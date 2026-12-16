# SPDX-License-Identifier: Apache-2.0
"""Integration tests that actually *run* the concurrent-PD engine.

The unit tests next to this file exercise each piece in isolation; none of them
calls ``PDEngineCore.start()`` (the test runner there asserts if executed). In
production ``build_engine`` is not wired into the engine core yet, so the two
threaded loops, the handoff, the ownership transfer and the per-phase quota were
never executed end to end. These tests close that gap: they start the real
engine, drive real requests through prefill -> decode -> completion with a
controllable device double, and assert the concurrent contract:

* the two cores run in parallel (decode of one request overlaps prefill of another);
* a request's decode starts only after its own prefill finished (per-request order);
* ownership transfers prefill -> decode exactly once and is released on completion;
* each phase launches under its own AI Core quota, and the two sum to the total;
* a slow prefill never stalls the decode tick;
* handoff back-pressure loses no request;
* aborts reach the owning core.

The device double simulates async forwards with a wall-clock delay, so the whole
file runs on a CPU-only box (no torch / torch_npu / NPU needed).
"""

from __future__ import annotations

import os
import sys
import threading
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pd_test_support  # noqa: E402,F401

from vllm_ascend.core.pd.config import PDRuntimeConfig  # noqa: E402
from vllm_ascend.core.pd.engine import PDEngineCore  # noqa: E402
from vllm_ascend.core.pd.handoff import DECODE, PREFILL, HandoffItem  # noqa: E402
from vllm_ascend.core.pd.quota import get_quota  # noqa: E402


def make_cfg(**overrides) -> PDRuntimeConfig:
    defaults = dict(
        enabled=True,
        total_cores=20,
        core_buckets=(2, 6, 10, 14, 18),
        # Keep the split fixed during a test unless a test drives control_tick.
        control_interval_ms=100000.0,
        max_inflight_prefill=4,
        handoff_capacity=1024,
    )
    defaults.update(overrides)
    return PDRuntimeConfig(**defaults)


class Request:
    def __init__(self, req_id: str, prompt_tokens: int = 8, max_tokens: int = 6) -> None:
        self.request_id = req_id
        self.prompt_tokens = prompt_tokens
        self.max_tokens = max_tokens
        self.output_tokens: list[int] = []


class Batch:
    def __init__(self, req_ids: list[str], tokens: int, side: str) -> None:
        self.req_ids = list(req_ids)
        self.total_num_scheduled_tokens = tokens
        self.side = side


class Output:
    def __init__(self, req_ids: list[str], token: int) -> None:
        self.req_ids = list(req_ids)
        self.sampled_token_ids = {rid: [token] for rid in req_ids}


class Handle:
    """A forward that completes after a wall-clock delay (non-blocking probe).

    An optional ``gate`` event holds completion open even after the delay has
    elapsed, so a test can pin a forward "in flight" deterministically.
    """

    def __init__(self, output: Output, delay_s: float, gate: threading.Event | None = None) -> None:
        self._output = output
        self._done_at = time.monotonic() + delay_s
        self._gate = gate
        self.device_ms = delay_s * 1000.0

    def _complete(self) -> bool:
        if time.monotonic() < self._done_at:
            return False
        return self._gate is None or self._gate.is_set()

    def get_output(self, block: bool = False):
        if block:
            wait = self._done_at - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            if self._gate is not None:
                self._gate.wait()
        return self._output if self._complete() else None

    @property
    def ready_probe(self):
        return self

    def query(self) -> bool:
        return self._complete()


class RecordingRunner:
    """Device double: records every launch (side, requests, quota, time)."""

    def __init__(self, prefill_delay_s: float = 0.02, decode_delay_s: float = 0.004) -> None:
        self.prefill_delay_s = prefill_delay_s
        self.decode_delay_s = decode_delay_s
        self.lock = threading.Lock()
        self.launches: list[dict] = []
        self._token = 1000
        # when set, decode forwards stay in flight until the event is set
        self.decode_gate: threading.Event | None = None

    def execute(self, batch: Batch, side: str, grammar_output=None) -> Handle:
        with self.lock:
            self._token += 1
            token = self._token
            self.launches.append(
                {
                    "side": side,
                    "req_ids": tuple(batch.req_ids),
                    "quota": get_quota(),
                    "start": time.monotonic(),
                    "delay": self.prefill_delay_s if side == PREFILL else self.decode_delay_s,
                }
            )
        delay = self.prefill_delay_s if side == PREFILL else self.decode_delay_s
        gate = self.decode_gate if side == DECODE else None
        return Handle(Output(batch.req_ids, token), delay, gate=gate)

    def launches_for(self, side: str, req_id: str) -> list[dict]:
        with self.lock:
            return [l for l in self.launches if l["side"] == side and req_id in l["req_ids"]]


class PhaseSchedulerDouble:
    """Faithful PhaseScheduler + the prefill/decode hooks the cores call."""

    def __init__(self, side: str, runner: RecordingRunner) -> None:
        self.side = side
        self.runner = runner
        self.lock = threading.Lock()
        self.waiting: list[Request] = []
        self.running: dict[str, Request] = {}
        self.completed: dict[str, Request] = {}
        # prefill keeps finished prompts here so the handoff builder can still
        # attach the request object as payload after it leaves the running set
        self.prefill_finished: dict[str, Request] = {}
        self.aborted: list[str] = []
        # per-request timeline, for ordering / concurrency assertions
        self.prefill_done_at: dict[str, float] = {}
        self.decode_first_at: dict[str, float] = {}
        self.decode_last_at: dict[str, float] = {}
        # A real decode scheduler advances its running batch one step at a time;
        # it does not re-launch requests whose forward is still in flight. Model
        # that so the decode core idles (releasing the GIL) while a step is
        # pending, instead of busy-spinning duplicate batches.
        self._decode_pending = False

    # -- PhaseScheduler protocol ------------------------------------------
    def add_request(self, request: Request) -> None:
        with self.lock:
            self.waiting.append(request)

    def has_work(self) -> bool:
        with self.lock:
            return bool(self.waiting or self.running)

    def queue_tokens(self) -> int:
        with self.lock:
            if self.side == PREFILL:
                return sum(r.prompt_tokens for r in self.waiting) + sum(
                    r.prompt_tokens for r in self.running.values()
                )
            return len(self.running)

    def schedule(self):
        with self.lock:
            if self.side == PREFILL:
                if not self.waiting:
                    return None
                batch_reqs = self.waiting
                self.waiting = []
                for r in batch_reqs:
                    self.running[r.request_id] = r
                tokens = sum(r.prompt_tokens for r in batch_reqs)
                return Batch([r.request_id for r in batch_reqs], tokens, PREFILL)
            if not self.running:
                return None
            if self._decode_pending:
                return None
            reqs = list(self.running.values())
            self._decode_pending = True
            return Batch([r.request_id for r in reqs], len(reqs), DECODE)

    def process_outputs(self, output: Output):
        now = time.monotonic()
        left: list[str] = []
        with self.lock:
            if self.side == DECODE:
                self._decode_pending = False
            for rid in output.req_ids:
                token = output.sampled_token_ids[rid][0]
                if self.side == PREFILL:
                    req = self.running.pop(rid, None)
                    if req is None:
                        continue
                    req.output_tokens.append(token)  # first token sampled by prefill
                    self.prefill_finished[rid] = req
                    self.prefill_done_at[rid] = now
                    left.append(rid)
                else:
                    req = self.running.get(rid)
                    if req is None:
                        continue
                    if rid not in self.decode_first_at:
                        self.decode_first_at[rid] = now
                    self.decode_last_at[rid] = now
                    req.output_tokens.append(token)
                    if len(req.output_tokens) >= req.max_tokens:
                        self.running.pop(rid, None)
                        self.completed[rid] = req
                        left.append(rid)
        return left

    def finish_requests(self, req_ids, finished_status=None) -> None:
        with self.lock:
            for rid in req_ids:
                self.aborted.append(rid)
                self.running.pop(rid, None)
                self.waiting = [r for r in self.waiting if r.request_id != rid]

    # -- hooks the cores use ----------------------------------------------
    def handoff_item(self, req_id: str, first_token):
        req = (
            self.prefill_finished.get(req_id)
            or self.running.get(req_id)
            or self.completed.get(req_id)
        )
        prompt = req.prompt_tokens if req is not None else 0
        return HandoffItem(
            req_id=req_id,
            block_ids=(hash(req_id) % 1000,),
            num_prompt_tokens=prompt,
            first_token_id=first_token,
            payload=req,
            ready=None,
        )

    def admit_handoff(self, item: HandoffItem) -> None:
        req = item.payload
        if req is None:
            return
        with self.lock:
            if req.request_id not in self.completed:
                self.running[req.request_id] = req


class Harness:
    def __init__(self, cfg: PDRuntimeConfig | None = None, **runner_kw) -> None:
        self.cfg = cfg or make_cfg()
        self.runner = RecordingRunner(**runner_kw)
        self.prefill = PhaseSchedulerDouble(PREFILL, self.runner)
        self.decode = PhaseSchedulerDouble(DECODE, self.runner)
        self.engine = PDEngineCore(
            self.cfg, self.prefill, self.decode, self.runner, total_cores=self.cfg.total_cores
        )

    def __enter__(self) -> "Harness":
        self.engine.start()
        return self

    def __exit__(self, *exc) -> None:
        self.engine.stop()
        self.engine.join(timeout=5.0)

    def wait_until(self, predicate, timeout: float = 10.0, interval: float = 0.005) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if predicate():
                return True
            time.sleep(interval)
        return predicate()

    def all_completed(self, req_ids) -> bool:
        with self.decode.lock:
            return all(rid in self.decode.completed for rid in req_ids)


class EngineIntegrationTest(unittest.TestCase):
    def test_requests_flow_prefill_to_decode_to_completion(self) -> None:
        ids = [f"r{i}" for i in range(6)]
        with Harness() as h:
            for i, rid in enumerate(ids):
                h.engine.add_request(Request(rid, prompt_tokens=8, max_tokens=5))
            ok = h.wait_until(lambda: h.all_completed(ids))
            self.assertTrue(ok, "requests did not all complete")
            for rid in ids:
                req = h.decode.completed[rid]
                self.assertEqual(len(req.output_tokens), 5, f"{rid} wrong token count")
            # handoff delivered every request exactly once
            self.assertEqual(h.engine.handoff.stats[2], len(ids))
            # ownership transferred prefill -> decode for each
            for rid in ids:
                self.assertEqual(h.engine.ownership.owner(rid), DECODE)
            # metrics reflect a legal split
            snap = h.engine.snapshot()
            self.assertEqual(snap["prefill_cores"] + snap["decode_cores"], 20)
            self.assertEqual(snap["total_cores"], 20)
            # releasing bookkeeping clears ownership
            for rid in ids:
                h.engine.forget_request(rid)
            self.assertEqual(len(h.engine.ownership), 0)

    def test_per_request_decode_starts_after_its_own_prefill(self) -> None:
        ids = [f"r{i}" for i in range(5)]
        with Harness() as h:
            for rid in ids:
                h.engine.add_request(Request(rid, max_tokens=4))
            self.assertTrue(h.wait_until(lambda: h.all_completed(ids)))
            for rid in ids:
                p_done = h.prefill.prefill_done_at[rid]
                d_first = h.decode.decode_first_at[rid]
                self.assertGreaterEqual(
                    d_first, p_done, f"{rid} decoded before its prefill finished"
                )

    def test_two_cores_run_in_parallel(self) -> None:
        # Pin A's decode in flight with a gate, then run B's prefill to
        # completion. If the two cores were a global phase barrier, B's prefill
        # could not finish while A's decode is still pending. The gate makes the
        # overlap deterministic instead of a wall-clock race.
        gate = threading.Event()
        with Harness(prefill_delay_s=0.03, decode_delay_s=0.004) as h:
            h.runner.decode_gate = gate
            h.engine.add_request(Request("A", max_tokens=20))
            self.assertTrue(
                h.wait_until(lambda: bool(h.runner.launches_for(DECODE, "A"))),
                "A never launched a decode forward",
            )
            a_start = h.runner.launches_for(DECODE, "A")[0]["start"]
            # A is in flight but gated: it has produced no token yet
            self.assertNotIn("A", h.decode.decode_first_at)
            h.engine.add_request(Request("B", max_tokens=3))
            self.assertTrue(
                h.wait_until(lambda: "B" in h.prefill.prefill_done_at),
                "B's prefill did not complete while A's decode was in flight",
            )
            b_done = h.prefill.prefill_done_at["B"]
            self.assertLessEqual(a_start, b_done, "B prefill ran only after A decode finished")
            # A's decode is still pending -- the cores genuinely overlapped
            self.assertNotIn("A", h.decode.decode_first_at)
            gate.set()
            self.assertTrue(h.wait_until(lambda: h.all_completed(["A", "B"])))
            self.assertEqual(len(h.decode.completed["A"].output_tokens), 20)
            self.assertEqual(len(h.decode.completed["B"].output_tokens), 3)

    def test_each_phase_launches_under_its_own_quota(self) -> None:
        with Harness() as h:
            # Pin the initial 10/10 split: add_request() now wakes the
            # controller synchronously (peer_idle would otherwise move it).
            h.engine._static_split = (10, 10)
            h.engine.controller._prefill_cores = 10
            self.assertEqual(h.engine.prefill_cores, 10)
            self.assertEqual(h.engine.decode_cores, 10)
            ids = [f"r{i}" for i in range(4)]
            for rid in ids:
                h.engine.add_request(Request(rid, max_tokens=4))
            self.assertTrue(h.wait_until(lambda: h.all_completed(ids)))
            p_launches = [l for l in h.runner.launches if l["side"] == PREFILL]
            d_launches = [l for l in h.runner.launches if l["side"] == DECODE]
            self.assertTrue(p_launches and d_launches)
            for l in p_launches:
                self.assertEqual(l["quota"], 10, "prefill launched under wrong quota")
            for l in d_launches:
                self.assertEqual(l["quota"], 10, "decode launched under wrong quota")
            self.assertEqual(p_launches[0]["quota"] + d_launches[0]["quota"], 20)

    def test_slow_prefill_does_not_stall_decode(self) -> None:
        # One very slow prefill (S) and one long-lived decode request (F). F must
        # keep producing tokens while S's prefill is still in flight -- a 50 ms
        # prefill cannot stretch the decode tick.
        def f_tokens(h):
            with h.decode.lock:
                req = h.decode.running.get("F") or h.decode.completed.get("F")
                return len(req.output_tokens) if req is not None else 0

        with Harness(prefill_delay_s=0.02, decode_delay_s=0.004) as h:
            h.engine.add_request(Request("F", max_tokens=400))
            self.assertTrue(h.wait_until(lambda: "F" in h.decode.decode_first_at))
            # make S's prefill slow, then admit it while F is mid-decode
            h.runner.prefill_delay_s = 0.5
            h.engine.add_request(Request("S", prompt_tokens=8, max_tokens=3))
            self.assertTrue(h.wait_until(lambda: bool(h.runner.launches_for(PREFILL, "S"))))
            baseline = f_tokens(h)
            # S's prefill needs 0.5 s; within 0.25 s of that window F must advance
            advanced = h.wait_until(lambda: f_tokens(h) > baseline, timeout=0.25)
            self.assertTrue(advanced, "decode stalled while a slow prefill was in flight")
            # and S's prefill is genuinely still in flight at that point
            self.assertNotIn("S", h.prefill.prefill_done_at)
            h.runner.prefill_delay_s = 0.02
            self.assertTrue(h.wait_until(lambda: h.all_completed(["S"]), timeout=10.0))

    def test_handoff_backpressure_loses_nothing(self) -> None:
        ids = [f"r{i}" for i in range(12)]
        cfg = make_cfg(handoff_capacity=1, max_inflight_prefill=1)
        with Harness(cfg=cfg) as h:
            for rid in ids:
                h.engine.add_request(Request(rid, max_tokens=3))
            self.assertTrue(h.wait_until(lambda: h.all_completed(ids), timeout=15.0))
            self.assertEqual(h.engine.handoff.stats[2], len(ids))
            for rid in ids:
                self.assertEqual(len(h.decode.completed[rid].output_tokens), 3)

    def test_abort_reaches_owning_core(self) -> None:
        with Harness() as h:
            h.engine.add_request(Request("P", max_tokens=50))
            self.assertTrue(h.wait_until(lambda: bool(h.runner.launches_for(PREFILL, "P"))))
            # abort while still owned by prefill (before handoff completes)
            h.engine.ownership.transfer("P", PREFILL, DECODE)  # simulate handoff ownership
            h.engine.abort_request("P")
            self.assertIn("P", h.decode.aborted)
            self.assertIsNone(h.engine.ownership.owner("P"))
            self.assertNotIn("P", h.engine.requests)

    def test_control_tick_moves_split_and_records_reason(self) -> None:
        with Harness() as h:
            h.engine.add_request(Request("load", prompt_tokens=4096, max_tokens=2))
            # give the prefill side a visible queue, then drive a tick manually
            self.assertTrue(h.wait_until(lambda: h.prefill.queue_tokens() > 0 or bool(h.runner.launches)))
            decision = h.engine.control_tick()
            self.assertEqual(decision.prefill_cores + decision.decode_cores, 20)
            self.assertIsNotNone(h.engine.last_decision)
            snap = h.engine.snapshot()
            self.assertEqual(snap["last_reason"], decision.reason)
            self.assertEqual(snap["prefill_cores"], decision.prefill_cores)

    def test_event_driven_split_parks_and_uses_full_core_decode(self) -> None:
        # A single request: arrival urgently gives prefill its bucket, then
        # prefill draining must immediately park prefill at 0 and run decode on
        # all 20 cores (no waiting for a 20 ms control period, no stale state).
        with Harness() as h:
            h.engine.add_request(Request("solo", prompt_tokens=16, max_tokens=4))
            self.assertTrue(h.wait_until(lambda: h.all_completed(["solo"])))
            final = h.engine.control_tick(urgent=True)
            self.assertEqual(final.prefill_cores, 0)
            self.assertEqual(final.decode_cores, 20)
            decode_quotas = {l["quota"] for l in h.runner.launches if l["side"] == DECODE}
            self.assertIn(20, decode_quotas, "decode did not launch under the full-core bucket")
            self.assertNotIn(2, decode_quotas, "decode launched under the prefill-heavy split")


if __name__ == "__main__":
    unittest.main()