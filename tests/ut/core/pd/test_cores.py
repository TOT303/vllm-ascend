# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the two PD core loops.

These run entirely on the host: the scheduler and runner are fakes, so the tests
pin down loop semantics (non-blocking harvest, handoff publication, back-pressure,
per-side quota) without an NPU.
"""

from __future__ import annotations

import os
import sys
import time
import threading
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pd_test_support  # noqa: E402,F401

from vllm_ascend.core.pd import cores  # noqa: E402
from vllm_ascend.core.pd.config import PDRuntimeConfig  # noqa: E402
from vllm_ascend.core.pd.handoff import DECODE, PREFILL, HandoffQueue, OwnershipMap  # noqa: E402
from vllm_ascend.core.pd.stats import PhaseStats  # noqa: E402


class _Batch:
    def __init__(self, tokens: int = 128) -> None:
        self.total_num_scheduled_tokens = tokens


class _Output:
    def __init__(self, finished=(), first_tokens=None, prompt_tokens=None, blocks=None) -> None:
        self.finished = list(finished)
        self.sampled_token_ids = dict(first_tokens or {})
        self.num_prompt_tokens = dict(prompt_tokens or {})
        self.block_ids = dict(blocks or {})


class _Handle:
    def __init__(self) -> None:
        self.output = None
        self.device_ms = 1.5
        self.ready_probe = None

    def get_output(self, block: bool = False):
        return self.output


class _FakeScheduler:
    def __init__(self, batches=(), finished=()) -> None:
        self._batches = list(batches)
        self._finished = list(finished)
        self.processed = []
        self.admitted = []
        self.requests = []

    def schedule(self):
        if not self._batches:
            return None
        return self._batches.pop(0)

    def process_outputs(self, output):
        self.processed.append(output)
        return list(self._finished)

    def queue_tokens(self):
        return 128 * len(self._batches)

    def has_work(self):
        return bool(self._batches)

    def admit_handoff(self, item):
        self.admitted.append(item)
        self.add_request(item.payload)

    def add_request(self, request):
        self.requests.append(request)


class _FakeRunner:
    def __init__(self) -> None:
        self.calls = []
        self.handles = []

    def execute(self, batch, side, grammar_output=None):
        handle = _Handle()
        self.calls.append((side, batch))
        self.handles.append(handle)
        return handle


def make_cfg(**overrides) -> PDRuntimeConfig:
    # Keep synthetic tick tests immediate; coalesce has its own tests below.
    defaults = dict(
        enabled=True, total_cores=20, max_inflight_prefill=1, prefill_coalesce_ms=0.0
    )
    defaults.update(overrides)
    return PDRuntimeConfig(**defaults)


class PrefillCoreTest(unittest.TestCase):
    def _build(self, cfg=None, finished=("r1",)):
        cfg = cfg or make_cfg()
        scheduler = _FakeScheduler(batches=[_Batch()], finished=finished)
        runner = _FakeRunner()
        handoff = HandoffQueue(cfg.handoff_capacity)
        ownership = OwnershipMap()
        ownership.claim("r1", PREFILL)
        core = cores.PrefillCore(
            cfg=cfg,
            scheduler=scheduler,
            runner=runner,
            stats=PhaseStats(PREFILL),
            handoff=handoff,
            ownership=ownership,
            quota_provider=lambda: 8,
            stop_event=threading.Event(),
        )
        return core, scheduler, runner, handoff, ownership

    def test_enqueue_then_harvest_publishes_handoff(self) -> None:
        core, scheduler, runner, handoff, ownership = self._build()
        self.assertTrue(core.tick())
        self.assertEqual(runner.calls[0][0], PREFILL)
        self.assertEqual(handoff.drain_ready(), [])

        runner.handles[0].output = _Output(
            finished=("r1",),
            first_tokens={"r1": 42},
            prompt_tokens={"r1": 128},
            blocks={"r1": (3, 4)},
        )
        core.tick()

        items = handoff.drain_ready()
        self.assertEqual(len(items), 1)
        item = items[0]
        self.assertEqual(item.req_id, "r1")
        self.assertEqual(item.first_token_id, 42)
        self.assertEqual(item.block_ids, (3, 4))
        self.assertEqual(item.num_prompt_tokens, 128)
        self.assertEqual(ownership.owner("r1"), DECODE)

    def test_inflight_window_limits_enqueue(self) -> None:
        core, scheduler, runner, handoff, _ = self._build()
        core.tick()
        core.tick()  # handle still pending, so no second forward
        self.assertEqual(len(runner.calls), 1)

    def test_full_handoff_is_retried_later(self) -> None:
        core, _, runner, handoff, _ = self._build(cfg=make_cfg(handoff_capacity=1))
        core.tick()
        runner.handles[0].output = _Output(finished=("r1",), prompt_tokens={"r1": 4})
        # Fill the queue with an unrelated ready item so capacity is taken.
        from vllm_ascend.core.pd.handoff import HandoffItem

        handoff.push(HandoffItem("other", (), 1))
        core.tick()
        self.assertEqual(len(handoff), 1)
        handoff.drain_ready()
        core.tick()
        self.assertEqual([i.req_id for i in handoff.drain_ready()], ["r1"])

    def test_idle_prefill_coalesces_before_first_forward(self) -> None:
        cfg = make_cfg(prefill_coalesce_ms=5.0)
        core, _, runner, _, _ = self._build(cfg=cfg)
        self.assertFalse(core.tick())
        self.assertEqual(runner.calls, [])
        self.assertGreater(core._idle_timeout(), 0.0)
        time.sleep(0.006)
        self.assertTrue(core.tick())
        self.assertEqual(len(runner.calls), 1)

    def test_batched_prefill_hands_off_all_requests_in_one_output(self) -> None:
        cfg = make_cfg()
        scheduler = _FakeScheduler(batches=[_Batch()], finished=("r1", "r2"))
        runner = _FakeRunner()
        handoff = HandoffQueue(cfg.handoff_capacity)
        ownership = OwnershipMap()
        ownership.claim("r1", PREFILL)
        ownership.claim("r2", PREFILL)
        core = cores.PrefillCore(
            cfg=cfg,
            scheduler=scheduler,
            runner=runner,
            stats=PhaseStats(PREFILL),
            handoff=handoff,
            ownership=ownership,
            quota_provider=lambda: 8,
            stop_event=threading.Event(),
        )
        self.assertTrue(core.tick())
        runner.handles[0].output = _Output(
            finished=("r1", "r2"),
            first_tokens={"r1": 11, "r2": 22},
            prompt_tokens={"r1": 16, "r2": 16},
            blocks={"r1": (1,), "r2": (2,)},
        )
        core.tick()
        items = handoff.drain_ready()
        self.assertEqual([item.req_id for item in items], ["r1", "r2"])
        self.assertEqual([item.first_token_id for item in items], [11, 22])
        self.assertEqual(ownership.owner("r1"), DECODE)
        self.assertEqual(ownership.owner("r2"), DECODE)


class DecodeCoreTest(unittest.TestCase):
    def _build(self, batches=()):
        cfg = make_cfg()
        scheduler = _FakeScheduler(batches=list(batches))
        runner = _FakeRunner()
        handoff = HandoffQueue(cfg.handoff_capacity)
        core = cores.DecodeCore(
            cfg=cfg,
            scheduler=scheduler,
            runner=runner,
            stats=PhaseStats(DECODE),
            handoff=handoff,
            quota_provider=lambda: 12,
            stop_event=threading.Event(),
        )
        return core, scheduler, runner, handoff

    def test_handoff_items_are_admitted(self) -> None:
        core, scheduler, _, handoff = self._build(batches=[_Batch()])
        from vllm_ascend.core.pd.handoff import HandoffItem

        handoff.push(HandoffItem("r1", (1,), 64, first_token_id=5, payload=object()))
        core.tick()
        self.assertEqual([item.req_id for item in scheduler.admitted], ["r1"])
        self.assertEqual(scheduler.requests, [scheduler.admitted[0].payload])

    def test_tick_does_not_wait_for_pending_prefill(self) -> None:
        core, _, _, _ = self._build()
        started = time.monotonic()
        core.tick()
        self.assertLess((time.monotonic() - started) * 1000.0, 50.0)

    def test_decode_quota_is_applied_per_side(self) -> None:
        cfg = make_cfg()
        seen = []
        original = cores.quota_scope

        class _Recorder:
            def __init__(self, value):
                self.value = value

            def __enter__(self):
                seen.append(self.value)
                return original(self.value).__enter__()

            def __exit__(self, *exc):
                return False

        cores.quota_scope = lambda value: _Recorder(value)
        try:
            core, _, _, _ = self._build()
            core.tick()
        finally:
            cores.quota_scope = original
        self.assertEqual(seen, [12])


if __name__ == "__main__":
    unittest.main()
