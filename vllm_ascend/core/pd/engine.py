# SPDX-License-Identifier: Apache-2.0
"""Engine wiring for concurrent in-process PD execution.

Topology::

    PDEngineCore
    |-- PrefillCore (thread) : Scheduler_P -> execute on stream_p
    |-- DecodeCore  (thread) : Scheduler_D -> execute on stream_d
    |-- control thread       : SplitController -> prefill core count
    `-- shared: model, weights, KV pool, block manager, sampler

The only cross-core dependency is per request: a request becomes visible to the
decode core once its own prefill has finished. Everything else — step cadence,
batch composition, back-pressure, core count — is independent.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, Dict, Optional

from vllm_ascend.core.pd.config import PDRuntimeConfig
from vllm_ascend.core.pd.controller import (
    EventSplitController,
    PredictiveSplitController,
    SloSplitController,
    SplitController,
    SplitDecision,
)
from vllm_ascend.core.pd.cores import DecodeCore, PhaseRunner, PhaseScheduler, PrefillCore
from vllm_ascend.core.pd.handoff import DECODE, PREFILL, HandoffQueue, OwnershipMap
from vllm_ascend.core.pd.quota import probe_total_cores, set_quota
from vllm_ascend.core.pd.stats import PDMetrics, PhaseStats, RequestView

logger = logging.getLogger(__name__)

_CONTROLLERS = {
    "pressure": SplitController,
    "slo": SloSplitController,
    "predictive": PredictiveSplitController,
    "event": EventSplitController,
}


class PDEngineCore:
    """Owns both scheduling cores and the split controller."""

    def __init__(
        self,
        cfg: PDRuntimeConfig,
        prefill_scheduler: PhaseScheduler,
        decode_scheduler: PhaseScheduler,
        runner: PhaseRunner,
        total_cores: Optional[int] = None,
        handoff: Optional[HandoffQueue] = None,
    ) -> None:
        self.cfg = cfg
        total = int(total_cores if total_cores is not None else cfg.total_cores)
        if total <= 0:
            total = probe_total_cores()
        if total <= 0:
            raise ValueError(
                "concurrent PD needs the device AI Core count: pass --pd-total-cores "
                "or make sure torch_npu can report it"
            )
        self.total_cores = total
        # Resolve total_cores before deriving buckets; otherwise cfg.buckets is
        # (0,) and the controller pins prefill to 0 cores forever.
        cfg = cfg.with_total_cores(total)
        self.cfg = cfg
        self._runner = runner
        self._static_split = None
        try:
            from vllm_ascend.worker.v2.pd_phase import static_core_split

            self._static_split = static_core_split()
        except Exception:
            self._static_split = None

        self.handoff = handoff or HandoffQueue(cfg.handoff_capacity)
        self.ownership = OwnershipMap()
        self.requests: Dict[str, Any] = {}
        # Arrival timestamps, used to measure TTFT for the SLO controller.
        self._arrivals: Dict[str, float] = {}
        controller_cls = _CONTROLLERS.get(cfg.controller, SplitController)
        self.controller = controller_cls(cfg, total_cores=total)
        if self._static_split is not None:
            static_p, static_d = self._static_split
            if static_p + static_d != total:
                logger.warning(
                    "Concurrent P/D static split %s does not sum to total cores %d",
                    self._static_split,
                    total,
                )
            # Keep controller/quota providers consistent with the static env
            # split (worker streams/graphs already use it).
            self.controller._prefill_cores = int(static_p)

        self.prefill_stats = PhaseStats(PREFILL)
        self.decode_stats = PhaseStats(DECODE)
        self.metrics = PDMetrics(self.prefill_stats, self.decode_stats)

        self._stop = threading.Event()
        self._prefill = PrefillCore(
            cfg=cfg,
            scheduler=prefill_scheduler,
            runner=runner,
            stats=self.prefill_stats,
            handoff=self.handoff,
            ownership=self.ownership,
            quota_provider=self._prefill_quota,
            stop_event=self._stop,
            reserve_provider=self._reserve_blocks,
            request_provider=self.requests.get,
            arrival_provider=self._arrivals.get,
            state_change=self._on_core_state_change,
        )
        self._decode = DecodeCore(
            cfg=cfg,
            scheduler=decode_scheduler,
            runner=runner,
            stats=self.decode_stats,
            handoff=self.handoff,
            quota_provider=self._decode_quota,
            stop_event=self._stop,
            state_change=self._on_core_state_change,
        )
        self._control_thread: Optional[threading.Thread] = None
        self._control_lock = threading.Lock()
        self._last_decision: Optional[SplitDecision] = None
        self._event_driven = bool(getattr(self.controller, "is_event_driven", False))
        self.handoff.set_wake_callback(self._decode.wake)

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        self._stop.clear()
        self._apply_split(self.controller.prefill_cores)
        self._prefill.start()
        self._decode.start()
        self._control_thread = threading.Thread(target=self._control_loop, name="pd-control", daemon=True)
        self._control_thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.handoff.close()
        # Break any idle phase thread out of its wake wait before join().
        self._prefill.wake()
        self._decode.wake()

    def join(self, timeout: Optional[float] = None) -> None:
        self._prefill.join(timeout)
        self._decode.join(timeout)
        if self._control_thread is not None:
            self._control_thread.join(timeout)
        if self._prefill.last_error is not None:
            raise RuntimeError("prefill core failed") from self._prefill.last_error
        if self._decode.last_error is not None:
            raise RuntimeError("decode core failed") from self._decode.last_error

    # -- request routing ---------------------------------------------------
    def add_request(self, request: Any, phase: str = PREFILL, publish: bool = True) -> None:
        req_id = getattr(request, "request_id", None) or getattr(request, "req_id", None)
        if req_id is None:
            raise ValueError("request has no request_id")
        req_id = str(req_id)
        self.requests[req_id] = request
        self._arrivals[req_id] = time.monotonic()
        self.ownership.claim(req_id, phase)
        if phase == PREFILL:
            self._prefill.scheduler.add_request(request)
            # Wake the controller on arrival so a single-batch prefill is not
            # launched on a stale decode-heavy split before the next 20 ms tick.
            # The EngineCore input drain defers this for a whole batch of
            # requests, so back-to-back arrivals are woken/scheduled once.
            if publish:
                self.control_tick(urgent=True)
                self._prefill.wake()
        else:
            self._decode.scheduler.add_request(request)
            if publish:
                self.control_tick(urgent=True)
                self._decode.wake()

    def flush_arrivals(self) -> None:
        """Publish a deferred batch of new prefill requests in one wake."""
        self.control_tick(urgent=True)
        self._prefill.wake()

    def _collect_request_views(self, core: Any, phase: str) -> tuple:
        """Copy lightweight per-request state from the scheduler.

        Works with the real vLLM scheduler (``requests`` mapping) and with the
        unit-test scheduler doubles (waiting list / running dict). Any
        concurrent mutation just yields a partial snapshot, which is fine for
        a periodic controller.
        """
        scheduler = core.scheduler
        now = time.monotonic()
        items = []
        try:
            reqs = getattr(scheduler, "requests", None)
            if isinstance(reqs, Mapping):
                items.extend(list(reqs.items()))
            if not items:
                for attr in ("waiting", "running", "kv_holding_waiting"):
                    bucket = getattr(scheduler, attr, None)
                    if isinstance(bucket, Mapping):
                        items.extend(list(bucket.items()))
                    elif bucket:
                        items.extend(
                            (getattr(req, "request_id", str(idx)), req)
                            for idx, req in enumerate(list(bucket))
                        )
        except Exception:
            pass
        views = []
        seen = set()
        for raw_id, request in items:
            req_id = str(raw_id or getattr(request, "request_id", "") or "")
            if not req_id or req_id in seen:
                continue
            seen.add(req_id)
            try:
                prompt = int(
                    getattr(request, "num_prompt_tokens", None)
                    or getattr(request, "prompt_tokens", 0)
                    or 0
                )
                computed = int(getattr(request, "num_computed_tokens", 0) or 0)
                output_ids = getattr(request, "output_token_ids", None)
                if output_ids is None:
                    output_ids = getattr(request, "output_tokens", None)
                output_len = len(output_ids or ())
                if phase == DECODE:
                    remaining = 1
                    context = prompt + output_len
                else:
                    remaining = max(prompt - computed, 0)
                    context = max(computed, 0)
                arrival = self._arrivals.get(req_id)
                age_ms = max((now - arrival) * 1000.0, 0.0) if arrival is not None else 0.0
                views.append(
                    RequestView(
                        req_id=req_id,
                        phase=phase,
                        remaining_tokens=remaining,
                        context_tokens=context,
                        age_ms=age_ms,
                    )
                )
            except Exception:
                continue
            if len(views) >= 256:
                break
        return tuple(views)

    def _live_snapshot(self, core: Any, stats: PhaseStats, phase: str = "") -> Any:
        """Combine live scheduler state with the EWMA stats for the controller.

        ``PhaseStats.batch_tokens`` is only updated at the end of a tick, so
        right after a phase finishes a batch it still holds the previous
        batch's token count. That stale value kept ``is_idle`` false after
        prefill drained and left decode launching its first step under the
        prefill-heavy split. Live state decides whether the phase has work;
        ``batch_tokens`` is cleared once it has none.
        """
        snap = stats.snapshot()
        executing = bool(getattr(core, "_executing", False))
        inflight = len(core._inflight) + (1 if executing else 0)
        live_queue = int(core.scheduler.queue_tokens())
        has_work = executing or inflight > 0 or live_queue > 0
        if not has_work:
            live_queue = 0
            batch_tokens = 0
        else:
            batch_tokens = snap.batch_tokens
            if executing:
                # During the blocking execute the scheduler may already have
                # moved the batch out of its waiting queue; keep the queued
                # token count published at tick start as a pressure signal.
                live_queue = max(live_queue, snap.queue_tokens)
        views = self._collect_request_views(core, phase) if phase and self._event_driven and has_work else ()
        return replace(
            snap,
            queue_tokens=max(live_queue, 0),
            inflight=inflight,
            batch_tokens=batch_tokens,
            requests=views,
        )

    def _on_core_state_change(self) -> None:
        """Event-driven split update when a phase gains or drains work.

        Called synchronously from a phase thread right after its scheduler
        state changes (prefill handoff / decode completion), so the next step
        already runs under the new split instead of waiting up to one 20 ms
        control interval.
        """
        try:
            self.control_tick(urgent=True)
        except Exception:  # pragma: no cover - defensive
            logger.exception("PD event-driven split update failed")

    def abort_request(self, req_id: str) -> None:
        req_id = str(req_id)
        owner = self.ownership.owner(req_id)
        if owner == PREFILL:
            self._prefill.scheduler.finish_requests([req_id], finished_status=None)
        elif owner == DECODE:
            self._decode.scheduler.finish_requests([req_id], finished_status=None)
        self.ownership.release(req_id)
        self.requests.pop(req_id, None)
        self._arrivals.pop(req_id, None)
        self.control_tick(urgent=True)
        self._prefill.wake()
        self._decode.wake()

    def forget_request(self, req_id: str) -> None:
        """Drop bookkeeping once a request has finished on either side."""
        self.ownership.release(req_id)
        self.requests.pop(req_id, None)
        self._arrivals.pop(req_id, None)

    # -- quotas ------------------------------------------------------------
    def _reserve_blocks(self) -> int:
        return self.controller.reserve_blocks(self.decode_stats.snapshot())
    def _prefill_quota(self) -> int:
        return self.controller.prefill_cores

    def _decode_quota(self) -> int:
        return self.controller.decode_cores

    def _apply_split(self, prefill_cores: int) -> None:
        self.metrics.note_split(prefill_cores, self.total_cores)
        setter = getattr(self._runner, "set_split", None)
        if setter is not None:
            setter(int(prefill_cores), int(self.total_cores) - int(prefill_cores))

    @property
    def prefill_cores(self) -> int:
        return self.controller.prefill_cores

    @property
    def decode_cores(self) -> int:
        return self.controller.decode_cores

    # -- control loop ------------------------------------------------------
    def _scan_interval_s(self) -> float:
        getter = getattr(self.controller, "scan_interval_ms", None)
        if callable(getter):
            try:
                return max(float(getter()), 1.0) / 1000.0
            except Exception:
                pass
        return max(self.cfg.control_interval_ms, 1.0) / 1000.0

    def _control_loop(self) -> None:
        while not self._stop.is_set():
            interval = self._scan_interval_s()
            self._stop.wait(interval)
            if self._stop.is_set():
                break
            try:
                self.control_tick()
            except Exception:  # pragma: no cover - defensive
                logger.exception("PD split controller tick failed")

    def control_tick(self, urgent: bool = False) -> SplitDecision:
        """Run one controller iteration; exposed for tests and diagnostics."""
        with self._control_lock:
            if self._static_split is not None:
                p, d = self._static_split
                decision = SplitDecision(int(p), int(d), "static")
            else:
                apply_getter = getattr(self.controller, "note_apply_ms", None)
                runner_getter = getattr(self._runner, "last_apply_ms", None)
                if callable(apply_getter) and callable(runner_getter):
                    try:
                        apply_getter(float(runner_getter()))
                    except Exception:
                        pass
                # Read live queue/inflight from the schedulers instead of only
                # PhaseStats: during a blocking runner.execute() the owner
                # thread cannot publish its tick-end stats, which made an
                # active phase look idle to the controller.
                p_snap = self._live_snapshot(self._prefill, self.prefill_stats, PREFILL)
                d_snap = self._live_snapshot(self._decode, self.decode_stats, DECODE)
                decision = self.controller.update(p_snap, d_snap, urgent=urgent)
            changed = self._last_decision is None or decision.prefill_cores != self._last_decision.prefill_cores
            self._last_decision = decision
            self._apply_split(decision.prefill_cores)
        if os.environ.get("VLLM_ASCEND_PD_TRACE", "0") == "1":
            logger.info(
                "PD trace split prefill=%d decode=%d reason=%s t=%.4f",
                decision.prefill_cores, decision.decode_cores, decision.reason, time.monotonic(),
            )
            info_getter = getattr(self.controller, "last_event_info", None)
            if self._event_driven and callable(info_getter) and (changed or int(getattr(self.controller, "_scan_count", 0)) % 50 == 0):
                try:
                    info = info_getter()
                    rt = info.get("runtime", {})
                    logger.info(
                        "PD event %s target=%s mode=%s runtime step=%.1f host=%.1f apply=%.1f react=%.1f scan=%.1f lead=%.1f dwell=%.1f margin=%.2f "
                        "p_ready=%s d_ready=%s p_samples=%s d_samples=%s current_tbt=%s target_tbt=%s current_ttft=%s events=%s scans=%s",
                        info.get("reason"), info.get("target"), info.get("mode"),
                        float(rt.get("step_ms", 0.0)), float(rt.get("host_ms", 0.0)),
                        float(rt.get("apply_ms", 0.0)),
                        float(rt.get("react_ms", 0.0)), float(rt.get("scan_ms", 0.0)),
                        float(rt.get("trigger_lead_ms", 0.0)), float(rt.get("dwell_ms", 0.0)),
                        float(rt.get("margin", 0.0)),
                        info.get("p_ready"), info.get("d_ready"),
                        info.get("p_samples"), info.get("d_samples"),
                        None if info.get("current_tbt") is None else round(float(info.get("current_tbt")), 1),
                        None if info.get("target_tbt") is None else round(float(info.get("target_tbt")), 1),
                        None if info.get("current_ttft") is None else round(float(info.get("current_ttft")), 1),
                        info.get("event_count", getattr(self.controller, "_event_count", 0)),
                        info.get("scan_count", getattr(self.controller, "_scan_count", 0)),
                    )
                except Exception:
                    pass
        logger.debug(
            "pd split: prefill=%d decode=%d reason=%s p_pressure=%.2f d_pressure=%.2f",
            decision.prefill_cores,
            decision.decode_cores,
            decision.reason,
            decision.prefill_pressure,
            decision.decode_pressure,
        )
        return decision

    @property
    def last_decision(self) -> Optional[SplitDecision]:
        return self._last_decision

    # -- observability -----------------------------------------------------
    def snapshot(self) -> Dict[str, Any]:
        data = self.metrics.snapshot()
        ready, pending, delivered = self.handoff.stats
        data.update(
            {
                "handoff_ready": ready,
                "handoff_pending": pending,
                "handoff_delivered": delivered,
                "owned_requests": len(self.ownership),
                "last_reason": None if self._last_decision is None else self._last_decision.reason,
            }
        )
        return data

    def _sync_quota(self) -> None:
        """Apply this thread's quota before launching kernels (used on start)."""
        set_quota(self.controller.prefill_cores)
