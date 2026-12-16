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
from typing import Any, Dict, Optional

from vllm_ascend.core.pd.config import PDRuntimeConfig
from vllm_ascend.core.pd.controller import (
    PredictiveSplitController,
    SloSplitController,
    SplitController,
    SplitDecision,
)
from vllm_ascend.core.pd.cores import DecodeCore, PhaseRunner, PhaseScheduler, PrefillCore
from vllm_ascend.core.pd.handoff import DECODE, PREFILL, HandoffQueue, OwnershipMap
from vllm_ascend.core.pd.quota import probe_total_cores, set_quota
from vllm_ascend.core.pd.stats import PDMetrics, PhaseStats

logger = logging.getLogger(__name__)

_CONTROLLERS = {
    "pressure": SplitController,
    "slo": SloSplitController,
    "predictive": PredictiveSplitController,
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

        self.handoff = handoff or HandoffQueue(cfg.handoff_capacity)
        self.ownership = OwnershipMap()
        self.requests: Dict[str, Any] = {}
        # Arrival timestamps, used to measure TTFT for the SLO controller.
        self._arrivals: Dict[str, float] = {}
        controller_cls = _CONTROLLERS.get(cfg.controller, SplitController)
        self.controller = controller_cls(cfg, total_cores=total)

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
        )
        self._decode = DecodeCore(
            cfg=cfg,
            scheduler=decode_scheduler,
            runner=runner,
            stats=self.decode_stats,
            handoff=self.handoff,
            quota_provider=self._decode_quota,
            stop_event=self._stop,
        )
        self._control_thread: Optional[threading.Thread] = None
        self._last_decision: Optional[SplitDecision] = None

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
    def add_request(self, request: Any, phase: str = PREFILL) -> None:
        req_id = getattr(request, "request_id", None) or getattr(request, "req_id", None)
        if req_id is None:
            raise ValueError("request has no request_id")
        req_id = str(req_id)
        self.requests[req_id] = request
        self._arrivals[req_id] = time.monotonic()
        self.ownership.claim(req_id, phase)
        if phase == PREFILL:
            self._prefill.scheduler.add_request(request)
        else:
            self._decode.scheduler.add_request(request)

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

    @property
    def prefill_cores(self) -> int:
        return self.controller.prefill_cores

    @property
    def decode_cores(self) -> int:
        return self.controller.decode_cores

    # -- control loop ------------------------------------------------------
    def _control_loop(self) -> None:
        interval = max(self.cfg.control_interval_ms, 1.0) / 1000.0
        while not self._stop.is_set():
            self._stop.wait(interval)
            if self._stop.is_set():
                break
            try:
                self.control_tick()
            except Exception:  # pragma: no cover - defensive
                logger.exception("PD split controller tick failed")

    def control_tick(self) -> SplitDecision:
        """Run one controller iteration; exposed for tests and diagnostics."""
        decision = self.controller.update(self.prefill_stats.snapshot(), self.decode_stats.snapshot())
        self._last_decision = decision
        self._apply_split(decision.prefill_cores)
        if os.environ.get("VLLM_ASCEND_PD_TRACE", "0") == "1":
            logger.info(
                "PD trace split prefill=%d decode=%d reason=%s t=%.4f",
                decision.prefill_cores, decision.decode_cores, decision.reason, time.monotonic(),
            )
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
