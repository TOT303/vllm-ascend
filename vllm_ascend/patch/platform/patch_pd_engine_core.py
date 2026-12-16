# SPDX-License-Identifier: Apache-2.0
"""Production takeover that runs the concurrent-PD engine inside vLLM's EngineCore.

The PD machinery (``vllm_ascend.core.pd``) was complete but never executed by the
normal startup path: ``build_engine`` had no caller. This module wires it in. When
``VLLM_ASCEND_PD_ENABLE=1``:

1. ``scheduler_cls`` is forced to ``PrefillScheduler`` so the engine core builds a
   phase scheduler through the normal path (and ``spawn_decode`` clones it over the
   same KV block space).
2. ``EngineCoreProc`` is replaced by :class:`PDEngineCoreProc`, which after the
   model and KV cache are up calls ``build_engine(worker, scheduler)`` and lets the
   two cores run on their own threads.
3. The busy loop is reused unchanged: ``step()`` only drains the outputs the two
   schedulers produce, ``add_request``/``abort_requests`` route into the PD engine,
   and ``has_work`` reflects both phases. vLLM keeps owning the input/output queues,
   shutdown, stats and client plumbing.

Scope: single process, TP/PP == 1, no speculative decoding, eager or graph mode.
The device-side contract (one model, one KV pool, per-phase scratch state) lives in
``core.pd.runner`` / ``worker.v2.pd_phase``; this file is only the engine-loop glue.
"""

from __future__ import annotations

import queue
import threading
import time
from typing import Any

from vllm.logger import logger
from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.engine.core import EngineCoreProc, EngineShutdownState
from vllm.v1.request import RequestStatus

from vllm_ascend.core.pd.config import PDRuntimeConfig
from vllm_ascend.core.pd.handoff import PREFILL

_ORIGINAL_ENGINE_CORE_PROC = EngineCoreProc


def _pd_enabled(vllm_config: Any) -> bool:
    try:
        return PDRuntimeConfig.from_vllm_config(vllm_config).enabled
    except Exception:
        return False


def _extract_worker(executor: Any) -> Any:
    """The real worker behind the executor (TP1 -> UniProcExecutor)."""
    driver = getattr(executor, "driver_worker", None)
    if driver is None:
        raise NotImplementedError("concurrent P/D requires a single-process executor (TP=1)")
    worker = getattr(driver, "worker", driver)
    return worker


class _OutputSink:
    """Thread-safe collection of the outputs both phase schedulers produce.

    The cores call ``scheduler.update_from_output`` on their own threads; the busy
    loop drains the result on the engine thread. Each item is the
    ``dict[int, EngineCoreOutputs]`` that vLLM's ``step()`` normally returns.
    """

    def __init__(self) -> None:
        self._q: queue.Queue = queue.Queue()
        self.finished: queue.Queue = queue.Queue()

    def push(self, outputs: Any) -> None:
        if outputs:
            self._q.put(outputs)

    def note_finished(self, req_ids: Any) -> None:
        for rid in req_ids:
            self.finished.put(rid)

    def drain(self) -> dict[int, EngineCoreOutputs]:
        merged: dict[int, EngineCoreOutputs] = {}
        while True:
            try:
                item = self._q.get_nowait()
            except queue.Empty:
                break
            for client_index, outputs in item.items():
                if client_index in merged:
                    merged[client_index].outputs.extend(outputs.outputs)
                else:
                    merged[client_index] = outputs
        return merged


def _install_capture(scheduler: Any, sink: _OutputSink) -> None:
    """Wrap a scheduler's ``update_from_output`` to tee its result into the sink.

    ``PDPhaseScheduler.process_outputs`` calls ``self.update_from_output``; an
    instance attribute shadows the class method, so the cores keep calling it the
    same way while every produced output (and finished id) is captured.
    """
    original = scheduler.update_from_output

    def wrapped(*args: Any, _orig=original, _sink=sink, **kwargs: Any) -> Any:
        result = _orig(*args, **kwargs)
        _sink.push(result)
        # collect finished request ids so the engine can drop its bookkeeping
        try:
            for outputs in (result or {}).values():
                for out in getattr(outputs, "outputs", []) or []:
                    if getattr(out, "finish_reason", None) is not None:
                        _sink.note_finished([getattr(out, "request_id", None)])
        except Exception:
            pass
        return result

    scheduler.update_from_output = wrapped  # type: ignore[method-assign]


class PDEngineCoreProc(_ORIGINAL_ENGINE_CORE_PROC):
    """EngineCoreProc whose inner loop is the concurrent-PD engine."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._pd_sink = _OutputSink()
        self._pd_lock = threading.Lock()
        cfg = PDRuntimeConfig.from_vllm_config(self.vllm_config)
        worker = _extract_worker(self.model_executor)
        from vllm_ascend.core.pd.assembly import build_engine

        # self.scheduler is the PrefillScheduler built through scheduler_cls.
        self.pd_engine = build_engine(
            worker, self.scheduler, cfg, vllm_config=self.vllm_config, start=True
        )
        decode_scheduler = self.pd_engine._decode.scheduler
        _install_capture(self.scheduler, self._pd_sink)
        _install_capture(decode_scheduler, self._pd_sink)
        # The PD cores schedule/execute internally; never use the batch queue or
        # async scheduling path, and always step through our drain.
        self.step_fn = self.step
        self.batch_queue = None
        logger.info(
            "Concurrent P/D engine started: total_cores=%d prefill=%d decode=%d controller=%s",
            self.pd_engine.total_cores,
            self.pd_engine.prefill_cores,
            self.pd_engine.decode_cores,
            cfg.controller,
        )

    # -- request routing ---------------------------------------------------
    def add_request(self, request: Any, request_wave: int = 0) -> None:
        self.pd_engine.add_request(request, PREFILL)

    def abort_requests(self, request_ids: list[str]) -> None:
        for rid in request_ids:
            self.pd_engine.abort_request(rid)

    # -- inner loop --------------------------------------------------------
    def _forget_finished(self) -> None:
        while True:
            try:
                rid = self._pd_sink.finished.get_nowait()
            except queue.Empty:
                break
            if rid is not None:
                self.pd_engine.forget_request(str(rid))

    def step(self):
        # A crashed core would otherwise look like an endless hang; surface it.
        for core in (self.pd_engine._prefill, self.pd_engine._decode):
            err = getattr(core, "last_error", None)
            if err is not None:
                raise RuntimeError(f"PD {core.side} core failed: {err!r}") from err
        self._forget_finished()
        outputs = self._pd_sink.drain()
        active = (
            self.scheduler.has_requests()
            or self.pd_engine._decode.scheduler.has_requests()
            or len(self.pd_engine.ownership) > 0
        )
        self._pd_diag(outputs, active)
        # model_executed reflects *delivered outputs*, not mere liveness: the PD
        # cores run on their own threads, so the busy loop must yield the GIL
        # whenever it has nothing to hand back, or it spins and starves the cores.
        return outputs, bool(outputs)

    def _process_engine_step(self) -> bool:
        executed = super()._process_engine_step()
        # The upstream yield only triggers on prefill.has_requests(), which is
        # empty once requests hand off to decode. Yield whenever the PD engine
        # still has work but this step delivered nothing, so the core threads run.
        if not executed and self.has_work():
            time.sleep(0.001)
        return executed

    def _maybe_publish_request_counts(self) -> None:
        """Aggregate both phase schedulers for the DP load balancer.

        The inherited implementation reads only ``self.scheduler`` (the prefill
        phase). Once a request hands off to decode it disappears from that
        scheduler, so a rank would advertise (0, 0) while it is busy decoding;
        the DP client would then pile new requests onto the wrong rank. Sum
        running/waiting across both phases instead.
        """
        if not self.publish_dp_lb_stats:
            return
        pd_engine = getattr(self, "pd_engine", None)
        if pd_engine is None:
            return
        prefill_counts = self.scheduler.get_request_counts()
        decode_sched = pd_engine._decode.scheduler
        decode_counts = decode_sched.get_request_counts()
        counts = (
            prefill_counts[0] + decode_counts[0],
            prefill_counts[1] + decode_counts[1],
        )
        if counts != self.last_counts:
            self.last_counts = counts
            usage = self.scheduler.get_kv_cache_usage()
            try:
                usage = max(usage, decode_sched.get_kv_cache_usage())
            except Exception:
                pass
            from vllm.v1.metrics.stats import SchedulerStats

            stats = SchedulerStats(*counts, kv_cache_usage=usage)
            self.output_queue.put_nowait((-1, EngineCoreOutputs(scheduler_stats=stats)))

    def _pd_diag(self, outputs: Any, active: bool) -> None:
        import time as _t

        now = _t.monotonic()
        if now - getattr(self, "_pd_diag_last", 0.0) < 2.0:
            return
        self._pd_diag_last = now
        pe, de = self.pd_engine._prefill, self.pd_engine._decode
        snap = self.pd_engine.snapshot()
        ds = de.scheduler
        req_detail = ""
        for rid, rq in list(ds.requests.items())[:1]:
            req_detail = (
                f" req={rid} status={getattr(rq, 'status', None)} "
                f"computed={getattr(rq, 'num_computed_tokens', None)}/"
                f"{getattr(rq, 'num_prompt_tokens', None)} "
                f"out={len(getattr(rq, 'output_token_ids', []) or [])}"
            )
        logger.debug(
            "PD diag: p_cores=%d d_cores=%d p_queue=%d d_queue=%d p_inflight=%d d_inflight=%d "
            "d_wait=%d d_run=%d handoff(r/p/d)=%s/%s/%s owned=%d reason=%s out_clients=%s "
            "p_alive=%s d_alive=%s%s",
            self.pd_engine.prefill_cores, self.pd_engine.decode_cores,
            pe.scheduler.queue_tokens(), de.scheduler.queue_tokens(),
            len(pe._inflight), len(de._inflight),
            len(ds.waiting), len(ds.running),
            snap.get("handoff_ready"), snap.get("handoff_pending"), snap.get("handoff_delivered"),
            snap.get("owned_requests"), snap.get("last_reason"),
            list(outputs.keys()), pe.alive, de.alive, req_detail,
        )

    def has_work(self) -> bool:
        return (
            self.engines_running
            or self.scheduler.has_requests()
            or self.pd_engine._decode.scheduler.has_requests()
            or len(self.pd_engine.ownership) > 0
        )

    def post_step(self, model_executed: bool) -> None:
        # No speculative decoding in PD mode; nothing to harvest here.
        return

    def _handle_shutdown(self) -> bool:
        """Abort/clear *both* phase schedulers when shutdown is requested.

        Upstream ``_handle_shutdown`` only finishes requests in ``self.scheduler``
        (the prefill phase). Our ``has_work()`` also counts the decode scheduler
        and the ownership map, so after the upstream abort those would stay
        non-empty forever and the busy loop would never exit -> the parent's
        process manager force-kills EngineCore after its grace window (the 5s
        hang and the leaked-semaphore warning at interpreter exit).
        """
        if self.shutdown_state == EngineShutdownState.RUNNING:
            return True
        if self.shutdown_state == EngineShutdownState.REQUESTED:
            logger.info(
                "[shutdown] EngineCore: concurrent P/D aborting requests in both phases"
            )
            aborted = []
            for sched in (self.scheduler, self.pd_engine._decode.scheduler):
                try:
                    aborted.extend(
                        sched.finish_requests(None, RequestStatus.FINISHED_ABORTED)
                    )
                except Exception:
                    logger.exception("Concurrent P/D failed to finish requests during shutdown")
            try:
                self._send_abort_outputs(aborted)
            except Exception:
                pass
            for rid in list(getattr(self.pd_engine, "requests", {}).keys()):
                try:
                    self.pd_engine.forget_request(rid)
                except Exception:
                    pass
            self.shutdown_state = EngineShutdownState.SHUTTING_DOWN
            logger.info(
                "[shutdown] EngineCore: concurrent P/D after abort: prefill_work=%s "
                "decode_work=%s owned=%s engines_running=%s",
                bool(self.scheduler.has_requests()),
                bool(self.pd_engine._decode.scheduler.has_requests()),
                len(self.pd_engine.ownership),
                bool(self.engines_running),
            )
        if self.vllm_config.shutdown_timeout == 0:
            # Abort mode: everything was just finished above; the shared
            # ownership/cluster bookkeeping cannot outlive it, so stop now
            # instead of spinning until the parent force-kills us.
            logger.info(
                "[shutdown] EngineCore: request processing complete; starting resource teardown"
            )
            return False
        if not self.has_work():
            logger.info(
                "[shutdown] EngineCore: request processing complete; starting resource teardown"
            )
            return False
        return True

    def shutdown(self) -> None:
        import time as _time

        t0 = _time.monotonic()
        try:
            self.pd_engine.stop()
            self.pd_engine.join(timeout=5.0)
        except Exception:
            logger.exception("Concurrent P/D engine shutdown failed")
        t1 = _time.monotonic()
        logger.info("Concurrent P/D shutdown: cores stopped in %.2fs", t1 - t0)
        self.pd_engine = None
        super().shutdown()
        logger.info("Concurrent P/D shutdown: teardown finished in %.2fs", _time.monotonic() - t1)
        # engine_core.shutdown() above already tore down the executor, scheduler,
        # distributed groups and NPU memory. Interpreter-level teardown of this
        # stack (torch_npu/ACL finalizers + multiprocessing resource tracker)
        # takes several seconds, which exceeds the parent ProcessManager's grace
        # window and makes it force-kill us with a leaked-semaphore warning.
        # Exit directly from the EngineCore child process now that teardown is done.
        try:
            import multiprocessing as _mp
            import os as _os
            import sys as _sys

            _sys.stdout.flush()
            _sys.stderr.flush()
            if _mp.parent_process() is not None:
                _os._exit(0)
        except Exception:
            pass


def apply_pd_engine_core_patch(vllm_config: Any) -> bool:
    """Force the PD scheduler and engine-core proc when PD is enabled.

    Called from the ``run_engine_core`` wrapper before the original runs, so the
    engine core is constructed with the PD scheduler and proc class. Returns True
    when the takeover was installed.
    """
    if not _pd_enabled(vllm_config):
        return False
    parallel = getattr(vllm_config, "parallel_config", None)
    model_config = getattr(vllm_config, "model_config", None)
    is_moe = bool(getattr(model_config, "is_moe", False))
    if getattr(parallel, "data_parallel_size", 1) > 1:
        # Dense models: vLLM treats non-MoE DP ranks as completely independent
        # EngineCoreProc processes (reconfigure_for_independent_dp_rank() resets
        # dp_size to 1 inside run_engine_core). Each rank is then exactly the
        # single-card engine this patch already supports, so let it through.
        # MoE models take the DPEngineCoreProc path (dp_group all-reduce / wave
        # sync / dummy batches), which this takeover does not wrap yet.
        if is_moe:
            raise NotImplementedError(
                "concurrent P/D does not support MoE data parallel yet "
                "(vLLM uses DPEngineCoreProc for MoE DP ranks)"
            )
        logger.info(
            "Concurrent P/D: dense data_parallel_size=%s; each DP rank runs an independent single-card PD engine",
            getattr(parallel, "data_parallel_size", 1),
        )
    if getattr(parallel, "pipeline_parallel_size", 1) > 1:
        raise NotImplementedError("concurrent P/D currently requires pipeline_parallel_size == 1")
    if getattr(vllm_config, "speculative_config", None) is not None:
        raise NotImplementedError("concurrent P/D does not support speculative decoding yet")

    import vllm.v1.engine.core as engine_core_mod

    vllm_config.scheduler_config.scheduler_cls = "vllm_ascend.core.pd.scheduler.PrefillScheduler"
    # Keep async scheduling ON: it defers the model runner's D2H syncs so
    # execute_model returns after enqueueing instead of blocking on the forward.
    # The PD cores do their own scheduling; the engine busy loop is overridden.
    # NOTE: async_scheduling=True was tested and gives NO overlap benefit on
    # Ascend eager: the model.forward is device-synchronous (host wall == device
    # elapsed, ~52ms/decode), so execute_model blocks regardless. Kept False
    # (the config under which single-request correctness was verified 32/32).
    vllm_config.scheduler_config.async_scheduling = False
    engine_core_mod.EngineCoreProc = PDEngineCoreProc
    # The two phase threads run execute_model concurrently (thread-local phase
    # bundles), so vLLM's module-global forward context must become per-thread
    # or attention in one phase would read the other phase's attn_metadata.
    from vllm_ascend.patch.platform.patch_forward_context import apply_thread_local_forward_context

    if not apply_thread_local_forward_context():
        logger.warning("Concurrent P/D: thread-local forward context patch did not apply.")
    logger.info("Concurrent P/D: EngineCore takeover installed (scheduler_cls=PrefillScheduler).")
    return True