# SPDX-License-Identifier: Apache-2.0
"""The two scheduling cores of concurrent PD execution.

Each core is an independent loop with its own scheduler, its own stream and its
own AI Core quota. They never wait for each other:

* The prefill core keeps chunks in flight and hands finished prompts over.
* The decode core polls that handoff and admits whatever is ready.

Nothing in either loop calls ``synchronize()``. Device work is harvested on a
later iteration through a non-blocking output probe, so a 50 ms prefill chunk
cannot stretch a 5 ms decode tick.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Callable, List, Optional, Protocol, Sequence, runtime_checkable

from vllm_ascend.core.pd.config import PDRuntimeConfig
from vllm_ascend.core.pd.handoff import (
    DECODE,
    PREFILL,
    HandoffItem,
    HandoffQueue,
    OwnershipMap,
    iter_first_tokens,
)
from vllm_ascend.core.pd.quota import quota_scope
from vllm_ascend.core.pd.stats import PhaseStats

# Opt-in execution trace (VLLM_ASCEND_PD_TRACE=1): one line per enqueue/harvest
# with the side, its AI Core quota and a monotonic timestamp, so concurrent P/D
# overlap and the per-side split can be read straight from the log.
_TRACE = os.environ.get("VLLM_ASCEND_PD_TRACE", "0") == "1"


def _trace(side: str, event: str, quota: int, tokens: int) -> None:
    if not _TRACE:
        return
    try:
        from vllm.logger import logger

        logger.info("PD trace %s %s quota=%d tokens=%d t=%.4f", side, event, quota, tokens, time.monotonic())
    except Exception:
        pass


@runtime_checkable
class BatchHandle(Protocol):
    """A forward that has been enqueued but may not have completed."""

    def get_output(self, block: bool = False) -> Optional[Any]:
        """Return the result, or ``None`` when the device is still working."""
 
    @property
    def ready_probe(self) -> Optional[Any]:
        """Object with ``query()`` used to publish per-request readiness."""

    @property
    def device_ms(self) -> float:
        """Device-side duration of the forward, measured with NPU events."""


@runtime_checkable
class PhaseScheduler(Protocol):
    """What a core needs from its scheduler."""

    def schedule(self) -> Optional[Any]:
        """Return the next batch, or ``None`` when there is nothing to run."""

    def process_outputs(self, output: Any) -> Sequence[str]:
        """Fold results back in; return ids of requests that left this phase."""

    def queue_tokens(self) -> int:
        """Pending work in tokens, used as the controller signal."""

    def has_work(self) -> bool:
        """Whether the core has queued or running requests."""


@runtime_checkable
class PhaseRunner(Protocol):
    """What a core needs from the device side."""

    def execute(self, batch: Any, side: str) -> BatchHandle:
        """Enqueue ``batch`` on the stream that belongs to ``side``."""


class _CoreBase:
    """Shared loop machinery for both phases."""

    side = PREFILL
    poll_interval_s = 0.0005

    def __init__(
        self,
        cfg: PDRuntimeConfig,
        scheduler: PhaseScheduler,
        runner: PhaseRunner,
        stats: PhaseStats,
        quota_provider: Callable[[], int],
        stop_event: threading.Event,
        state_change: Optional[Callable[[], None]] = None,
    ) -> None:
        self.cfg = cfg
        self.scheduler = scheduler
        self.runner = runner
        self.stats = stats
        self._quota_provider = quota_provider
        self._stop = stop_event
        self._state_change = state_change
        self._thread: Optional[threading.Thread] = None
        self._inflight: List[BatchHandle] = []
        self._handle_meta: dict = {}
        self._wake_event = threading.Event()
        self._executing = False
        self._last_error: Optional[BaseException] = None

    def wake(self) -> None:
        """Wake an idle phase thread after new work or a split change."""
        self._wake_event.set()

    def _notify_state_change(self) -> None:
        """Notify the engine that work appeared or drained (event-driven split)."""
        if self._state_change is not None:
            self._state_change()

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError(f"{type(self).__name__} already started")
        self._thread = threading.Thread(target=self._run, name=f"pd-{self.side}", daemon=True)
        self._thread.start()

    def join(self, timeout: Optional[float] = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    @property
    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def last_error(self) -> Optional[BaseException]:
        return self._last_error

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                # Clear before probing work so a wake that races with the idle
                # sleep is never lost (the add/push happened after this point).
                self._wake_event.clear()
                self.tick()
        except BaseException as exc:  # surfaced through ``last_error``
            self._last_error = exc
            self._stop.set()
            # A silent core death looks like a hang to the engine loop; make the
            # failure visible in the log as well as through ``last_error``.
            try:
                from vllm.logger import logger

                logger.error("PD %s core crashed: %r", self.side, exc, exc_info=exc)
            except Exception:
                pass

    # -- one iteration -----------------------------------------------------
    def tick(self) -> bool:
        """Run one iteration; returns whether device work was enqueued."""
        started = time.monotonic()
        quota = self._quota_provider()
        with quota_scope(quota):
            self.harvest()
            # Publish pending work before execute_model(): runner.execute() can
            # block for tens of milliseconds (and during sampling), while the
            # controller samples PhaseStats from another thread. Updating only
            # at tick end made an actively prefilling phase look idle, so the
            # controller held the previous decode-heavy split (2/18) and the
            # whole prefill ran on 2 cores.
            self.stats.set_queue_tokens(self.scheduler.queue_tokens())
            self.stats.set_inflight(len(self._inflight))
            self.stats.set_cores(quota)
            enqueued = self._maybe_enqueue()
        if enqueued is not None:
            quota = getattr(self, "_enqueue_quota", None) or quota
            _trace(self.side, "enqueue", quota, _batch_tokens(enqueued))
            if self._inflight:
                self._handle_meta[id(self._inflight[-1])] = (_batch_tokens(enqueued), int(quota))
        elapsed_ms = (time.monotonic() - started) * 1000.0
        self.stats.set_queue_tokens(self.scheduler.queue_tokens())
        self.stats.set_inflight(len(self._inflight))
        self.stats.set_cores(quota)
        self.stats.note_step(_batch_tokens(enqueued), elapsed_ms, self._device_ms_last)
        self._device_ms_last = 0.0
        if enqueued is None:
            if self._inflight:
                # Waiting for an in-flight async forward. Decode can block on
                # the phase-stream event instead of polling every 0.5 ms
                # (thousands of wakeups per request); test doubles without a
                # blocking wait keep the short probe.
                if not self._wait_inflight():
                    self._idle(0.0005)
            else:
                # No work and nothing in flight: sleep until explicitly woken
                # (add_request / handoff push / shutdown). The bounded timeout
                # is only a safety net.
                self._idle(self._idle_timeout())
        return enqueued is not None

    _device_ms_last = 0.0

    def harvest(self) -> None:
        """Collect finished forwards without blocking."""
        for handle in list(self._inflight):
            output = handle.get_output(block=False)
            if output is None:
                continue
            self._inflight.remove(handle)
            try:
                device_ms = float(handle.device_ms)
            except Exception:
                device_ms = 0.0
            self._device_ms_last = max(self._device_ms_last, device_ms)
            tokens, cores = self._handle_meta.pop(id(handle), (0, 0))
            if device_ms > 0.0 and tokens > 0 and cores > 0:
                self.stats.note_device_step(tokens, device_ms, cores)
            # Paired with the wall-time completion recorded in _on_output so
            # the full-step TBT model sees both values from the same step.
            self._last_step_sample = (tokens, device_ms, cores)
            self._on_output(output)
            _trace(self.side, "harvest", self._quota_provider(), 0)

    def _maybe_enqueue(self) -> Optional[Any]:
        raise NotImplementedError

    def _run_execute(self, batch: Any, side: str, **kwargs: Any) -> BatchHandle:
        """Run the blocking host launch, exposed to the controller as in-flight.

        The handle is only appended after ``runner.execute()`` returns (it can
        block for tens of milliseconds while launching/sampling), so without
        this flag a periodic controller tick saw an empty inflight list and an
        apparently idle phase and reassigned its cores mid-launch.
        """
        self._executing = True
        try:
            return self.runner.execute(batch, side, **kwargs)
        finally:
            self._executing = False

    def _on_output(self, output: Any) -> None:
        raise NotImplementedError

    def _idle_timeout(self) -> float:
        """Safety-net sleep when idle; explicit wake handles the fast path."""
        return 0.02

    def _wait_inflight(self) -> bool:
        """Block until in-flight work resolves; False falls back to polling."""
        return False

    def _idle(self, timeout: Optional[float] = None) -> None:
        self._wake_event.wait(self.poll_interval_s if timeout is None else timeout)

    def _grammar_output(self, batch: Any) -> Any:
        """Structured-output bitmask for this step, if the scheduler produces one.

        The engine core computes it right after ``schedule()`` and hands it to
        the sampler; a concurrent-PD core has to do the same or every schema-
        constrained request silently loses its constraint.
        """
        getter = getattr(self.scheduler, "get_grammar_bitmask", None)
        if getter is None or batch is None:
            return None
        try:
            return getter(batch)
        except Exception:
            return None

    def _admit_output(self, output: Any) -> Sequence[str]:
        return self.scheduler.process_outputs(output)


def _batch_tokens(batch: Any) -> int:
    if batch is None:
        return 0
    for attr in ("total_num_scheduled_tokens", "num_tokens", "batch_tokens"):
        value = getattr(batch, attr, None)
        if value is not None:
            try:
                return int(value)
            except (TypeError, ValueError):
                return 0
    return 0


class PrefillCore(_CoreBase):
    """Schedules prompts, runs them on the prefill stream, publishes them."""

    side = PREFILL

    def __init__(
        self,
        cfg: PDRuntimeConfig,
        scheduler: PhaseScheduler,
        runner: PhaseRunner,
        stats: PhaseStats,
        handoff: HandoffQueue,
        ownership: OwnershipMap,
        quota_provider: Callable[[], int],
        stop_event: threading.Event,
        reserve_provider: Optional[Callable[[], int]] = None,
        request_provider: Optional[Callable[[str], Any]] = None,
        arrival_provider: Optional[Callable[[str], Optional[float]]] = None,
        state_change: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__(
            cfg, scheduler, runner, stats, quota_provider, stop_event, state_change=state_change
        )
        self.handoff = handoff
        self.ownership = ownership
        self._reserve_provider = reserve_provider or (lambda: 0)
        self._request_provider = request_provider
        self._arrival_provider = arrival_provider
        self._backlog: List[HandoffItem] = []
        self._coalesce_started_at: Optional[float] = None
        self._coalesce_wait_s = 0.0
        self._last_activity_at: Optional[float] = None

    def _idle_timeout(self) -> float:
        if self._coalesce_wait_s > 0.0:
            return max(self._coalesce_wait_s, 0.0002)
        return super()._idle_timeout()

    def _maybe_enqueue(self) -> Optional[Any]:
        # Publish whatever could not fit into the handoff last time.
        self._flush_backlog()
        # One prefill batch in flight: num_computed_tokens only advances when the
        # previous chunk is folded back in process_outputs, and the scheduler
        # pairs outputs through a single ``_last_scheduler_output`` slot. A second
        # chunk enqueued before that would recompute the same positions.
        if self._inflight:
            return None
        if not self.scheduler.has_work():
            self._coalesce_started_at = None
            self._coalesce_wait_s = 0.0
            return None
        now = time.monotonic()
        coalesce_s = max(float(self.cfg.prefill_coalesce_ms), 0.0) / 1000.0
        # Coalesce only when prefill transitions from idle to active. A chunked
        # prefill that just produced an intermediate output (or a queued batch
        # right behind the previous one) schedules immediately; adding a wait
        # between chunks would stretch a single long prompt.
        recent_activity = (
            self._last_activity_at is not None
            and (now - self._last_activity_at) < coalesce_s
        )
        if coalesce_s > 0.0 and not recent_activity:
            if self._coalesce_started_at is None:
                self._coalesce_started_at = now
            elapsed = now - self._coalesce_started_at
            if elapsed < coalesce_s:
                self._coalesce_wait_s = coalesce_s - elapsed
                return None
        self._coalesce_started_at = None
        self._coalesce_wait_s = 0.0
        batch = self.scheduler.schedule()
        if batch is None:
            return None
        handle = self._run_execute(batch, PREFILL, grammar_output=self._grammar_output(batch))
        self._inflight.append(handle)
        return batch

    def _on_output(self, output: Any) -> None:
        now = time.monotonic()
        self._last_activity_at = now
        outgoing = self._admit_output(output)
        if not outgoing:
            return
        first_tokens = dict(iter_first_tokens(output, list(outgoing)))
        builder = getattr(self.scheduler, "handoff_item", None)
        for req_id in outgoing:
            ttft_ms = self._ttft_ms_of(req_id, now)
            if ttft_ms is not None:
                self.stats.note_ttft(ttft_ms)
            item = self._build_item(builder, req_id, first_tokens.get(req_id), output)
            if self.ownership.owner(req_id) == PREFILL:
                self.ownership.transfer(req_id, PREFILL, DECODE)
            self._backlog.append(item)
        # Update the split before the handoff becomes visible so decode starts
        # its first step on the decoded-core budget, not on the prefill-heavy
        # split that was active while prefill was running.
        self._notify_state_change()
        self._flush_backlog()

    def _build_item(self, builder: Any, req_id: str, first_token: Optional[int], output: Any) -> HandoffItem:
        """Ask the scheduler for block ids and prompt length.

        They are not on ``ModelRunnerOutput``: block ids live in the shared
        ``KVCacheManager`` and the prompt length lives on the ``Request``. A
        scheduler without the hook falls back to the model output, which is
        enough for the unit-test doubles.
        """
        if builder is not None:
            try:
                return builder(req_id, first_token)
            except Exception:
                pass
        return HandoffItem(
            req_id=req_id,
            block_ids=_blocks_of(output, req_id),
            num_prompt_tokens=_prompt_tokens_of(output, req_id),
            first_token_id=first_token,
            payload=self._request_provider(req_id) if self._request_provider is not None else None,
        )

    def _ttft_ms_of(self, req_id: str, now: float) -> Optional[float]:
        """Time to first token for ``req_id``, or ``None`` without an arrival stamp.

        The first token is sampled by the last prefill chunk, so this is exactly
        the latency a TTFT objective constrains: queueing in the waiting queue,
        the chunks before it, and this step's compute.
        """
        if self._arrival_provider is None:
            return None
        arrival = self._arrival_provider(req_id)
        if arrival is None:
            return None
        return max((now - float(arrival)) * 1000.0, 0.0)

    def _flush_backlog(self) -> None:
        while self._backlog:
            if not self.handoff.push(self._backlog[0]):
                return
            self._backlog.pop(0)


class DecodeCore(_CoreBase):
    """Admits handed-off prompts and keeps decoding on the decode stream."""

    side = DECODE

    def __init__(
        self,
        cfg: PDRuntimeConfig,
        scheduler: PhaseScheduler,
        runner: PhaseRunner,
        stats: PhaseStats,
        handoff: HandoffQueue,
        quota_provider: Callable[[], int],
        stop_event: threading.Event,
        state_change: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__(
            cfg, scheduler, runner, stats, quota_provider, stop_event, state_change=state_change
        )
        self.handoff = handoff
        self._last_decode_done_at: Optional[float] = None

    def _idle_timeout(self) -> float:
        # Pending handoffs become ready asynchronously; poll them briefly when
        # present, otherwise rely on the explicit wake callback.
        return 0.002 if self.handoff.pending_count else 0.02

    def _wait_inflight(self) -> bool:
        if not self._inflight:
            return False
        waiter = getattr(self._inflight[-1], "wait_ready", None)
        if waiter is None:
            return False
        waiter()
        return True

    def _maybe_enqueue(self) -> Optional[Any]:
        self._enqueue_quota = None
        admitted = self._admit_handoff()
        if admitted:
            # Handoff admission turns decode from idle to active; update the
            # split synchronously and launch the first decode step under the
            # refreshed decode quota instead of the prefill-heavy split.
            self._notify_state_change()
        # Exactly one decode batch in flight. The scheduler folds a batch's
        # result back (advancing num_computed_tokens) only in process_outputs;
        # enqueuing a second batch before that would re-schedule the same request
        # at the same position -> duplicated tokens, and the single
        # ``_last_scheduler_output`` slot cannot pair two outputs anyway.
        if self._inflight:
            return None
        if not self.scheduler.has_work():
            return None
        batch = self.scheduler.schedule()
        if batch is None:
            return None
        quota = self._quota_provider()
        self._enqueue_quota = quota
        with quota_scope(quota):
            handle = self._run_execute(batch, DECODE, grammar_output=self._grammar_output(batch))
        self._inflight.append(handle)
        return batch

    def _admit_handoff(self) -> bool:
        admit = getattr(self.scheduler, "admit_handoff", None)
        if admit is None:
            return False
        admitted = False
        for item in self.handoff.drain_ready():
            admit(item)
            admitted = True
        return admitted

    def _on_output(self, output: Any) -> None:
        finished = self._admit_output(output)
        now = time.monotonic()
        # harvest() removes the completed handle from _inflight before calling
        # _on_output, so checking self._inflight here would always be false and
        # the ITL/TBT EWMA would never learn. With one decode batch in flight,
        # the gap between consecutive completions is the per-request TBT.
        if self._last_decode_done_at is not None:
            itl_ms = (now - self._last_decode_done_at) * 1000.0
            tokens, device_ms, cores = getattr(self, "_last_step_sample", (0, 0.0, 0))
            self.stats.note_itl(
                itl_ms, tokens=tokens, device_ms=device_ms, cores=cores
            )
        self._last_decode_done_at = now
        if finished:
            self._notify_state_change()


def _blocks_of(output: Any, req_id: str) -> tuple:
    getter = getattr(output, "block_ids", None)
    if callable(getter):
        try:
            return tuple(getter(req_id))
        except Exception:
            return ()
    if isinstance(getter, dict):
        return tuple(getter.get(req_id, ()))
    return ()


def _prompt_tokens_of(output: Any, req_id: str) -> int:
    for attr in ("num_prompt_tokens", "prompt_tokens"):
        mapping = getattr(output, attr, None)
        if isinstance(mapping, dict):
            try:
                return int(mapping[req_id])
            except (KeyError, TypeError, ValueError):
                continue
    return 0
