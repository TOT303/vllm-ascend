# SPDX-License-Identifier: Apache-2.0
"""Device-side adapter that lets two cores share one model instance.

The model, the weights and the KV cache are shared; everything that a forward
mutates while it is in flight is not. That is the whole contract:

* ``input_buffers`` / ``input_batch`` - slot mapping and block table are written
  by every step.
* ``model_state`` - positions, ``slot_mapping`` and ``input_ids`` are reused
  buffers; a second forward overwriting them while the first is still queued is
  the classic silent-corruption bug.
* ``execute_model_state`` - the hidden states of the step in flight.

Each phase therefore gets its own bundle. The bundle is *thread-local*: the
bundle attributes are resolved by descriptors installed on the runner class
from the calling thread's active bundle, so the two phase threads can prepare
and enqueue their forwards concurrently without a lock and without either one
observing the other's buffers. Threads without an active phase (startup code,
engine-side helpers) see the runner's ordinary attributes.
"""

from __future__ import annotations

import inspect
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Protocol

from vllm_ascend.core.pd.config import PDRuntimeConfig
from vllm_ascend.core.pd.handoff import DECODE, PREFILL

# Per-thread stack of active phase bundles (nested activations pushed/popped).
_ACTIVE = threading.local()


def _bundle_stack() -> list:
    stack = getattr(_ACTIVE, "stack", None)
    if stack is None:
        stack = []
        _ACTIVE.stack = stack
    return stack


def _active_bundle() -> Optional["PhaseBundle"]:
    stack = getattr(_ACTIVE, "stack", None)
    return stack[-1] if stack else None


class _Missing:
    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "<missing>"


_MISSING = _Missing()


class PhaseAttribute:
    """Resolve a runner attribute from the calling thread's active bundle.

    ``original`` is whatever the class held before (``_MISSING`` for a plain
    instance attribute, otherwise the original descriptor - e.g. the
    ``functools.cached_property`` behind ``main_stream``). Without an active
    bundle the descriptor behaves exactly like that original attribute, so
    non-PD use of the class is unchanged.
    """

    def __init__(self, name: str, original: Any = _MISSING) -> None:
        self._name = name
        self._original = original

    def __get__(self, obj: Any, owner: Any = None) -> Any:
        if obj is None:
            return self
        bundle = _active_bundle()
        if bundle is not None and self._name in bundle.attributes:
            return bundle.attributes[self._name]
        if self._original is not _MISSING:
            getter = getattr(self._original, "__get__", None)
            if getter is not None:
                return getter(obj, owner if owner is not None else type(obj))
            if self._name in obj.__dict__:
                return obj.__dict__[self._name]
            return self._original
        try:
            return obj.__dict__[self._name]
        except KeyError:
            raise AttributeError(self._name) from None

    def __set__(self, obj: Any, value: Any) -> None:
        bundle = _active_bundle()
        if bundle is not None and self._name in bundle.attributes:
            bundle.attributes[self._name] = value
            return
        obj.__dict__[self._name] = value

    def __delete__(self, obj: Any) -> None:
        bundle = _active_bundle()
        if bundle is not None and self._name in bundle.attributes:
            bundle.attributes.pop(self._name, None)
            return
        obj.__dict__.pop(self._name, None)


def install_phase_attributes(runner: Any, bundles: Dict[str, "PhaseBundle"]) -> None:
    """Install :class:`PhaseAttribute` descriptors for every bundle name.

    Idempotent: an already-installed :class:`PhaseAttribute` is left alone so a
    second switcher over the same runner class keeps the original fallback.
    """
    cls = type(runner)
    names = []
    for bundle in bundles.values():
        for name in bundle.attributes:
            if name not in names:
                names.append(name)
    for name in names:
        current = inspect.getattr_static(cls, name, _MISSING)
        if isinstance(current, PhaseAttribute):
            continue
        setattr(cls, name, PhaseAttribute(name, current))


@dataclass
class PhaseBundle:
    """Per-phase mutable runner state.

    ``attributes`` maps attribute names on the model runner to the values that
    phase must see while its forward is being prepared and enqueued. Reads and
    writes go through :class:`PhaseAttribute` into this dict; nothing is
    mutated on the shared runner object, so the two phases never collide.
    """

    phase: str
    attributes: Dict[str, Any] = field(default_factory=dict)


class PhaseSwitcher:
    """Selects a phase bundle for the calling thread, re-entrantly.

    No lock is involved: each phase thread resolves bundle attributes from its
    own thread-local stack, so the prefill and decode host-side calls run
    concurrently (an eager prefill dispatch loop no longer blocks the decode
    thread from enqueueing its graph replay).
    """

    def __init__(self, runner: Any, bundles: Dict[str, PhaseBundle]) -> None:
        self._runner = runner
        self._bundles = dict(bundles)
        install_phase_attributes(runner, self._bundles)

    def __enter__(self) -> "PhaseSwitcher":
        raise TypeError("use activate(phase)")

    def activate(self, phase: str) -> "_Activation":
        return _Activation(self._bundles[phase])


class _Activation:
    def __init__(self, bundle: PhaseBundle) -> None:
        self._bundle = bundle

    def __enter__(self) -> None:
        _bundle_stack().append(self._bundle)

    def __exit__(self, exc_type, exc, tb) -> None:
        stack = _bundle_stack()
        if stack and stack[-1] is self._bundle:
            stack.pop()
        else:  # pragma: no cover - defensive
            try:
                stack.remove(self._bundle)
            except ValueError:
                pass


class _Handle:
    """A forward that may still be running on the device."""

    def __init__(self, output: Any, done_event: Any, started: Any) -> None:
        self._output = output
        self._done = done_event
        self._started = started
        self._resolved: Optional[Any] = output
        self._device_ms = 0.0

    def get_output(self, block: bool = False) -> Optional[Any]:
        """Resolve the sampled output, never blocking unless asked to.

        Two readiness conventions exist in the wild: an async wrapper with a
        ``ready()`` probe / ``get_output(block=...)`` keyword, and the Ascend
        ``AsyncModelRunnerOutput`` whose ``get_output()`` is blocking-only with no
        keyword and no probe. For the latter we gate on the phase-stream event we
        recorded around the forward: once it queries done the device work is
        complete, so the blocking-only ``get_output()`` returns immediately. Gating
        on that event (instead of calling ``get_output(block=False)``, which raises
        ``TypeError`` and used to be swallowed into a permanent ``None``) is what
        lets harvest actually collect finished forwards.
        """
        if self._resolved is not None and not hasattr(self._resolved, "get_output"):
            return self._resolved
        getter = getattr(self._output, "get_output", None)
        if getter is None:
            self._resolved = self._output
            return self._resolved
        if not block:
            query = getattr(self._output, "ready", None)
            if callable(query):
                if not query():
                    return None
            elif self._done is not None and hasattr(self._done, "query"):
                if not self._done.query():
                    return None
            # ready: resolve below
        try:
            resolved = getter(block=block)
        except TypeError:  # blocking-only get_output() with no keyword
            if not block and self._done is not None and hasattr(self._done, "query"):
                if not self._done.query():
                    return None
            resolved = getter()
        self._resolved = resolved
        return self._resolved

    def wait_ready(self) -> None:
        """Block until this forward's output is resolvable (decode fast path).

        Waits on the phase-stream completion event instead of letting the core
        poll every 0.5 ms. Then resolves the output once so the next harvest
        takes the cached value; a copy-stream D2H may still be finishing, so
        the blocking get_output() call below waits only for that copy.
        """
        sync = getattr(self._done, "synchronize", None)
        if callable(sync):
            sync()
        if self.get_output(block=False) is None:
            try:
                self.get_output(block=True)
            except Exception:
                pass

    @property
    def ready_probe(self) -> Any:
        return self._done

    @property
    def device_ms(self) -> float:
        try:
            self._device_ms = float(self._started.elapsed_time(self._done))
        except Exception:
            pass
        return self._device_ms


class StreamSet:
    """One stream per phase, optionally requesting the high-priority pool."""

    def __init__(self, cfg: PDRuntimeConfig) -> None:
        self._cfg = cfg
        self._streams: Dict[str, Any] = {}
        self._events: Dict[str, List[Any]] = {PREFILL: [], DECODE: []}

    def build(self) -> None:
        import torch

        for side in (PREFILL, DECODE):
            priority = -1 if (self._cfg.stream_priority and side == DECODE) else 0
            try:
                stream = torch.npu.Stream(priority=priority)
            except Exception:  # torch_npu without a priority argument on Stream
                stream = torch.npu.Stream()
            self._streams[side] = stream

    def stream(self, side: str) -> Any:
        return self._streams[side]

    def events(self, side: str) -> "tuple[Any, Any]":
        import torch

        pool = self._events[side]
        if len(pool) < 2:
            # device_ms is read via start.elapsed_time(done); torch_npu requires
            # events to be created with timing enabled or that call raises and
            # is swallowed, leaving every device sample at 0 so the predictive
            # models never become ready.
            try:
                pool.extend([
                    torch.npu.Event(enable_timing=True),
                    torch.npu.Event(enable_timing=True),
                ])
            except TypeError:
                pool.extend([torch.npu.Event(), torch.npu.Event()])
        return pool[0], pool[1]


class PhaseRunner(Protocol):
    def execute(self, batch: Any, side: str, grammar_output: Any = None) -> _Handle: ...


class VLLMPhaseRunner:
    """Drives a vLLM-ascend worker with per-phase state installed.

    ``bundle_factory`` is the only place that knows how to build per-phase
    runner state; see :mod:`vllm_ascend.worker.v2.pd_phase` for the adapter that
    targets ``ModelRunnerV2``.
    """

    def __init__(
        self,
        worker: Any,
        cfg: PDRuntimeConfig,
        bundle_factory: Any,
        streams: Optional[StreamSet] = None,
    ) -> None:
        self._worker = worker
        self._cfg = cfg
        self._streams = streams or StreamSet(cfg)
        self._switcher: Optional[PhaseSwitcher] = None
        self._bundle_factory = bundle_factory
        # Dynamic split: controller thread publishes the desired split; each
        # phase thread applies its own side before launching work (stream limits
        # and ACL graph selection are updated on the owning thread).
        self._split_lock = threading.Lock()
        self._desired_split: Optional[tuple[int, int]] = None
        self._applied_side_split: Dict[str, int] = {}
        self._static_split: Optional[tuple[int, int]] = None
        # Runtime calibration signal: wall time spent applying a bucket on the
        # owning phase thread. The event controller folds this into its lead
        # time instead of relying on an offline estimate.
        self._last_apply_ms: Dict[str, float] = {}
        self._apply_ms_samples: Dict[str, list] = {PREFILL: [], DECODE: []}

    def set_split(self, prefill_cores: int, decode_cores: int) -> None:
        """Publish a dynamic split; applied lazily on each phase thread."""
        if self._static_split is not None:
            return
        self._desired_split = (int(prefill_cores), int(decode_cores))

    def initialize(self) -> None:
        import torch  # noqa: F401  (stream creation needs torch_npu loaded)

        self._streams.build()
        bundles = self._bundle_factory(self._worker, self._cfg)
        runner = getattr(self._worker, "model_runner", self._worker)
        # AsyncOutput's D2H copy does ``copy_stream.wait_stream(main_stream)``.
        # The base runner caches main_stream as the DEFAULT stream (cached_property
        # resolved at init), but under PD the sampler runs on the phase stream.
        # Without this shadow the copy waits the wrong stream and reads the sampler
        # output before the phase stream finishes writing it -> stale/duplicated
        # tokens. Eager hides the race (forward blocks until done); async graph
        # replay exposes it. Shadow main_stream per phase with the phase stream.
        for side, bundle in bundles.items():
            bundle.attributes["main_stream"] = self._streams.stream(side)
        # Static spatial partition (VLLM_ASCEND_PD_CORE_SPLIT='P,D'): limit each
        # phase stream's cube/vector cores. Prefill eager honours this per step;
        # decode's ACL graph already baked its budget at capture (capture_model).
        from vllm_ascend.worker.v2.pd_phase import apply_core_limit, static_core_split

        split = static_core_split()
        self._static_split = split
        if split is not None:
            from vllm_ascend.core.pd.handoff import DECODE, PREFILL

            apply_core_limit(self._streams.stream(PREFILL), split[0])
            apply_core_limit(self._streams.stream(DECODE), split[1])
        self._switcher = PhaseSwitcher(runner, bundles)

    def _apply_split_for_side(self, side: str) -> None:
        """Apply the latest controller split on the calling phase thread.

        Called while the phase bundle is active, so ``update_stream`` resolves
        to this phase's stream. Prefill eager takes a stream limit; decode also
        selects its pre-captured graph set and limits update_stream so FIA host
        tiling matches the workspace captured for that bucket.
        """
        desired = self._desired_split
        if desired is None or self._static_split is not None:
            return
        target = desired[0] if side == PREFILL else desired[1]
        # Fast path: only this side's thread mutates its own entry, so a plain
        # read avoids taking the lock on every decode step.
        if self._applied_side_split.get(side) == target:
            return
        with self._split_lock:
            if self._applied_side_split.get(side) == target:
                return
            apply_started = time.monotonic()
            from vllm_ascend.worker.v2.pd_phase import apply_core_limit

            apply_core_limit(self._streams.stream(side), target)
            if side == DECODE:
                runner = getattr(self._worker, "model_runner", self._worker)
                update_stream = getattr(runner, "update_stream", None)
                if update_stream is not None:
                    apply_core_limit(update_stream, target)
                manager = getattr(runner, "cudagraph_manager", None)
                selector = getattr(manager, "set_pd_decode_cores", None)
                if selector is not None and not selector(target):
                    raise RuntimeError(
                        f"PD dynamic split has no captured decode graph set for {target} cores"
                    )
            self._applied_side_split[side] = target
            apply_ms = (time.monotonic() - apply_started) * 1000.0
            self._last_apply_ms[side] = apply_ms
            samples = self._apply_ms_samples[side]
            samples.append(apply_ms)
            if len(samples) > 16:
                del samples[:-16]
            from vllm.logger import logger

            logger.info(
                "PD dynamic split applied: side=%s prefill=%d decode=%d apply_ms=%.2f",
                side,
                desired[0],
                desired[1],
                apply_ms,
            )

    def last_apply_ms(self) -> float:
        """Most recent dynamic-split application time in milliseconds."""
        if not self._last_apply_ms:
            return 0.0
        return max(self._last_apply_ms.values())

    def execute(self, batch: Any, side: str, grammar_output: Any = None) -> _Handle:
        import torch

        if self._switcher is None:
            raise RuntimeError("VLLMPhaseRunner.initialize() must run before execute()")
        stream = self._streams.stream(side)
        start, done = self._streams.events(side)
        trace = os.environ.get("VLLM_ASCEND_PD_TRACE", "0") == "1"
        t_enter = time.monotonic() if trace else 0.0
        with torch.npu.stream(stream):
            start.record()
            with self._switcher.activate(side):
                if trace:
                    t_apply_start = time.monotonic()
                self._apply_split_for_side(side)
                if trace:
                    t_apply_end = time.monotonic()
                output = self._worker.execute_model(batch)
                if trace:
                    t_fwd = time.monotonic()
                output = self._maybe_sample(output, grammar_output)
                if trace:
                    t_sample = time.monotonic()
            done.record()
        if trace:
            try:
                from vllm.logger import logger

                logger.info(
                    "PD exec[%s] thread=%s lock_wait=%.1fms apply=%.1fms execute_model=%.1fms sample=%.1fms t=%.4f",
                    side, threading.current_thread().name,
                    (t_apply_start - t_enter) * 1000,
                    (t_apply_end - t_apply_start) * 1000,
                    (t_fwd - t_apply_end) * 1000,
                    (t_sample - t_fwd) * 1000, t_enter,
                )
            except Exception:
                pass
        return _Handle(output, done, start)

    def _maybe_sample(self, output: Any, grammar_output: Any) -> Any:
        """Complete the forward when the worker splits it into two stages.

        The Ascend worker exposes ``execute_model`` (forward) and
        ``sample_tokens`` (sampling + grammar) separately, mirroring the engine
        core's own step. A forward-only result (``None`` on the last PP rank) has
        to be sampled before ``update_from_output`` can fold it in.

        Deliberately conservative: a ``ModelRunnerOutput`` is already complete,
        and an ``AsyncModelRunnerOutput`` resolves through ``get_output()``, so
        only ``None`` triggers the second stage. Calling ``sample_tokens`` on
        either of those would sample the same step twice.
        """
        if output is not None:
            return output
        sampler = getattr(self._worker, "sample_tokens", None)
        if sampler is None:
            return output
        return sampler(grammar_output)
