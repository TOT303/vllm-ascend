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

Each phase therefore gets its own bundle, and a bundle is installed on the
runner only for the duration of that phase's host-side call, under a lock. The
lock covers enqueueing, not device execution, so it never serialises the NPU.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple

from vllm_ascend.core.pd.config import PDRuntimeConfig
from vllm_ascend.core.pd.handoff import DECODE, PREFILL


@dataclass
class PhaseBundle:
    """Per-phase mutable runner state.

    ``attributes`` maps attribute names on the model runner to the values that
    phase must see while its forward is being prepared and enqueued.

    ``mirrors`` handles the attributes that other long-lived objects copied out
    of the runner at construction time. Reassigning ``runner.update_stream`` does
    nothing to a graph manager that cached the old value, and that kind of stale
    alias fails silently, so each entry names ``(owner, attribute)`` and gets the
    same value pushed into it. Owners are resolved lazily through the callable in
    ``mirror_owners`` so a bundle can be built before those objects exist.
    """

    phase: str
    attributes: Dict[str, Any] = field(default_factory=dict)
    mirror_owners: Tuple[Callable[[Any], Any], ...] = ()
    mirrored_attributes: Tuple[str, ...] = ()

    def install(self, runner: Any) -> "_PreviousState":
        previous = _PreviousState()
        for name, value in self.attributes.items():
            previous.runner[name] = getattr(runner, name, _MISSING)
            setattr(runner, name, value)
        for owner, name, value in self._mirror_pairs(runner):
            previous.mirrors.append((owner, name, getattr(owner, name, _MISSING)))
            setattr(owner, name, value)
        return previous

    def _mirror_pairs(self, runner: Any):
        if not self.mirror_owners or not self.mirrored_attributes:
            return
        for resolve in self.mirror_owners:
            try:
                owner = resolve(runner)
            except Exception:
                continue
            if owner is None or owner is runner:
                continue
            for name in self.mirrored_attributes:
                if name in self.attributes:
                    yield owner, name, self.attributes[name]

    @staticmethod
    def restore(runner: Any, previous: "_PreviousState") -> None:
        for name, value in previous.runner.items():
            if value is _MISSING:
                try:
                    delattr(runner, name)
                except AttributeError:
                    pass
            else:
                setattr(runner, name, value)
        for owner, name, value in reversed(previous.mirrors):
            try:
                if value is _MISSING:
                    # The owner did not have the attribute before this install;
                    # leaving our value behind would make the next phase's
                    # install look like a no-op.
                    delattr(owner, name)
                else:
                    setattr(owner, name, value)
            except Exception:
                pass


@dataclass
class _PreviousState:
    """What a :meth:`PhaseBundle.install` overwrote, for exact restoration."""

    runner: Dict[str, Any] = field(default_factory=dict)
    mirrors: List[Tuple[Any, str, Any]] = field(default_factory=list)


class _Missing:
    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "<missing>"


_MISSING = _Missing()


class PhaseSwitcher:
    """Installs a phase bundle around a call, re-entrantly and thread-safely.

    The lock is held for the *whole* activation, not just the swap. Holding it
    only around ``install``/``restore`` lets two cores interleave as
    ``install(P) -> install(D) -> execute(P)``: prefill then prepares its
    forward against decode's buffers, which is the exact silent corruption the
    bundles exist to prevent. Holding it across the host-side call costs
    nothing on the device, because the call only enqueues.
    """

    def __init__(self, runner: Any, bundles: Dict[str, PhaseBundle]) -> None:
        self._runner = runner
        self._bundles = dict(bundles)
        self._lock = threading.RLock()
        self._depth = 0
        self._previous: Dict[str, Any] = {}

    def __enter__(self) -> "PhaseSwitcher":
        raise TypeError("use activate(phase)")

    def activate(self, phase: str) -> "_Activation":
        return _Activation(self, phase)

    def _install(self, phase: str) -> None:
        bundle = self._bundles[phase]
        if self._depth == 0:
            self._previous = bundle.install(self._runner)
        self._depth += 1

    def _uninstall(self) -> None:
        self._depth -= 1
        if self._depth == 0:
            PhaseBundle.restore(self._runner, self._previous)
            self._previous = {}


class _Activation:
    def __init__(self, switcher: PhaseSwitcher, phase: str) -> None:
        self._switcher = switcher
        self._phase = phase

    def __enter__(self) -> None:
        self._switcher._lock.acquire()
        try:
            self._switcher._install(self._phase)
        except BaseException:
            self._switcher._lock.release()
            raise

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            self._switcher._uninstall()
        finally:
            self._switcher._lock.release()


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

        ``AsyncOutput.get_output`` defaults to ``block=True``; calling it with
        no arguments inside a scheduling loop would stall the whole core until
        the device finished. The flag must be forwarded, not assumed.
        """
        if self._resolved is not None and not hasattr(self._resolved, "get_output"):
            return self._resolved
        getter = getattr(self._output, "get_output", None)
        if getter is None:
            self._resolved = self._output
            return self._resolved
        if not block:
            query = getattr(self._output, "ready", None)
            if callable(query) and not query():
                return None
            if query is None and getattr(self._done, "query", None) is not None:
                if not self._done.query():
                    return None
        try:
            resolved = getter(block=block)
        except TypeError:  # an async wrapper without the keyword
            if not block:
                return None
            resolved = getter()
        self._resolved = resolved
        return self._resolved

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

    def initialize(self) -> None:
        import torch  # noqa: F401  (stream creation needs torch_npu loaded)

        self._streams.build()
        bundles = self._bundle_factory(self._worker, self._cfg)
        runner = getattr(self._worker, "model_runner", self._worker)
        self._switcher = PhaseSwitcher(runner, bundles)

    def execute(self, batch: Any, side: str, grammar_output: Any = None) -> _Handle:
        import torch

        if self._switcher is None:
            raise RuntimeError("VLLMPhaseRunner.initialize() must run before execute()")
        stream = self._streams.stream(side)
        start, done = self._streams.events(side)
        with torch.npu.stream(stream):
            start.record()
            with self._switcher.activate(side):
                output = self._worker.execute_model(batch)
                output = self._maybe_sample(output, grammar_output)
            done.record()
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
