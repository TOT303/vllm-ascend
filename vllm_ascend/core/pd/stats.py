# SPDX-License-Identifier: Apache-2.0
"""Load signals for the PD split controller.

Device utilisation reported by ``npu-smi`` cannot separate two threads of one
process, so the controller is driven by *measured step time* per phase: the
wall clock a scheduler tick takes, and the device time measured with NPU events
around the forward. Their ratio is the achieved share of the device.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Optional


class Ewma:
    """Exponentially weighted moving average with a warm-up phase."""

    def __init__(self, alpha: float = 0.2) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self._alpha = float(alpha)
        self._value: Optional[float] = None

    def update(self, sample: float) -> float:
        sample = float(sample)
        if self._value is None:
            self._value = sample
        else:
            self._value = (1.0 - self._alpha) * self._value + self._alpha * sample
        return self._value

    @property
    def value(self) -> Optional[float]:
        return self._value

    def reset(self) -> None:
        self._value = None


@dataclass(frozen=True)
class RequestView:
    """Lightweight per-request observation used by the event controller.

    Only the fields needed to project the next TTFT/TBT are copied; the
    controller never touches scheduler objects directly from another thread.
    """

    req_id: str
    phase: str
    remaining_tokens: int = 0
    context_tokens: int = 0
    age_ms: float = 0.0


@dataclass(frozen=True)
class PhaseSnapshot:
    """Immutable view of one phase's load, safe to hand to the controller."""

    phase: str
    queue_tokens: int = 0
    inflight: int = 0
    batch_tokens: int = 0
    step_ms: float = 0.0
    device_ms: float = 0.0
    itl_ms: float = 0.0
    ttft_ms: float = 0.0
    cores: int = 0
    finished: int = 0
    step_samples: int = 0
    itl_samples: int = 0
    ttft_samples: int = 0
    requests: tuple = ()
    # Last *completed* device forward sample (tokens, device time, cores used
    # when it was enqueued). Unlike batch_tokens/device_ms this survives the
    # phase going idle and pairs the right token count with the right device
    # time for the predictive models.
    device_samples: int = 0
    last_step_tokens: int = 0
    last_step_device_ms: float = 0.0
    last_step_cores: int = 0
    # Completed decode wall step paired with the device sample above:
    # (itl_ms, tokens, device_ms, cores) captured in one lock update so the
    # full-step TBT model can separate core-scaled device time from the fixed
    # host/sampling overhead.
    wall_samples: int = 0
    last_wall_itl_ms: float = 0.0
    last_wall_tokens: int = 0
    last_wall_device_ms: float = 0.0
    last_wall_cores: int = 0

    @property
    def is_idle(self) -> bool:
        return self.queue_tokens <= 0 and self.inflight <= 0 and self.batch_tokens <= 0


class PhaseStats:
    """Thread-safe counters for one core.

    The owner thread writes; the controller thread reads snapshots.
    """

    def __init__(self, phase: str, alpha: float = 0.2) -> None:
        self.phase = phase
        self._lock = threading.Lock()
        self._queue_tokens = 0
        self._inflight = 0
        self._batch_tokens = 0
        self._cores = 0
        self._finished = 0
        self._step_samples = 0
        self._itl_samples = 0
        self._ttft_samples = 0
        self._device_samples = 0
        self._last_step_tokens = 0
        self._last_step_device_ms = 0.0
        self._last_step_cores = 0
        self._wall_samples = 0
        self._last_wall_itl_ms = 0.0
        self._last_wall_tokens = 0
        self._last_wall_device_ms = 0.0
        self._last_wall_cores = 0
        self._step = Ewma(alpha)
        self._device = Ewma(alpha)
        self._itl = Ewma(alpha)
        self._ttft = Ewma(alpha)

    def set_queue_tokens(self, tokens: int) -> None:
        with self._lock:
            self._queue_tokens = max(int(tokens), 0)

    def set_inflight(self, count: int) -> None:
        with self._lock:
            self._inflight = max(int(count), 0)

    def set_cores(self, cores: int) -> None:
        """Cores this phase ran the step with; the predictor needs it."""
        with self._lock:
            self._cores = max(int(cores), 0)

    def note_step(self, batch_tokens: int, step_ms: float, device_ms: float) -> None:
        with self._lock:
            self._batch_tokens = max(int(batch_tokens), 0)
            self._step.update(step_ms)
            self._device.update(device_ms)
            if self._batch_tokens > 0:
                self._step_samples += 1

    def note_device_step(self, tokens: int, device_ms: float, cores: int) -> None:
        """Record one completed forward with its exact launch attributes.

        Called from harvest() when the device result is ready, so tokens,
        device duration and cores belong to the same step even if the phase is
        already idle when the controller next scans.
        """
        if tokens <= 0 or device_ms <= 0.0 or cores <= 0:
            return
        with self._lock:
            self._last_step_tokens = int(tokens)
            self._last_step_device_ms = float(device_ms)
            self._last_step_cores = int(cores)
            self._device_samples += 1

    def note_itl(
        self,
        itl_ms: float,
        tokens: int = 0,
        device_ms: float = 0.0,
        cores: int = 0,
    ) -> None:
        with self._lock:
            self._itl.update(itl_ms)
            self._itl_samples += 1
            if tokens > 0 and device_ms > 0.0 and cores > 0 and itl_ms > 0.0:
                self._last_wall_itl_ms = float(itl_ms)
                self._last_wall_tokens = int(tokens)
                self._last_wall_device_ms = float(device_ms)
                self._last_wall_cores = int(cores)
                self._wall_samples += 1

    def note_ttft(self, ttft_ms: float) -> None:
        """Time from request arrival to its first token.

        Prefill is the only place that can observe this: the first token is
        sampled by the last prefill chunk, so TTFT is what an SLO on "time to
        first token" actually constrains.
        """
        with self._lock:
            self._ttft.update(ttft_ms)
            self._ttft_samples += 1

    def note_finished(self, count: int = 1) -> None:
        with self._lock:
            self._finished += int(count)

    def snapshot(self) -> PhaseSnapshot:
        with self._lock:
            return PhaseSnapshot(
                phase=self.phase,
                queue_tokens=self._queue_tokens,
                inflight=self._inflight,
                batch_tokens=self._batch_tokens,
                step_ms=self._step.value or 0.0,
                device_ms=self._device.value or 0.0,
                itl_ms=self._itl.value or 0.0,
                ttft_ms=self._ttft.value or 0.0,
                cores=self._cores,
                finished=self._finished,
                step_samples=self._step_samples,
                itl_samples=self._itl_samples,
                ttft_samples=self._ttft_samples,
                device_samples=self._device_samples,
                last_step_tokens=self._last_step_tokens,
                last_step_device_ms=self._last_step_device_ms,
                last_step_cores=self._last_step_cores,
                wall_samples=self._wall_samples,
                last_wall_itl_ms=self._last_wall_itl_ms,
                last_wall_tokens=self._last_wall_tokens,
                last_wall_device_ms=self._last_wall_device_ms,
                last_wall_cores=self._last_wall_cores,
            )


class PDMetrics:
    """Both phases plus the current split, for logging and ``/metrics``."""

    def __init__(self, prefill: PhaseStats, decode: PhaseStats) -> None:
        self.prefill = prefill
        self.decode = decode
        self._lock = threading.Lock()
        self._prefill_cores = 0
        self._total_cores = 0
        self._split_changes = 0

    def note_split(self, prefill_cores: int, total_cores: int) -> None:
        with self._lock:
            if prefill_cores != self._prefill_cores:
                self._split_changes += 1
            self._prefill_cores = int(prefill_cores)
            self._total_cores = int(total_cores)

    def snapshot(self) -> dict:
        with self._lock:
            prefill_cores = self._prefill_cores
            total_cores = self._total_cores
            changes = self._split_changes
        return {
            "prefill_cores": prefill_cores,
            "decode_cores": max(total_cores - prefill_cores, 0),
            "total_cores": total_cores,
            "split_changes": changes,
            "prefill": self.prefill.snapshot(),
            "decode": self.decode.snapshot(),
        }
