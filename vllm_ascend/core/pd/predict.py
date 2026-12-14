# SPDX-License-Identifier: Apache-2.0
"""Latency prediction from the *current* queue, for SLO-driven core allocation.

A controller that reacts to completed samples always arrives late: by the time
an ITL average shows a violation, the requests that suffered it already
finished. What the split should be decided on is the latency the queue *is about
to* experience:

* prefill — ``TTFT = tokens ahead of the request / prefill throughput``;
* decode — ``TBT = one step time``, because one step advances every running
  request by exactly one token.

Both are functions of the decision variable (cores), so the controller can score
every candidate split instead of nudging one bucket and waiting to see.

Models are fitted online from the same signals the stats layer already collects,
and stay disabled until they have seen enough samples, so a cold start falls
back to the incremental controller instead of acting on garbage.

Cores enter the models through an elasticity exponent rather than assuming
linear speedup. Linear is right for compute-bound work (prefill) and wrong for
bandwidth-bound work (dense decode, where step time is dominated by weight
traffic and barely moves with core count) — using linear there would make the
controller keep handing cores to decode and see nothing happen.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

PREFILL_ELASTICITY = 1.0
DECODE_ELASTICITY_DEFAULT = 0.5


class ThroughputModel:
    """Prefill throughput: ``tokens / (ms * core)``, tracked as an EWMA.

    Prefill is compute-bound, so throughput scales linearly with cores. One
    scalar is enough: with it, ``tokens_per_ms(c) = rate * c``.
    """

    def __init__(self, alpha: float = 0.3, min_samples: int = 3) -> None:
        self._alpha = float(alpha)
        self._min_samples = int(min_samples)
        self._rate: Optional[float] = None
        self._samples = 0

    def observe(self, tokens: int, device_ms: float, cores: int) -> None:
        if tokens <= 0 or device_ms <= 0.0 or cores <= 0:
            return
        rate = float(tokens) / (float(device_ms) * float(cores))
        if self._rate is None:
            self._rate = rate
        else:
            self._rate = (1.0 - self._alpha) * self._rate + self._alpha * rate
        self._samples += 1

    @property
    def ready(self) -> bool:
        return self._samples >= self._min_samples and bool(self._rate)

    @property
    def rate(self) -> Optional[float]:
        return self._rate

    def tokens_per_ms(self, cores: int) -> Optional[float]:
        if not self.ready or cores <= 0:
            return None
        return self._rate * float(cores)

    def predict_ttft_ms(self, tokens_ahead: int, cores: int, floor_ms: float = 0.0) -> Optional[float]:
        """Latency until the last token ahead of a newly arrived request is done."""
        throughput = self.tokens_per_ms(cores)
        if throughput is None:
            return None
        if tokens_ahead <= 0:
            return floor_ms
        return float(tokens_ahead) / throughput + floor_ms


class StepTimeModel:
    """Decode step time: ``step_ms = (a + b * running) / cores ** elasticity``.

    Two parameters fitted by ordinary least squares on a sliding window of
    ``(running, step_ms * cores ** elasticity)``. ``b ~ 0`` means the step is
    bandwidth-bound and batch size is nearly free; ``a ~ 0`` means it is
    compute-bound and throughput scales with batch.

    A window, not an EWMA, because a forgetting scalar destroys the very
    variation the fit needs: on a steady load every observation has the same
    batch size, and any decay that keeps only the newest sample leaves the slope
    undetermined. A window still covers the batch sweep that a real workload
    produces, and it forgets old regimes just as well.
    """

    def __init__(
        self,
        window: int = 64,
        elasticity: float = DECODE_ELASTICITY_DEFAULT,
        min_samples: int = 4,
    ) -> None:
        if elasticity <= 0.0:
            raise ValueError("elasticity must be positive")
        if window < 2:
            raise ValueError("window must be at least 2")
        self._window = int(window)
        self._elasticity = float(elasticity)
        self._min_samples = int(min_samples)
        self._xs: "deque[float]" = deque(maxlen=self._window)
        self._ys: "deque[float]" = deque(maxlen=self._window)
        self._a: Optional[float] = None
        self._b: Optional[float] = None

    def observe(self, running: int, device_ms: float, cores: int) -> None:
        if running <= 0 or device_ms <= 0.0 or cores <= 0:
            return
        self._xs.append(float(running))
        self._ys.append(float(device_ms) * (float(cores) ** self._elasticity))
        self._refit()

    def _refit(self) -> None:
        n = len(self._xs)
        if n < 2:
            return
        mean_x = sum(self._xs) / n
        mean_y = sum(self._ys) / n
        sxx = sum((x - mean_x) ** 2 for x in self._xs)
        if sxx < 1e-9:
            # Every observation has the same batch size: only the level is known.
            self._b = 0.0
            self._a = max(mean_y, 0.0)
            return
        sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(self._xs, self._ys))
        b = sxy / sxx
        a = mean_y - b * mean_x
        # Physical constraints: a step costs at least its fixed part, and a token
        # never makes it cheaper.
        self._b = max(b, 0.0)
        self._a = max(a, 0.0)

    @property
    def ready(self) -> bool:
        return len(self._xs) >= self._min_samples and self._a is not None

    @property
    def coefficients(self) -> "tuple[Optional[float], Optional[float]]":
        return self._a, self._b

    def predict_step_ms(self, running: int, cores: int) -> Optional[float]:
        if not self.ready or cores <= 0:
            return None
        a = self._a or 0.0
        b = self._b or 0.0
        step = (a + b * max(float(running), 0.0)) / (float(cores) ** self._elasticity)
        return max(step, 0.0)

    def predict_tbt_ms(self, running: int, cores: int) -> Optional[float]:
        """Time between two consecutive tokens of one running request."""
        return self.predict_step_ms(running, cores)


@dataclass
class PredictedLatency:
    """Predicted latency for one candidate split."""

    prefill_cores: int
    decode_cores: int
    ttft_ms: Optional[float]
    tbt_ms: Optional[float]
    ttft_ratio: Optional[float]
    tbt_ratio: Optional[float]

    @property
    def worst_ratio(self) -> Optional[float]:
        ratios = [r for r in (self.ttft_ratio, self.tbt_ratio) if r is not None]
        if not ratios:
            return None
        return max(ratios)

    @property
    def feasible(self) -> bool:
        worst = self.worst_ratio
        return worst is not None and worst <= 1.0
