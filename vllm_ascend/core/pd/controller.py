# SPDX-License-Identifier: Apache-2.0
"""Dynamic AI Core split between the prefill and decode cores.

The controller is intentionally small and dependency-free so it can be unit
tested without an NPU. It is driven only by load signals that the two cores
publish, and it writes a single integer: how many cores prefill may use. Decode
always receives ``total - prefill``, which makes oversubscription impossible.

Design notes:

* The split is quantized to pre-captured buckets, because an ACL graph bakes its
  block count in at capture time.
* Changes are rate limited and hysteretic; a split that oscillates every tick
  costs more than a slightly suboptimal steady split.
* Two edge cases deliver most of the benefit: an idle decode side frees the
  whole device for prefill and vice versa.
* A starvation guard overrides the pressure signal so a side with real work can
  never be squeezed out indefinitely.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from vllm_ascend.core.pd.config import PDRuntimeConfig
from vllm_ascend.core.pd.handoff import DECODE, PREFILL
from vllm_ascend.core.pd.predict import PredictedLatency, StepTimeModel, ThroughputModel
from vllm_ascend.core.pd.quota import quantize
from vllm_ascend.core.pd.stats import PhaseSnapshot

_REASON_IDLE = "peer_idle"
_REASON_PRESSURE = "pressure"
_REASON_STARVED = "starvation"
_REASON_HOLD = "hold"
_REASON_CLAMP = "clamp"
_REASON_SLO_DECODE = "slo_decode"
_REASON_SLO_PREFILL = "slo_prefill"
_REASON_SLO_HEADROOM = "slo_headroom"
_REASON_SLO_STUCK = "slo_stuck"
_REASON_SLO_PREDICT = "slo_predict"


@dataclass(frozen=True)
class SplitDecision:
    """Outcome of one control tick, including why it was taken."""

    prefill_cores: int
    decode_cores: int
    reason: str
    prefill_pressure: float = 0.0
    decode_pressure: float = 0.0


def _pressure_prefill(snapshot: PhaseSnapshot, high_watermark: int) -> float:
    if high_watermark <= 0:
        return 0.0
    pending = float(snapshot.queue_tokens) + float(snapshot.inflight) * 0.5
    return max(0.0, min(2.0, pending / high_watermark))


def _pressure_decode(snapshot: PhaseSnapshot, slo_ms: float) -> float:
    # No completed decode step yet: no evidence of decode pressure.
    if snapshot.itl_ms <= 0.0 or slo_ms <= 0.0:
        return 0.0
    return max(0.0, min(2.0, snapshot.itl_ms / slo_ms - 1.0))


class SplitController:
    """Computes the prefill/decode core split once per control tick."""

    # Predictive policies score every candidate bucket and may jump straight to
    # the winner; incremental policies only nudge one bucket per tick.
    allow_bucket_jump: bool = False

    def __init__(self, cfg: PDRuntimeConfig, total_cores: Optional[int] = None) -> None:
        self.cfg = cfg
        total = int(total_cores if total_cores is not None else cfg.total_cores)
        if total <= 0:
            raise ValueError("total_cores must be positive before the controller starts")
        self.total_cores = total
        self._buckets = tuple(cfg.buckets)
        self._prefill_cores = quantize(total / 2.0, self._buckets)
        self._starved_ticks = {PREFILL: 0, DECODE: 0}
        self._last_reason = _REASON_HOLD

    @property
    def prefill_cores(self) -> int:
        return self._prefill_cores

    @property
    def decode_cores(self) -> int:
        return self.total_cores - self._prefill_cores

    def cores_for(self, side: str) -> int:
        return self._prefill_cores if side == PREFILL else self.decode_cores

    def _bounds(self) -> "tuple[int, int]":
        lo = max(self.cfg.min_prefill_cores, 0)
        hi = self.total_cores - max(self.cfg.min_decode_cores, 0)
        hi = max(hi, lo)
        # Stay inside the captured buckets as well.
        buckets = self._buckets
        lo_allowed = min(b for b in buckets if b >= lo) if any(b >= lo for b in buckets) else buckets[-1]
        hi_allowed = max(b for b in buckets if b <= hi) if any(b <= hi for b in buckets) else buckets[0]
        if lo_allowed > hi_allowed:
            return hi_allowed, hi_allowed
        return lo_allowed, hi_allowed

    def _neighbor_gap(self, value: int) -> int:
        """Distance to the closest neighbouring bucket, at least 1."""
        buckets = self._buckets
        if not buckets:
            return 1
        if value in buckets:
            index = buckets.index(value)
        else:
            index = min(range(len(buckets)), key=lambda k: abs(buckets[k] - value))
        gaps = []
        if index > 0:
            gaps.append(buckets[index] - buckets[index - 1])
        if index < len(buckets) - 1:
            gaps.append(buckets[index + 1] - buckets[index])
        return max(gaps) if gaps else 1

    def update(self, prefill: PhaseSnapshot, decode: PhaseSnapshot) -> SplitDecision:
        """Return the split to apply for the next tick."""
        lo, hi = self._bounds()
        p_pressure = _pressure_prefill(prefill, self.cfg.prefill_high_watermark_tokens)
        d_pressure = _pressure_decode(decode, self.cfg.decode_slo_ms)
        target, reason = self._target(prefill, decode, p_pressure, d_pressure, lo, hi)
        return self._finalize(target, reason, prefill, decode, lo, hi, p_pressure, d_pressure)

    # -- policy hooks (overridden by SloSplitController) -------------------
    def _target(
        self,
        prefill: PhaseSnapshot,
        decode: PhaseSnapshot,
        p_pressure: float,
        d_pressure: float,
        lo: int,
        hi: int,
    ) -> "tuple[float, str]":
        """Ideal prefill core count before quantisation.

        Edge cases first: an idle side parks at its floor and the other side
        takes everything it is allowed to.
        """
        if decode.is_idle and not prefill.is_idle:
            return hi, _REASON_IDLE
        if prefill.is_idle and not decode.is_idle:
            return lo, _REASON_IDLE
        if prefill.is_idle and decode.is_idle:
            return self._prefill_cores, _REASON_HOLD
        span = max((hi - lo) / 2.0, 1.0)
        return self._prefill_cores + (p_pressure - d_pressure) * span, _REASON_PRESSURE

    def _finalize(
        self,
        target: float,
        reason: str,
        prefill: PhaseSnapshot,
        decode: PhaseSnapshot,
        lo: int,
        hi: int,
        p_pressure: float,
        d_pressure: float,
    ) -> SplitDecision:
        """Guards shared by every policy: starvation, buckets, rate, hysteresis."""
        # Starvation guard: a side with work that has been pinned at the floor
        # for too long gets the floor regardless of the policy signal.
        if target <= lo and not prefill.is_idle:
            self._starved_ticks[PREFILL] += 1
        else:
            self._starved_ticks[PREFILL] = 0
        if target >= hi and not decode.is_idle:
            self._starved_ticks[DECODE] += 1
        else:
            self._starved_ticks[DECODE] = 0

        ticks = max(self.cfg.starvation_ticks, 1)
        if self._starved_ticks[PREFILL] >= ticks:
            # Prefill is pinned at the floor with work pending: hand it the
            # ceiling for a tick so it can make progress.
            target, reason = hi, _REASON_STARVED
            self._starved_ticks[PREFILL] = 0
        elif self._starved_ticks[DECODE] >= ticks:
            # Decode is pinned at the ceiling: prefill yields to it.
            target, reason = lo, _REASON_STARVED
            self._starved_ticks[DECODE] = 0

        target = min(max(target, lo), hi)
        target = quantize(target, self._buckets)

        # Rate limit, then hysteresis: a big jump is clipped to a nearby
        # captured bucket, and a tiny move is dropped entirely. The allowed
        # span never drops below the distance to the neighbouring bucket,
        # otherwise widely spaced buckets could never be reached.
        limit = max(self.cfg.max_core_delta, 1)
        span = (hi - lo) if self.allow_bucket_jump else max(limit, self._neighbor_gap(self._prefill_cores))
        lower = max(lo, self._prefill_cores - span)
        upper = min(hi, self._prefill_cores + span)
        candidates = [b for b in self._buckets if lower <= b <= upper]
        if not candidates:
            candidates = [min(max(self._prefill_cores, lo), hi)]
        bounded = quantize(target, candidates)
        if bounded != target and reason in (_REASON_PRESSURE, _REASON_IDLE):
            # Keep starvation and SLO reasons: they explain *why* the split moved,
            # and the bucket clamp is the mechanism, not the reason.
            reason = _REASON_CLAMP
        target = bounded

        if target != self._prefill_cores and abs(target - self._prefill_cores) < max(self.cfg.hysteresis_cores, 1):
            target = self._prefill_cores
            reason = _REASON_HOLD

        self._prefill_cores = target
        self._last_reason = reason
        return SplitDecision(
            prefill_cores=self._prefill_cores,
            decode_cores=self.decode_cores,
            reason=reason,
            prefill_pressure=p_pressure,
            decode_pressure=d_pressure,
        )

    def apply_manual_split(self, prefill_cores: int) -> SplitDecision:
        """Pin the split, e.g. from a test or an operator override."""
        lo, hi = self._bounds()
        value = quantize(min(max(prefill_cores, lo), hi), self._buckets)
        self._prefill_cores = value
        self._last_reason = _REASON_CLAMP
        return SplitDecision(
            prefill_cores=value,
            decode_cores=self.decode_cores,
            reason=self._last_reason,
        )

    def reserve_blocks(self, decode: PhaseSnapshot) -> int:
        """Blocks the prefill core must leave untouched for decode growth."""
        running = max(decode.batch_tokens, decode.inflight)
        return int(running) * max(self.cfg.kv_reserve_blocks_per_decode, 0)


class SloSplitController(SplitController):
    """Split the device so each phase meets its own latency objective.

    Instead of balancing two abstract "pressures", this treats the objectives as
    constraints and allocates the *minimum* cores that satisfy them:

    * decode ``ITL <= decode_slo_ms`` is the hard constraint — it is what the
      user feels on every token, and it cannot be recovered later;
    * prefill ``TTFT <= prefill_ttft_slo_ms`` is satisfied next, and only when
      decode is already inside its band;
    * when both are met, cores are handed to prefill only while decode keeps a
      configured headroom (``slo_headroom_ratio``), which is what makes an
      otherwise idle device work-conserving without spending the decode margin.

    Two properties the pressure controller lacked:

    * a phase that already meets its objective stops asking for cores, so the
      split settles instead of drifting to a bound;
    * if decode is already at the ceiling and still misses its objective, the
      controller reports ``slo_stuck`` — the device cannot fix this, and the
      caller should shed load rather than keep moving cores.
    """

    def _decode_error(self, decode: PhaseSnapshot) -> float:
        slo = float(self.cfg.decode_slo_ms)
        if slo <= 0.0 or decode.itl_ms <= 0.0:
            return 0.0
        return decode.itl_ms / slo - 1.0

    def _prefill_error(self, prefill: PhaseSnapshot) -> float:
        slo = float(self.cfg.prefill_ttft_slo_ms)
        if slo <= 0.0 or prefill.ttft_ms <= 0.0:
            return 0.0
        return prefill.ttft_ms / slo - 1.0

    def _step_toward(self, side: str, error: float, lo: int, hi: int) -> float:
        """Move at least one core, at most half the legal range, in one tick."""
        span = max((hi - lo) / 2.0, 1.0)
        push = min(max(float(error), 0.0), 1.0) * span
        push = max(push, 1.0)
        if side == DECODE:
            return self._prefill_cores - push
        return self._prefill_cores + push

    def _target(
        self,
        prefill: PhaseSnapshot,
        decode: PhaseSnapshot,
        p_pressure: float,
        d_pressure: float,
        lo: int,
        hi: int,
    ) -> "tuple[float, str]":
        if decode.is_idle and not prefill.is_idle:
            return hi, _REASON_IDLE
        if prefill.is_idle and not decode.is_idle:
            return lo, _REASON_IDLE
        if prefill.is_idle and decode.is_idle:
            return self._prefill_cores, _REASON_HOLD

        band = float(self.cfg.slo_deadband)
        e_d = self._decode_error(decode)
        e_p = self._prefill_error(prefill)

        # Decode first: it is the constraint that cannot be recovered later.
        if e_d > band:
            if self._prefill_cores <= lo:
                return self._prefill_cores, _REASON_SLO_STUCK
            return self._step_toward(DECODE, e_d, lo, hi), _REASON_SLO_DECODE

        if e_p > band:
            if self._prefill_cores >= hi:
                return self._prefill_cores, _REASON_SLO_STUCK
            return self._step_toward(PREFILL, e_p, lo, hi), _REASON_SLO_PREFILL

        # Both inside their bands: spend only the decode margin, never the band.
        headroom = float(self.cfg.slo_headroom_ratio)
        slo = float(self.cfg.decode_slo_ms)
        has_margin = headroom > 0.0 and decode.itl_ms > 0.0 and decode.itl_ms <= slo * (1.0 - headroom)
        if has_margin and prefill.queue_tokens > 0 and self._prefill_cores < hi:
            return self._step_toward(PREFILL, 0.5, lo, hi), _REASON_SLO_HEADROOM

        return self._prefill_cores, _REASON_HOLD


class PredictiveSplitController(SloSplitController):
    """Predict the latency the *current queue* will see, then pick the split.

    The SLO controller reacts to completed samples, so it always arrives after
    the request that missed its objective. This one scores every candidate
    bucket before deciding:

    * ``TTFT_pred = tokens ahead / (rate_per_core * prefill_cores)``;
    * ``TBT_pred  = step_time(running, decode_cores)``, since one step advances
      every running request by exactly one token.

    Among the splits where both predictions fit their SLOs it takes the one that
    gives prefill the most cores — decode keeps only what its SLO requires, and
    the rest is throughput. If nothing fits, it minimises the worst violation
    ratio and reports ``slo_stuck``, because the device cannot satisfy both.

    Until the models have enough samples it defers to ``SloSplitController``, so
    a cold start behaves exactly like the incremental policy.
    """

    allow_bucket_jump = True

    def __init__(self, cfg: PDRuntimeConfig, total_cores: Optional[int] = None) -> None:
        super().__init__(cfg, total_cores)
        self._prefill_model = ThroughputModel()
        self._decode_model = StepTimeModel(elasticity=cfg.decode_core_elasticity)
        self._last_plan: "list[PredictedLatency]" = []

    @property
    def plan(self) -> "list[PredictedLatency]":
        """Predictions for the last decision, for logging and tests."""
        return self._last_plan

    def _observe(self, prefill: PhaseSnapshot, decode: PhaseSnapshot) -> None:
        self._prefill_model.observe(prefill.batch_tokens, prefill.device_ms, prefill.cores)
        self._decode_model.observe(decode.batch_tokens, decode.device_ms, decode.cores)

    def _candidates(self, lo: int, hi: int) -> "list[int]":
        inside = [b for b in self._buckets if lo <= b <= hi]
        return inside or [min(max(self._prefill_cores, lo), hi)]

    def predict(self, prefill: PhaseSnapshot, decode: PhaseSnapshot, lo: int, hi: int) -> "list[PredictedLatency]":
        tokens_ahead = int(prefill.queue_tokens) + int(prefill.inflight) * int(prefill.batch_tokens)
        running = max(int(decode.batch_tokens), int(decode.inflight))
        floor = max(float(prefill.device_ms), 0.0)
        ttft_slo = float(self.cfg.prefill_ttft_slo_ms)
        tbt_slo = float(self.cfg.decode_slo_ms)
        plan: "list[PredictedLatency]" = []
        for cores in self._candidates(lo, hi):
            decode_cores = self.total_cores - cores
            ttft = self._prefill_model.predict_ttft_ms(tokens_ahead, cores, floor)
            tbt = self._decode_model.predict_tbt_ms(running, decode_cores)
            plan.append(
                PredictedLatency(
                    prefill_cores=cores,
                    decode_cores=decode_cores,
                    ttft_ms=ttft,
                    tbt_ms=tbt,
                    ttft_ratio=None if ttft is None else ttft / ttft_slo,
                    tbt_ratio=None if tbt is None else tbt / tbt_slo,
                )
            )
        return plan

    def _target(
        self,
        prefill: PhaseSnapshot,
        decode: PhaseSnapshot,
        p_pressure: float,
        d_pressure: float,
        lo: int,
        hi: int,
    ) -> "tuple[float, str]":
        if decode.is_idle and not prefill.is_idle:
            return hi, _REASON_IDLE
        if prefill.is_idle and not decode.is_idle:
            return lo, _REASON_IDLE
        if prefill.is_idle and decode.is_idle:
            return self._prefill_cores, _REASON_HOLD

        self._observe(prefill, decode)
        if not (self._prefill_model.ready and self._decode_model.ready):
            self._last_plan = []
            return super()._target(prefill, decode, p_pressure, d_pressure, lo, hi)

        plan = self.predict(prefill, decode, lo, hi)
        self._last_plan = plan
        feasible = [p for p in plan if p.feasible]
        if feasible:
            # Decode keeps only what its SLO needs; prefill takes the rest.
            best = max(feasible, key=lambda p: p.prefill_cores)
            return best.prefill_cores, _REASON_SLO_PREDICT

        def worst(p: PredictedLatency) -> float:
            return p.worst_ratio if p.worst_ratio is not None else 9e9

        best = min(plan, key=worst)
        reason = _REASON_SLO_STUCK if worst(best) > 1.0 + float(self.cfg.slo_deadband) else _REASON_SLO_PREDICT
        return best.prefill_cores, reason
