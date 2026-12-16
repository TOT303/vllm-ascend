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

import math
import time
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
_REASON_EVENT_TBT = "tbt_risk"
_REASON_EVENT_TTFT = "ttft_risk"
_REASON_EVENT_RECLAIM = "reclaim"
_REASON_EVENT_COST = "opportunity_cost"
_REASON_EVENT_STUCK = "event_stuck"
_REASON_EVENT_WAIT = "recover_wait"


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

    @property
    def _parked_prefill_cores(self) -> int:
        """Prefill cores used when prefill has no work: 0 (full-core decode)."""
        return 0 if 0 in self._buckets else max(self.cfg.min_prefill_cores, 0)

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

    def update(self, prefill: PhaseSnapshot, decode: PhaseSnapshot, urgent: bool = False) -> SplitDecision:
        """Return the split to apply for the next tick.

        ``urgent`` is set for event-driven ticks (request arrival / phase work
        drained): the chosen bucket is applied in one step, bypassing the rate
        limit and hysteresis so a short request does not sit out several 20 ms
        control periods before its bucket is active.
        """
        lo, hi = self._bounds()
        p_pressure = _pressure_prefill(prefill, self.cfg.prefill_high_watermark_tokens)
        d_pressure = _pressure_decode(decode, self.cfg.decode_slo_ms)
        target, reason = self._target(prefill, decode, p_pressure, d_pressure, lo, hi)
        return self._finalize(
            target, reason, prefill, decode, lo, hi, p_pressure, d_pressure, urgent=urgent
        )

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
            return self._parked_prefill_cores, _REASON_IDLE
        if prefill.is_idle and decode.is_idle:
            return self._parked_prefill_cores, _REASON_HOLD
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
        urgent: bool = False,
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

        # An idle prefill phase may park at bucket 0 (decode gets the whole
        # device), even though active prefill respects min_prefill_cores.
        floor = self._parked_prefill_cores if prefill.is_idle else lo
        target = min(max(target, floor), hi)
        allowed = [b for b in self._buckets if floor <= b <= hi]
        if not allowed:
            allowed = [min(max(self._prefill_cores, floor), hi)]
        target = quantize(target, allowed)

        # Rate limit, then hysteresis: a big jump is clipped to a nearby
        # captured bucket, and a tiny move is dropped entirely. The allowed
        # span never drops below the distance to the neighbouring bucket,
        # otherwise widely spaced buckets could never be reached. Event-driven
        # ticks (urgent) skip both so the selected bucket takes effect now.
        if urgent:
            bounded = target
        else:
            limit = max(self.cfg.max_core_delta, 1)
            span = (hi - floor) if self.allow_bucket_jump else max(limit, self._neighbor_gap(self._prefill_cores))
            lower = max(floor, self._prefill_cores - span)
            upper = min(hi, self._prefill_cores + span)
            candidates = [b for b in allowed if lower <= b <= upper]
            if not candidates:
                candidates = [min(max(self._prefill_cores, floor), hi)]
            bounded = quantize(target, candidates)
        if bounded != target and reason in (_REASON_PRESSURE, _REASON_IDLE):
            # Keep starvation and SLO reasons: they explain *why* the split moved,
            # and the bucket clamp is the mechanism, not the reason.
            reason = _REASON_CLAMP
        target = bounded

        if (
            not urgent
            and target != self._prefill_cores
            and abs(target - self._prefill_cores) < max(self.cfg.hysteresis_cores, 1)
        ):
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
            return self._parked_prefill_cores, _REASON_IDLE
        if prefill.is_idle and decode.is_idle:
            return self._parked_prefill_cores, _REASON_HOLD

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
            return self._parked_prefill_cores, _REASON_IDLE
        if prefill.is_idle and decode.is_idle:
            return self._parked_prefill_cores, _REASON_HOLD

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


class RuntimeCalibration:
    """Runtime estimation of the event controller's timing constants.

    The configured values are only the cold-start seed. Once the controller has
    seen actual decode ITL samples and split-apply latency it re-derives the
    scan interval, trigger lead, dwell/cooldown and safety margin. Values are
    clamped so a noisy sample cannot collapse or explode the control loop.
    """

    def __init__(self, cfg: PDRuntimeConfig) -> None:
        self.cfg = cfg
        self.scan_ms = float(cfg.event_scan_ms)
        self.idle_scan_ms = float(cfg.event_idle_scan_ms)
        self.trigger_lead_ms = float(cfg.event_trigger_lead_ms)
        self.dwell_ms = float(cfg.event_dwell_ms)
        self.recovery_dwell_ms = float(cfg.event_recovery_dwell_ms)
        self.cooldown_ms = float(cfg.event_cooldown_ms)
        self.margin = float(cfg.event_tbt_margin)
        self.recover_margin = float(cfg.event_recover_margin)
        self.step_ms = 0.0
        self.apply_ms = 0.0
        self.react_ms = 0.0
        self.residual_ratio = 0.0
        self.step_samples = 0
        self.apply_samples = 0

    def observe_step(self, itl_ms: float) -> None:
        if itl_ms <= 0.0:
            return
        self.step_samples += 1
        if self.step_ms <= 0.0:
            self.step_ms = float(itl_ms)
        else:
            self.step_ms = 0.8 * self.step_ms + 0.2 * float(itl_ms)
        self._recompute()

    def observe_apply(self, apply_ms: float) -> None:
        if apply_ms <= 0.0:
            return
        self.apply_samples += 1
        if self.apply_ms <= 0.0:
            self.apply_ms = float(apply_ms)
        else:
            self.apply_ms = 0.8 * self.apply_ms + 0.2 * float(apply_ms)
        self._recompute()

    def observe_residual(self, predicted_ms: float, actual_ms: float) -> None:
        if predicted_ms <= 0.0 or actual_ms <= 0.0:
            return
        ratio = min(1.0, abs(float(actual_ms) - float(predicted_ms)) / float(predicted_ms))
        if self.residual_ratio == 0.0:
            self.residual_ratio = ratio
        else:
            self.residual_ratio = 0.8 * self.residual_ratio + 0.2 * ratio
        self.margin = min(0.40, max(self.cfg.event_tbt_margin, self.cfg.event_tbt_margin + self.residual_ratio))
        self._recompute()

    def _recompute(self) -> None:
        step = max(self.step_ms, 1.0) if self.step_samples else 20.0
        apply = max(self.apply_ms, 0.5) if self.apply_samples else 1.0
        # A core switch can only affect the next step: account for one full
        # step plus application time, then add one more step of look-ahead.
        self.react_ms = step + apply + 2.0
        self.trigger_lead_ms = max(15.0, min(120.0, self.react_ms + step))
        # Worst-case detection delay must fit inside one step before the lead
        # deadline, so scan at no more than half a step (clamped for idle loops).
        self.scan_ms = max(5.0, min(20.0, step * 0.5))
        dwell = max(50.0, min(250.0, step * 5.0))
        self.dwell_ms = dwell
        self.recovery_dwell_ms = dwell
        self.cooldown_ms = dwell

    def snapshot(self) -> dict:
        return {
            "step_ms": self.step_ms,
            "apply_ms": self.apply_ms,
            "react_ms": self.react_ms,
            "scan_ms": self.scan_ms,
            "trigger_lead_ms": self.trigger_lead_ms,
            "dwell_ms": self.dwell_ms,
            "cooldown_ms": self.cooldown_ms,
            "margin": self.margin,
            "recover_margin": self.recover_margin,
            "residual_ratio": self.residual_ratio,
            "step_samples": self.step_samples,
            "apply_samples": self.apply_samples,
        }


class EventSplitController(PredictiveSplitController):
    """Periodic prediction with event-driven split changes.

    Every scan observes per-request TTFT/TBT projections but holds the split
    unless a predicted TBT/TTFT violation event fires (or a sustained margin
    allows reclaiming a bucket for prefill). Downward moves for an active
    risk event are immediate; upward/reclaim moves require dwell time so a
    noisy prediction cannot cause a split storm.
    """

    is_event_driven = True
    allow_bucket_jump = True

    def __init__(self, cfg: PDRuntimeConfig, total_cores: Optional[int] = None) -> None:
        super().__init__(cfg, total_cores)
        # The event policy is meant to work from the first runtime samples, not
        # wait for a long calibration sweep. One prefill observation gives a
        # usable tokens/(ms*core) rate; two decode completions give the first
        # ITL/step-time point. This is still runtime-measured, just faster to
        # become ready than the offline-friendly default thresholds.
        self._prefill_model = ThroughputModel(min_samples=1)
        self._decode_model = StepTimeModel(
            elasticity=cfg.decode_core_elasticity, min_samples=2
        )
        self._calib = RuntimeCalibration(cfg)
        self._observed_itl_samples = 0
        self._observed_p_steps = 0
        self._observed_d_steps = 0
        self._observed_p_device_samples = 0
        self._observed_d_device_samples = 0
        self._observed_wall_samples = 0
        # Fixed per-step host/sampling cost that does not scale with decode
        # core count; learned as wall_ITL - measured_device_ms.
        self._host_overhead_ms = 0.0
        self._host_samples = 0
        self._last_itl: Optional[float] = None
        self._last_itl_cores = 0
        self._itl_history: list[float] = []
        self._last_pred_tbt_ms = 0.0
        self._last_pred_cores = 0
        self._last_event_at = 0.0
        self._recover_since: Optional[float] = None
        self._last_event: Optional[str] = None
        self._scan_count = 0
        self._event_count = 0
        self._last_active = False
        self._last_info: dict = {}

    # -- runtime calibration hooks ----------------------------------------
    def note_apply_ms(self, apply_ms: float) -> None:
        self._calib.observe_apply(apply_ms)

    def scan_interval_ms(self) -> float:
        return self._calib.scan_ms if self._last_active else self._calib.idle_scan_ms

    def runtime_values(self) -> dict:
        values = self._calib.snapshot()
        values["host_ms"] = self._host_overhead_ms
        values["host_samples"] = self._host_samples
        return values

    def last_event_info(self) -> dict:
        return dict(self._last_info)

    # -- per-request projections ------------------------------------------
    @staticmethod
    def _running_of(decode: PhaseSnapshot) -> int:
        views = len(getattr(decode, "requests", ()) or ())
        return max(int(decode.batch_tokens), int(decode.inflight), views)

    def _observe_new_samples(self, prefill: PhaseSnapshot, decode: PhaseSnapshot) -> None:
        def completed(phase: PhaseSnapshot) -> tuple[int, float, int]:
            return (
                int(getattr(phase, "last_step_tokens", 0) or 0),
                float(getattr(phase, "last_step_device_ms", 0.0) or 0.0),
                int(getattr(phase, "last_step_cores", 0) or 0),
            )

        p_count = int(getattr(prefill, "device_samples", 0) or 0)
        if p_count and p_count != self._observed_p_device_samples:
            self._observed_p_device_samples = p_count
            tokens, device_ms, cores = completed(prefill)
            if tokens > 0 and device_ms > 0.0 and cores > 0:
                # A 4-token warm-up prefill is dominated by fixed launch
                # overhead and its tokens/(ms*core) rate is 20-50x slower
                # than real prompt batches; letting it into the EWMA makes
                # every TTFT projection absurdly pessimistic and triggers
                # needless split jumps. Real prompt batches are kept.
                if tokens >= 16:
                    self._prefill_model.observe(tokens, device_ms, cores)
        d_count = int(getattr(decode, "device_samples", 0) or 0)
        if d_count and d_count != self._observed_d_device_samples:
            self._observed_d_device_samples = d_count
            tokens, device_ms, cores = completed(decode)
            if tokens > 0 and device_ms > 0.0 and cores > 0:
                self._decode_model.observe(tokens, device_ms, cores)
        w_count = int(getattr(decode, "wall_samples", 0) or 0)
        if w_count and w_count != self._observed_wall_samples:
            self._observed_wall_samples = w_count
            wall_itl = float(getattr(decode, "last_wall_itl_ms", 0.0) or 0.0)
            wall_device = float(getattr(decode, "last_wall_device_ms", 0.0) or 0.0)
            if wall_itl > 0.0 and wall_device > 0.0:
                residual = max(0.0, wall_itl - wall_device)
                if self._host_samples == 0:
                    self._host_overhead_ms = residual
                else:
                    self._host_overhead_ms = 0.8 * self._host_overhead_ms + 0.2 * residual
                self._host_samples += 1
        if decode.itl_samples != self._observed_itl_samples and decode.itl_ms > 0.0:
            self._observed_itl_samples = decode.itl_samples
            wall_actual = float(getattr(decode, "last_wall_itl_ms", 0.0) or 0.0)
            actual = wall_actual if wall_actual > 0.0 else float(decode.itl_ms)
            completed_cores = int(
                getattr(decode, "last_wall_cores", 0)
                or getattr(decode, "last_step_cores", 0)
                or 0
            )
            if completed_cores > 0:
                self._last_itl_cores = completed_cores
            # Only compare a prediction with an actual sample taken under the
            # same decode split. Comparing across a split transition inflated
            # the safety margin to its 40% cap and caused split oscillation.
            if (
                self._last_pred_tbt_ms > 0.0
                and self._last_pred_cores > 0
                and completed_cores == self._last_pred_cores
            ):
                self._calib.observe_residual(self._last_pred_tbt_ms, actual)
            self._calib.observe_step(actual)
            self._last_itl = actual
            self._itl_history.append(actual)
            if len(self._itl_history) > 8:
                del self._itl_history[:-8]

    def _predict_ttft_ms(self, prefill: PhaseSnapshot, prefill_cores: int) -> Optional[float]:
        rate = self._prefill_model.tokens_per_ms(prefill_cores)
        if rate is None or rate <= 0.0:
            return None
        pending = int(prefill.queue_tokens) + int(prefill.inflight) * int(prefill.batch_tokens)
        floor = max(float(prefill.device_ms), 0.0)
        base = max(0.0, float(pending) / rate + floor)
        worst = base
        for view in getattr(prefill, "requests", ()) or ():
            remaining = max(int(getattr(view, "remaining_tokens", 0)), 1)
            ahead = max(int(prefill.queue_tokens) - remaining, 0) + remaining
            predicted = float(getattr(view, "age_ms", 0.0)) + float(ahead) / rate + floor
            if predicted > worst:
                worst = predicted
        return worst

    def _predict_tbt_ms(self, decode: PhaseSnapshot, decode_cores: int) -> Optional[float]:
        if decode_cores <= 0:
            return None
        running = max(self._running_of(decode), 1)
        model_pred = self._decode_model.predict_step_ms(running, decode_cores)
        if model_pred is None:
            return None
        # Full-step TBT = core-scaled device time + fixed host/sampling cost.
        host = max(float(self._host_overhead_ms), 0.0)
        model_pred = float(model_pred) + host
        latest = self._last_itl or 0.0
        if latest > 0.0 and self._last_itl_cores > 0:
            # The latest ITL was measured under _last_itl_cores and includes
            # the fixed host cost. Scale only its device part with the core
            # elasticity, then add the fixed host part back.
            latest_dev = max(0.0, float(latest) - host)
            latest = host + latest_dev * (
                float(self._last_itl_cores) / float(decode_cores)
            ) ** float(self.cfg.decode_core_elasticity)
        pred = max(float(model_pred), float(latest)) if latest > 0.0 else float(model_pred)
        # Simple violation trend: if recent completed steps are rising, look
        # ahead over the configured horizon rather than waiting for the mean
        # EWMA to cross the threshold.
        if len(self._itl_history) >= 2:
            slope = max(0.0, self._itl_history[-1] - self._itl_history[-2])
            pred += slope * max(int(self.cfg.event_prediction_horizon) - 1, 0)
        return pred

    def _pending_prefill_tokens(self, prefill: PhaseSnapshot) -> int:
        pending = int(prefill.queue_tokens) + int(prefill.inflight) * int(prefill.batch_tokens)
        if pending <= 0:
            pending = sum(
                max(int(getattr(view, "remaining_tokens", 0) or 0), 0)
                for view in (getattr(prefill, "requests", ()) or ())
            )
        return max(pending, 0)

    def _select_parked_target(
        self,
        prefill: PhaseSnapshot,
        decode: PhaseSnapshot,
        feasible: list,
    ) -> "tuple[int, dict]":
        """Pick an active bucket when prefill was parked at P0.

        The TBT constraint alone ignores that a tiny one-chunk prefill can
        finish soon while paying a full slow decode step on an aggressive
        bucket such as P14/D6. For short prefill work, compare each feasible
        bucket's total latency proxy: TTFT for the prefill requests plus the
        extra decode wait its step-time increase imposes on every running
        decode request. Long backlogs (above the chunk budget) keep the
        original largest-feasible P-priority choice.
        """
        if not feasible:
            return 0, {}
        max_point = max(feasible, key=lambda x: x[0])
        max_p = int(max_point[0])
        pending = self._pending_prefill_tokens(prefill)
        budget = max(int(getattr(self.cfg, "prefill_token_budget", 0) or 0), 0)
        if len(feasible) <= 1 or budget <= 0 or pending > budget:
            return max_p, {"cost_max": max_p, "cost_choice": max_p, "cost_applied": False}
        base_tbt = self._predict_tbt_ms(decode, self.total_cores)
        if base_tbt is None:
            base_tbt = min(float(p[2]) for p in feasible if p[2] is not None)
        running = max(self._running_of(decode), 1)
        prefill_count = max(len(getattr(prefill, "requests", ()) or ()), 1)
        best_p = max_p
        best_key = None
        for pcores, dcores, tbt, ttft in feasible:
            if tbt is None or ttft is None:
                continue
            rate = self._prefill_model.tokens_per_ms(int(pcores))
            if rate is None or rate <= 0.0:
                continue
            work_ms = float(pending) / rate
            steps = max(1, int(math.ceil(work_ms / max(float(tbt), 1.0))))
            # Conservative compute-bound scaling for the opportunity-cost
            # guard: TBT cannot get cheaper than inverse-core scaling when
            # shrinking decode from the current full-core split.
            cost_tbt = max(
                float(tbt),
                float(base_tbt) * float(self.total_cores) / max(float(dcores), 1.0),
            )
            extra_wait = max(0.0, cost_tbt - float(base_tbt)) * steps
            score = float(ttft) * prefill_count + extra_wait * running
            key = (score, -int(pcores))
            if best_key is None or key < best_key:
                best_key = key
                best_p = int(pcores)
        return best_p, {
            "cost_max": max_p,
            "cost_choice": best_p,
            "cost_applied": best_p != max_p,
        }

    def _select_active_target(
        self,
        plan: list,
        feasible: list,
        prefill: PhaseSnapshot,
        decode: PhaseSnapshot,
        current: int,
    ) -> "tuple[int, dict]":
        """Apply the short-prefill opportunity-cost guard while both sides run.

        Only blocks a move UP to a more aggressive prefill bucket; TBT-driven
        downward moves remain immediate. The guard uses a conservative
        inverse-core penalty for the decode step so a cheap-looking D6 bucket
        cannot buy a tiny TTFT gain with a long decode step.
        """
        if not feasible:
            return 0, {}
        max_p = max(int(p[0]) for p in feasible)
        if max_p <= current:
            return max_p, {}
        pending = self._pending_prefill_tokens(prefill)
        budget = max(int(getattr(self.cfg, "prefill_token_budget", 0) or 0), 0)
        if budget <= 0 or pending > budget:
            return max_p, {"cost_max": max_p, "cost_choice": max_p, "cost_applied": False}
        current_point = next((x for x in plan if int(x[0]) == int(current)), None)
        if current_point is None or current_point[2] is None or current_point[3] is None:
            return max_p, {"cost_max": max_p, "cost_choice": max_p, "cost_applied": False}
        base_tbt = float(current_point[2])
        base_ttft = float(current_point[3])
        base_dcores = float(current_point[1])
        running = max(self._running_of(decode), 1)
        prefill_count = max(len(getattr(prefill, "requests", ()) or ()), 1)
        chosen = current
        for pcores, dcores, tbt, ttft in sorted(feasible, key=lambda x: -int(x[0])):
            pcores = int(pcores)
            if pcores <= current or tbt is None or ttft is None:
                continue
            rate = self._prefill_model.tokens_per_ms(pcores)
            if rate is None or rate <= 0.0:
                continue
            work_ms = float(pending) / rate
            steps = max(1, int(math.ceil(work_ms / max(float(tbt), 1.0))))
            cost_tbt = max(
                float(tbt),
                base_tbt * base_dcores / max(float(dcores), 1.0),
            )
            decode_cost = max(0.0, cost_tbt - base_tbt) * steps * running
            benefit = max(0.0, base_ttft - float(ttft)) * prefill_count
            if benefit > decode_cost:
                chosen = pcores
                break
        return chosen, {
            "cost_max": max_p,
            "cost_choice": chosen,
            "cost_applied": chosen != max_p,
        }

    def _fallback_target(
        self,
        prefill: PhaseSnapshot,
        decode: PhaseSnapshot,
        lo: int,
        hi: int,
        now: float,
        urgent: bool,
    ) -> tuple[int, str, bool]:
        """Event-gated cold-start policy (no model samples yet).

        Unlike ``SloSplitController`` this never walks through every bucket on
        consecutive scans: idle edges act immediately, a measured TBT breach
        drops a bucket immediately, and a prefill reclaim waits for the dwell
        window. Urgent request-arrival ticks may enter the smallest active
        bucket immediately so a parked P0 split does not serialize the request.
        """
        if decode.is_idle and not prefill.is_idle:
            return hi, _REASON_IDLE, True
        if prefill.is_idle and not decode.is_idle:
            return self._parked_prefill_cores, _REASON_IDLE, True
        if prefill.is_idle and decode.is_idle:
            return self._parked_prefill_cores, _REASON_HOLD, False
        warn = float(self.cfg.decode_slo_ms) * (1.0 - self._calib.margin)
        recover = float(self.cfg.decode_slo_ms) * (1.0 - self._calib.recover_margin)
        allowed = [b for b in self._buckets if lo <= b <= hi]
        if not allowed:
            return self._prefill_cores, _REASON_HOLD, False
        if decode.itl_ms > warn and self._prefill_cores > min(allowed):
            lower = [b for b in allowed if b < self._prefill_cores]
            if lower:
                self._recover_since = None
                return max(lower), _REASON_EVENT_TBT, True
        if prefill.queue_tokens > 0 and self._prefill_cores < hi:
            if self._prefill_cores not in allowed:
                # Parked at P0 with decode active: entering an active bucket on
                # an arrival event is immediate; it is the only transition that
                # avoids running the new request on zero prefill cores.
                return min(allowed), _REASON_EVENT_RECLAIM, True
            if decode.itl_ms <= 0.0 or decode.itl_ms <= recover:
                higher = [b for b in allowed if b > self._prefill_cores]
                if higher:
                    if self._recover_since is None:
                        self._recover_since = now
                    dwell_s = self._calib.dwell_ms / 1000.0
                    cooldown_s = self._calib.cooldown_ms / 1000.0
                    can_move = (
                        now - self._recover_since >= dwell_s
                        and now - self._last_event_at >= cooldown_s
                    )
                    if can_move:
                        return min(higher), _REASON_EVENT_RECLAIM, True
                    return self._prefill_cores, _REASON_EVENT_WAIT, False
        self._recover_since = None
        return self._prefill_cores, _REASON_HOLD, False

    def update(self, prefill: PhaseSnapshot, decode: PhaseSnapshot, urgent: bool = False) -> SplitDecision:
        self._scan_count += 1
        now = time.monotonic()
        self._last_active = not (prefill.is_idle and decode.is_idle)
        self._observe_new_samples(prefill, decode)
        lo, hi = self._bounds()
        self._last_info = {
            "mode": "fallback" if not (self._prefill_model.ready and self._decode_model.ready) else "model",
            "p_ready": self._prefill_model.ready,
            "d_ready": self._decode_model.ready,
            "p_samples": int(getattr(self._prefill_model, "_samples", 0)),
            "d_samples": len(getattr(self._decode_model, "_xs", ())),
        }

        if not (self._prefill_model.ready and self._decode_model.ready):
            target, reason, immediate = self._fallback_target(
                prefill, decode, lo, hi, now, urgent
            )
            self._last_info.update({
                "reason": reason,
                "target": target,
                "runtime": self._calib.snapshot(),
            })
            return self._commit_decision(
                target, reason, prefill, decode, now, urgent=urgent or immediate
            )

        # Idle sides have unambiguous, immediate actions; keep them event-gated
        # just like the rest of the policy.
        if decode.is_idle and not prefill.is_idle:
            return self._commit_decision(hi, _REASON_IDLE, prefill, decode, now, urgent=True)
        if prefill.is_idle and not decode.is_idle:
            return self._commit_decision(self._parked_prefill_cores, _REASON_IDLE, prefill, decode, now, urgent=True)
        if prefill.is_idle and decode.is_idle:
            return self._commit_decision(self._parked_prefill_cores, _REASON_HOLD, prefill, decode, now, urgent=False)

        # Both phases active: score every captured active bucket and choose
        # the largest prefill share whose projected TBT meets the safe margin.
        tbt_warn = float(self.cfg.decode_slo_ms) * (1.0 - self._calib.margin)
        tbt_recover = float(self.cfg.decode_slo_ms) * (1.0 - self._calib.recover_margin)
        ttft_warn = float(self.cfg.prefill_ttft_slo_ms) * (1.0 - self._calib.margin)
        candidates = [b for b in self._buckets if lo <= b <= hi]
        plan = []
        for pcores in candidates:
            dcores = self.total_cores - pcores
            tbt = self._predict_tbt_ms(decode, dcores)
            ttft = self._predict_ttft_ms(prefill, pcores)
            plan.append((pcores, dcores, tbt, ttft))
        self._last_plan = []
        current = self._prefill_cores
        if current not in candidates:
            # Prefill was parked at bucket 0 and now has work while decode is
            # active: enter an active bucket immediately instead of waiting for
            # a reclaim dwell window. Among TBT-feasible buckets, short prefill
            # work uses the opportunity-cost proxy instead of blindly taking
            # the most prefill-heavy bucket.
            feasible_parked = [
                (p, d, t, tt) for p, d, t, tt in plan if t is not None and t <= tbt_warn
            ]
            target, cost_info = self._select_parked_target(
                prefill, decode, feasible_parked
            )
            if not feasible_parked:
                min_point = min(plan, key=lambda x: x[0])
                target = min_point[0]
                cost_info = {}
            target_point = next((x for x in plan if x[0] == target), (target, self.total_cores - target, None, None))
            self._last_pred_tbt_ms = float(target_point[2]) if target_point[2] is not None else 0.0
            self._last_pred_cores = int(target_point[1]) if target_point[2] is not None else 0
            self._last_info.update({
                "target": target,
                "current_tbt": None,
                "target_tbt": target_point[2],
                "target_ttft": target_point[3],
                "opportunity": cost_info,
                "runtime": self.runtime_values(),
            })
            reason = _REASON_EVENT_COST if cost_info.get("cost_applied") else _REASON_EVENT_RECLAIM
            return self._commit_decision(target, reason, prefill, decode, now, urgent=True)
        current_tbt = next((t for p, d, t, tt in plan if p == current), None)
        current_ttft = next((tt for p, d, t, tt in plan if p == current), None)

        feasible = [(p, d, t, tt) for p, d, t, tt in plan if t is not None and t <= tbt_warn]
        cost_info: dict = {}
        if not feasible:
            target, reason = min(plan, key=lambda x: x[0])[0], _REASON_EVENT_STUCK
        else:
            # Prefill priority under the TBT constraint: largest prefill bucket
            # that still satisfies the margin, unless a short prefill's
            # opportunity cost says the extra decode slowdown is not worth it.
            target, cost_info = self._select_active_target(
                plan, feasible, prefill, decode, current
            )
            max_feasible = max(int(x[0]) for x in feasible)
            if cost_info.get("cost_applied") and target < max_feasible:
                reason = _REASON_EVENT_COST
            else:
                reason = _REASON_EVENT_TBT
        target_point = next((x for x in plan if x[0] == target), (target, self.total_cores - target, None, None))
        target_tbt, target_ttft = target_point[2], target_point[3]
        self._last_pred_tbt_ms = float(current_tbt) if current_tbt is not None else 0.0
        self._last_pred_cores = self.total_cores - current if current_tbt is not None else 0

        # Event condition 1: predicted TBT violation on the current split.
        tbt_risk = (
            current_tbt is not None and current_tbt > tbt_warn
        ) or (
            current_tbt is None and decode.itl_ms > tbt_warn
        )
        # Event condition 2: projected TTFT violation can be relieved by moving
        # to a more prefill-heavy bucket that still satisfies TBT.
        ttft_risk = (
            target > current
            and target_tbt is not None
            and target_tbt <= tbt_warn
            and current_ttft is not None
            and current_ttft > ttft_warn
        )
        self._last_info.update({
            "target": target,
            "current_tbt": current_tbt,
            "target_tbt": target_tbt,
            "current_ttft": current_ttft,
            "target_ttft": target_ttft,
            "opportunity": cost_info,
            "runtime": self.runtime_values(),
        })
        if tbt_risk and target < current:
            reason = _REASON_EVENT_TBT
            return self._commit_decision(target, reason, prefill, decode, now, urgent=True)
        if tbt_risk and target >= current:
            reason = _REASON_EVENT_STUCK if target == lo else _REASON_EVENT_TBT
            return self._commit_decision(max(target, current), reason, prefill, decode, now, urgent=True)
        if ttft_risk and target > current:
            cooldown_s = self._calib.cooldown_ms / 1000.0
            if now - self._last_event_at >= cooldown_s or urgent:
                reason = _REASON_EVENT_COST if cost_info.get("cost_applied") else _REASON_EVENT_TTFT
                return self._commit_decision(target, reason, prefill, decode, now, urgent=True)
            self._last_info.update({
                "reason": _REASON_EVENT_WAIT,
                "target": target,
            })
            return SplitDecision(
                current, self.total_cores - current, _REASON_EVENT_WAIT,
                prefill_pressure=float(current_tbt or 0.0), decode_pressure=float(current_ttft or 0.0),
            )

        # Event condition 3: reclaim cores for prefill only after the decode
        # margin has been stable for a full dwell window.
        can_reclaim = (
            target > current
            and target_tbt is not None
            and target_tbt <= tbt_recover
            and prefill.queue_tokens > 0
        )
        if can_reclaim:
            if self._recover_since is None:
                self._recover_since = now
            dwell_s = self._calib.dwell_ms / 1000.0
            cooldown_s = self._calib.cooldown_ms / 1000.0
            if (
                now - self._recover_since >= dwell_s
                and now - self._last_event_at >= cooldown_s
            ):
                return self._commit_decision(target, _REASON_EVENT_RECLAIM, prefill, decode, now, urgent=True)
            self._last_info.update({
                "reason": _REASON_EVENT_WAIT,
                "target": target,
            })
            return SplitDecision(
                current, self.total_cores - current, _REASON_EVENT_WAIT,
                prefill_pressure=float(current_tbt or 0.0), decode_pressure=float(current_ttft or 0.0),
            )
        self._recover_since = None
        self._last_info.update({
            "reason": _REASON_HOLD,
            "target": target,
        })
        return SplitDecision(
            current, self.total_cores - current, _REASON_HOLD,
            prefill_pressure=float(current_tbt or 0.0), decode_pressure=float(current_ttft or 0.0),
        )

    def _commit_decision(
        self,
        target: int,
        reason: str,
        prefill: PhaseSnapshot,
        decode: PhaseSnapshot,
        now: float,
        urgent: bool = False,
    ) -> SplitDecision:
        current = self._prefill_cores
        if target != current:
            self._prefill_cores = int(target)
            self._last_reason = reason
            self._last_event = reason
            self._last_event_at = now
            self._event_count += 1
            self._recover_since = None
        else:
            reason = _REASON_HOLD if reason not in (_REASON_IDLE, _REASON_EVENT_STUCK) else reason
            self._last_reason = reason
        self._last_info.update({
            "reason": reason,
            "target": target,
            "event": self._last_event,
            "event_count": self._event_count,
            "scan_count": self._scan_count,
            "runtime": self.runtime_values(),
        })
        return SplitDecision(
            self._prefill_cores,
            self.decode_cores,
            reason,
            prefill_pressure=float(self._last_pred_tbt_ms or 0.0),
            decode_pressure=0.0,
        )
