# SPDX-License-Identifier: Apache-2.0
"""Runtime configuration for concurrent in-process PD execution.

The values are read from ``VLLM_ASCEND_PD_*`` environment variables and may be
overridden by ``kv_transfer_config.kv_connector_extra_config`` so that a
deployment can keep everything in one launch command.

Nothing here imports vLLM, so the module stays importable in unit tests and in
processes that never enable PD concurrency.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import Any, Mapping, Optional, Sequence

ENV_PREFIX = "VLLM_ASCEND_PD_"

_TRUTHY = ("1", "true", "yes", "on")


def _as_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in _TRUTHY


def _as_int(value: Any, default: int) -> int:
    if value is None or value == "":
        return default
    return int(value)


def _as_float(value: Any, default: float) -> float:
    if value is None or value == "":
        return default
    return float(value)


def _as_buckets(value: Any, default: Sequence[int]) -> tuple[int, ...]:
    if value is None or value == "":
        return tuple(default)
    if isinstance(value, str):
        parts = [p for p in value.replace(" ", "").split(",") if p]
        return tuple(sorted({int(p) for p in parts}))
    return tuple(sorted({int(v) for v in value}))


@dataclass(frozen=True)
class PDRuntimeConfig:
    """Immutable knobs for the concurrent PD engine.

    Attributes:
        enabled: Whether the engine should run in concurrent PD mode.
        total_cores: AI Core count used for the split. ``0`` means "probe the
            device at start-up".
        min_prefill_cores: Floor reserved for prefill when it has pending work.
        min_decode_cores: Floor reserved for decode while decoding is active.
        core_buckets: Quantized split points that have captured graphs. The
            controller only ever selects a value from this set.
        prefill_token_budget: Tokens a single prefill schedule may admit.
        decode_token_budget: Tokens a single decode schedule may admit
            (one token per running request).
        max_inflight_prefill: Upper bound on prefill forwards in flight. This is
            the flow-control window that keeps prefill from eating the pool.
        prefill_high_watermark_tokens: Pending prefill tokens that count as
            "saturated" for the controller.
        decode_slo_ms: Target inter-token latency used as the decode pressure
            signal.
        control_interval_ms: How often the split controller runs.
        max_core_delta: Largest change in prefill cores per control tick.
        hysteresis_cores: Dead band, in cores, before a new split is applied.
        starvation_ticks: Consecutive ticks a side may be starved before the
            guard forces a floor allocation to it.
        handoff_capacity: Depth of the prefill -> decode handoff queue.
        kv_reserve_blocks_per_decode: Blocks kept available per running decode
            request so prefill cannot drain the pool.
        stream_priority: Whether to request the high-priority stream pool for
            the decode stream.
    """

    enabled: bool = False
    total_cores: int = 0
    min_prefill_cores: int = 2
    min_decode_cores: int = 2
    core_buckets: tuple[int, ...] = ()
    prefill_token_budget: int = 4096
    decode_token_budget: int = 256
    # Short coalescing window before the prefill core launches an idle-to-active
    # batch. Requests that arrive back-to-back are then scheduled in one forward
    # instead of serial prefill forwards and intermediate decode graph buckets.
    prefill_coalesce_ms: float = 1.0
    max_inflight_prefill: int = 2
    prefill_high_watermark_tokens: int = 8192
    decode_slo_ms: float = 50.0
    control_interval_ms: float = 20.0
    max_core_delta: int = 2
    hysteresis_cores: int = 2
    starvation_ticks: int = 8
    handoff_capacity: int = 1024
    kv_reserve_blocks_per_decode: int = 2
    stream_priority: bool = True
    controller: str = "pressure"
    prefill_ttft_slo_ms: float = 300.0
    slo_deadband: float = 0.1
    slo_headroom_ratio: float = 0.2
    decode_core_elasticity: float = 0.5
    # Event-driven predictive controller (VLLM_ASCEND_PD_CONTROLLER=event).
    # These are initial/fallback values; the controller refines scan/lead/dwell
    # and the safety margin at runtime from observed step/apply latency and
    # prediction residuals.
    event_scan_ms: float = 10.0
    event_idle_scan_ms: float = 100.0
    event_tbt_margin: float = 0.15
    event_recover_margin: float = 0.30
    event_trigger_lead_ms: float = 40.0
    event_dwell_ms: float = 100.0
    event_recovery_dwell_ms: float = 100.0
    event_cooldown_ms: float = 100.0
    event_prediction_horizon: int = 2
    graph_memory_reserve_ratio: float = 1.0
    phase_scratch_bytes: int = 16 * 1024 * 1024

    def __post_init__(self) -> None:
        if self.min_prefill_cores < 0 or self.min_decode_cores < 0:
            raise ValueError("PD core floors must be non-negative")
        if self.prefill_token_budget <= 0 or self.decode_token_budget <= 0:
            raise ValueError("PD token budgets must be positive")
        if self.prefill_coalesce_ms < 0:
            raise ValueError("prefill_coalesce_ms must be non-negative")
        if self.max_inflight_prefill < 1:
            raise ValueError("max_inflight_prefill must be at least 1")
        if self.handoff_capacity < 1:
            raise ValueError("handoff_capacity must be at least 1")
        if self.control_interval_ms <= 0:
            raise ValueError("control_interval_ms must be positive")
        if self.controller not in ("pressure", "slo", "predictive", "event"):
            raise ValueError(
                "unknown PD controller "
                f"{self.controller!r}; expected 'pressure', 'slo', 'predictive' or 'event'"
            )
        if self.prefill_ttft_slo_ms <= 0:
            raise ValueError("prefill_ttft_slo_ms must be positive")
        if not 0.0 <= self.slo_deadband < 1.0:
            raise ValueError("slo_deadband must be in [0, 1)")
        if self.slo_headroom_ratio < 0 or self.slo_headroom_ratio >= 1.0:
            raise ValueError("slo_headroom_ratio must be in [0, 1)")
        if self.event_scan_ms <= 0 or self.event_idle_scan_ms <= 0:
            raise ValueError("event scan intervals must be positive")
        if not 0.0 <= self.event_tbt_margin < 1.0:
            raise ValueError("event_tbt_margin must be in [0, 1)")
        if not 0.0 <= self.event_recover_margin < 1.0:
            raise ValueError("event_recover_margin must be in [0, 1)")
        if self.event_trigger_lead_ms <= 0:
            raise ValueError("event_trigger_lead_ms must be positive")
        if self.event_dwell_ms <= 0 or self.event_recovery_dwell_ms <= 0 or self.event_cooldown_ms <= 0:
            raise ValueError("event dwell/cooldown intervals must be positive")
        if self.event_prediction_horizon < 1:
            raise ValueError("event_prediction_horizon must be >= 1")
        if not 0.0 < self.decode_core_elasticity <= 1.0:
            raise ValueError("decode_core_elasticity must be in (0, 1]")
        if self.graph_memory_reserve_ratio < 0.0:
            raise ValueError("graph_memory_reserve_ratio must be non-negative")
        if self.phase_scratch_bytes < 0:
            raise ValueError("phase_scratch_bytes must be non-negative")

    def with_total_cores(self, total_cores: int | None = None) -> "PDRuntimeConfig":
        """Return a copy with ``total_cores`` resolved before deriving buckets.

        ``buckets`` is computed from ``total_cores``; keeping the field at 0 and
        probing internally in PDEngineCore made the controller see ``(0,)`` even
        though the engine knew the device had 20 cores.
        """
        if self.total_cores > 0:
            return self
        if total_cores is None or int(total_cores) <= 0:
            return self
        return replace(self, total_cores=int(total_cores))

    @property
    def buckets(self) -> tuple[int, ...]:
        """Split points, always clamped into the legal range.

        Besides the active split range ``[min_prefill_cores, total -
        min_decode_cores]`` this includes a parked prefill ``0`` bucket when a
        prefill floor is configured. With no pending prefill work the parked
        split gives decode all AI Cores (and uses the full-core decode graph
        captured for ``decode_cores == total``); the controller only leaves it
        when prefill work arrives and then returns to it as soon as prefill
        drains.
        """
        total = self.total_cores
        if total <= 0:
            return (0,)
        lo = self.min_prefill_cores
        hi = total - self.min_decode_cores
        if lo > hi:
            lo = hi
        raw = self.core_buckets or (lo, (lo + hi) // 2, hi)
        if not self.core_buckets:
            # Add one extra point at 3/4 of the active range (prefill=14 on a
            # 20-core device -> decode=6), matching the event controller's
            # desire for a less coarse step between 10 and 18.
            extra = lo + (3 * (hi - lo)) // 4
            if lo < extra < hi and extra not in raw:
                raw = tuple(raw) + (extra,)
        bounded = sorted({min(max(int(b), lo), hi) for b in raw})
        if bounded[0] != lo:
            bounded.insert(0, lo)
        if bounded[-1] != hi:
            bounded.append(hi)
        if lo > 0 and hi > 0:
            bounded = [0] + [b for b in bounded if b > 0]
        return tuple(bounded)

    @classmethod
    def from_env(
        cls,
        extra: Optional[Mapping[str, Any]] = None,
        environ: Optional[Mapping[str, str]] = None,
    ) -> "PDRuntimeConfig":
        """Build a config from env vars, then override with ``extra``."""
        env = os.environ if environ is None else environ
        extra = dict(extra or {})

        def pick(env_key: str, extra_key: str) -> Any:
            if extra_key in extra:
                return extra[extra_key]
            return env.get(ENV_PREFIX + env_key)

        defaults = cls()
        return cls(
            enabled=_as_bool(pick("ENABLE", "pd_concurrent_enable"), defaults.enabled),
            total_cores=_as_int(pick("TOTAL_CORES", "pd_total_cores"), defaults.total_cores),
            min_prefill_cores=_as_int(pick("MIN_PREFILL_CORES", "pd_min_prefill_cores"), defaults.min_prefill_cores),
            min_decode_cores=_as_int(pick("MIN_DECODE_CORES", "pd_min_decode_cores"), defaults.min_decode_cores),
            core_buckets=_as_buckets(pick("CORE_BUCKETS", "pd_core_buckets"), defaults.core_buckets),
            prefill_token_budget=_as_int(
                pick("PREFILL_TOKEN_BUDGET", "pd_prefill_token_budget"), defaults.prefill_token_budget
            ),
            decode_token_budget=_as_int(
                pick("DECODE_TOKEN_BUDGET", "pd_decode_token_budget"), defaults.decode_token_budget
            ),
            prefill_coalesce_ms=_as_float(
                pick("PREFILL_COALESCE_MS", "pd_prefill_coalesce_ms"), defaults.prefill_coalesce_ms
            ),
            max_inflight_prefill=_as_int(
                pick("MAX_INFLIGHT_PREFILL", "pd_max_inflight_prefill"), defaults.max_inflight_prefill
            ),
            prefill_high_watermark_tokens=_as_int(
                pick("PREFILL_HIGH_WATERMARK", "pd_prefill_high_watermark_tokens"),
                defaults.prefill_high_watermark_tokens,
            ),
            decode_slo_ms=_as_float(pick("DECODE_SLO_MS", "pd_decode_slo_ms"), defaults.decode_slo_ms),
            control_interval_ms=_as_float(
                pick("CONTROL_INTERVAL_MS", "pd_control_interval_ms"), defaults.control_interval_ms
            ),
            max_core_delta=_as_int(pick("MAX_CORE_DELTA", "pd_max_core_delta"), defaults.max_core_delta),
            hysteresis_cores=_as_int(pick("HYSTERESIS_CORES", "pd_hysteresis_cores"), defaults.hysteresis_cores),
            starvation_ticks=_as_int(pick("STARVATION_TICKS", "pd_starvation_ticks"), defaults.starvation_ticks),
            handoff_capacity=_as_int(pick("HANDOFF_CAPACITY", "pd_handoff_capacity"), defaults.handoff_capacity),
            kv_reserve_blocks_per_decode=_as_int(
                pick("KV_RESERVE_BLOCKS_PER_DECODE", "pd_kv_reserve_blocks_per_decode"),
                defaults.kv_reserve_blocks_per_decode,
            ),
            stream_priority=_as_bool(pick("STREAM_PRIORITY", "pd_stream_priority"), defaults.stream_priority),
            controller=str(pick("CONTROLLER", "pd_controller") or defaults.controller),
            prefill_ttft_slo_ms=_as_float(
                pick("PREFILL_TTFT_SLO_MS", "pd_prefill_ttft_slo_ms"), defaults.prefill_ttft_slo_ms
            ),
            slo_deadband=_as_float(pick("SLO_DEADBAND", "pd_slo_deadband"), defaults.slo_deadband),
            slo_headroom_ratio=_as_float(
                pick("SLO_HEADROOM_RATIO", "pd_slo_headroom_ratio"), defaults.slo_headroom_ratio
            ),
            decode_core_elasticity=_as_float(
                pick("DECODE_CORE_ELASTICITY", "pd_decode_core_elasticity"), defaults.decode_core_elasticity
            ),
            event_scan_ms=_as_float(pick("EVENT_SCAN_MS", "pd_event_scan_ms"), defaults.event_scan_ms),
            event_idle_scan_ms=_as_float(
                pick("EVENT_IDLE_SCAN_MS", "pd_event_idle_scan_ms"), defaults.event_idle_scan_ms
            ),
            event_tbt_margin=_as_float(
                pick("EVENT_TBT_MARGIN", "pd_event_tbt_margin"), defaults.event_tbt_margin
            ),
            event_recover_margin=_as_float(
                pick("EVENT_RECOVER_MARGIN", "pd_event_recover_margin"), defaults.event_recover_margin
            ),
            event_trigger_lead_ms=_as_float(
                pick("EVENT_TRIGGER_LEAD_MS", "pd_event_trigger_lead_ms"), defaults.event_trigger_lead_ms
            ),
            event_dwell_ms=_as_float(pick("EVENT_DWELL_MS", "pd_event_dwell_ms"), defaults.event_dwell_ms),
            event_recovery_dwell_ms=_as_float(
                pick("EVENT_RECOVERY_DWELL_MS", "pd_event_recovery_dwell_ms"),
                defaults.event_recovery_dwell_ms,
            ),
            event_cooldown_ms=_as_float(
                pick("EVENT_COOLDOWN_MS", "pd_event_cooldown_ms"), defaults.event_cooldown_ms
            ),
            event_prediction_horizon=_as_int(
                pick("EVENT_PREDICTION_HORIZON", "pd_event_prediction_horizon"),
                defaults.event_prediction_horizon,
            ),
            graph_memory_reserve_ratio=_as_float(
                pick("GRAPH_MEMORY_RESERVE_RATIO", "pd_graph_memory_reserve_ratio"),
                defaults.graph_memory_reserve_ratio,
            ),
            phase_scratch_bytes=_as_int(
                pick("PHASE_SCRATCH_BYTES", "pd_phase_scratch_bytes"), defaults.phase_scratch_bytes
            ),
        )

    @classmethod
    def from_vllm_config(cls, vllm_config: Any) -> "PDRuntimeConfig":
        """Read the config from a ``VllmConfig`` without importing vLLM types."""
        extra: dict[str, Any] = {}
        kv_transfer = getattr(vllm_config, "kv_transfer_config", None)
        connector_extra = getattr(kv_transfer, "kv_connector_extra_config", None)
        if isinstance(connector_extra, Mapping):
            extra = {k: v for k, v in connector_extra.items() if k.startswith("pd_")}
        return cls.from_env(extra=extra)
