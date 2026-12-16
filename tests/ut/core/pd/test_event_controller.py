# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the event-driven predictive split controller."""

from __future__ import annotations

import os
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pd_test_support  # noqa: E402,F401

from vllm_ascend.core.pd.config import PDRuntimeConfig  # noqa: E402
from vllm_ascend.core.pd.controller import EventSplitController  # noqa: E402
from vllm_ascend.core.pd.handoff import DECODE, PREFILL  # noqa: E402
from vllm_ascend.core.pd.stats import PhaseSnapshot, RequestView  # noqa: E402


def make_cfg(**overrides) -> PDRuntimeConfig:
    defaults = dict(
        enabled=True,
        total_cores=20,
        controller="event",
        decode_slo_ms=50.0,
        prefill_ttft_slo_ms=300.0,
        event_tbt_margin=0.15,
        event_recover_margin=0.30,
        starvation_ticks=1000,
    )
    defaults.update(overrides)
    return PDRuntimeConfig(**defaults)


def prefill_busy(queue_tokens: int = 1024) -> PhaseSnapshot:
    return PhaseSnapshot(
        phase=PREFILL,
        queue_tokens=queue_tokens,
        inflight=1,
        batch_tokens=8192,
        device_ms=20.0,
        cores=10,
        requests=(RequestView("p0", PREFILL, remaining_tokens=queue_tokens, context_tokens=0, age_ms=0.0),),
    )


def decode_busy(running: int, itl: float) -> PhaseSnapshot:
    return PhaseSnapshot(
        phase=DECODE,
        queue_tokens=running,
        inflight=1,
        batch_tokens=running,
        itl_ms=itl,
        device_ms=itl,
        step_ms=itl,
        cores=10,
        requests=tuple(RequestView(f"d{i}", DECODE, remaining_tokens=1, context_tokens=128) for i in range(running)),
    )


class EventSplitControllerTest(unittest.TestCase):
    def _warm(self, controller: EventSplitController) -> None:
        for running in (32, 128, 512, 1000):
            controller._prefill_model.observe(8192, 20.0, 10)
            controller._decode_model.observe(running, 4.0 + 0.05 * running, 10)
        # Prevent snapshots below from adding accidental duplicate observations.
        controller._observed_p_steps = 0
        controller._observed_d_steps = 0
        controller._observed_itl_samples = 0

    def test_cold_start_parks_full_decode_when_idle(self) -> None:
        controller = EventSplitController(make_cfg())
        decision = controller.update(PhaseSnapshot(phase=PREFILL), PhaseSnapshot(phase=DECODE), urgent=True)
        self.assertEqual(decision.prefill_cores, 0)
        self.assertEqual(decision.decode_cores, 20)

    def test_tbt_risk_moves_to_lower_prefill_bucket(self) -> None:
        controller = EventSplitController(make_cfg())
        self._warm(controller)
        controller._prefill_cores = 10
        # model at 10 cores: 4 + 0.05*800 = 44ms > 50*(1-.15)=42.5ms.
        # Buckets are (0,2,10,14,18): P10 is infeasible, P2/D18 is the only
        # larger-decode bucket that meets the margin (there is no P6 bucket).
        decision = controller.update(prefill_busy(), decode_busy(800, 44.0), urgent=False)
        self.assertEqual(decision.prefill_cores, 2)
        self.assertEqual(decision.decode_cores, 18)
        self.assertEqual(decision.reason, "tbt_risk")

    def test_reclaim_needs_dwell_then_moves_to_p14(self) -> None:
        controller = EventSplitController(make_cfg())
        self._warm(controller)
        controller._prefill_cores = 10
        # 24ms at 10 cores -> 31ms at decode=6 (P14), still inside recover
        # margin 35ms; P18/D2 is 53ms and infeasible.
        d = decode_busy(400, 24.0)
        first = controller.update(prefill_busy(queue_tokens=20_000), d, urgent=False)
        self.assertEqual(first.prefill_cores, 10)
        self.assertEqual(first.reason, "recover_wait")
        controller._recover_since = time.monotonic() - 1.0
        second = controller.update(prefill_busy(queue_tokens=20_000), d, urgent=False)
        self.assertEqual(second.prefill_cores, 14)
        self.assertEqual(second.decode_cores, 6)
        self.assertEqual(second.reason, "reclaim")

    def test_ttft_risk_moves_to_max_feasible_prefill_bucket(self) -> None:
        controller = EventSplitController(make_cfg())
        self._warm(controller)
        controller._prefill_cores = 10
        # Huge prefill backlog violates TTFT at P10; P18 still keeps TBT inside
        # the margin because decode is light.
        decision = controller.update(
            prefill_busy(queue_tokens=200_000), decode_busy(128, 10.4), urgent=False
        )
        self.assertEqual(decision.prefill_cores, 18)
        self.assertEqual(decision.reason, "ttft_risk")

    def test_per_request_age_increases_ttft_projection(self) -> None:
        controller = EventSplitController(make_cfg())
        self._warm(controller)
        base = prefill_busy(queue_tokens=1024)
        aged = PhaseSnapshot(
            phase=PREFILL,
            queue_tokens=1024,
            inflight=1,
            batch_tokens=8192,
            device_ms=20.0,
            cores=10,
            requests=(RequestView("old", PREFILL, remaining_tokens=1024, context_tokens=0, age_ms=900.0),),
        )
        self.assertGreater(
            controller._predict_ttft_ms(aged, 10),
            controller._predict_ttft_ms(base, 10),
        )

    def test_full_step_tbt_includes_fixed_host_overhead(self) -> None:
        controller = EventSplitController(make_cfg())
        self._warm(controller)
        controller._last_itl = None
        base = controller._predict_tbt_ms(decode_busy(100, 1.0), 20)
        self.assertIsNotNone(base)
        controller._host_overhead_ms = 10.0
        controller._host_samples = 1
        with_host = controller._predict_tbt_ms(decode_busy(100, 1.0), 20)
        self.assertAlmostEqual(with_host - base, 10.0, places=4)
        # A completed wall sample learns host = wall_itl - device_ms.
        controller._host_overhead_ms = 0.0
        controller._host_samples = 0
        controller._observed_wall_samples = 0
        controller.update(
            PhaseSnapshot(phase=PREFILL),
            PhaseSnapshot(
                phase=DECODE,
                itl_ms=24.0,
                device_ms=20.0,
                itl_samples=2,
                wall_samples=1,
                last_wall_itl_ms=30.0,
                last_wall_tokens=1,
                last_wall_device_ms=20.0,
                last_wall_cores=20,
            ),
        )
        rt = controller.runtime_values()
        self.assertEqual(rt["host_samples"], 1)
        self.assertAlmostEqual(rt["host_ms"], 10.0, places=4)

    def test_short_parked_prefill_uses_opportunity_cost(self) -> None:
        controller = EventSplitController(make_cfg())
        self._warm(controller)
        controller._prefill_cores = 0
        short_prefill = PhaseSnapshot(
            phase=PREFILL,
            queue_tokens=20,
            device_ms=20.0,
            cores=10,
            requests=(RequestView("s", PREFILL, remaining_tokens=20),),
        )
        # At running=400: P14/D6 is TBT-feasible (31ms) while P18/D2 is not
        # (54ms). Paying D6's extra step for a 20-token prefill is not worth
        # the tiny TTFT gain over P2/D18, so the cost proxy picks P2.
        short = controller.update(short_prefill, decode_busy(400, 24.0), urgent=True)
        self.assertEqual(short.prefill_cores, 2)
        self.assertEqual(short.reason, "opportunity_cost")
        self.assertEqual(controller.last_event_info()["opportunity"]["cost_max"], 14)

        controller._prefill_cores = 0
        controller._last_event_at = 0.0
        long_prefill = PhaseSnapshot(
            phase=PREFILL,
            queue_tokens=20_000,
            device_ms=20.0,
            cores=10,
            requests=(RequestView("l", PREFILL, remaining_tokens=20_000),),
        )
        long = controller.update(long_prefill, decode_busy(400, 24.0), urgent=True)
        self.assertEqual(long.prefill_cores, 14)
        self.assertEqual(long.reason, "reclaim")

        # Active split P10/D10: moving UP to P14/D6 for a short 20-token
        # prefill is blocked as well; holding P10 keeps the decode step safe.
        controller._prefill_cores = 10
        controller._last_event_at = 0.0
        held = controller.update(short_prefill, decode_busy(400, 24.0), urgent=False)
        self.assertEqual(held.prefill_cores, 10)
        self.assertEqual(held.reason, "hold")
        self.assertEqual(controller.last_event_info()["opportunity"]["cost_choice"], 10)

    def test_runtime_calibration_derives_scan_and_lead(self) -> None:
        controller = EventSplitController(make_cfg())
        controller.note_apply_ms(2.0)
        # Feed one completed decode ITL sample through the live path.
        controller.update(
            PhaseSnapshot(phase=PREFILL),
            PhaseSnapshot(
                phase=DECODE,
                queue_tokens=1,
                inflight=1,
                batch_tokens=1,
                itl_ms=20.0,
                device_ms=20.0,
                step_samples=1,
                itl_samples=1,
                cores=10,
            ),
        )
        rt = controller.runtime_values()
        self.assertAlmostEqual(rt["step_ms"], 20.0)
        self.assertAlmostEqual(rt["apply_ms"], 2.0)
        self.assertAlmostEqual(rt["scan_ms"], 10.0)
        # react = 20 + 2 + 2 = 24ms; trigger lead = react + 1 step = 44ms.
        self.assertAlmostEqual(rt["trigger_lead_ms"], 44.0)
        self.assertAlmostEqual(rt["dwell_ms"], 100.0)
        self.assertGreaterEqual(rt["step_samples"], 1)
        self.assertGreaterEqual(rt["apply_samples"], 1)


if __name__ == "__main__":
    unittest.main()