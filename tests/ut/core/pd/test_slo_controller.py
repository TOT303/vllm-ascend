# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the SLO-driven split controller."""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pd_test_support  # noqa: E402,F401

from vllm_ascend.core.pd.config import PDRuntimeConfig  # noqa: E402
from vllm_ascend.core.pd.controller import SloSplitController  # noqa: E402
from vllm_ascend.core.pd.handoff import DECODE, PREFILL  # noqa: E402
from vllm_ascend.core.pd.stats import PhaseSnapshot  # noqa: E402


def make_cfg(**overrides) -> PDRuntimeConfig:
    defaults = dict(
        enabled=True,
        total_cores=20,
        core_buckets=(2, 6, 10, 14, 18),
        controller="slo",
        decode_slo_ms=50.0,
        prefill_ttft_slo_ms=300.0,
        slo_deadband=0.1,
        slo_headroom_ratio=0.2,
        max_core_delta=4,
        hysteresis_cores=2,
        starvation_ticks=1000,
    )
    defaults.update(overrides)
    return PDRuntimeConfig(**defaults)


def busy(queue_tokens: int = 4000, inflight: int = 1, batch_tokens: int = 256, **kw) -> PhaseSnapshot:
    return PhaseSnapshot(
        phase=PREFILL,
        queue_tokens=queue_tokens,
        inflight=inflight,
        batch_tokens=batch_tokens,
        **kw,
    )


def decoding(itl_ms: float = 30.0, **kw) -> PhaseSnapshot:
    return PhaseSnapshot(
        phase=DECODE,
        queue_tokens=1,
        inflight=1,
        batch_tokens=128,
        itl_ms=itl_ms,
        **kw,
    )


class SloSplitControllerTest(unittest.TestCase):
    def test_starts_in_the_middle(self) -> None:
        controller = SloSplitController(make_cfg())
        self.assertEqual(controller.prefill_cores, 10)

    def test_decode_over_slo_takes_cores_from_prefill(self) -> None:
        controller = SloSplitController(make_cfg())
        # itl 100 ms against a 50 ms SLO: error 1.0, one bucket down.
        decision = controller.update(busy(ttft_ms=200.0), decoding(itl_ms=100.0))
        self.assertLess(decision.prefill_cores, 10)
        self.assertEqual(decision.prefill_cores, 6)
        self.assertEqual(decision.reason, "slo_decode")

    def test_prefill_over_slo_takes_cores_back(self) -> None:
        controller = SloSplitController(make_cfg())
        # ttft 600 ms against a 300 ms SLO, decode comfortably inside its band.
        decision = controller.update(busy(ttft_ms=600.0), decoding(itl_ms=30.0))
        self.assertGreater(decision.prefill_cores, 10)
        self.assertEqual(decision.prefill_cores, 14)
        self.assertEqual(decision.reason, "slo_prefill")

    def test_both_inside_band_holds(self) -> None:
        controller = SloSplitController(make_cfg())
        decision = controller.update(busy(ttft_ms=200.0), decoding(itl_ms=48.0))
        self.assertEqual(decision.prefill_cores, 10)
        self.assertEqual(decision.reason, "hold")

    def test_decode_margin_is_spent_on_prefill(self) -> None:
        controller = SloSplitController(make_cfg())
        # itl 30 ms <= 50 * (1 - 0.2) = 40 ms: decode keeps its margin, the rest
        # goes to a backlogged prefill.
        decision = controller.update(busy(ttft_ms=200.0), decoding(itl_ms=30.0))
        self.assertEqual(decision.prefill_cores, 14)
        self.assertEqual(decision.reason, "slo_headroom")

    def test_no_margin_means_no_drift(self) -> None:
        controller = SloSplitController(make_cfg())
        # 45 ms is inside the band but outside the 20% headroom.
        decision = controller.update(busy(ttft_ms=200.0), decoding(itl_ms=45.0))
        self.assertEqual(decision.prefill_cores, 10)
        self.assertEqual(decision.reason, "hold")

    def test_decode_pinned_at_the_ceiling_reports_stuck(self) -> None:
        controller = SloSplitController(make_cfg())
        controller.apply_manual_split(2)
        decision = controller.update(busy(ttft_ms=200.0), decoding(itl_ms=500.0))
        self.assertEqual(decision.prefill_cores, 2)
        self.assertEqual(decision.reason, "slo_stuck")

    def test_idle_decode_still_hands_the_device_to_prefill(self) -> None:
        controller = SloSplitController(make_cfg())
        idle = PhaseSnapshot(phase=DECODE)
        # One bucket per tick, same rate limit as the pressure controller; the
        # clipped first tick reports "clamp", the final one "peer_idle".
        decisions = [controller.update(busy(), idle) for _ in range(3)]
        self.assertEqual(decisions[0].reason, "clamp")
        self.assertEqual(decisions[-1].prefill_cores, 18)
        self.assertEqual(decisions[-1].reason, "peer_idle")

    def test_no_decode_sample_does_not_count_as_pressure(self) -> None:
        controller = SloSplitController(make_cfg())
        # itl_ms == 0: warm-up, no evidence; ttft inside band -> hold.
        decision = controller.update(busy(ttft_ms=200.0), decoding(itl_ms=0.0))
        self.assertEqual(decision.reason, "hold")
        self.assertEqual(decision.prefill_cores, 10)

    def test_deadband_absorbs_noise(self) -> None:
        controller = SloSplitController(make_cfg())
        # itl 52 ms -> error 0.04, inside the 0.1 deadband.
        decision = controller.update(busy(ttft_ms=200.0), decoding(itl_ms=52.0))
        self.assertEqual(decision.reason, "hold")

    def test_config_rejects_unknown_controller(self) -> None:
        with self.assertRaises(ValueError):
            make_cfg(controller="pid")


if __name__ == "__main__":
    unittest.main()
