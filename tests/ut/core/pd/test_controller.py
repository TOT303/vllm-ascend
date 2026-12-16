# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the dynamic prefill/decode AI Core split."""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pd_test_support  # noqa: E402,F401

from vllm_ascend.core.pd.config import PDRuntimeConfig  # noqa: E402
from vllm_ascend.core.pd.controller import SplitController  # noqa: E402
from vllm_ascend.core.pd.stats import PhaseSnapshot  # noqa: E402

PREFILL_BUSY = PhaseSnapshot(phase="prefill", queue_tokens=4000, inflight=1, batch_tokens=2048)
DECODE_BUSY = PhaseSnapshot(phase="decode", queue_tokens=64, inflight=1, batch_tokens=64, itl_ms=80.0)
PREFILL_IDLE = PhaseSnapshot(phase="prefill")
DECODE_IDLE = PhaseSnapshot(phase="decode")


def make_cfg(**overrides) -> PDRuntimeConfig:
    defaults = dict(
        enabled=True,
        total_cores=20,
        min_prefill_cores=2,
        min_decode_cores=2,
        core_buckets=(2, 6, 10, 14, 18),
        max_core_delta=2,
        hysteresis_cores=2,
        starvation_ticks=3,
        prefill_high_watermark_tokens=4000,
        decode_slo_ms=50.0,
    )
    defaults.update(overrides)
    return PDRuntimeConfig(**defaults)


class SplitControllerTest(unittest.TestCase):
    def test_initial_split_is_middle_bucket(self) -> None:
        controller = SplitController(make_cfg())
        self.assertEqual(controller.prefill_cores, 10)
        self.assertEqual(controller.decode_cores, 10)

    def test_idle_decode_frees_the_device_for_prefill(self) -> None:
        controller = SplitController(make_cfg())
        for _ in range(10):
            decision = controller.update(PREFILL_BUSY, DECODE_IDLE)
        self.assertEqual(decision.prefill_cores, 18)
        self.assertEqual(decision.decode_cores, 2)
        self.assertEqual(decision.reason, "peer_idle")

    def test_idle_prefill_parks_prefill_at_floor(self) -> None:
        controller = SplitController(make_cfg())
        for _ in range(10):
            decision = controller.update(PREFILL_IDLE, DECODE_BUSY)
        # Parked prefill bucket 0 leaves all 20 cores to decode.
        self.assertEqual(decision.prefill_cores, 0)
        self.assertEqual(decision.decode_cores, 20)

    def test_urgent_event_jumps_straight_to_full_bucket(self) -> None:
        cfg = make_cfg(
            core_buckets=(0, 2, 10, 18),
            min_prefill_cores=2,
            min_decode_cores=2,
            max_core_delta=2,
            hysteresis_cores=2,
        )
        controller = SplitController(cfg)
        controller._prefill_cores = 0
        # Parked for decode (0/20): a prefill arrival must get its active floor
        # in one urgent tick, not creep 0 -> 2 over several 20 ms periods.
        decision = controller.update(PREFILL_BUSY, DECODE_BUSY, urgent=True)
        self.assertEqual(decision.prefill_cores, 2)
        self.assertEqual(decision.decode_cores, 18)
        decision = controller.update(PREFILL_BUSY, DECODE_IDLE, urgent=True)
        self.assertEqual(decision.prefill_cores, 18)
        self.assertEqual(decision.decode_cores, 2)
        # Prefill drained: release all cores back to decode immediately.
        decision = controller.update(PREFILL_IDLE, DECODE_BUSY, urgent=True)
        self.assertEqual(decision.prefill_cores, 0)
        self.assertEqual(decision.decode_cores, 20)

    def test_split_moves_at_most_one_bucket_per_tick(self) -> None:
        controller = SplitController(make_cfg())
        buckets = (2, 6, 10, 14, 18)
        decision = controller.update(PREFILL_BUSY, DECODE_IDLE)
        # A tick never jumps more than one captured bucket, which also keeps the
        # configured core delta reachable when buckets are widely spaced.
        self.assertIn(decision.prefill_cores, buckets)
        self.assertLessEqual(abs(decision.prefill_cores - 10), 4)

    def test_both_busy_keeps_a_middle_split(self) -> None:
        controller = SplitController(make_cfg())
        for _ in range(5):
            decision = controller.update(PREFILL_BUSY, DECODE_BUSY)
        self.assertGreaterEqual(decision.prefill_cores, 6)
        self.assertLessEqual(decision.prefill_cores, 14)

    def test_decode_pressure_moves_cores_to_decode(self) -> None:
        cfg = make_cfg(max_core_delta=4, hysteresis_cores=2)
        controller = SplitController(cfg)
        slow_decode = PhaseSnapshot(phase="decode", queue_tokens=128, batch_tokens=128, itl_ms=200.0)
        light_prefill = PhaseSnapshot(phase="prefill", queue_tokens=100, batch_tokens=64)
        for _ in range(6):
            decision = controller.update(light_prefill, slow_decode)
        self.assertLess(decision.prefill_cores, 10)
        self.assertGreater(decision.decode_cores, 10)

    def test_starvation_guard_breaks_a_pinned_split(self) -> None:
        cfg = make_cfg(max_core_delta=1, hysteresis_cores=1, starvation_ticks=2)
        controller = SplitController(cfg)
        controller.apply_manual_split(18)
        # Neutral pressures: the controller *wants* to stay pinned at the
        # ceiling, which is exactly the case the guard exists for.
        neutral_decode = PhaseSnapshot(phase="decode", batch_tokens=256, itl_ms=100.0)
        decisions = [controller.update(PREFILL_BUSY, neutral_decode) for _ in range(4)]
        reasons = [d.reason for d in decisions]
        self.assertIn("starvation", reasons)
        self.assertLess(decisions[-1].prefill_cores, 18)

    def test_manual_split_is_quantized_and_clamped(self) -> None:
        controller = SplitController(make_cfg())
        self.assertEqual(controller.apply_manual_split(11).prefill_cores, 10)
        self.assertEqual(controller.apply_manual_split(99).prefill_cores, 18)
        self.assertEqual(controller.apply_manual_split(-5).prefill_cores, 2)

    def test_reserve_blocks_scales_with_decode(self) -> None:
        controller = SplitController(make_cfg(kv_reserve_blocks_per_decode=4))
        self.assertEqual(controller.reserve_blocks(DECODE_BUSY), 4 * 64)
        self.assertEqual(controller.reserve_blocks(DECODE_IDLE), 0)

    def test_zero_total_cores_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SplitController(make_cfg(total_cores=0))


class PhaseSnapshotTest(unittest.TestCase):
    def test_idle_detection(self) -> None:
        self.assertTrue(PREFILL_IDLE.is_idle)
        self.assertFalse(PREFILL_BUSY.is_idle)


if __name__ == "__main__":
    unittest.main()
