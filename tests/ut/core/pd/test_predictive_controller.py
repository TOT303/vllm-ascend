# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the predictive (queue-latency) split controller."""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pd_test_support  # noqa: E402,F401

from vllm_ascend.core.pd.config import PDRuntimeConfig  # noqa: E402
from vllm_ascend.core.pd.controller import (  # noqa: E402
    PredictiveSplitController,
    SloSplitController,
)
from vllm_ascend.core.pd.handoff import DECODE, PREFILL  # noqa: E402
from vllm_ascend.core.pd.stats import PhaseSnapshot  # noqa: E402

# Synthetic device, all measurements taken on 10 cores:
#   prefill: one step eats 8192 tokens in 20 ms  -> 40.96 tok/ms/core
#   decode : one step takes 4 ms + 0.05 ms per running request
PREFILL_BATCH = 8192
PREFILL_DEVICE_MS = 20.0
MEASURED_CORES = 10
DECODE_A = 4.0
DECODE_B = 0.05
WARMUP_RUNNING = (32, 128, 512, 1000)


def make_cfg(**overrides) -> PDRuntimeConfig:
    defaults = dict(
        enabled=True,
        total_cores=20,
        core_buckets=(2, 6, 10, 14, 18),
        controller="predictive",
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


def prefill_snapshot(queue_tokens: int = 8192, inflight: int = 1) -> PhaseSnapshot:
    return PhaseSnapshot(
        phase=PREFILL,
        queue_tokens=queue_tokens,
        inflight=inflight,
        batch_tokens=PREFILL_BATCH,
        device_ms=PREFILL_DEVICE_MS,
        cores=MEASURED_CORES,
    )


def decode_snapshot(running: int, cores: int = MEASURED_CORES) -> PhaseSnapshot:
    step = DECODE_A + DECODE_B * running
    return PhaseSnapshot(
        phase=DECODE,
        queue_tokens=1,
        inflight=1,
        batch_tokens=running,
        itl_ms=step,
        device_ms=step,
        cores=cores,
    )


class PredictiveSplitControllerTest(unittest.TestCase):
    def _warm(self, controller: PredictiveSplitController) -> None:
        """Sweep the decode batch so the step-time slope is identifiable."""
        for _ in range(2):
            for running in WARMUP_RUNNING:
                controller.update(prefill_snapshot(), decode_snapshot(running))
        self.assertTrue(controller._prefill_model.ready)
        self.assertTrue(controller._decode_model.ready)

    def test_gives_prefill_everything_decode_does_not_need(self) -> None:
        controller = PredictiveSplitController(make_cfg(), total_cores=20)
        self._warm(controller)
        decision = controller.update(prefill_snapshot(), decode_snapshot(128))
        # Decode at its floor is still well inside 50 ms, so prefill takes the
        # top bucket in one tick instead of crawling up one step per tick.
        self.assertEqual(decision.prefill_cores, 18)
        self.assertEqual(decision.decode_cores, 2)
        self.assertEqual(decision.reason, "slo_predict")

    def test_decode_keeps_only_the_cores_its_slo_needs(self) -> None:
        controller = PredictiveSplitController(make_cfg(), total_cores=20)
        self._warm(controller)
        decision = controller.update(prefill_snapshot(queue_tokens=1024), decode_snapshot(1000))
        # 4 + 0.05*1000 = 54 ms on 10 cores; the SLO needs
        # sqrt(54/50) * 10 ~= 11.7 cores, so decode must hold 14 -> prefill 6.
        self.assertEqual(decision.prefill_cores, 6)
        self.assertEqual(decision.decode_cores, 14)
        self.assertEqual(decision.reason, "slo_predict")

    def test_more_decode_load_steals_cores_from_prefill(self) -> None:
        controller = PredictiveSplitController(make_cfg(), total_cores=20)
        self._warm(controller)
        light = controller.update(prefill_snapshot(), decode_snapshot(128))
        heavy = controller.update(prefill_snapshot(), decode_snapshot(1000))
        self.assertGreater(light.prefill_cores, heavy.prefill_cores)

    def test_reports_stuck_when_no_split_can_meet_both(self) -> None:
        controller = PredictiveSplitController(make_cfg(), total_cores=20)
        self._warm(controller)
        decision = controller.update(prefill_snapshot(queue_tokens=1), decode_snapshot(5000))
        self.assertEqual(decision.reason, "slo_stuck")
        # Minimising the worst violation means handing decode the maximum.
        self.assertEqual(decision.prefill_cores, 2)
        self.assertGreater(controller.plan[-1].tbt_ratio, 1.0)

    def test_prefill_backlog_never_shrinks_the_prefill_share(self) -> None:
        controller = PredictiveSplitController(make_cfg(), total_cores=20)
        self._warm(controller)
        small = controller.update(prefill_snapshot(queue_tokens=1024), decode_snapshot(1000))
        huge = controller.update(prefill_snapshot(queue_tokens=4_000_000), decode_snapshot(1000))
        self.assertLessEqual(small.prefill_cores, huge.prefill_cores)

    def test_plan_covers_every_bucket_in_bounds(self) -> None:
        controller = PredictiveSplitController(make_cfg(), total_cores=20)
        self._warm(controller)
        controller.update(prefill_snapshot(), decode_snapshot(128))
        plan = controller.plan
        self.assertEqual([p.prefill_cores for p in plan], [2, 6, 10, 14, 18])
        for point in plan:
            self.assertEqual(point.prefill_cores + point.decode_cores, 20)
            self.assertIsNotNone(point.ttft_ms)
            self.assertIsNotNone(point.tbt_ms)

    def test_chosen_split_satisfies_both_predictions_when_feasible(self) -> None:
        controller = PredictiveSplitController(make_cfg(), total_cores=20)
        self._warm(controller)
        controller.update(prefill_snapshot(queue_tokens=1024), decode_snapshot(1000))
        chosen = [p for p in controller.plan if p.prefill_cores == 6]
        self.assertTrue(chosen)
        self.assertLessEqual(chosen[0].ttft_ratio, 1.0 + 1e-9)
        self.assertLessEqual(chosen[0].tbt_ratio, 1.0 + 1e-9)
        wider = [p for p in controller.plan if p.prefill_cores == 10][0]
        self.assertGreater(wider.tbt_ratio, 1.0)

    def test_idle_decode_hands_the_device_to_prefill(self) -> None:
        controller = PredictiveSplitController(make_cfg(), total_cores=20)
        self._warm(controller)
        decision = controller.update(prefill_snapshot(), PhaseSnapshot(phase=DECODE))
        self.assertEqual(decision.prefill_cores, 18)
        self.assertEqual(decision.reason, "peer_idle")

    def test_cold_start_defers_to_the_incremental_policy(self) -> None:
        predictive = PredictiveSplitController(make_cfg(), total_cores=20)
        incremental = SloSplitController(make_cfg(controller="slo"), total_cores=20)
        # cores=0 means "unknown measurement", so neither model may learn.
        prefill, decode = prefill_snapshot(queue_tokens=64_000), decode_snapshot(128, cores=0)
        decision = predictive.update(prefill, decode)
        self.assertEqual(predictive.plan, [])
        self.assertNotEqual(decision.reason, "slo_predict")
        self.assertEqual(decision.reason, incremental.update(prefill, decode).reason)

    def test_jumps_buckets_instead_of_crawling(self) -> None:
        controller = PredictiveSplitController(make_cfg(max_core_delta=4), total_cores=20)
        self._warm(controller)
        decision = controller.update(prefill_snapshot(queue_tokens=4_000_000), decode_snapshot(64))
        # Prefill cannot be rescued by any split, so the worst-ratio pick is the
        # top bucket, and the rate limit must not hold it back.
        self.assertEqual(decision.prefill_cores, 18)
        self.assertEqual(decision.reason, "slo_stuck")


if __name__ == "__main__":
    unittest.main()
