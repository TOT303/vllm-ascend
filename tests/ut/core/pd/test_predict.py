# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the latency prediction models."""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pd_test_support  # noqa: E402,F401

from vllm_ascend.core.pd.predict import StepTimeModel, ThroughputModel  # noqa: E402


class ThroughputModelTest(unittest.TestCase):
    def test_recovers_rate_per_core(self) -> None:
        model = ThroughputModel(alpha=1.0, min_samples=1)
        # 8192 tokens, 20 ms, 10 cores -> 40.96 tokens per ms per core.
        model.observe(tokens=8192, device_ms=20.0, cores=10)
        self.assertTrue(model.ready)
        self.assertAlmostEqual(model.rate, 40.96, places=4)
        self.assertAlmostEqual(model.tokens_per_ms(4), 163.84, places=4)

    def test_ttft_scales_with_tokens_ahead_and_cores(self) -> None:
        model = ThroughputModel(alpha=1.0, min_samples=1)
        model.observe(tokens=4096, device_ms=10.0, cores=8)  # 51.2 tok/ms/core
        self.assertAlmostEqual(model.predict_ttft_ms(8192, 8), 20.0, places=4)
        self.assertAlmostEqual(model.predict_ttft_ms(8192, 16), 10.0, places=4)

    def test_ttft_adds_the_inflight_floor(self) -> None:
        model = ThroughputModel(alpha=1.0, min_samples=1)
        model.observe(tokens=4096, device_ms=10.0, cores=8)
        self.assertAlmostEqual(model.predict_ttft_ms(8192, 8, floor_ms=7.0), 27.0, places=4)
        # Nothing queued: a request still waits one step.
        self.assertAlmostEqual(model.predict_ttft_ms(0, 8, floor_ms=7.0), 7.0, places=4)

    def test_not_ready_until_enough_samples(self) -> None:
        model = ThroughputModel(alpha=1.0, min_samples=3)
        model.observe(tokens=1024, device_ms=10.0, cores=4)
        model.observe(tokens=1024, device_ms=10.0, cores=4)
        self.assertFalse(model.ready)
        self.assertIsNone(model.predict_ttft_ms(1024, 4))
        model.observe(tokens=1024, device_ms=10.0, cores=4)
        self.assertTrue(model.ready)

    def test_ignores_useless_samples(self) -> None:
        model = ThroughputModel(alpha=1.0, min_samples=1)
        model.observe(tokens=0, device_ms=10.0, cores=4)
        model.observe(tokens=1024, device_ms=0.0, cores=4)
        model.observe(tokens=1024, device_ms=10.0, cores=0)
        self.assertFalse(model.ready)


class StepTimeModelTest(unittest.TestCase):
    def _fed(self, elasticity: float = 1.0) -> StepTimeModel:
        """Fit on step_ms = 4 + 0.05 * running at a fixed 10 cores."""
        model = StepTimeModel(elasticity=elasticity, min_samples=4)
        for running in (32, 64, 128, 256):
            model.observe(running=running, device_ms=4.0 + 0.05 * running, cores=10)
        return model

    def test_recovers_fixed_and_per_request_cost(self) -> None:
        # Coefficients live in core-normalised space: step_ms * cores.
        model = self._fed(elasticity=1.0)
        a, b = model.coefficients
        self.assertAlmostEqual(a, 40.0, places=4)
        self.assertAlmostEqual(b, 0.5, places=6)

    def test_predicts_step_time(self) -> None:
        model = self._fed(elasticity=1.0)
        self.assertAlmostEqual(model.predict_step_ms(128, 10), 10.4, places=4)
        self.assertAlmostEqual(model.predict_tbt_ms(128, 10), 10.4, places=4)

    def test_more_cores_never_make_a_step_slower(self) -> None:
        model = self._fed(elasticity=0.5)
        wide = model.predict_step_ms(512, 32)
        narrow = model.predict_step_ms(512, 8)
        self.assertLess(wide, narrow)

    def test_batch_independence_is_learned(self) -> None:
        # Bandwidth-bound: step time is flat in batch size.
        model = StepTimeModel(elasticity=1.0, min_samples=4)
        for running in (16, 64, 256, 512):
            model.observe(running=running, device_ms=12.0, cores=10)
        a, b = model.coefficients
        self.assertAlmostEqual(b, 0.0, places=6)
        self.assertAlmostEqual(a, 120.0, places=4)  # 12 ms * 10 cores
        self.assertAlmostEqual(model.predict_step_ms(1024, 10), 12.0, places=4)

    def test_flat_history_still_gives_a_level(self) -> None:
        model = StepTimeModel(elasticity=1.0, min_samples=4)
        for _ in range(4):
            model.observe(running=64, device_ms=9.0, cores=10)
        self.assertTrue(model.ready)
        self.assertAlmostEqual(model.predict_step_ms(64, 10), 9.0, places=4)

    def test_window_forgets_stale_regimes(self) -> None:
        model = StepTimeModel(window=8, elasticity=1.0, min_samples=4)
        for running in (64, 448):
            model.observe(running=running, device_ms=4.0 + 0.05 * running, cores=10)
        for _ in range(8):  # the old regime rolls out of the window
            model.observe(running=64, device_ms=40.0, cores=10)
        self.assertAlmostEqual(model.predict_step_ms(64, 10), 40.0, places=4)

    def test_needs_samples(self) -> None:
        model = StepTimeModel(elasticity=1.0, min_samples=4)
        model.observe(running=64, device_ms=9.0, cores=10)
        self.assertFalse(model.ready)
        self.assertIsNone(model.predict_step_ms(64, 10))

    def test_rejects_non_positive_elasticity(self) -> None:
        with self.assertRaises(ValueError):
            StepTimeModel(elasticity=0.0)


if __name__ == "__main__":
    unittest.main()
