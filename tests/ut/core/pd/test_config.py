# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the concurrent-PD runtime configuration."""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pd_test_support  # noqa: E402,F401  (installs import stubs)

from vllm_ascend.core.pd.config import PDRuntimeConfig  # noqa: E402


class PDRuntimeConfigTest(unittest.TestCase):
    def test_defaults_are_disabled(self) -> None:
        cfg = PDRuntimeConfig.from_env(environ={})
        self.assertFalse(cfg.enabled)
        self.assertGreater(cfg.prefill_token_budget, 0)

    def test_env_overrides(self) -> None:
        cfg = PDRuntimeConfig.from_env(
            environ={
                "VLLM_ASCEND_PD_ENABLE": "1",
                "VLLM_ASCEND_PD_TOTAL_CORES": "20",
                "VLLM_ASCEND_PD_CORE_BUCKETS": "2, 6,10",
                "VLLM_ASCEND_PD_DECODE_SLO_MS": "35.5",
                "VLLM_ASCEND_PD_PREFILL_COALESCE_MS": "2.5",
                "VLLM_ASCEND_PD_STREAM_PRIORITY": "false",
            }
        )
        self.assertTrue(cfg.enabled)
        self.assertEqual(cfg.total_cores, 20)
        self.assertEqual(cfg.core_buckets, (2, 6, 10))
        self.assertAlmostEqual(cfg.decode_slo_ms, 35.5)
        self.assertAlmostEqual(cfg.prefill_coalesce_ms, 2.5)
        self.assertFalse(cfg.stream_priority)

    def test_extra_config_wins_over_env(self) -> None:
        cfg = PDRuntimeConfig.from_env(
            extra={"pd_prefill_token_budget": 512},
            environ={"VLLM_ASCEND_PD_PREFILL_TOKEN_BUDGET": "4096"},
        )
        self.assertEqual(cfg.prefill_token_budget, 512)

    def test_buckets_are_clamped_to_bounds(self) -> None:
        cfg = PDRuntimeConfig(total_cores=20, min_prefill_cores=4, min_decode_cores=6)
        buckets = cfg.buckets
        # Zero is the parked prefill bucket (decode gets all cores when prefill
        # is idle); active splits still respect both core floors.
        self.assertEqual(buckets[0], 0)
        self.assertGreaterEqual(min(b for b in buckets if b > 0), 4)
        self.assertLessEqual(max(buckets), 14)

    def test_buckets_insert_bounds(self) -> None:
        cfg = PDRuntimeConfig(total_cores=20, core_buckets=(8, 12), min_prefill_cores=2, min_decode_cores=2)
        self.assertEqual(cfg.buckets, (0, 2, 8, 12, 18))

    def test_default_buckets_include_full_core_decode(self) -> None:
        cfg = PDRuntimeConfig(total_cores=20)
        self.assertEqual(cfg.buckets, (0, 2, 10, 14, 18))
        # prefill=0 -> decode=20 graph bucket must be captured.
        self.assertIn(20, [20 - p for p in cfg.buckets if 20 - p > 0])
        # prefill=14 -> decode=6 graph bucket must be captured.
        self.assertIn(6, [20 - p for p in cfg.buckets if 20 - p > 0])

    def test_invalid_values_rejected(self) -> None:
        with self.assertRaises(ValueError):
            PDRuntimeConfig(prefill_token_budget=0)
        with self.assertRaises(ValueError):
            PDRuntimeConfig(prefill_coalesce_ms=-0.1)
        with self.assertRaises(ValueError):
            PDRuntimeConfig(control_interval_ms=0)
        with self.assertRaises(ValueError):
            PDRuntimeConfig(graph_memory_reserve_ratio=-0.1)
        with self.assertRaises(ValueError):
            PDRuntimeConfig(phase_scratch_bytes=-1)

    def test_pd_memory_reserve_knobs_are_configurable(self) -> None:
        cfg = PDRuntimeConfig.from_env(
            environ={
                "VLLM_ASCEND_PD_GRAPH_MEMORY_RESERVE_RATIO": "0.5",
                "VLLM_ASCEND_PD_PHASE_SCRATCH_BYTES": "1048576",
            }
        )
        self.assertAlmostEqual(cfg.graph_memory_reserve_ratio, 0.5)
        self.assertEqual(cfg.phase_scratch_bytes, 1048576)

    def test_pd_memory_reserve_defaults_are_conservative(self) -> None:
        cfg = PDRuntimeConfig()
        # One extra activation peak of graph workspace, plus a flat allowance
        # for the per-phase request state and input buffers.
        self.assertAlmostEqual(cfg.graph_memory_reserve_ratio, 1.0)
        self.assertEqual(cfg.phase_scratch_bytes, 16 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
