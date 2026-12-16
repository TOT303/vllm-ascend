# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the concurrent-PD engine wiring."""

from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pd_test_support  # noqa: E402,F401

from vllm_ascend.core.pd.config import PDRuntimeConfig  # noqa: E402
from vllm_ascend.core.pd.engine import PDEngineCore  # noqa: E402
from vllm_ascend.core.pd.handoff import DECODE, PREFILL  # noqa: E402


class _Scheduler:
    def __init__(self) -> None:
        self.added = []
        self.finished = []

    def add_request(self, request):
        self.added.append(request)

    def finish_requests(self, req_ids, finished_status=None):
        self.finished.extend(req_ids)

    def schedule(self):
        return None

    def process_outputs(self, output):
        return []

    def queue_tokens(self):
        return 0

    def has_work(self):
        return False


class _Runner:
    def execute(self, batch, side, grammar_output=None):  # pragma: no cover - never called here
        raise AssertionError("runner should not run in this test")


class _Request:
    def __init__(self, req_id: str) -> None:
        self.request_id = req_id


def make_cfg(**overrides) -> PDRuntimeConfig:
    defaults = dict(enabled=True, total_cores=20, core_buckets=(2, 6, 10, 14, 18))
    defaults.update(overrides)
    return PDRuntimeConfig(**defaults)


class PDEngineCoreTest(unittest.TestCase):
    def _build(self):
        prefill, decode = _Scheduler(), _Scheduler()
        engine = PDEngineCore(make_cfg(), prefill, decode, _Runner(), total_cores=20)
        return engine, prefill, decode

    def test_request_is_routed_and_owned(self) -> None:
        engine, prefill, decode = self._build()
        request = _Request("r1")
        engine.add_request(request)
        self.assertEqual(prefill.added, [request])
        self.assertEqual(engine.ownership.owner("r1"), PREFILL)
        self.assertIn("r1", engine.requests)

    def test_abort_reaches_the_owning_core(self) -> None:
        engine, prefill, decode = self._build()
        engine.add_request(_Request("r1"))
        engine.ownership.transfer("r1", PREFILL, DECODE)
        engine.abort_request("r1")
        self.assertEqual(decode.finished, ["r1"])
        self.assertIsNone(engine.ownership.owner("r1"))

    def test_control_tick_updates_metrics(self) -> None:
        engine, _, _ = self._build()
        decision = engine.control_tick()
        self.assertEqual(decision.prefill_cores + decision.decode_cores, 20)
        snapshot = engine.snapshot()
        self.assertEqual(snapshot["prefill_cores"], decision.prefill_cores)
        self.assertEqual(snapshot["total_cores"], 20)
        self.assertIn("handoff_ready", snapshot)

    def test_zero_cores_without_probe_is_rejected(self) -> None:
        # The device probe succeeds on real hardware, so pin it to "unknown"
        # here: the engine must refuse instead of inheriting the probe result.
        engine_mod = sys.modules["vllm_ascend.core.pd.engine"]
        with mock.patch.object(engine_mod, "probe_total_cores", return_value=0):
            with self.assertRaises(ValueError):
                PDEngineCore(make_cfg(total_cores=0), _Scheduler(), _Scheduler(), _Runner(), total_cores=0)

    def test_reserve_blocks_tracks_decode(self) -> None:
        engine, _, _ = self._build()
        engine.decode_stats.note_step(batch_tokens=32, step_ms=10.0, device_ms=5.0)
        self.assertGreater(engine._reserve_blocks(), 0)

    def test_deferred_arrivals_publish_once(self) -> None:
        engine, prefill, _ = self._build()
        r1, r2 = _Request("r1"), _Request("r2")
        with mock.patch.object(engine._prefill, "wake") as wake, mock.patch.object(
            engine, "control_tick"
        ) as tick:
            engine.add_request(r1, publish=False)
            engine.add_request(r2, publish=False)
            wake.assert_not_called()
            tick.assert_not_called()
            engine.flush_arrivals()
            wake.assert_called_once()
            tick.assert_called_once_with(urgent=True)
        self.assertEqual(prefill.added, [r1, r2])


if __name__ == "__main__":
    unittest.main()
