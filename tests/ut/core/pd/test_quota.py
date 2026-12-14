# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the thread-scoped AI Core quota."""

from __future__ import annotations

import os
import sys
import threading
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pd_test_support  # noqa: E402,F401

from vllm_ascend.core.pd import quota  # noqa: E402


class QuotaTest(unittest.TestCase):
    def tearDown(self) -> None:
        quota.clear_quota()

    def test_set_and_get_roundtrip(self) -> None:
        quota.set_quota(7)
        self.assertEqual(quota.get_quota(), 7)
        quota.clear_quota()
        self.assertEqual(quota.get_quota(), -1)

    def test_quota_is_thread_local(self) -> None:
        quota.set_quota(5)
        seen = {}

        def worker() -> None:
            seen["before"] = quota.get_quota()
            quota.set_quota(11)
            seen["after"] = quota.get_quota()

        thread = threading.Thread(target=worker)
        thread.start()
        thread.join()
        # The other thread starts unrestricted even though this one set 5.
        self.assertEqual(seen["before"], -1)
        self.assertEqual(seen["after"], 11)
        self.assertEqual(quota.get_quota(), 5)

    def test_scope_restores_previous(self) -> None:
        quota.set_quota(3)
        with quota.quota_scope(9):
            self.assertEqual(quota.get_quota(), 9)
        self.assertEqual(quota.get_quota(), 3)

    def test_quantize_prefers_larger_on_tie(self) -> None:
        buckets = (2, 6, 10, 14, 18)
        self.assertEqual(quota.quantize(7.5, buckets), 6)
        self.assertEqual(quota.quantize(12.0, buckets), 14)
        self.assertEqual(quota.quantize(19.0, buckets), 18)

    def test_split_for_side_never_oversubscribes(self) -> None:
        self.assertEqual(quota.split_for_side(20, 6, "prefill"), 6)
        self.assertEqual(quota.split_for_side(20, 6, "decode"), 14)
        self.assertEqual(quota.split_for_side(20, 25, "decode"), 0)
        with self.assertRaises(ValueError):
            quota.split_for_side(20, 6, "sideways")


if __name__ == "__main__":
    unittest.main()
