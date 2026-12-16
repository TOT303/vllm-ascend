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


class _NoNativeMixin:
    """Pin the pure-Python quota path.

    Without this the assertions depend on whether ``vllm_ascend_C`` happens to
    be built in the environment running the tests: with a live extension
    ``clear_quota`` lands on 0 ("unlimited") instead of the -1 sentinel, and
    ``promote_extension``/``verify_native`` report a working bridge.
    """

    def setUp(self) -> None:
        self._saved = (quota._native_set, quota._native_get,
                       quota._extension_path, quota._PROMOTED)
        quota._native_set = lambda n: False
        quota._native_get = lambda: None
        quota._extension_path = lambda: None
        quota._PROMOTED = False

    def tearDown(self) -> None:
        (quota._native_set, quota._native_get,
         quota._extension_path, quota._PROMOTED) = self._saved
        quota.clear_quota()


class QuotaTest(_NoNativeMixin, unittest.TestCase):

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


class NativeBridgeTest(_NoNativeMixin, unittest.TestCase):
    """The bridge must report "missing", never silently "0 cores".

    0 is a legal value (unlimited), so a dead bridge and a working bridge are
    indistinguishable from ``get_quota()`` alone. ``verify_native`` is what the
    engine logs at start-up to tell them apart.
    """

    def test_verify_reports_missing_without_the_extension(self) -> None:
        # No torch in this environment: the answer must be None, not False, so
        # the caller can say "older build" rather than "broken".
        self.assertIsNone(quota.verify_native())

    def test_promote_is_safe_without_the_extension(self) -> None:
        self.assertFalse(quota.promote_extension())
        self.assertFalse(quota.promote_extension())  # idempotent, no raise

    def test_extension_path_lookup_never_raises(self) -> None:
        path = quota._extension_path()
        self.assertTrue(path is None or isinstance(path, str))


if __name__ == "__main__":
    unittest.main()
