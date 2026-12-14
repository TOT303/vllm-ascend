# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the prefill -> decode handoff."""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pd_test_support  # noqa: E402,F401

from vllm_ascend.core.pd.handoff import (  # noqa: E402
    DECODE,
    PREFILL,
    HandoffItem,
    HandoffQueue,
    OwnershipMap,
)


class _Probe:
    def __init__(self) -> None:
        self.ready = False

    def query(self) -> bool:
        return self.ready


class HandoffQueueTest(unittest.TestCase):
    def test_ready_item_is_drained_immediately(self) -> None:
        queue = HandoffQueue(8)
        self.assertTrue(queue.push(HandoffItem("r1", (1, 2), 128, first_token_id=7)))
        items = queue.drain_ready()
        self.assertEqual([item.req_id for item in items], ["r1"])
        self.assertEqual(items[0].first_token_id, 7)
        self.assertEqual(queue.drain_ready(), [])

    def test_unready_item_stays_queued_until_probe_fires(self) -> None:
        queue = HandoffQueue(8)
        probe = _Probe()
        queue.push(HandoffItem("r1", (1,), 64, ready=probe))
        self.assertEqual(queue.drain_ready(), [])
        self.assertEqual(len(queue), 1)
        probe.ready = True
        self.assertEqual([i.req_id for i in queue.drain_ready()], ["r1"])

    def test_queue_applies_backpressure(self) -> None:
        queue = HandoffQueue(2)
        probe = _Probe()
        self.assertTrue(queue.push(HandoffItem("r1", (), 0, ready=probe)))
        self.assertTrue(queue.push(HandoffItem("r2", (), 0, ready=probe)))
        self.assertFalse(queue.push(HandoffItem("r3", (), 0)))

    def test_drain_orders_by_publication_time(self) -> None:
        queue = HandoffQueue(8)
        queue.push(HandoffItem("late", (), 0, published_at=20.0))
        queue.push(HandoffItem("early", (), 0, published_at=10.0))
        self.assertEqual([i.req_id for i in queue.drain_ready()], ["early", "late"])

    def test_closed_queue_rejects_new_items_but_drains_old_ones(self) -> None:
        queue = HandoffQueue(4)
        queue.push(HandoffItem("r1", (), 0))
        queue.close()
        self.assertFalse(queue.push(HandoffItem("r2", (), 0)))
        self.assertEqual([i.req_id for i in queue.drain_ready()], ["r1"])

    def test_stats_track_delivery(self) -> None:
        queue = HandoffQueue(4)
        queue.push(HandoffItem("r1", (), 0))
        queue.drain_ready()
        ready, pending, delivered = queue.stats
        self.assertEqual((ready, pending, delivered), (0, 0, 1))


class OwnershipMapTest(unittest.TestCase):
    def test_claim_transfer_release(self) -> None:
        owners = OwnershipMap()
        owners.claim("r1", PREFILL)
        self.assertEqual(owners.owner("r1"), PREFILL)
        owners.transfer("r1", PREFILL, DECODE)
        self.assertEqual(owners.owner("r1"), DECODE)
        owners.release("r1")
        self.assertIsNone(owners.owner("r1"))

    def test_double_claim_is_rejected(self) -> None:
        owners = OwnershipMap()
        owners.claim("r1", PREFILL)
        with self.assertRaises(RuntimeError):
            owners.claim("r1", DECODE)

    def test_transfer_from_wrong_owner_is_rejected(self) -> None:
        owners = OwnershipMap()
        owners.claim("r1", PREFILL)
        with self.assertRaises(RuntimeError):
            owners.transfer("r1", DECODE, PREFILL)

    def test_owned_by_is_filtered(self) -> None:
        owners = OwnershipMap()
        owners.claim("r1", PREFILL)
        owners.claim("r2", DECODE)
        self.assertEqual(owners.owned_by(PREFILL), ["r1"])
        self.assertEqual(len(owners), 2)


if __name__ == "__main__":
    unittest.main()
