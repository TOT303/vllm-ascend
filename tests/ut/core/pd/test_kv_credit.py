# SPDX-License-Identifier: Apache-2.0
"""Unit tests for block credits, pinning and the single-writer guard."""

from __future__ import annotations

import os
import sys
import threading
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pd_test_support  # noqa: E402,F401

from vllm_ascend.core.pd.kv_credit import (  # noqa: E402
    BlockCredit,
    OwnerThreadGuard,
    pin_blocks,
    unpin_blocks,
)


class _Block:
    def __init__(self, block_id: int) -> None:
        self.block_id = block_id


class _Pool:
    """Records touch / free calls like ``BlockPool`` would mutate ref_cnt."""

    def __init__(self) -> None:
        self.blocks = [_Block(i) for i in range(64)]
        self.touched = []
        self.freed = []

    def touch(self, blocks):
        self.touched.extend(b.block_id for b in blocks)

    def free_blocks(self, blocks):
        self.freed.extend(b.block_id for b in blocks)


class BlockCreditTest(unittest.TestCase):
    def test_take_never_partially_satisfies(self) -> None:
        credit = BlockCredit(capacity=8)
        credit.refill([1, 2, 3])
        self.assertIsNone(credit.take(4))
        self.assertEqual(len(credit), 3)
        self.assertEqual(credit.take(2), [1, 2])

    def test_refill_is_capped_by_capacity(self) -> None:
        credit = BlockCredit(capacity=4)
        self.assertEqual(credit.refill([1, 2, 3, 4, 5, 6]), 4)
        self.assertEqual(len(credit), 4)

    def test_drain_keeps_the_low_watermark(self) -> None:
        credit = BlockCredit(capacity=8, low_watermark=3)
        credit.refill(range(1, 9))
        self.assertEqual(credit.drain(), [4, 5, 6, 7, 8])
        self.assertEqual(len(credit), 3)
        self.assertEqual(credit.drain(), [])

    def test_need_tracks_the_low_watermark(self) -> None:
        credit = BlockCredit(capacity=8, low_watermark=3)
        self.assertEqual(credit.need(), 3)
        credit.refill([1, 2])
        self.assertEqual(credit.need(), 1)
        credit.refill([3])
        self.assertEqual(credit.need(), 0)

    def test_give_back_overflows_to_the_sink(self) -> None:
        overflow = []
        credit = BlockCredit(capacity=4, overflow_sink=overflow.extend)
        credit.refill([1, 2, 3])
        credit.give_back([4, 5, 6])
        self.assertEqual(len(credit), 4)
        self.assertEqual(overflow, [5, 6])

    def test_blocks_for_tokens_rounds_up(self) -> None:
        credit = BlockCredit(capacity=4, block_size=128)
        self.assertEqual(credit.blocks_for_tokens(0), 0)
        self.assertEqual(credit.blocks_for_tokens(1), 1)
        self.assertEqual(credit.blocks_for_tokens(129), 2)

    def test_starvation_is_counted(self) -> None:
        credit = BlockCredit(capacity=4)
        credit.take(2)
        held, taken, returned, starved = credit.stats
        self.assertEqual((held, taken, starved), (0, 0, 1))

    def test_concurrent_take_never_double_hands_a_block(self) -> None:
        credit = BlockCredit(capacity=256)
        credit.refill(range(1, 257))
        got = []
        lock = threading.Lock()

        def worker() -> None:
            while True:
                blocks = credit.take(4)
                if blocks is None:
                    return
                with lock:
                    got.extend(blocks)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(len(got), len(set(got)))
        self.assertEqual(len(got), 256)


class PinningTest(unittest.TestCase):
    def test_pin_skips_the_null_block(self) -> None:
        pool = _Pool()
        self.assertEqual(pin_blocks(pool, [0, 3, 5]), 2)
        self.assertEqual(pool.touched, [3, 5])

    def test_unpin_releases_tail_first(self) -> None:
        pool = _Pool()
        unpin_blocks(pool, [3, 5, 7])
        self.assertEqual(pool.freed, [7, 5, 3])

    def test_pin_and_unpin_ignore_empty_input(self) -> None:
        pool = _Pool()
        self.assertEqual(pin_blocks(pool, []), 0)
        self.assertEqual(unpin_blocks(pool, [0, 0]), 0)
        self.assertEqual(pool.touched, [])
        self.assertEqual(pool.freed, [])


class OwnerThreadGuardTest(unittest.TestCase):
    def test_unbound_guard_allows_anything(self) -> None:
        OwnerThreadGuard().check()

    def test_owner_passes_and_other_thread_raises(self) -> None:
        guard = OwnerThreadGuard("kv")
        guard.bind()
        guard.check()

        errors = []

        def other() -> None:
            try:
                guard.check()
            except RuntimeError as exc:
                errors.append(exc)

        thread = threading.Thread(target=other)
        thread.start()
        thread.join()
        self.assertEqual(len(errors), 1)
        self.assertIn("only one thread", str(errors[0]))


if __name__ == "__main__":
    unittest.main()
