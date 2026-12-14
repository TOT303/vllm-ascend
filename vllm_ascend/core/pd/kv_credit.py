# SPDX-License-Identifier: Apache-2.0
"""Block ownership for concurrent PD, following the pool-sharing idiom already
used by the AscendStore connector.

The repository already knows how to let a background thread work on the same
``BlockPool`` as the scheduler thread, and it does *not* do it with a mutex:

* pool structure is only mutated on the scheduler thread
  (``InFlightSaveBlockTracker.retain`` / ``complete`` are called from
  ``retain_blocks_for_save`` and ``update_connector_output``);
* cross-thread lifetimes are protected by reference counts
  (``block_pool.touch`` to pin, ``block_pool.free_blocks`` to release);
* the pool is shared by handing the same instance out
  (``bind_gpu_block_pool``).

Concurrent PD has the same shape but one extra writer: the decode core. Giving
it direct access to the global free queue would make it a second mutator, and a
lock that only the two cores take would not protect against the connector's own
releases. So decode gets a *credit bucket* instead: a small, pre-filled set of
blocks it owns outright. It never touches the global queue; the prefill core
(the single mutator) refills and drains the bucket once per control tick.

The bucket also gives the split controller the hard reservation it was missing:
blocks sitting in the bucket are unavailable to prefill by construction, which
is what keeps decode from being preempted.
"""

from __future__ import annotations

import threading
from typing import Any, Iterable, List, Optional, Sequence, Tuple


class OwnerThreadGuard:
    """Assert that pool mutation happens on the one thread allowed to do it.

    A second writer is not a performance problem, it is a correctness problem
    that surfaces hours later as a wrong token or a shrinking pool. Fail at the
    call site instead.
    """

    def __init__(self, name: str = "kv") -> None:
        self.name = name
        self._owner: Optional[int] = None
        self._lock = threading.Lock()

    def bind(self) -> None:
        with self._lock:
            self._owner = threading.get_ident()

    @property
    def owner(self) -> Optional[int]:
        with self._lock:
            return self._owner

    def check(self) -> None:
        owner = self.owner
        if owner is None:
            return
        current = threading.get_ident()
        if current != owner:
            raise RuntimeError(
                f"{self.name} pool mutated from thread {current}, but the owner is {owner}: "
                "only one thread may allocate or free blocks while prefill and decode run concurrently"
            )

    def __enter__(self) -> "OwnerThreadGuard":
        self.check()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


class BlockCredit:
    """A local bucket of blocks the decode core owns outright.

    ``take`` never partially satisfies a request: a scheduler step that needs
    more blocks than the bucket holds receives ``None`` and waits, exactly like
    an out-of-memory step in the stock scheduler. ``refill`` / ``drain`` are the
    only operations that need the global pool, and they run on the owning
    (prefill) thread.
    """

    def __init__(
        self,
        capacity: int,
        low_watermark: int = 0,
        high_watermark: Optional[int] = None,
        block_size: int = 1,
        overflow_sink: Optional[Any] = None,
    ) -> None:
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        if low_watermark < 0 or low_watermark > capacity:
            raise ValueError("low_watermark must be within [0, capacity]")
        high = capacity if high_watermark is None else int(high_watermark)
        if high < low_watermark or high > capacity:
            raise ValueError("high_watermark must be within [low_watermark, capacity]")
        self._capacity = int(capacity)
        self._low = int(low_watermark)
        self._high = high
        self._block_size = max(int(block_size), 1)
        self._held: List[int] = []
        self._lock = threading.Lock()
        self._taken = 0
        self._returned = 0
        self._starved = 0
        # Called with blocks that do not fit when decode returns more than the
        # bucket can hold. Must run on the owner thread; ``unpin_blocks`` is the
        # intended sink.
        self._overflow_sink = overflow_sink

    # -- introspection -----------------------------------------------------
    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def high_watermark(self) -> int:
        return self._high

    @property
    def low_watermark(self) -> int:
        return self._low

    def __len__(self) -> int:
        with self._lock:
            return len(self._held)

    @property
    def stats(self) -> Tuple[int, int, int, int]:
        """``(held, taken, returned, starved)``."""
        with self._lock:
            return len(self._held), self._taken, self._returned, self._starved

    # -- decode side -------------------------------------------------------
    def take(self, blocks: int) -> Optional[List[int]]:
        """Hand out ``blocks`` block ids, or ``None`` if the bucket is short."""
        blocks = int(blocks)
        if blocks <= 0:
            return []
        with self._lock:
            if len(self._held) < blocks:
                self._starved += 1
                return None
            out = self._held[:blocks]
            del self._held[:blocks]
            self._taken += blocks
            return out

    def blocks_for_tokens(self, num_tokens: int) -> int:
        """Blocks needed to append ``num_tokens`` to one request."""
        num_tokens = int(num_tokens)
        if num_tokens <= 0:
            return 0
        return (num_tokens + self._block_size - 1) // self._block_size

    def give_back(self, block_ids: Iterable[int]) -> None:
        """Return blocks to the bucket (request finished, or a step was skipped)."""
        ids = [int(b) for b in block_ids]
        if not ids:
            return
        with self._lock:
            room = max(self._capacity - len(self._held), 0)
            accepted = ids[:room]
            self._held.extend(accepted)
            self._returned += len(accepted)
            overflow = ids[len(accepted):]
        if overflow:
            # Overflow goes back to the global pool; the bucket never grows past
            # its capacity, so decode cannot hoard the device.
            self._overflow_hook(overflow)

    def _overflow_hook(self, block_ids: Sequence[int]) -> None:
        sink = self._overflow_sink
        if sink is not None:
            sink(list(block_ids))

    # -- owner (prefill) side ---------------------------------------------
    def need(self) -> int:
        """How many blocks the owner should hand over to reach the low watermark."""
        with self._lock:
            held = len(self._held)
        if held >= self._low:
            return 0
        return self._low - held

    def refill(self, block_ids: Iterable[int]) -> int:
        """Admit blocks from the global pool; returns how many were accepted."""
        ids = [int(b) for b in block_ids]
        if not ids:
            return 0
        with self._lock:
            room = self._capacity - len(self._held)
            accepted = ids[: max(room, 0)]
            self._held.extend(accepted)
        return len(accepted)

    def drain(self) -> List[int]:
        """Take back everything above the low watermark, for the global pool."""
        with self._lock:
            keep = self._low
            surplus = len(self._held) - keep
            if surplus <= 0:
                return []
            out = self._held[keep:]
            del self._held[keep:]
        return out

    def clear(self) -> List[int]:
        with self._lock:
            out = self._held
            self._held = []
        return out


def pin_blocks(block_pool: Any, block_ids: Iterable[int]) -> int:
    """Pin blocks the way the KV connector does (``InFlightSaveBlockTracker``).

    Null blocks (id 0) are skipped: they back no storage and pinning them would
    corrupt the free list. Reference counts are additive, so a block already
    pinned by the connector can be pinned again here for the handoff.
    """
    ids = [int(b) for b in block_ids if int(b) > 0]
    if not ids:
        return 0
    block_pool.touch([block_pool.blocks[block_id] for block_id in ids])
    return len(ids)


def unpin_blocks(block_pool: Any, block_ids: Iterable[int]) -> int:
    """Release a pin, tail first so a shared prefix reaches the eviction queue last."""
    ids = [int(b) for b in block_ids if int(b) > 0]
    if not ids:
        return 0
    block_pool.free_blocks([block_pool.blocks[block_id] for block_id in reversed(ids)])
    return len(ids)
