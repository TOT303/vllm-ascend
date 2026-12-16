# SPDX-License-Identifier: Apache-2.0
"""Prefill -> decode handoff for concurrent in-process PD execution.

The handoff carries no payload: prefill and decode share one KV cache pool, so
a request's blocks are valid for decode as soon as prefill's last chunk has
finished. The only thing that crosses the boundary is identity plus a readiness
probe.

Readiness is *polled*, never waited on. A prefill forward that takes 50 ms must
not stall the decode core's 5 ms tick; it simply means that request is not
admitted this tick.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Iterable, List, Optional, Sequence, Tuple

PREFILL = "prefill"
DECODE = "decode"


@dataclass
class HandoffItem:
    """A finished prompt handed from the prefill core to the decode core."""

    req_id: str
    block_ids: Tuple[int, ...]
    num_prompt_tokens: int
    first_token_id: Optional[int] = None
    # The request object itself, so the decode scheduler can re-admit it with
    # its sampling parameters intact. Kept opaque here to avoid a vLLM import.
    payload: Optional[object] = None
    # Anything exposing ``query()`` (a torch.npu.Event) or a zero-argument
    # callable. ``None`` means "already complete".
    ready: Optional[object] = None
    published_at: float = field(default_factory=time.monotonic)

    def is_ready(self) -> bool:
        probe = self.ready
        if probe is None:
            return True
        query = getattr(probe, "query", None)
        if callable(query):
            try:
                return bool(query())
            except Exception:
                return False
        if callable(probe):
            try:
                return bool(probe())
            except Exception:
                return False
        return True


class HandoffQueue:
    """Bounded single-producer/single-consumer queue with polled readiness.

    ``push`` never blocks: when the queue is full it returns ``False`` and the
    producer is expected to retry on its next tick. Back-pressure is intentional
    — an unbounded queue would let prefill run arbitrarily far ahead of decode
    and drain the KV pool.
    """

    def __init__(self, capacity: int = 1024) -> None:
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self._capacity = int(capacity)
        self._ready: Deque[HandoffItem] = deque()
        self._pending: List[HandoffItem] = []
        self._lock = threading.Lock()
        self._closed = False
        self._pushed = 0
        self._delivered = 0
        self._wake_callback: Optional[Callable[[], None]] = None

    def set_wake_callback(self, callback: Optional[Callable[[], None]]) -> None:
        """Install a callback fired after a successful push (decode wakeup)."""
        self._wake_callback = callback

    @property
    def capacity(self) -> int:
        return self._capacity

    def __len__(self) -> int:
        with self._lock:
            return len(self._ready) + len(self._pending)

    @property
    def stats(self) -> Tuple[int, int, int]:
        """``(ready, pending, delivered)`` snapshot."""
        with self._lock:
            return len(self._ready), len(self._pending), self._delivered

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    def push(self, item: HandoffItem) -> bool:
        with self._lock:
            if self._closed:
                return False
            if len(self._ready) + len(self._pending) >= self._capacity:
                return False
            if item.is_ready():
                self._ready.append(item)
            else:
                self._pending.append(item)
            self._pushed += 1
            wake = self._wake_callback
        if wake is not None:
            try:
                wake()
            except Exception:
                pass
        return True

    def drain_ready(self) -> List[HandoffItem]:
        """Return everything currently ready, promoting late arrivals first.

        Items whose readiness probe has not fired stay queued, so a slow prefill
        chunk delays only its own request.
        """
        out: List[HandoffItem] = []
        with self._lock:
            if self._closed and not self._ready and not self._pending:
                return out
            still_pending: List[HandoffItem] = []
            for item in self._pending:
                if item.is_ready():
                    out.append(item)
                else:
                    still_pending.append(item)
            self._pending = still_pending
            while self._ready:
                out.append(self._ready.popleft())
            self._delivered += len(out)
        out.sort(key=lambda it: it.published_at)
        return out

    def close(self) -> None:
        """Stop accepting new items; already-queued items stay drainable."""
        with self._lock:
            self._closed = True

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed


class OwnershipMap:
    """Which core currently owns a request.

    Ownership transfers exactly once per request (prefill -> decode), and the
    map exists so aborts and output routing can find the right core without a
    global lock in the hot path.
    """

    def __init__(self) -> None:
        self._owners: dict = {}
        self._lock = threading.Lock()

    def claim(self, req_id: str, owner: str) -> None:
        if owner not in (PREFILL, DECODE):
            raise ValueError(f"unknown owner: {owner!r}")
        with self._lock:
            current = self._owners.get(req_id)
            if current is not None and current != owner:
                raise RuntimeError(f"request {req_id!r} already owned by {current!r}")
            self._owners[req_id] = owner

    def transfer(self, req_id: str, from_owner: str, to_owner: str) -> None:
        with self._lock:
            current = self._owners.get(req_id)
            if current != from_owner:
                raise RuntimeError(f"request {req_id!r} owned by {current!r}, expected {from_owner!r}")
            self._owners[req_id] = to_owner

    def owner(self, req_id: str) -> Optional[str]:
        with self._lock:
            return self._owners.get(req_id)

    def release(self, req_id: str) -> None:
        with self._lock:
            self._owners.pop(req_id, None)

    def owned_by(self, owner: str) -> List[str]:
        with self._lock:
            return [rid for rid, who in self._owners.items() if who == owner]

    def __len__(self) -> int:
        with self._lock:
            return len(self._owners)


def first_token_of(output: object, req_id: str) -> Optional[int]:
    """Extract the first sampled token for ``req_id`` from a runner output.

    Accepts the shapes vLLM uses (``ModelRunnerOutput`` with per-request token
    lists or a plain mapping) so the handoff does not depend on one runner
    version.
    """
    for attr in ("sampled_token_ids", "output_token_ids"):
        per_req = getattr(output, attr, None)
        if per_req is None:
            continue
        if isinstance(per_req, dict):
            tokens = per_req.get(req_id)
        else:
            try:
                index = list(getattr(output, "req_ids", [])).index(req_id)
            except (AttributeError, ValueError):
                continue
            tokens = per_req[index]
        if isinstance(tokens, int):
            return int(tokens)
        if tokens:
            return int(tokens[0])
    return None


def iter_first_tokens(output: object, req_ids: Sequence[str]) -> Iterable[Tuple[str, Optional[int]]]:
    for req_id in req_ids:
        yield req_id, first_token_of(output, req_id)
