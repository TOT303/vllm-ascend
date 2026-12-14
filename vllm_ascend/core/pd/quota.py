# SPDX-License-Identifier: Apache-2.0
"""Thread-scoped AI Core quota for concurrent prefill/decode execution.

The quota is a per-thread integer that operator tiling reads right before it
calls ``SetBlockDim`` (see ``csrc/common/include/pd_quota.h``). Because the
prefill and decode cores run in different host threads, each of them can hold a
different quota without any locking, and every kernel launched from that thread
is tiled onto at most that many AI Cores.

Python owns the value here as well so that:

* the value is visible for logging and metrics even when the compiled extension
  is an older build that does not expose the setter,
* a missing extension degrades to "no quota" instead of failing a launch.

The native bridge is ``torch.ops._C_ascend.set_pd_cores`` / ``get_pd_cores``.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Iterator, Optional, Sequence

_STATE = threading.local()


def _native_set(n: int) -> bool:
    try:
        import torch  # noqa: F401  (ensures the extension namespace is loaded)
    except Exception:
        return False
    try:
        op = getattr(torch.ops._C_ascend, "set_pd_cores", None)
    except Exception:
        return False
    if op is None:
        return False
    try:
        op(int(n))
    except Exception:
        return False
    return True


def _native_get() -> Optional[int]:
    try:
        import torch  # noqa: F401
    except Exception:
        return None
    try:
        op = getattr(torch.ops._C_ascend, "get_pd_cores", None)
    except Exception:
        return None
    if op is None:
        return None
    try:
        return int(op())
    except Exception:
        return None


def set_quota(cores: int) -> None:
    """Restrict kernels launched from this thread to ``cores`` AI Cores.

    ``cores <= 0`` means "unrestricted", which is also the default outside a PD
    core thread.
    """
    cores = int(cores)
    _STATE.cores = cores
    _native_set(cores)


def get_quota() -> int:
    """Quota visible to this thread; ``-1`` when unrestricted."""
    native = _native_get()
    if native is not None:
        return native
    return int(getattr(_STATE, "cores", -1))


def clear_quota() -> None:
    set_quota(-1)


@contextmanager
def quota_scope(cores: int) -> Iterator[None]:
    """Temporarily apply ``cores`` and restore the previous value."""
    previous = get_quota()
    set_quota(cores)
    try:
        yield
    finally:
        set_quota(previous)


def quantize(value: float, buckets: Sequence[int]) -> int:
    """Snap ``value`` to the nearest bucket, preferring the larger bucket.

    Quantization matters because a captured ACL graph bakes in its block count:
    the controller may only choose splits that a graph exists for.
    """
    if not buckets:
        raise ValueError("buckets must not be empty")
    ordered = sorted(buckets)
    best = ordered[0]
    best_distance = abs(value - best)
    for candidate in ordered:
        distance = abs(value - candidate)
        if distance < best_distance or (distance == best_distance and candidate > best):
            best, best_distance = candidate, distance
    return int(best)


def split_for_side(total: int, prefill_cores: int, side: str) -> int:
    """Return this side's quota so that both sides always sum to ``total``.

    Decode is derived from the prefill value rather than stored separately so a
    concurrent update can never oversubscribe the device.
    """
    prefill_cores = int(prefill_cores)
    if side == "prefill":
        return prefill_cores
    if side == "decode":
        return max(int(total) - prefill_cores, 0)
    raise ValueError(f"unknown PD side: {side!r}")


def probe_total_cores(default: int = 0) -> int:
    """Best-effort AI Core count of the current device.

    Falls back to ``default`` when the platform cannot report it; the caller is
    expected to pass ``--pd-total-cores`` in that case.
    """
    try:
        import torch
        import torch_npu  # noqa: F401
    except Exception:
        return default
    try:
        props = torch.npu.get_device_properties(torch.npu.current_device())
    except Exception:
        return default
    for attr in ("num_ai_core", "ai_core_num", "aicore_num"):
        value = getattr(props, attr, None)
        if value:
            return int(value)
    return default
