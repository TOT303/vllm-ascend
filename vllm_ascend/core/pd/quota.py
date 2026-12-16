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

# The quota variable lives in ``vllm_ascend_C``; the op host libraries keep an
# undefined reference and let the dynamic loader resolve it. That only works if
# ``vllm_ascend_C`` was loaded with RTLD_GLOBAL. CPython imports extension
# modules with RTLD_LOCAL, so the symbols are *not* in the global scope by
# default and every tiling call would read 0 ("unlimited") without any error.
# Re-opening the already-loaded object with RTLD_GLOBAL promotes it in place;
# this is the same trick ``distributed/eplb/hixl_compat.py`` uses for HIXL.
_PROMOTED = False


def _extension_path() -> Optional[str]:
    try:
        from vllm.utils.system_utils import find_loaded_library
    except Exception:
        find_loaded_library = None  # type: ignore[assignment]
    if find_loaded_library is not None:
        try:
            return find_loaded_library("vllm_ascend_C")
        except Exception:
            return None
    # Fallback for environments without the vLLM helper: /proc/self/maps.
    try:
        with open("/proc/self/maps", "r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if "vllm_ascend_C" in line and ".so" in line:
                    return line.split()[-1]
    except OSError:
        pass
    return None


def promote_extension(RTLD_GLOBAL: int = 0x00100) -> bool:
    """Make ``vllm_ascend_C`` symbols visible to the op host libraries.

    Idempotent and best-effort: returns True when the import object is known to
    be in the global scope. Called before the first ``set_pd_cores`` so that a
    failure shows up here instead of as a silently ignored quota.
    """
    global _PROMOTED
    if _PROMOTED:
        return True
    try:
        import ctypes
        import torch  # noqa: F401  (ensures the extension is loaded)
        import vllm_ascend.vllm_ascend_C  # noqa: F401
    except Exception:
        return False
    path = _extension_path()
    if not path:
        return False
    try:
        # Re-opening an already-loaded DSO does not load it twice; it only adds
        # it to the global scope, which is exactly what is needed here.
        ctypes.CDLL(path, mode=getattr(ctypes, "RTLD_GLOBAL", RTLD_GLOBAL))
    except Exception:
        return False
    _PROMOTED = True
    return True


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
    promote_extension()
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


def verify_native(probe: int = 7) -> Optional[bool]:
    """Round-trip the native setter/getter to prove the bridge is alive.

    ``None`` means the extension is missing (older build); ``False`` means the
    ops exist but the value did not survive the trip. Either way the caller
    should log it once at startup: a dead bridge is invisible at runtime because
    quota 0 is a valid "unlimited" value.
    """
    if not promote_extension():
        return None
    if not _native_set(probe):
        return None
    got = _native_get()
    if got is None:
        return None
    try:
        clear_quota()
    except Exception:
        pass
    return got == int(probe)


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
    # Ascend exposes the AI Core count as cube_core_num; the names below are
    # kept for older torch_npu builds. vector_core_num (AIV) is not the
    # launch dimension, so it is only a last resort.
    for attr in ("cube_core_num", "num_ai_core", "ai_core_num", "aicore_num", "vector_core_num"):
        value = getattr(props, attr, None)
        if value:
            return int(value)
    return default
