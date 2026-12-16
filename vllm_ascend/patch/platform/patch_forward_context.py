# SPDX-License-Identifier: Apache-2.0
"""Thread-local forward context for concurrent P/D.

``vllm.forward_context`` keeps the active ``ForwardContext`` in a module-level
global. With one thread running forwards that is equivalent to a per-thread
value, but under concurrent P/D the prefill thread and the decode thread are
both inside ``execute_model`` at the same time: whichever calls
``set_forward_context`` later overwrites the other's context, and attention
layers calling ``get_forward_context()`` then read the wrong ``attn_metadata``
(silent wrong tokens, no error).

This module swaps the storage to ``threading.local``:

* ``override_forward_context`` / ``get_forward_context`` /
  ``is_forward_context_available`` are replaced on ``vllm.forward_context``.
* ``set_forward_context`` itself stays as-is: its body resolves
  ``override_forward_context`` from the module globals at call time, so it
  picks up the thread-local version.
* Every already-imported module that did
  ``from vllm.forward_context import get_forward_context`` is rebound by
  identity; modules imported later get the new functions automatically.

Apply once, before the phase threads start (called from
``apply_pd_engine_core_patch``).
"""

from __future__ import annotations

import contextlib
import sys
import threading

_PATCHED = False


def apply_thread_local_forward_context() -> bool:
    """Make vLLM's forward context per-thread. Idempotent."""
    global _PATCHED
    if _PATCHED:
        return True
    try:
        import vllm.forward_context as fc
    except Exception:
        return False

    orig_get = fc.get_forward_context
    orig_available = fc.is_forward_context_available
    orig_override = fc.override_forward_context

    tls = threading.local()

    def _current():
        return getattr(tls, "context", None)

    def get_forward_context():
        ctx = _current()
        if ctx is None:
            raise AssertionError(
                "Forward context is not set. "
                "Please use `set_forward_context` to set the forward context."
            )
        return ctx

    def is_forward_context_available() -> bool:
        return _current() is not None

    @contextlib.contextmanager
    def override_forward_context(forward_context):
        prev = _current()
        tls.context = forward_context
        try:
            yield
        finally:
            tls.context = prev

    fc.get_forward_context = get_forward_context
    fc.is_forward_context_available = is_forward_context_available
    fc.override_forward_context = override_forward_context

    for module in list(sys.modules.values()):
        namespace = getattr(module, "__dict__", None)
        if not isinstance(namespace, dict):
            continue
        for attr, value in list(namespace.items()):
            if value is orig_get:
                new = get_forward_context
            elif value is orig_available:
                new = is_forward_context_available
            elif value is orig_override:
                new = override_forward_context
            else:
                continue
            try:
                setattr(module, attr, new)
            except Exception:
                pass

    _PATCHED = True
    return True