# SPDX-License-Identifier: Apache-2.0
"""Import bootstrap for the concurrent-PD unit tests.

``import vllm_ascend`` pulls in torch, torch_npu and vLLM. The PD core logic
does not need any of them, so the tests install lightweight stub packages and
let the real submodules load from disk. This keeps the control logic testable on
a CPU-only box and in CI images without an Ascend toolkit.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[4]
_PD_DIR = _REPO_ROOT / "vllm_ascend" / "core" / "pd"


def _install_stub_package(name: str, path: Path) -> None:
    if name in sys.modules:
        return
    module = types.ModuleType(name)
    module.__path__ = [str(path)]  # type: ignore[attr-defined]
    sys.modules[name] = module


def bootstrap() -> None:
    _install_stub_package("vllm_ascend", _REPO_ROOT / "vllm_ascend")
    _install_stub_package("vllm_ascend.core", _REPO_ROOT / "vllm_ascend" / "core")


bootstrap()
