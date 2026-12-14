# SPDX-License-Identifier: Apache-2.0
"""Concurrent prefill/decode (PD) execution inside one process and one NPU.

Two independent scheduling cores share a single model instance, a single KV
cache pool and one device, while running their forwards on separate streams so
that prefill and decode overlap on different AI Core subsets.

Public entry points live in :mod:`vllm_ascend.core.pd.engine`.
"""

from vllm_ascend.core.pd.config import PDRuntimeConfig
from vllm_ascend.core.pd.controller import PredictiveSplitController, SloSplitController, SplitController
from vllm_ascend.core.pd.engine import PDEngineCore

__all__ = [
    "PDEngineCore",
    "PDRuntimeConfig",
    "PredictiveSplitController",
    "SloSplitController",
    "SplitController",
]
