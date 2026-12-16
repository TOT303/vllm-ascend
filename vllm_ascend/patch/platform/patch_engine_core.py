#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import vllm.v1.engine.core as _engine_core_mod
from vllm.v1.engine.core import EngineCoreProc

from vllm_ascend.ascend_config import init_ascend_config
from vllm_ascend.patch.platform.patch_balance_schedule import BalanceDPEngineCoreProc, _balance_scheduling_enabled
from vllm_ascend.patch.platform.patch_dyntra_lb_core import DyntraLBDPEngineCoreProc, _get_dyntra_lb_config
from vllm_ascend.patch.platform.patch_dyntra_lb_core import _print_rank_0 as dyntra_print_rank_0

_PATCHED = False

_OriginalRunEngineCore = EngineCoreProc.run_engine_core


def _patch_dp_engine_core_proc(vllm_config, dp_rank: int):
    dyntra_lb_config = _get_dyntra_lb_config(vllm_config)
    if dyntra_lb_config.enabled:
        dyntra_print_rank_0(
            "Enable DyntraLB DP load balancing.",
            dp_rank,
            dyntra_lb_config.enable_diagnostics,
        )
        _engine_core_mod.DPEngineCoreProc = DyntraLBDPEngineCoreProc
    elif _balance_scheduling_enabled(vllm_config):
        _engine_core_mod.DPEngineCoreProc = BalanceDPEngineCoreProc


def _run_engine_core_patch_func(*args, dp_rank: int = 0, local_dp_rank: int = 0, **kwargs):
    vllm_config = kwargs.get("vllm_config")
    init_ascend_config(vllm_config)

    # Concurrent in-process P/D: when enabled, take over the engine core so the
    # two phase cores run inside the normal busy loop. Installed before the
    # original run_engine_core constructs the EngineCoreProc.
    from vllm_ascend.patch.platform.patch_pd_engine_core import apply_pd_engine_core_patch

    pd_enabled = apply_pd_engine_core_patch(vllm_config)
    parallel = getattr(vllm_config, "parallel_config", None)
    if pd_enabled and parallel is not None and getattr(parallel, "data_parallel_size", 1) > 1:
        # Dense DP ranks are independent single-card engines. The front-end
        # picks MultiprocExecutor when world_size_across_dp > 1, which spawns
        # a separate worker process; the concurrent-PD engine needs the worker
        # in-process (thread-local phase state, phase runner on the worker's
        # model_runner). Force UniProcExecutor for each independent DP rank.
        from vllm.v1.executor.abstract import UniProcExecutor

        kwargs["executor_class"] = UniProcExecutor
        parallel.distributed_executor_backend = "uni"
        from vllm.logger import logger

        logger.info(
            "Concurrent P/D: dense DP rank %s forced to UniProcExecutor",
            dp_rank,
        )

    if getattr(getattr(vllm_config, "parallel_config", None), "enable_fault_tolerance", False):
        from vllm_ascend.patch.platform.patch_engine_core_sentinel import AscendEngineCoreSentinel

        _engine_core_mod.EngineCoreSentinel = AscendEngineCoreSentinel
    _patch_dp_engine_core_proc(vllm_config, dp_rank)

    return _OriginalRunEngineCore(*args, dp_rank=dp_rank, local_dp_rank=local_dp_rank, **kwargs)


def _apply_patch() -> None:
    global _PATCHED
    if _PATCHED:
        return
    _PATCHED = True

    # Patch EngineCoreProc.run_engine_core
    # And in _run_engine_core_patch_func:
    # 1. Patch EngineCore.__init__ by _apply_profiling_patches
    # 2. Patch class DPEngineCoreProc by _patch_dp_engine_core_proc
    EngineCoreProc.run_engine_core = staticmethod(_run_engine_core_patch_func)


_apply_patch()
