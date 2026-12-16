/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING, BUT NOT LIMITED TO, NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file pd_quota.cpp
 * \brief The one and only definition of the thread-local AI Core budget.
 *
 * This translation unit is compiled into the pybind module (``vllm_ascend_C``)
 * and nowhere else. The op host libraries reference the symbol as undefined and
 * resolve it against this definition at load time, which is what makes the
 * Python setter and the tiling reader agree on a single variable — and, because
 * it is thread-local, on a single per-thread value.
 *
 * Adding this file to the op host build as well would silently reintroduce the
 * two-copy bug; see the header for the ``nm -D`` check that proves it has not
 * happened.
 */

#include "include/pd_quota.h"

namespace vllm_ascend {
namespace pd {

thread_local int32_t g_pd_core_quota = 0;

void SetPdCoreQuota(int32_t cores)
{
    g_pd_core_quota = cores < 0 ? 0 : cores;
}

int32_t GetPdCoreQuota()
{
    return g_pd_core_quota;
}

void ClearPdCoreQuota()
{
    g_pd_core_quota = 0;
}

extern "C" uint32_t vllm_ascend_pd_clamp_block_dim(uint32_t blockDim)
{
    const int32_t quota = GetPdCoreQuota();
    if (quota <= 0) {
        return blockDim;
    }
    if (blockDim == 0) {
        return blockDim;
    }
    return static_cast<uint32_t>(std::min<int64_t>(blockDim, quota));
}

} // namespace pd
} // namespace vllm_ascend