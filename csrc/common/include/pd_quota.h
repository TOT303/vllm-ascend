/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file pd_quota.h
 * \brief Thread-local AI Core budget used to split one device between a
 *        prefill core thread and a decode core thread inside a single process.
 *
 * The budget is consumed by the tiling functions right before they call
 * ``context->SetBlockDim(...)``: an op launched from the prefill thread gets
 * its block dim clamped to the prefill budget, an op launched from the decode
 * thread to the decode budget. Nothing else in the kernel changes. The sum of
 * the two budgets never exceeds the physical core count, so the two threads
 * can run concurrently without over-subscribing the Cube units.
 *
 * A value of 0 means "no budget set" and disables clamping, which keeps the
 * behaviour identical for every process that never touches this header.
 */

#pragma once

#include <algorithm>
#include <cstdint>

namespace vllm_ascend {
namespace pd {

// 0 == unlimited, i.e. the op keeps whatever block dim it computed.
inline thread_local int32_t g_pd_core_quota = 0;

inline void SetPdCoreQuota(int32_t cores)
{
    g_pd_core_quota = cores < 0 ? 0 : cores;
}

inline int32_t GetPdCoreQuota()
{
    return g_pd_core_quota;
}

inline void ClearPdCoreQuota()
{
    g_pd_core_quota = 0;
}

// Clamp a block dim to the current thread budget. Never returns 0, because a
// zero block dim would make the launch invalid instead of merely slower.
inline uint32_t ClampBlockDimByQuota(uint32_t blockDim)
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
