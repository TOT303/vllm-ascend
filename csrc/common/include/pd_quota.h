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
 *
 * ### Contract for tiling functions that use the clamp
 *
 * Clamp FIRST, then derive the work partitioning (rows per block, tiles per
 * core, ...) from the clamped value -- never from the unclamped core count.
 * Kernels typically give block i a fixed slice sized by the tiling data; if the
 * slice is computed for 40 blocks but only 2 are launched, every slice beyond
 * block 1 is silently never computed. Also note that CANN caches tiling output
 * per (op, shape, attrs) inside a process: a quota change only takes effect for
 * shapes tiled after the change, so runtime re-splitting must either use new
 * shapes, recapture graphs, or otherwise invalidate the cached tiling.
 *
 * ### Why the state is declared, never defined, here
 *
 * This header is compiled into two different shared objects: the pybind module
 * (``vllm_ascend_C``, which owns the Python-facing setter) and the op host
 * libraries (``op_host_aclnn*``, where tiling runs). An ``inline thread_local``
 * definition in a header gives **one copy per DSO**, so the setter would write
 * ``vllm_ascend_C``'s copy while tiling reads ``op_host_aclnn``'s copy and sees
 * 0 — which means "unlimited", so the quota would silently do nothing.
 *
 * The single definition therefore lives in ``csrc/common/pd_quota.cpp``, which
 * is compiled into ``vllm_ascend_C`` only. Every other DSO keeps an undefined
 * reference that the dynamic loader resolves against that one definition.
 * The invariant is checkable:
 *
 *     nm -D vllm_ascend_C*.so  | grep g_pd_core_quota   # must be defined
 *     nm -D op_host_aclnn*.so  | grep g_pd_core_quota   # must be 'U'
 *
 * and if the definition is ever missing the load fails by name instead of
 * returning a wrong answer.
 */

#pragma once

#include <algorithm>
#include <cstdint>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

// Both DSOs are built with -fvisibility=hidden (pybind11_add_module and the op
// host libraries both set it), so the definition has to opt back in explicitly
// or the other DSO ends up with an unresolvable reference.
#if defined(_WIN32)
#define PD_QUOTA_EXPORT __declspec(dllexport)
#else
#define PD_QUOTA_EXPORT __attribute__((visibility("default")))
#endif

namespace vllm_ascend {
namespace pd {

// Defined once, in csrc/common/pd_quota.cpp (compiled into vllm_ascend_C).
// 0 == unlimited, i.e. the op keeps whatever block dim it computed.
extern PD_QUOTA_EXPORT thread_local int32_t g_pd_core_quota;

void PD_QUOTA_EXPORT SetPdCoreQuota(int32_t cores);

int32_t PD_QUOTA_EXPORT GetPdCoreQuota();

void PD_QUOTA_EXPORT ClearPdCoreQuota();

// Clamp a block dim to the current thread budget. Never returns 0, because a
// zero block dim would make the launch invalid instead of merely slower.
// C-ABI entry point owned by vllm_ascend_C (see pd_quota.cpp).
extern "C" PD_QUOTA_EXPORT uint32_t vllm_ascend_pd_clamp_block_dim(uint32_t blockDim);

// Resolve the budget lazily through the global symbol scope. An ordinary extern
// reference would make every op host DSO carry an undefined symbol, and the
// standalone `opc` tool -- which loads those DSOs while building an operator,
// with vllm_ascend_C absent -- then fails with
//     liboptiling.so: undefined symbol ... ClampBlockDimByQuota
// which aborts tiling-struct registration and therefore the whole op build.
// Looking the symbol up on first use keeps the single-definition invariant at
// runtime and degrades to "no budget" where no budget is ever set.
inline uint32_t ClampBlockDimByQuota(uint32_t blockDim)
{
#if defined(_WIN32)
    return vllm_ascend_pd_clamp_block_dim(blockDim);
#else
    using ClampFn = uint32_t (*)(uint32_t);
    static ClampFn fn = nullptr;
    if (fn == nullptr) {
        fn = reinterpret_cast<ClampFn>(dlsym(RTLD_DEFAULT, "vllm_ascend_pd_clamp_block_dim"));
        if (fn == nullptr) {
            return blockDim;
        }
    }
    return fn(blockDim);
#endif
}

} // namespace pd
} // namespace vllm_ascend