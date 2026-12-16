# SPDX-License-Identifier: Apache-2.0
"""Torch-only replacement for vLLM's Triton ``gumbel_sample`` on Ascend.

Both the NPU port (``vllm_ascend.ops.triton.sample.categorical_sample``) and
vanilla vLLM's ``_gumbel_sample_kernel`` fault on 910B with

    The UB address accessed by the VEC instruction is not aligned.

while plain elementwise Triton kernels (including 8192-wide bf16 tiles over the
same 151936-element vocab) run fine, so the fault is in these two kernels'
masked-reduction access pattern rather than in the toolchain. Since the sampler
sits on the critical path of *every* engine start (the profile run samples once),
we keep the Gumbel-max formulation but evaluate it with plain torch ops.
"""

import torch


def npu_gumbel_sample(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor | None = None,
    temperature: torch.Tensor | None = None,
    seed: torch.Tensor | None = None,
    pos: torch.Tensor | None = None,
    apply_temperature: bool = False,
    is_drafting: bool = False,
    logits_cache: torch.Tensor | None = None,
    logits_cache_col: torch.Tensor | None = None,
    use_fp64: bool = False,
    **kwargs,
) -> torch.Tensor:
    """Sample one token per row of ``logits`` via the Gumbel-max trick.

    Mirrors the Triton kernel's observable behaviour for the arguments vLLM
    actually passes at the sampling call site: temperature (when not already
    applied upstream) and the optional logits-cache write-back. Noise is drawn
    from the global RNG instead of the per-request Philox stream, so results are
    not seed-reproducible; that only matters for deterministic-output tests.
    """
    x = logits.float()
    rows = expanded_idx_mapping
    if rows is None:
        rows = torch.arange(x.shape[0], device=x.device)
    greedy: torch.Tensor | None = None
    if temperature is not None:
        temps = temperature.to(x.device).float()[rows]
        greedy = temps <= 0
        if bool(greedy.all()):
            # temperature == 0 is vLLM's greedy sentinel: return argmax without
            # injecting Gumbel noise (otherwise greedy output is random).
            return logits.float().argmax(dim=-1).to(torch.int64)
        if apply_temperature:
            x = x / temps.clamp_min(1e-5).unsqueeze(-1)

    if logits_cache is not None:
        cache_rows = kwargs.get("logits_cache_row_mapping")
        if cache_rows is None:
            cache_rows = expanded_idx_mapping
        if cache_rows is None:
            cache_rows = torch.arange(x.shape[0], device=x.device)
        col = 0 if logits_cache_col is None else logits_cache_col
        logits_cache[cache_rows, col, : x.shape[1]] = x.to(logits_cache.dtype)

    # Gumbel-max: argmax(logits + G), G = -log(-log(U)).
    u = torch.rand(x.shape, dtype=torch.float32, device=x.device).clamp_min_(1e-20)
    gumbel = -torch.log(-torch.log(u))
    sampled = (x + gumbel).argmax(dim=-1)
    if greedy is not None and bool(greedy.any()):
        sampled = torch.where(greedy, logits.float().argmax(dim=-1), sampled)
    return sampled.to(torch.int64)
