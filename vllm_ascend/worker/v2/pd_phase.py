# SPDX-License-Identifier: Apache-2.0
"""Per-phase runner state for concurrent prefill/decode on one device.

:class:`~vllm_ascend.core.pd.runner.VLLMPhaseRunner` shares one model (hence one
set of weights and one KV cache) between the two cores. What must not be shared
is the scratch state a forward writes while it is in flight. This module builds
exactly that state, once per phase, at startup.

The three pieces:

``req_states``
    ``AscendRequestState`` holds ``num_computed_tokens``, ``token_ids``,
    ``sampling_params`` ... Its device tensors are written by the input
    preparation of *every* step, so two phases need two copies. Two phases write
    disjoint request ids, so no cross-contamination of semantics - only of
    memory.

``input_buffers``
    ``AscendInputBuffers`` holds ``input_ids``, ``positions``, ``slot_mapping``,
    ``seq_lens``, ``block_table`` ... The classic silent-corruption source: a
    second forward overwriting ``slot_mapping`` while the first is still queued
    on the device.

``model_state``
    Attention metadata, graph bindings and the per-step ``hidden_states``.

``execute_model_state`` is *not* built here: it is produced and consumed inside
a single ``execute_model`` call, so each bundle simply starts empty and is
replaced by the phase's own step.

Each bundle is installed on the runner only while that phase prepares and
enqueues its hosts-side work (see ``PhaseSwitcher``), never while the other
phase is executing on the device.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from typing import Any, Dict

from vllm_ascend.core.pd.config import PDRuntimeConfig
from vllm_ascend.core.pd.handoff import DECODE, PREFILL
from vllm_ascend.core.pd.runner import PhaseBundle

# Memory pool tags: the two phases must capture their ACL graphs into separate
# pools, otherwise the graph workspaces (which are sized for the full core
# count at capture time) would be reused by a phase running with a smaller
# budget and the launch would fault.
PREFILL_POOL_TAG = "pd_prefill"
DECODE_POOL_TAG = "pd_decode"

_POOL_TAGS = {PREFILL: PREFILL_POOL_TAG, DECODE: DECODE_POOL_TAG}


def _model_runner(worker: Any) -> Any:
    return getattr(worker, "model_runner", worker)


def _check_supported(runner: Any) -> None:
    """Fail loudly on configurations this design does not cover yet."""
    if not hasattr(runner, "req_states") or not hasattr(runner, "input_buffers"):
        raise NotImplementedError(
            "concurrent P/D requires the v2 ModelRunner (req_states + input_buffers); "
            f"got {type(runner).__name__}"
        )
    spec_steps = getattr(runner, "num_speculative_steps", 0)
    if spec_steps:
        raise NotImplementedError(
            "concurrent P/D does not support speculative decoding yet: the draft "
            f"phase would need its own state per phase (num_speculative_steps={spec_steps})"
        )
    pp_size = getattr(getattr(runner, "parallel_config", None), "pipeline_parallel_size", 1)
    if pp_size and pp_size > 1:
        raise NotImplementedError("concurrent P/D currently requires pipeline_parallel_size == 1")
    if not getattr(runner, "model", None):
        raise RuntimeError("concurrent P/D must be enabled after the model is loaded")


def _token_budget(cfg: PDRuntimeConfig, side: str, cap: int) -> int:
    raw = cfg.prefill_token_budget if side == PREFILL else cfg.decode_token_budget
    if raw <= 0:
        raw = cap
    return max(1, min(int(raw), int(cap)))


def _request_state(runner: Any, token_budget: int) -> Any:
    from vllm_ascend.worker.v2.states import AscendRequestState

    return AscendRequestState(
        max_num_reqs=runner.max_num_reqs,
        max_model_len=runner.max_model_len,
        max_num_batched_tokens=token_budget,
        num_speculative_steps=0,
        vocab_size=runner.vocab_size,
        device=runner.device,
        use_dense_all_token_ids=False,
    )


def _input_buffers(runner: Any, token_budget: int) -> Any:
    from vllm_ascend.worker.v2.input_batch import AscendInputBuffers

    return AscendInputBuffers(
        max_num_reqs=runner.max_num_reqs,
        max_num_tokens=token_budget,
        device=runner.device,
    )


def _model_state(runner: Any) -> Any:
    from vllm_ascend.worker.v2.model_states import init_asecnd_model_state

    encoder_cache = getattr(runner, "encoder_cache", None)
    return init_asecnd_model_state(runner.vllm_config, runner.model, encoder_cache, runner.device)


def _phase_update_stream(runner: Any) -> Any:
    """One graph parameter-update stream per phase.

    ``update_stream`` carries the per-step rewrite of the graph parameters
    (block table, seq lens) before each replay. It is a single stream by default,
    so with two phases in flight both rewrites land on it and the second
    overwrites the first's arguments while the first replay is still queued - a
    wrong block table read by a correct kernel, i.e. no error and wrong tokens.

    Returns ``None`` when the runner has no update stream, which is the case
    unless full cudagraphs are enabled; then the graph path is not used at all
    and the value is simply carried along.
    """
    if getattr(runner, "update_stream", None) is None:
        return None
    try:
        import torch

        return torch.npu.Stream(device=runner.device)
    except Exception:
        # No NPU stream available (import smoke tests): keep the shared one.
        return getattr(runner, "update_stream", None)


def _graph_manager_owner(worker: Any):
    def resolve(_runner: Any) -> Any:
        return getattr(worker, "graph_manager", None) or getattr(_runner, "cudagraph_manager", None)

    return resolve


def _encoder_graph_owner(worker: Any):
    def resolve(_runner: Any) -> Any:
        return getattr(_runner, "encoder_manager", None)

    return resolve


def build_phase_bundles(worker: Any, cfg: PDRuntimeConfig) -> Dict[str, PhaseBundle]:
    """Build one :class:`PhaseBundle` per phase.

    Passed straight to ``VLLMPhaseRunner(worker, cfg, build_phase_bundles)``.
    """
    runner = _model_runner(worker)
    _check_supported(runner)

    cap = int(getattr(runner, "max_num_tokens", 0) or 0)
    if cap <= 0:
        raise RuntimeError("model runner reports max_num_tokens=0; cannot size per-phase buffers")

    bundles: Dict[str, PhaseBundle] = {}
    for side in (PREFILL, DECODE):
        budget = _token_budget(cfg, side, cap)
        bundles[side] = PhaseBundle(
            phase=side,
            attributes={
                "req_states": _request_state(runner, budget),
                "input_buffers": _input_buffers(runner, budget),
                "model_state": _model_state(runner),
                # Produced and consumed inside one execute_model() call.
                "execute_model_state": None,
                # Per-phase so the two graph parameter rewrites cannot interleave
                # on one stream (see _phase_update_stream).
                "update_stream": _phase_update_stream(runner),
            },
            # Objects that cached a reference to the runner's attributes at
            # construction time and therefore do not follow a reassignment.
            mirror_owners=(_graph_manager_owner(worker), _encoder_graph_owner(worker)),
            mirrored_attributes=("update_stream",),
        )
    return bundles


def phase_memory_pool(worker: Any, side: str) -> AbstractContextManager:
    """Memory pool a phase must allocate its ACL graph in.

    Use it around the phase's graph capture so the two graphs never share a
    workspace: the prefill graph is captured with the prefill budget and the
    decode graph with the decode budget, and a workspace sized for one budget is
    not valid for the other. Outside sleep mode there is no pool to isolate, so
    this degrades to a no-op and callers fall back to capturing once per
    ``core_buckets`` value.
    """
    tag = _POOL_TAGS.get(side)
    if tag is None:
        raise ValueError(f"unknown phase {side!r}")
    getter = getattr(worker, "_maybe_get_memory_pool_context", None)
    if getter is None:
        return nullcontext()
    return getter(tag)
