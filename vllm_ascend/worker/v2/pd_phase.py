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

Each bundle is active on the runner for the phase's own thread only (via the
thread-local ``PhaseSwitcher`` in ``core.pd.runner``); the two phases prepare
and enqueue their forwards concurrently with no lock and no shared writable
attribute on the runner object.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import replace
from typing import Any, Dict, Optional, Tuple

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


def static_core_split() -> Any:
    """Read ``VLLM_ASCEND_PD_CORE_SPLIT='P,D'`` (cube cores per phase).

    Returns ``(prefill_cube, decode_cube)`` or ``None`` when unset/invalid. This
    is the static spatial partition: prefill eager runs on P cube cores, the
    decode ACL graph is captured (baked) on D cube cores. Vector cores are split
    proportionally by :func:`apply_core_limit`.
    """
    import os

    raw = os.environ.get("VLLM_ASCEND_PD_CORE_SPLIT", "").strip()
    if not raw:
        return None
    try:
        p, d = (int(x) for x in raw.split(","))
    except Exception:
        return None
    if p > 0 and d > 0:
        return p, d
    return None


_CAPTURE_DECODE_LIMIT: ContextVar[Optional[int]] = ContextVar(
    "pd_capture_decode_limit", default=None
)


@contextmanager
def capture_decode_core_limit(decode_cores: int):
    """Override the decode core budget baked into graphs being captured."""
    token = _CAPTURE_DECODE_LIMIT.set(int(decode_cores))
    try:
        yield
    finally:
        _CAPTURE_DECODE_LIMIT.reset(token)


def active_graph_decode_cores() -> Optional[int]:
    """Decode core budget for the ACL graph currently being captured.

    Priority: explicit multi-bucket capture override, then the static
    ``VLLM_ASCEND_PD_CORE_SPLIT`` compatibility path. ``None`` keeps the full
    device core count.
    """
    override = _CAPTURE_DECODE_LIMIT.get()
    if override is not None:
        return override
    split = static_core_split()
    return split[1] if split is not None else None


def _resolved_pd_config(vllm_config: Any = None) -> Optional[PDRuntimeConfig]:
    """PD runtime config with total_cores/buckets resolved for graph capture."""
    if vllm_config is not None:
        cfg = PDRuntimeConfig.from_vllm_config(vllm_config)
    else:
        cfg = PDRuntimeConfig.from_env()
    if not cfg.enabled:
        return None
    total = cfg.total_cores
    if total <= 0:
        try:
            from vllm_ascend.core.pd.quota import probe_total_cores

            total = probe_total_cores()
        except Exception:
            total = 0
    if total <= 0:
        return None
    return cfg.with_total_cores(total)


def dynamic_pd_decode_budgets(vllm_config: Any = None) -> Tuple[int, ...]:
    """Decode core budgets to pre-capture for dynamic PD splitting.

    Empty when PD is disabled, a static split env is set (single graph captured
    with that fixed budget), or the device core count is unavailable.
    """
    if static_core_split() is not None:
        return ()
    cfg = _resolved_pd_config(vllm_config)
    if cfg is None:
        return ()
    total = cfg.total_cores
    return tuple(sorted({total - p for p in cfg.buckets if total - p > 0}))


def initial_pd_decode_budget(vllm_config: Any = None) -> Optional[int]:
    """Decode budget the pressure controller starts with (nearest total/2)."""
    cfg = _resolved_pd_config(vllm_config)
    if cfg is None:
        return None
    from vllm_ascend.core.pd.quota import quantize

    buckets = cfg.buckets
    total = cfg.total_cores
    prefill = quantize(total / 2.0, buckets)
    return total - prefill


def apply_core_limit(stream: Any, cube_num: int) -> None:
    """Limit ``stream`` to ``cube_num`` cube cores + proportional vector cores.

    Official ``torch.npu.set_stream_limit`` (Eager aclnn/Aclop path). For ACL
    graphs the limit must be set on the *capture* stream before capture so the
    Block Num is baked into the graph; replay then keeps that partition.
    """
    import torch

    if stream is None or cube_num <= 0:
        return
    lim = torch.npu.get_device_limit(torch.npu.current_device())
    cube_total = int(lim["cube_core_num"])
    vec_total = int(lim["vector_core_num"])
    cube_num = min(cube_num, cube_total)
    vec_num = max(1, vec_total * cube_num // cube_total)
    torch.npu.set_stream_limit(stream, cube_num=cube_num, vector_num=vec_num)
    import os

    if os.environ.get("VLLM_ASCEND_PD_TRACE", "0") == "1":
        from vllm.logger import logger

        logger.info(
            "PD apply_core_limit stream=%s cube=%d vec=%d -> get=%s",
            getattr(stream, "npu_stream", stream), cube_num, vec_num,
            torch.npu.get_stream_limit(stream),
        )


def core_limit_scope(stream: Any, cube_num: int) -> Any:
    """Official graph-mode core-limit scope for ACL graph capture.

    Uses ``torch.npu.npugraph_ex.scope.limit_core_num`` (the dedicated API per
    the TorchAir core-limit guide) rather than a bare ``set_stream_limit``. The
    scope sets the capture stream's core budget on entry and restores it on
    exit, so the Block Num is baked into the graph at capture without leaking
    the limit to later eager work. Returns a nullcontext when no split is set.
    """
    from contextlib import nullcontext

    import torch

    if stream is None or cube_num <= 0:
        return nullcontext()
    lim = torch.npu.get_device_limit(torch.npu.current_device())
    cube_total = int(lim["cube_core_num"])
    vec_total = int(lim["vector_core_num"])
    cube_num = min(cube_num, cube_total)
    vec_num = max(1, vec_total * cube_num // cube_total)
    from torch_npu.npu.npugraph_ex.scope import limit_core_num

    return limit_core_num(cube_num, vec_num, stream=stream)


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


def _block_tables(runner: Any) -> Any:
    """Fresh :class:`BlockTables` scratch for the prefill phase.

    ``BlockTables`` is not just a lookup table: every step its
    ``gather_block_tables`` / ``compute_slot_mappings`` write into shared output
    tensors (``input_block_tables``, ``slot_mappings``) that the attention
    metadata of the *other* phase may still be reading on the device, and its
    ``StagedWriteTensor`` / ``_num_dirty_rows`` are host-side mutable. The decode
    phase must keep the runner's ORIGINAL instance because the captured decode
    ACL graph baked the addresses of its ``input_block_tables`` tensors; the
    prefill phase is eager, so it can own an independent copy rebuilt from the
    scheduler-supplied block ids.
    """
    from vllm.v1.worker.gpu.block_table import BlockTables

    bt = runner.block_tables
    clone = BlockTables(
        block_sizes=list(bt.block_sizes),
        max_num_reqs=bt.max_num_reqs,
        max_num_batched_tokens=bt.max_num_batched_tokens,
        max_num_blocks_per_group=[int(b.gpu.shape[1]) for b in bt.block_tables],
        device=runner.device,
        cp_size=bt.cp_size,
        cp_rank=bt.cp_rank,
        cp_interleave=bt.cp_interleave,
        slot_mapping_enabled=list(bt._slot_mapping_enabled),
        dcp_sharded=[bool(x) for x in bt.dcp_sharded.cpu().tolist()],
        sliding_window_reach=list(bt._sliding_window_reach),
    )
    redirect = getattr(bt, "redirect_writes_to_null_block", False)
    if redirect:
        clone.redirect_writes_to_null_block = True
    return clone


def _sampler(runner: Any, req_states: Any) -> Any:
    """Fresh :class:`Sampler` for the prefill phase, bound to its own req_states.

    The shared sampler is mutated per step (staged writes of per-request
    sampling params, penalties/logit-bias arrays indexed by req_idx, and its
    ``req_states`` reference); two phases sampling concurrently through one
    instance corrupt each other's rows. Its ``req_states`` must be the phase's
    own request state too: the original sampler holds the runner's (decode)
    req_states.
    """
    cfg = runner.vllm_config
    if getattr(cfg, "watermark_config", None) is not None:
        raise NotImplementedError("concurrent P/D does not support watermark sampling")
    from vllm.v1.worker.gpu.sample.logits_processor import build_custom_logits_processors
    from vllm.v1.worker.gpu.sample.sampler import Sampler

    config_processors = runner.model_config.logits_processors or ()
    custom_processors = build_custom_logits_processors(
        cfg, req_states, runner.is_pooling_model, config_processors
    )
    sampler = Sampler(
        vllm_config=cfg,
        max_num_reqs=runner.max_num_reqs,
        vocab_size=runner.vocab_size,
        device=runner.device,
        req_states=req_states,
        logprobs_mode=runner.model_config.logprobs_mode,
        num_speculative_tokens=runner.decode_query_len,
        use_fp64_gumbel=runner.model_config.use_fp64_gumbel,
        enable_trace_replay=runner.model_config.enable_trace_replay,
        return_sampling_mask=runner.model_config.return_sampling_mask,
        custom_logits_processors=custom_processors,
    )
    if runner.model_state.custom_sampler(sampler):
        raise NotImplementedError("concurrent P/D does not support models with a custom sampler")
    return sampler


def _lora_state(runner: Any) -> Any:
    """Per-phase :class:`LoraState` (host arrays indexed by ``req_index``)."""
    from vllm.v1.worker.gpu.lora_utils import LoraState

    return LoraState(max_num_reqs=runner.max_num_reqs)


def _prompt_logprobs_worker(runner: Any) -> Any:
    """Per-phase :class:`PromptLogprobsWorker` if prompt logprobs are enabled."""
    orig = getattr(runner, "prompt_logprobs_worker", None)
    if orig is None:
        return None
    from vllm.v1.worker.gpu.sample.prompt_logprob import PromptLogprobsWorker

    return PromptLogprobsWorker(
        runner.max_num_reqs,
        runner.device,
        logprobs_mode=runner.model_config.logprobs_mode,
    )


def _structured_outputs_worker(runner: Any) -> Any:
    """Per-phase :class:`StructuredOutputsWorker` if structured outputs are enabled."""
    orig = getattr(runner, "structured_outputs_worker", None)
    if orig is None:
        return None
    from vllm.v1.worker.gpu.structured_outputs import StructuredOutputsWorker

    return StructuredOutputsWorker(
        max_num_logits=runner.max_num_reqs * runner.decode_query_len,
        vocab_size=runner.vocab_size,
        device=runner.device,
        mask_stride=runner.decode_query_len,
    )


def _draft_tokens_handler(runner: Any) -> Any:
    """Per-phase :class:`DraftTokensHandler` (owns a d2h stream + event)."""
    from vllm.v1.worker.gpu.spec_decode.utils import DraftTokensHandler

    return DraftTokensHandler(runner.device)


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
        if side == DECODE and getattr(runner, "update_stream", None) is not None:
            # Full decode ACL graphs were captured at initialize against the
            # runner's ORIGINAL buffers (input_ids/positions/block_table/...).
            # Graph replay reads those fixed addresses, so the decode phase must
            # keep using them — fresh decode buffers make input prep write where
            # the graph never reads (verified: garbage tokens, 1/32 match).
            # Prefill stays eager and gets its own scratch buffers below.
            attributes = {
                "req_states": runner.req_states,
                "input_buffers": runner.input_buffers,
                "model_state": runner.model_state,
                "block_tables": runner.block_tables,
                "sampler": runner.sampler,
                "lora_state": runner.lora_state,
                "prompt_logprobs_worker": getattr(runner, "prompt_logprobs_worker", None),
                "structured_outputs_worker": getattr(runner, "structured_outputs_worker", None),
                "draft_tokens_handler": getattr(runner, "draft_tokens_handler", None),
                "execute_model_state": None,
                "update_stream": getattr(runner, "update_stream", None),
            }
        else:
            budget = _token_budget(cfg, side, cap)
            req_states = _request_state(runner, budget)
            attributes = {
                "req_states": req_states,
                "input_buffers": _input_buffers(runner, budget),
                "model_state": _model_state(runner),
                "block_tables": _block_tables(runner),
                "sampler": _sampler(runner, req_states),
                "lora_state": _lora_state(runner),
                "prompt_logprobs_worker": _prompt_logprobs_worker(runner),
                "structured_outputs_worker": _structured_outputs_worker(runner),
                "draft_tokens_handler": _draft_tokens_handler(runner),
                # Produced and consumed inside one execute_model() call.
                "execute_model_state": None,
                # Per-phase so the two graph parameter rewrites cannot interleave
                # on one stream (see _phase_update_stream).
                "update_stream": _phase_update_stream(runner),
            }
        bundles[side] = PhaseBundle(phase=side, attributes=attributes)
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
