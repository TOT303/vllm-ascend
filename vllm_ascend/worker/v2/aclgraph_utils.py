# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/aclgraph_utils.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
# This file is a part of the vllm-ascend project.
#
from collections.abc import Callable, Hashable, Mapping
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn as nn
from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context, set_forward_context
from vllm.logger import logger
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor, ModelCudaGraphManager
from vllm.v1.worker.gpu.input_batch import InputBuffers
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.pp_utils import PPHandler
from vllm.v1.worker.gpu.ubatch_utils import UBatchRunner
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.compilation.acl_graph import (
    set_graph_params,
    update_full_graph_params,
)
from vllm_ascend.compilation.breakable_aclgraph import BreakableACLGraphWrapper
from vllm_ascend.compilation.updatable_graph import (
    ContextSource,
    UpdatableGraph,
)
from vllm_ascend.distributed.expert_transfer import expert_offload_utils as expert_offload
from vllm_ascend.utils import use_updatable_graph, vllm_version_is
from vllm_ascend.worker.v2.utils import communicator_switch


def collect_sorted_captured_token_sizes(capture_descs: dict) -> list[int]:
    """Collect the actual per-graph token counts that will be captured.

    With speculative decoding under FULL_DECODE_ONLY, each raw
    ``cudagraph_capture_size`` is rounded up to a multiple of
    ``decode_query_len`` (see ``CudaGraphManager._init_candidates``), so the
    real graph sizes differ from ``compilation_config.cudagraph_capture_sizes``.
    The attention backend keys its per-size graph params (events/handles/...)
    by these rounded token counts, so they must be derived from the actual
    capture descriptors, not the raw config sizes.
    """
    return sorted({desc.num_tokens for descs in capture_descs.values() for desc in descs})


def _get_graph_update_backend(
    attn_groups: list[list[AttentionGroup]],
) -> type[AttentionBackend]:
    for groups in attn_groups:
        for group in groups:
            backend = group.backend
            try:
                impl_cls = backend.get_impl_cls()
            except NotImplementedError:
                # Metadata-only backends such as GDN have no attention impl.
                continue
            if impl_cls is not None:
                return backend
    raise RuntimeError("No executable attention backend is available for full-graph parameter updates.")


class AscendGraphManagerMixin:
    vllm_config: VllmConfig
    breakable_cg_runner: BreakableACLGraphWrapper | None

    def init_breakable_cg_runner(self, model: nn.Module, key_fn: Callable[..., Hashable] | None = None) -> None:
        if self.breakable_cg_runner is None:
            self.breakable_cg_runner = BreakableACLGraphWrapper(model, self.vllm_config, key_fn=key_fn)


class ModelAclGraphManager(AscendGraphManagerMixin, ModelCudaGraphManager):
    """ACL Model Cuda Graph Manager for Ascend NPUs."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        cudagraph_mode: CUDAGraphMode,
        decode_query_lens: Mapping[int, int],
        model_runner: Any,
        lora_capture_cases: list[int] | None = None,
        varlen_decode: bool = False,
        ubatch_runner: UBatchRunner | None = None,
    ):
        # vLLM main (#51700) passes the microbatch runner into the graph
        # manager.
        super().__init__(
            vllm_config,
            device,
            cudagraph_mode,
            decode_query_lens,
            lora_capture_cases=lora_capture_cases,
            varlen_decode=varlen_decode,
            ubatch_runner=ubatch_runner,
        )
        self.breakable_cg_runner: BreakableACLGraphWrapper | None = None
        self.model_runner = model_runner
        expert_offload.prepare_graph_capture(self, super().needs_capture)
        self.capture_sizes = collect_sorted_captured_token_sizes(self._capture_descs)
        self.recovery_replayed_graphs: set[BatchExecutionDescriptor] | None = None
        # Dynamic PD splitting: decode graphs pre-captured per decode-core bucket.
        # Empty for normal/static-split runs (single graph set in self.graphs).
        self.pd_bucket_graphs: dict[int, dict[BatchExecutionDescriptor, Any]] = {}
        self.pd_active_decode_cores: int | None = None
        if super().needs_capture():
            set_graph_params(self.capture_sizes)

    # ``update_stream`` used to be copied from the model runner here, which made
    # it a stale alias: rebinding ``model_runner.update_stream`` (as the
    # concurrent P/D phase switcher does) left the manager holding the old
    # stream, so both phases queued their per-step graph parameter updates onto
    # the same stream and silently overwrote each other's block tables.
    # Reading it through the model runner keeps the graph path on whichever
    # stream the currently installed phase owns.
    @property
    def update_stream(self):
        return getattr(self.model_runner, "update_stream", None)

    @update_stream.setter
    def update_stream(self, stream) -> None:
        runner = getattr(self, "model_runner", None)
        if runner is not None:
            runner.update_stream = stream

    def run_pw_graph(self, model: nn.Module, model_inputs: dict[str, Any]) -> Any:
        try:
            return super().run_pw_graph(model, model_inputs)
        finally:
            if self.use_breakable_cg:
                metadata = getattr(self.model_runner.model_state, "device_metadata", None)
                if metadata is not None:
                    metadata.finish()

    def set_pd_decode_cores(self, decode_cores: int) -> bool:
        """Select the pre-captured decode graph set for ``decode_cores``.

        Called on the decode phase thread before replay, so switching the dict
        reference is serialized with graph dispatch/replay on that thread.
        Returns True when the bucket is active (or dynamic buckets are unused).
        """
        decode_cores = int(decode_cores)
        if not self.pd_bucket_graphs:
            return True
        if self.pd_active_decode_cores == decode_cores:
            return True
        graphs = self.pd_bucket_graphs.get(decode_cores)
        if graphs is None:
            logger.error(
                "PD dynamic split: no decode graph captured for decode_cores=%d (have %s)",
                decode_cores,
                sorted(self.pd_bucket_graphs),
            )
            return False
        self.graphs = graphs
        self.pd_active_decode_cores = decode_cores
        logger.info(
            "PD dynamic split: decode graph set switched to decode_cores=%d (%d graphs)",
            decode_cores,
            len(graphs),
        )
        return True

    def run_fullgraph(self, desc: BatchExecutionDescriptor) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Override run_fullgraph to update full graph params in run_fullgraph."""
        num_tokens = desc.num_tokens
        assert self.update_stream is not None
        with set_current_vllm_config(self.vllm_config):
            attn_backend = _get_graph_update_backend(self.model_runner.attn_groups)
        attn_metadata = self.model_runner.model_state.attn_metadata

        metadata = getattr(self.model_runner.model_state, "device_metadata", None)
        try:
            prepare_engram = getattr(self.model_runner.model_state, "prepare_engram", None)
            has_pending_engram = getattr(self.model_runner.model_state, "has_pending_engram", True)
            if prepare_engram is not None and has_pending_engram:
                # Match FULL replay's DP padding before lookup consumes it.
                with (
                    set_current_vllm_config(self.vllm_config),
                    set_forward_context(
                        attn_metadata,
                        self.vllm_config,
                        num_tokens=num_tokens,
                        cudagraph_runtime_mode=desc.cg_mode,
                        num_tokens_across_dp=torch.full([self.model_runner.dp_size], num_tokens),
                        batch_descriptor=None,
                        slot_mapping=None,
                    ),
                ):
                    prepare_engram()
            if use_updatable_graph(attn_backend):
                result = self._updatable_graph_replay(desc, attn_metadata)
            else:
                # This will be removed once the refactoring is fully complete.
                result = self._graph_relay(attn_backend, desc, num_tokens, attn_metadata)
            if self.recovery_replayed_graphs is not None:
                self.recovery_replayed_graphs.add(desc)
            return result
        finally:
            if metadata is not None:
                metadata.finish_replay()

    def _graph_relay(self, attn_backend, desc, num_tokens, attn_metadata):
        self.update_stream.wait_stream(torch.npu.current_stream())
        ret = super().run_fullgraph(desc)

        # refer to vllm.v1.worker.gpu.dp_utils.sync_cudagraph_and_dp_padding to
        # calculate num_tokens_across_dp.
        num_tokens_across_dp = torch.full([self.model_runner.dp_size], num_tokens)
        # Attention graph updates must see the target ModelConfig.
        # set_forward_context() does not update the current VllmConfig.
        # TODO: Remove this explicit current-config scope once ACL graph replay
        # passes VllmConfig directly through the graph-update interfaces.
        with (
            set_current_vllm_config(self.vllm_config),
            set_forward_context(
                attn_metadata,
                self.vllm_config,
                num_tokens=num_tokens,
                cudagraph_runtime_mode=desc.cg_mode,
                num_tokens_across_dp=num_tokens_across_dp,
                batch_descriptor=None,  # Full graph model don't need batch_descriptor
                slot_mapping=None,
            ),
        ):
            forward_context = get_forward_context()
            update_full_graph_params(
                # FIXME(Ronald1995): support hybrid attn backend
                attn_backend,
                self.update_stream,
                forward_context,
                num_tokens,
                self.vllm_config,
                self.model_runner.speculative_config,
            )
        logger.info_once("ACL graph replay is active for the V2 target model (logged once).")
        return ret

    def _updatable_graph_replay(self, desc, attn_metadata):
        graph = self.graphs[desc]
        assert isinstance(graph, UpdatableGraph)
        resolved_tasks = graph.resolve_tasks(ContextSource(attn_metadata))
        self.update_stream.wait_stream(torch.npu.current_stream())
        ret = super().run_fullgraph(desc)
        graph.update(self.update_stream, resolved_tasks)
        return ret

    def _capture_stream(self, desc: BatchExecutionDescriptor) -> Any:
        """Return the real NPU current stream for this capture pass.

        vLLM's cached ``current_stream()`` only updates on its patched
        ``torch.cuda.set_stream``. Ascend's ``torch.npu.stream`` context used by
        ``graph_capture`` bypasses that patch, so after the first capture the
        cache still holds the previous graph's stream. Capturing a second PD
        core-budget bucket on that stale stream would run outside the core-limit
        scope applied to the new capture stream (Block Num / FIA workspace stay
        at full cores). Query torch.npu directly instead.
        """
        if desc.num_ubatches > 1:
            return super()._capture_stream(desc)
        return torch.npu.current_stream()

    def capture(
        self,
        model: nn.Module,
        model_state: ModelState,
        input_buffers: InputBuffers,
        intermediate_tensors: IntermediateTensors | None,
        block_tables: BlockTables,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        use_aux_hidden_state_outputs: bool = False,
        lora_capture_hook: Callable[[int, int, int], None] | None = None,
        progress_bar_desc: str = "Capturing CUDA graphs",
        # vLLM #53869 supplies PCP slot mappings during graph capture.
        pcp_manager: Any = None,
        pp_handler: PPHandler | None = None,
    ) -> None:
        """Capture CUDA graphs for model forward pass."""
        metadata = getattr(model_state, "device_metadata", None)
        model = ModelWithContext(model, device_metadata=metadata)
        # vLLM main supplies a handler for layout-aware PP capture.
        capture_kwargs: dict[str, Any] = {} if vllm_version_is("0.34.0") else {"pp_handler": pp_handler}
        try:
            with communicator_switch():
                from vllm_ascend.worker.v2.pd_phase import (
                    apply_core_limit,
                    capture_decode_core_limit,
                    dynamic_pd_decode_budgets,
                    initial_pd_decode_budget,
                )

                budgets = dynamic_pd_decode_budgets(self.vllm_config)
                capture_modes = set(self._capture_descs)
                dynamic_ok = (
                    len(budgets) > 1
                    and capture_modes == {CUDAGraphMode.FULL}
                    and use_updatable_graph(_get_graph_update_backend(attn_groups))
                )
                if len(budgets) > 1 and not dynamic_ok:
                    logger.warning(
                        "PD dynamic split: falling back to a single graph capture "
                        "(budgets=%s modes=%s); dynamic decode graph switching disabled",
                        budgets,
                        sorted(m.name for m in capture_modes),
                    )
                if not dynamic_ok:
                    return super().capture(
                        model,
                        model_state,
                        input_buffers,
                        intermediate_tensors,
                        block_tables,
                        attn_groups,
                        kv_cache_config,
                        pcp_manager=pcp_manager,
                        use_aux_hidden_state_outputs=use_aux_hidden_state_outputs,
                        lora_capture_hook=lora_capture_hook,
                        progress_bar_desc=progress_bar_desc,
                        **capture_kwargs,
                    )

                logger.info(
                    "PD dynamic split: capturing decode graphs for core budgets %s",
                    budgets,
                )
                # Each bucket is captured with its decode core limit applied to
                # both the capture stream (bakes Block Num + FIA workspace) and
                # update_stream (FIA host tiling at replay must match the
                # workspace captured for that bucket).
                for bucket_idx, decode_cores in enumerate(budgets):
                    if bucket_idx > 0:
                        self.graphs.clear()
                        self._graphs_captured = False
                    if self.update_stream is not None:
                        apply_core_limit(self.update_stream, decode_cores)
                    with capture_decode_core_limit(decode_cores):
                        logger.info(
                            "PD dynamic split: capturing decode_cores=%d (%d/%d)",
                            decode_cores,
                            bucket_idx + 1,
                            len(budgets),
                        )
                        super().capture(
                            model,
                            model_state,
                            input_buffers,
                            intermediate_tensors,
                            block_tables,
                            attn_groups,
                            kv_cache_config,
                            pcp_manager=pcp_manager,
                            use_aux_hidden_state_outputs=use_aux_hidden_state_outputs,
                            lora_capture_hook=lora_capture_hook,
                            progress_bar_desc=f"{progress_bar_desc} [D={decode_cores}]",
                            **capture_kwargs,
                        )
                    if not self.graphs:
                        raise RuntimeError(
                            f"PD dynamic split captured no graphs for decode_cores={decode_cores}"
                        )
                    self.pd_bucket_graphs[int(decode_cores)] = dict(self.graphs)

                initial = initial_pd_decode_budget(self.vllm_config)
                if initial not in self.pd_bucket_graphs:
                    initial = min(
                        self.pd_bucket_graphs,
                        key=lambda d: abs(d - (initial if initial is not None else 0)),
                    )
                self.graphs = self.pd_bucket_graphs[int(initial)]
                self._graphs_captured = True
                self.pd_active_decode_cores = int(initial)
                if self.update_stream is not None:
                    apply_core_limit(self.update_stream, int(initial))
                logger.info(
                    "PD dynamic split: graph buckets ready %s, initial decode_cores=%d",
                    sorted(self.pd_bucket_graphs),
                    self.pd_active_decode_cores,
                )
                return None
        finally:
            # Input preparation can fail before ModelWithContext.forward runs.
            if metadata is not None:
                metadata.finish()


class ModelWithContext(nn.Module):
    """Define a wrapper model to inject forward context.
    so we can inherit vllm's CudaGraphManager._capture_full_graph.
    """

    def __init__(self, original_model, is_draft_model=False, is_draft_model_prefill=False, device_metadata=None):
        super().__init__()
        self.original_model = original_model
        self.is_draft_model = is_draft_model
        self.is_draft_model_prefill = is_draft_model_prefill
        self.device_metadata = device_metadata

    def forward(self, *args, **kwargs):
        forward_context = get_forward_context()
        # In warmup phase, capturing=False by default.
        # when capturing, we need to set capturing=True in forward context.
        _EXTRA_CTX.capturing = (
            torch.npu.is_current_stream_capturing()
            and forward_context.cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE
        )
        if self.is_draft_model:
            _EXTRA_CTX.is_draft_model = True
        if self.is_draft_model_prefill:
            _EXTRA_CTX.is_draft_model_prefill = True

        try:
            if self.device_metadata is not None:
                self.device_metadata.begin_forward()
            return self.original_model(*args, **kwargs)
        finally:
            # Breakable PIECEWISE records metadata events before capture.
            # run_pw_graph retires unused producers after the last segment closes.
            if self.device_metadata is not None and (
                forward_context.cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE
                or not BreakableCUDAGraphCapture.is_active()
            ):
                self.device_metadata.finish()

    def get_original_model(self):
        return self.original_model

    def __getattr__(self, name: str):
        # vLLM #57632 moved the draft context-K/V precompute into the
        # capture path, which reaches model methods through this wrapper.
        try:
            return super().__getattr__(name)
        except AttributeError:
            original_model = self._modules.get("original_model")
            if original_model is None:
                raise
            return getattr(original_model, name)


@contextmanager
def model_capture_wrapper(speculator, is_draft_model_prefill):
    """Context manager to override speculator's model for speculator capturing."""
    try:
        speculator.model = ModelWithContext(speculator.model, True, is_draft_model_prefill)
        yield
    finally:
        speculator.model = speculator.model.get_original_model()
