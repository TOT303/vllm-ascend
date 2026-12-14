#!/usr/bin/env bash
# Concurrent prefill/decode on a single NPU: one process, one model, one KV pool.
#
# Prefill and decode run as two independent scheduling cores on two streams; the
# controller moves AI Cores between them while the server is serving.
#
# Usage:
#   ./run.sh /path/to/Qwen3-8B
set -euo pipefail

MODEL="${1:?usage: run.sh <model-path>}"

export VLLM_ASCEND_PD_ENABLED=1

# AI Cores on the device. Leave empty to let torch_npu report it.
export VLLM_ASCEND_PD_TOTAL_CORES=""
# Floor per side. The remaining cores are handed to the other phase, so the two
# numbers must satisfy min_prefill + min_decode <= total.
export VLLM_ASCEND_PD_MIN_PREFILL_CORES=4
export VLLM_ASCEND_PD_MIN_DECODE_CORES=4

# Graph buckets: the split is quantised to this set, and each value needs one
# captured graph per phase (see pd_phase.phase_memory_pool). Keep it small.
export VLLM_ASCEND_PD_CORE_BUCKETS="6,10,14,18,22,26"

# Per-phase token budgets. Split the old --max-num-batched-tokens between them;
# they must sum to roughly what one phase alone used to get.
export VLLM_ASCEND_PD_PREFILL_TOKEN_BUDGET=8192
export VLLM_ASCEND_PD_DECODE_TOKEN_BUDGET=8192

# Control loop.
export VLLM_ASCEND_PD_CONTROL_INTERVAL_MS=10
# "slo" allocates the minimum cores that satisfy the two objectives below;
# "pressure" balances queue depth against ITL instead.
export VLLM_ASCEND_PD_CONTROLLER=slo   # pressure | slo | predictive
export VLLM_ASCEND_PD_DECODE_SLO_MS=50
export VLLM_ASCEND_PD_PREFILL_TTFT_SLO_MS=300
export VLLM_ASCEND_PD_SLO_DEADBAND=0.1
export VLLM_ASCEND_PD_SLO_HEADROOM_RATIO=0.2
export VLLM_ASCEND_PD_DECODE_CORE_ELASTICITY=0.5
export VLLM_ASCEND_PD_MAX_CORE_DELTA=4
export VLLM_ASCEND_PD_HYSTERESIS_CORES=2
export VLLM_ASCEND_PD_STARVATION_TICKS=50
export VLLM_ASCEND_PD_MAX_INFLIGHT_PREFILL=2
export VLLM_ASCEND_PD_PREFILL_HIGH_WATERMARK=8192
export VLLM_ASCEND_PD_DECODE_SLO_MS=50

# Handoff queue depth: full queue = prefill stops admitting, which is the
# intended back-pressure when decode is the bottleneck.
export VLLM_ASCEND_PD_HANDOFF_CAPACITY=64

# Speculative decoding / MTP must stay off (one draft state per phase is not
# supported yet).
vllm serve "$MODEL" \
  --max-model-len 32768 \
  --max-num-seqs 128 \
  --gpu-memory-utilization 0.92 \
  --enable-prefix-caching \
  --compilation-config '{"cudagraph_mode": "PIECEWISE"}'
