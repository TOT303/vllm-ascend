# Concurrent prefill/decode on one NPU

Single process, single model, single KV pool. Prefill and decode are two
scheduling cores with their own queues, their own `Scheduler` and their own
stream, so a long prefill and a decode step overlap on disjoint AI Core budgets
instead of taking turns.

```bash
chmod +x run.sh
./run.sh /path/to/Qwen3-8B
```

## What to expect

- **Time to first token** drops when decode is light: prefill is no longer
  waiting behind a decode step that has to finish first.
- **Inter-token latency** is kept near `VLLM_ASCEND_PD_DECODE_SLO_MS` under
  load: when decode falls behind, the controller takes cores away from prefill
  (down to `MIN_PREFILL_CORES`).
- **Throughput** is highest at the extremes — an idle decode side hands its whole
  budget to prefill and vice versa — which is exactly when the old single-stream
  design wasted half the machine.

## Reading the split

`PDEngineCore.snapshot()` reports, per phase: `queue_tokens`, `inflight`,
`batch_tokens`, `step_ms`, `device_ms`, `itl_ms`, plus `prefill_cores`,
`decode_cores` and the controller's `last_reason`
(`peer_idle` / `pressure` / `starvation` / `hold` / `clamp`).

`last_reason` is the one to watch: a steady `clamp` means `max_core_delta` and
`core_buckets` are fighting each other (buckets too coarse — add one between the
values the loop keeps choosing); repeated `starvation` means one phase's floor is
too low for the traffic mix.

## Tuning

| Variable | Effect |
| --- | --- |
| `VLLM_ASCEND_PD_CORE_BUCKETS` | Values the split may take. Each needs a captured graph per phase, so 4-6 values is plenty. |
| `VLLM_ASCEND_PD_MAX_CORE_DELTA` | How fast the split may move (at most one bucket per tick). |
| `VLLM_ASCEND_PD_HYSTERESIS_CORES` | Dead band; below this a move is dropped. |
| `VLLM_ASCEND_PD_CONTROLLER` | `slo` (default in this example) or `pressure`. |
| `VLLM_ASCEND_PD_DECODE_SLO_MS` | Target inter-token latency; the hard constraint in SLO mode. |
| `VLLM_ASCEND_PD_PREFILL_TTFT_SLO_MS` | Target time-to-first-token; satisfied only after decode is inside its band. |
| `VLLM_ASCEND_PD_SLO_DEADBAND` | Fraction of SLO that counts as "inside the band" (absorbs noise). |
| `VLLM_ASCEND_PD_SLO_HEADROOM_RATIO` | Decode margin that may be spent on prefill when both objectives are met. |
| `VLLM_ASCEND_PD_PREFILL_HIGH_WATERMARK` | Queue depth that counts as "prefill is saturated". |
| `VLLM_ASCEND_PD_HANDOFF_CAPACITY` | Decode backlog before prefill throttles itself. |

## Limits

- One pipeline stage (`pipeline_parallel_size == 1`).
- Speculative decoding / MTP off.
- The split is per AI Core; you cannot hand Cube to prefill and Vector to decode.

Design notes and the enforcement chain live in
[`vllm_ascend/core/pd/README.md`](../../vllm_ascend/core/pd/README.md).
