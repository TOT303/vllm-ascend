# Concurrent prefill/decode inside one process and one NPU

Two scheduling cores, one model, one KV cache pool, one device. Prefill and
decode each own their queue, their `Scheduler`, their `SchedulerOutput` and their
stream; the only dependency between them is per request — a request becomes
visible to decode once *its own* prefill has finished.

```
PDEngineCore
├── PrefillCore  (thread) : Scheduler_P -> schedule() -> execute on stream_p -> update_from_output
├── DecodeCore   (thread) : Scheduler_D -> schedule() -> execute on stream_d -> update_from_output
├── control thread        : SplitController -> prefill AI Core budget
└── shared                : weights, KV tensors, block manager, sampler, model code
```

There is no step-level join, no combined `SchedulerOutput`, no cross-core
barrier. A prefill step of 4096 tokens can be in flight while decode advances
128 requests, and the two steps do not have to be the same length.

## Why this works at all

| Concern | Why sharing is safe |
| --- | --- |
| KV cache | One `KVCacheManager`. A request keeps its `request_id` across the handoff, so its block-table entry stays valid: handoff is a pointer move, not a copy. |
| Weights | Read-only after load. |
| Sampler / logits | Per-step buffers, so each phase needs its own `model_state` (see below). |
| Scheduling | Two independent `Scheduler` objects; only the block manager is shared. |

What must **not** be shared is the scratch state a forward overwrites while it
is still queued: `input_buffers` (`slot_mapping`, `positions`, `input_ids`),
`req_states`, `model_state`, `execute_model_state`. Each phase gets a bundle
(`runner.PhaseBundle`) that is installed on the runner only while that phase
prepares and enqueues its host-side work, under a lock that never covers device
execution.

## KV ownership under concurrency

One `KVCacheManager` is shared, but only **one thread mutates it**: the prefill
core. This mirrors what the AscendStore connector already does — it shares the
pool via `bind_gpu_block_pool`, pins blocks with `block_pool.touch` in
`retain_blocks_for_save`, and releases them in `update_connector_output`, with
every pool mutation staying on the scheduler thread and background workers only
touching data.

Decode does not allocate from the global free queue. It draws from a
`BlockCredit` bucket (`kv_credit.py`) that prefill refills once per control tick
and drains when decode is idle. Consequences:

- the global free queue has a single writer, so there is no lock to take and no
  interleaving to get wrong;
- blocks in the bucket are a hard reservation — prefill physically cannot take
  them, which is what stops decode from ever being preempted;
- pinning for the handoff uses `pin_blocks` / `unpin_blocks`, which are the same
  `touch` / `free_blocks` pair the connector uses, and `ref_cnt` is additive so
  both pin protocols compose;
- `OwnerThreadGuard` raises if anything mutates the pool from a non-owner
  thread, turning a silent corruption into a stack trace.

Still to wire on the vLLM side: a `KVCacheManager` subclass for decode whose
`allocate_slots` / `free_blocks` draw from and return to the bucket.

## Files

| File | Role |
| --- | --- |
| `config.py` | `PDRuntimeConfig`: token budgets, core split, control loop tuning, `VLLM_ASCEND_PD_*` env parsing. |
| `quota.py` | Thread-local AI Core budget; calls `torch.ops._C_ascend.set_pd_cores` when the extension provides it. |
| `handoff.py` | `HandoffItem` + bounded `HandoffQueue` (push failure = back-pressure) + `OwnershipMap`. |
| `stats.py` | Per-phase snapshots (`queue_tokens`, `inflight`, `itl_ms`, `is_idle`) used as the controller's input. |
| `controller.py` | `SplitController`: pressure -> target cores -> quantise to a graph bucket -> rate limit -> hysteresis -> starvation guard. |
| `cores.py` | `PrefillCore` / `DecodeCore`: one tick = schedule, execute, harvest. Harvest is non-blocking. |
| `runner.py` | Per-phase bundles, phase switcher, one stream per phase, non-blocking output handle. |
| `scheduler.py` | `PrefillScheduler` / `DecodeScheduler` sharing one block pool. |
| `kv_credit.py` | Decode's block-credit bucket, `touch`-based pinning, single-writer guard. |
| `engine.py` | Owns both cores plus the control thread; request routing and abort. |
| `assembly.py` | `build_engine(worker, vllm_config, kv_cache_config)` — the one call the engine core makes. |

Worker-side adapter: `vllm_ascend/worker/v2/pd_phase.py` builds the per-phase
`req_states` / `input_buffers` / `model_state`.

## The dynamic split

The unit of the split is an AI Core. A 910B core is one Cube plus two Vector
units and a kernel occupies whole cores, so the only divisible resource is the
core count — you cannot give Cube to prefill and Vector to decode.

Three enforcement layers, in increasing order of intrusiveness:

1. **Block dim clamp (primary).** Python sets the calling thread's budget with
   `torch.ops._C_ascend.set_pd_cores(n)`; the tiling of each op clamps
   `SetBlockDim` to that budget (`csrc/common/include/pd_quota.h`,
   `TilingBaseClass::PdClampBlockDim`, wired in
   `csrc/moe/rms_norm_cast/op_host/rms_norm_cast_tiling.cpp`). Different streams
   then launch different numbers of blocks, and the device schedules them
   concurrently instead of one stream saturating the machine.
2. **Graph buckets.** An ACL graph bakes `blockDim` into its task descriptors,
   so a captured graph cannot be re-split. Capture one graph per value in
   `core_buckets` and the runtime only ever picks an already-captured budget;
   `quantize()` in `quota.py` maps the controller's ideal value onto that set.
3. **Stream separation.** One `torch.npu.Stream` per phase (decode optionally on
   the high-priority pool). Streams alone do **not** partition cores — they
   only let two launches be resident — which is why layer 1 exists.

`total = prefill + decode` always holds: decode's budget is written as
`total - prefill` from a single atomic read, so a torn update cannot oversubscribe
the device.

Control law (`controller.py`):

```
p_pressure = (queue_tokens + 0.5 * inflight) / prefill_high_watermark_tokens
d_pressure = max(0, itl_ms / decode_slo_ms - 1)
error      = p_pressure - d_pressure          # > 0: give prefill more cores
idle peer  -> hand it the whole device (the cheapest win available)
starvation -> a side pinned at its bound for N ticks gets flipped once
```

Two properties matter more than the formula: the loop is **rate limited** (at
most one captured bucket per tick, so a burst cannot oscillate the split), and
it is **hysteretic** (moves smaller than `hysteresis_cores` are dropped).

### SLO mode

`VLLM_ASCEND_PD_CONTROLLER=slo` swaps the policy for `SloSplitController`, which
treats the objectives as constraints and allocates the *minimum* cores that
satisfy them:

| Condition | Action | `last_reason` |
| --- | --- | --- |
| `ITL > decode_slo_ms` | take cores from prefill | `slo_decode` |
| decode inside its band, `TTFT > prefill_ttft_slo_ms` | give prefill cores | `slo_prefill` |
| both inside their bands, decode has `slo_headroom_ratio` margin, prefill backlogged | spend only that margin | `slo_headroom` |
| both inside their bands, no margin | hold | `hold` |
| decode over SLO while already at the ceiling | report, do not thrash | `slo_stuck` |

`slo_stuck` is the actionable one: it means no core movement can fix the miss,
so the fix is admission control (shed load), not scheduling.

TTFT is measured where it is produced: `PDEngineCore.add_request` stamps the
arrival, and the prefill core records `now - arrival` when it publishes the
handoff item that carries the first token. Decode's ITL is the interval between
successive decode completions. Both feed EWMA averages in `PhaseStats`.

### Predictive mode (default policy to prefer)

`slo` is a reactive loop: it compares *completed* samples against the objective,
so it always moves after the request that missed it, and it probes one bucket at
a time. `VLLM_ASCEND_PD_CONTROLLER=predictive` replaces both properties with one
model and one argmax over the captured buckets:

```
tokens_ahead = queue_tokens + inflight * batch_tokens
TTFT_pred(c) = tokens_ahead / (rate_per_core * c) + prefill_step_ms
TBT_pred(c)  = (a + b * running) / (total - c) ** elasticity
```

`rate_per_core` is an EWMA of `tokens / (device_ms * cores)`; `(a, b)` is a
least-squares fit of the recent step time against the running batch. The choice
rule is a constraint solve, not a nudge:

| Predictions | Action | `last_reason` |
| --- | --- | --- |
| at least one bucket keeps both ratios <= 1 | take the **largest** such `c` (decode keeps only what its SLO needs) | `slo_predict` |
| no bucket fits | minimise the worst ratio | `slo_stuck` when that ratio still exceeds `1 + slo_deadband` |

Consequences worth knowing:

* **No probing.** All buckets are scored every tick, so a step change in load
  produces a step change in split instead of a bucket-per-tick crawl; the rate
  limit is deliberately bypassed (`allow_bucket_jump`). Hysteresis still stops
  churn at the boundary.
* **Decode elasticity is a measured fact, not an assumption.** `b ~ 0` means
  decode steps are weight-bandwidth-bound, so extra cores buy nothing and the
  planner stops feeding them; `b` large means compute-bound and cores do help.
  The exponent is `PD_DECODE_CORE_ELASTICITY` (default `0.5`), the honest middle
  between "linear" and "useless".
* **Cold start is safe.** Until the models have `min_samples` observations the
  controller defers to the incremental SLO policy, so the first seconds of a
  deployment behave exactly like `slo`.
* **TTFT prediction is about the tail of the queue**, i.e. the request that just
  arrived. A backlog that already blows the SLO cannot be fixed by cores; that
  surfaces as `slo_stuck`, and the fix is admission control.

## Integration contract

`EngineCore` (or its Ascend subclass) does three things and then stays out of
the way:

1. Build the Prefill/Decode schedulers instead of one: pass
   `PrefillScheduler` as `scheduler_config.scheduler_cls` (same mechanism as
   `vllm_ascend/core/recompute_scheduler.py`), and after the worker has loaded
   the model call

   ```python
   from vllm_ascend.core.pd.assembly import build_engine

   self._pd = build_engine(worker, self.scheduler)   # scheduler -> decode is cloned
   ```

   `build_engine` takes the live prefill scheduler instead of `(vllm_config,
   kv_cache_config)`: vLLM decides the constructor argument list
   (`kv_cache_config`, `structured_output_manager`, ...) and it moves between
   releases. The engine core already holds it, and the decode scheduler is
   cloned from the exact arguments recorded in `PDPhaseScheduler.__init__`, so
   nothing here has to guess a signature.

2. Route requests: `self._pd.add_request(request)` in `add_request`,
   `self._pd.abort_request(req_id)` in `abort_requests`. The prefill core's
   scheduler is the one the engine already built, so KV-block accounting,
   prefix caching and structured output keep working unchanged.

3. Drain outputs each iteration instead of calling `schedule()`/`execute_model()`
   yourself: both cores already ran them and pushed finished `ModelRunnerOutput`
   onto the engine's output queue via `scheduler.process_outputs()`.

Everything else in the engine core loop — request queues, RPC, stats — is
untouched. The two cores' threads keep the device busy even while the host loop
is idle, which is what makes the overlap real rather than cooperative.

## Constraints (enforced, not advisory)

- `pipeline_parallel_size == 1`.
- Speculative decoding / MTP off (`pd_phase._check_supported` raises).
- One model per process; the design does not try to split two *models*.
- `max_num_batched_tokens` becomes two budgets: `prefill_token_budget` and
  `decode_token_budget` (both default to the original value).
- Graph capture must run inside the phase's own memory pool
  (`pd_phase.phase_memory_pool`), otherwise a workspace sized for one budget is
  reused under another.
- The block-dim clamp assumes tiling runs on the thread that enqueues the kernel
  (true for the eager path and for graph capture). If a launch path moves tiling
  to a worker thread, the budget has to travel with the launch instead of in
  thread-local storage — verify with `torch.ops._C_ascend.get_pd_cores()` inside
  a tiling function before trusting a build.

## Integration status (read this before trusting a build)

Verified against this repository's vLLM API surface:

| Point | Source of truth | State |
| --- | --- | --- |
| `schedule(throttle_prefills=False)` | `patch_balance_schedule.py:151` | fixed: flag forwarded |
| `update_from_output(SchedulerOutput, ModelRunnerOutput)` | `recompute_scheduler.py:1164` | fixed: takes the runner output |
| `execute_model` / `sample_tokens` split | `worker.py:1008/1066` | fixed: second stage called when the forward returns `None` |
| `AsyncOutput.get_output(block=...)` | `worker.py:1066` note | fixed: flag forwarded, never defaulted to blocking |
| `scheduler_cls` is a fully-qualified string | `platform.py:2480` | fixed: constructors are cloned, not re-called |
| `init_asecnd_model_state(cfg, model, cache, device)` | `model_states/__init__.py:39` | matches |
| `AscendRequestState` / `AscendInputBuffers` signatures | `states.py:27`, `input_batch.py:49` | matches |
| Phase switch lock scope | this design | fixed: lock spans the whole enqueue |

Still **not** wired, and none of it can be exercised on a machine without
torch/CANN — each item names the check that settles it:

1. **EngineCore loop takeover.** Nothing calls `build_engine` yet. The loop must
   stop calling `schedule()`/`execute_model()` and instead drain
   `scheduler.process_outputs()` results from the cores. Hook point:
   `patch_engine_core.py` (the same `run_engine_core` swap the repo already uses)
   plus an `EngineCoreProc` subclass; check that `step()` no longer schedules.
2. **`Request.num_computed_tokens` on re-admit.** `DecodeScheduler.admit_handoff`
   sets it to the prompt length and calls `add_request`. Verify by reading
   `Scheduler.add_request` in the installed vLLM that it does not reset the
   counter; if it does, pass the value through the waiting queue instead.
3. **Captured graph buckets.** `blockDim` is frozen into each task descriptor, so
   each `core_buckets` value needs its own capture and its own
   `phase_memory_pool` tag. Today only the eager path honours the split.
4. **Model-state rebinding.** `model_runner` captures references to
   `self.req_states` at init (`model_runner.py:623` binds
   `_offload_live_req_ids = self.req_states.req_id_to_index`). Swapping the
   attribute does not update those aliases; each captured reference needs an
   audit, or the bundle must restore them too.
5. **`pd_quota.h` thread-local across DSOs.** `inline thread_local` is one copy
   per shared object (`op_host_aclnn*` vs `vllm_ascend_C`), so the clamp can
   silently read 0. Fix: `extern` declaration + one definition +
   `libpd_quota.so` linked by both; verify with `nm -D`.
6. **Two managers, one pool.** Decode's scheduler is constructed normally and its
   own `KVCacheManager` is then discarded. Confirm the discarded one holds no
   device memory (it is host bookkeeping only) before shipping.

## Tests

```
python3 -m unittest discover -s tests/ut/core/pd -p "test_*.py" -v
```

No torch/NPU needed: the pure-logic layers (config, quota quantisation, handoff
queue, controller, cores, engine) are exercised with fakes.
