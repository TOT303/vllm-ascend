# SPDX-License-Identifier: Apache-2.0
"""Two phase-restricted schedulers that share one KV cache manager.

vLLM's ``Scheduler`` owns the request queues *and* the block manager. Concurrent
PD needs them separated:

* each phase gets its own waiting/running queues and its own ``schedule()``, so
  the two loops never share a step;
* both phases must see the same block allocation, otherwise prefill's blocks
  would have to be copied into decode's pool.

The sharing rule that makes this safe: the ``KVCacheManager`` is a host-side
bookkeeping object created from ``KVCacheConfig``; device KV tensors are
allocated once by the worker from the same config. Handing decode the prefill
manager therefore shares the block space without allocating a second pool.

A request keeps its ``request_id`` across the handoff, so its block table entry
stays valid and decode simply becomes "a request whose ``num_computed_tokens``
already equals its prompt length".

The second scheduler is *cloned*, never re-constructed from a guessed signature:
``PDPhaseScheduler.__init__`` records the exact ``(args, kwargs)`` the engine
core passed, and :meth:`PDPhaseScheduler.spawn_decode` replays them. That keeps
this compatible with vLLM releases that add required constructor parameters
(``structured_output_manager`` is one such parameter) without this module having
to know about them.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from vllm.logger import logger
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request, RequestStatus

from vllm_ascend.core.pd.handoff import DECODE, PREFILL, HandoffItem


class PDPhaseScheduler(Scheduler):
    """A ``Scheduler`` that only ever sees one phase's requests."""

    phase = PREFILL

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        original_args, original_kwargs = args, kwargs
        # Each phase sizes its model-runner scratch buffers from its own token
        # budget (prefill_token_budget / decode_token_budget). The scheduler
        # must enforce the same cap, otherwise a large chunked-prefill batch
        # can exceed the prefill input buffers; the model then sees a truncated
        # query tensor while attention metadata still carries the full
        # actual_seq_lengths (FIA error: queryT < actualSeqLengths[-1]).
        try:
            vllm_config = args[0] if args else kwargs.get("vllm_config")
            if vllm_config is not None:
                from vllm_ascend.core.pd.config import PDRuntimeConfig

                cfg = PDRuntimeConfig.from_vllm_config(vllm_config)
                if cfg.enabled:
                    budget = int(cfg.prefill_token_budget if self.phase == PREFILL else cfg.decode_token_budget)
                    sched_cfg = copy.copy(vllm_config.scheduler_config)
                    cur_batched = int(sched_cfg.max_num_batched_tokens)
                    budget = max(1, min(budget, cur_batched))
                    sched_cfg.max_num_batched_tokens = budget
                    cur_scheduled = sched_cfg.max_num_scheduled_tokens
                    if cur_scheduled is None or int(cur_scheduled) > budget:
                        sched_cfg.max_num_scheduled_tokens = budget
                    phase_config = copy.copy(vllm_config)
                    phase_config.scheduler_config = sched_cfg
                    if args:
                        args = (phase_config, *args[1:])
                    else:
                        kwargs = dict(kwargs)
                        kwargs["vllm_config"] = phase_config
        except Exception:
            logger.exception("Concurrent PD: failed to apply per-phase scheduler token budget")
            args, kwargs = original_args, original_kwargs
        super().__init__(*args, **kwargs)
        # Replayed by spawn_decode(); see the module docstring. Keep the
        # unmodified config so DecodeScheduler applies its own budget.
        self._init_args: Tuple[Any, ...] = original_args
        self._init_kwargs: Dict[str, Any] = original_kwargs
        self._last_scheduler_output: Any = None
        self._awaiting_handoff: Dict[str, Request] = {}
        # Requests whose KV now belongs to decode. Prefill must not schedule
        # them again and must not free their blocks.
        self._handed_off: set = set()

    # -- construction ------------------------------------------------------
    def spawn_decode(self) -> "DecodeScheduler":
        """Build the decode scheduler over the *same* block space.

        Called by the engine core after it has created the prefill scheduler
        through the normal ``scheduler_cls`` path, so both see the same
        ``KVCacheConfig``, the same structured-output manager and the same
        ``include_finished_set`` / ``log_stats`` switches.
        """
        decode = DecodeScheduler(*self._init_args, **self._init_kwargs)
        # The second manager only holds host bookkeeping; keep exactly one.
        decode.kv_cache_manager = self.kv_cache_manager
        decode.block_pool = getattr(self, "block_pool", None)
        logger.info_once("Concurrent PD: prefill and decode schedulers share one KV block space.")
        return decode

    # -- phase interface used by the cores ---------------------------------
    def add_request(self, request: Request) -> None:
        super().add_request(request)
        if self.phase == PREFILL:
            self._awaiting_handoff[request.request_id] = request

    def schedule(self, throttle_prefills: bool = False) -> Any:
        # Mirror the upstream signature exactly: the engine core and the balance
        # patch both forward this flag, and dropping it turns a scheduling
        # tweak into a TypeError at the first throttled step.
        output = super().schedule(throttle_prefills)
        self._last_scheduler_output = output
        return output

    def has_work(self) -> bool:
        # Must count *every* scheduling queue, not just ``waiting``/``running``:
        # an adopted handoff already holds KV blocks, so vLLM routes it into
        # ``kv_holding_waiting``. Checking only ``waiting`` made the decode core
        # believe it was idle and never call schedule() for handed-off requests.
        return self.get_num_unfinished_requests() > 0

    def queue_tokens(self) -> int:
        """Remaining prompt tokens plus one step per running request."""
        num_running, num_waiting = self.get_request_counts()
        if self.phase == DECODE:
            # Each live request (running or queued, incl. kv-holding) needs a step.
            return num_running + num_waiting
        pending = 0
        for request in list(self.requests.values()):
            remaining = getattr(request, "num_prompt_tokens", 0) - getattr(request, "num_computed_tokens", 0)
            pending += max(int(remaining), 0)
        return pending

    def process_outputs(self, model_output: Any) -> Sequence[str]:
        """Fold a completed forward back in; return ids leaving this phase.

        ``model_output`` is the worker's ``ModelRunnerOutput`` (or its async
        wrapper already resolved), i.e. exactly what
        ``Scheduler.update_from_output`` expects.
        """
        scheduler_output = self._last_scheduler_output
        if scheduler_output is None:
            raise RuntimeError("process_outputs() called before schedule()")
        self._last_scheduler_output = None
        self.update_from_output(scheduler_output, model_output)
        if self.phase != PREFILL:
            return []
        return self._take_finished_prefills()

    # -- handoff -----------------------------------------------------------
    def handoff_item(self, req_id: str, first_token_id: Optional[int] = None) -> HandoffItem:
        """Describe a finished prompt for the decode core.

        Built here rather than in the core because the block ids live in the
        shared manager and the prompt length lives on the request — neither is
        present on ``ModelRunnerOutput``.
        """
        request = self.requests.get(req_id)
        prompt_tokens = int(getattr(request, "num_prompt_tokens", 0) or 0)
        return HandoffItem(
            req_id=req_id,
            block_ids=self.block_ids_of(req_id),
            num_prompt_tokens=prompt_tokens,
            first_token_id=first_token_id,
            payload=request,
        )

    def block_ids_of(self, req_id: str) -> Tuple[int, ...]:
        """Manager-granularity block ids currently held for ``req_id``."""
        manager = getattr(self, "kv_cache_manager", None)
        if manager is None:
            return ()
        try:
            blocks = manager.get_blocks(req_id)
        except Exception:  # unknown request, or an older manager API
            return ()
        raw = getattr(blocks, "blocks", blocks)
        ids: List[int] = []
        for block in raw or ():
            block_id = getattr(block, "block_id", block)
            if isinstance(block_id, int) and block_id != 0:
                ids.append(block_id)
        return tuple(ids)

    def _take_finished_prefills(self) -> List[str]:
        """Requests whose prompt is fully computed and that decode must adopt.

        A request whose prompt *is* its whole answer (``max_tokens`` reached on
        the last prompt step, or an ``ignore_eos``-style short generation) is
        already finished by ``update_from_output`` at this point: its blocks are
        back in the pool and it is gone from ``requests``. Handing it off would
        make decode re-run a step for it, and - because the pool may already have
        handed those blocks to somebody else - read another request's KV. The
        finished check therefore has to come before the handoff, not after.
        """
        done: List[str] = []
        for req_id, request in list(self._awaiting_handoff.items()):
            if request.num_computed_tokens < request.num_prompt_tokens:
                continue
            del self._awaiting_handoff[req_id]
            if not self._still_owned(req_id, request):
                continue
            done.append(req_id)
            self._detach(req_id, request)
        return done

    def _still_owned(self, req_id: str, request: Request) -> bool:
        """Whether this side still owns ``req_id`` after ``update_from_output``.

        The authoritative signal is membership: vLLM's ``_free_request`` pops the
        id out of ``requests`` when the request finishes or is aborted, and that
        is also what returns its blocks to the pool. The status check is a
        second, cheap guard for schedulers that defer the pop.
        """
        live = getattr(self, "requests", None)
        if isinstance(live, Mapping) and req_id not in live:
            return False
        finished = {
            getattr(RequestStatus, name)
            for name in ("FINISHED_ABORTED", "FINISHED_IGNORED", "FINISHED_LENGTH_CAPPED", "FINISHED_STOPPED")
            if hasattr(RequestStatus, name)
        }
        if getattr(request, "status", None) in finished:
            return False
        if req_id in self._handed_off:
            return False
        return True

    def _detach(self, req_id: str, request: Request) -> None:
        """Stop owning a request without freeing its KV.

        This is the same shape as the in-repo pause path
        (``dyntra_lb_scheduler._lb_pause_request``): flip the status, drop the
        request from the queues, and remember the id so a late finish or abort
        on this side is ignored. Skipping this step is what makes a request get
        scheduled by *both* cores in the same tick.
        """
        self._handed_off.add(req_id)
        running = getattr(self, "running", None)
        if running is not None:
            try:
                if request in running:
                    running.remove(request)
            except (ValueError, TypeError):
                pass
        try:
            request.status = RequestStatus.PREEMPTED
        except Exception:  # status is advisory for a request this side dropped
            pass

    def _free_request(self, request: Request, *args: Any, **kwargs: Any) -> Any:
        """Never return blocks that decode now owns."""
        if getattr(request, "request_id", None) in self._handed_off:
            return None
        return super()._free_request(request, *args, **kwargs)


class PrefillScheduler(PDPhaseScheduler):
    """Owns prompts until their last chunk has been computed."""

    phase = PREFILL

    def admit_handoff(self, item: HandoffItem) -> None:  # pragma: no cover - decode side only
        raise RuntimeError("prefill scheduler never admits handoffs")


class DecodeScheduler(PDPhaseScheduler):
    """Owns requests from their first decode step onwards."""

    phase = DECODE

    def add_request(self, request: Request) -> None:
        self._awaiting_handoff.pop(request.request_id, None)
        super().add_request(request)

    def admit_handoff(self, item: HandoffItem) -> None:
        """Adopt a request whose prompt is already in the shared KV cache."""
        request = item.payload
        if request is None:
            raise ValueError(f"handoff for {item.req_id!r} carries no request object")
        if item.req_id in self.requests:
            # A duplicate handoff would double-count the request and race its
            # blocks; drop it rather than corrupt the batch.
            return
        # The prompt is already computed and its blocks already live in the
        # shared manager, so decode starts where prefill stopped.
        request.num_computed_tokens = item.num_prompt_tokens
        # Prefill's ``_detach`` flipped this shared object to PREEMPTED to mark
        # "no longer owned by prefill". That status must not leak into decode:
        # vLLM routes a PREEMPTED request into ``deferred_waiting`` (a blocked
        # queue) instead of ``waiting``, so it would never be scheduled. This is a
        # fresh adoption, not a preemption resume -> present it as WAITING.
        request.status = RequestStatus.WAITING
        # Prefill's ``update_from_output`` already appended the sampled first
        # token to this same request object; appending ``first_token_id`` again
        # would duplicate it. Only fill it in if it is somehow missing.
        out_before = len(request.output_token_ids)
        computed_before = request.num_computed_tokens
        if item.first_token_id is not None and not request.output_token_ids:
            request.append_output_token_ids([item.first_token_id])
        logger.debug(
            "PD admit_handoff %s: item_prompt=%s first_tok=%s req_prompt=%s computed_before=%s out_before=%s out_after=%s",
            item.req_id, item.num_prompt_tokens, item.first_token_id,
            getattr(request, "num_prompt_tokens", None), computed_before,
            out_before, len(request.output_token_ids),
        )
        self.add_request(request)

    def _take_finished_prefills(self) -> List[str]:  # pragma: no cover - decode side only
        return []
