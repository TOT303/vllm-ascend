# SPDX-License-Identifier: Apache-2.0
"""One-call assembly of the concurrent-PD engine.

Everything the pieces need, in the order they need it::

    worker (ModelRunnerV2 + weights + KV tensors)
      -> prefill scheduler (built by the engine core, through scheduler_cls)
      -> decode scheduler    (cloned from it, same KV block space)
      -> two per-phase bundles + two streams      (VLLMPhaseRunner)
      -> PDEngineCore (two threads + control loop)

The prefill scheduler is built by the *engine core*, not here. vLLM decides how
to construct a ``Scheduler`` (``vllm_config``, ``kv_cache_config``,
``structured_output_manager``, ...) and the parameter list differs between
releases; re-creating it here would mean guessing it. Instead the engine core
installs :class:`~vllm_ascend.core.pd.scheduler.PrefillScheduler` through the
normal ``scheduler_cls`` path and hands it over; the decode scheduler is cloned
from the recorded constructor arguments, so both see the same configuration.
"""

from __future__ import annotations

from typing import Any, Optional

from vllm_ascend.core.pd.config import PDRuntimeConfig
from vllm_ascend.core.pd.engine import PDEngineCore
from vllm_ascend.core.pd.runner import VLLMPhaseRunner
from vllm_ascend.core.pd.scheduler import PDPhaseScheduler


def build_engine(
    worker: Any,
    prefill_scheduler: Any,
    cfg: Optional[PDRuntimeConfig] = None,
    *,
    vllm_config: Any = None,
    start: bool = True,
) -> PDEngineCore:
    """Build (and by default start) a :class:`PDEngineCore`.

    ``worker`` must already have loaded the model and allocated KV tensors, and
    ``prefill_scheduler`` must be the live scheduler the engine core created
    (an instance of :class:`PrefillScheduler`). Decode's scheduler is cloned
    from it so the two share one block space.
    """
    vllm_config = vllm_config or getattr(worker, "vllm_config", None)
    cfg = cfg or PDRuntimeConfig.from_vllm_config(vllm_config)
    if not cfg.enabled:
        raise ValueError("concurrent PD is disabled; run with VLLM_ASCEND_PD_ENABLED=1")

    if not isinstance(prefill_scheduler, PDPhaseScheduler):
        raise TypeError(
            "prefill_scheduler must be a PDPhaseScheduler (install "
            "vllm_ascend.core.pd.scheduler.PrefillScheduler via scheduler_cls first)"
        )
    prefill_scheduler.phase = "prefill"
    decode_scheduler = prefill_scheduler.spawn_decode()

    from vllm_ascend.worker.v2.pd_phase import build_phase_bundles

    runner = VLLMPhaseRunner(worker, cfg, build_phase_bundles)
    runner.initialize()

    engine = PDEngineCore(
        cfg=cfg,
        prefill_scheduler=prefill_scheduler,
        decode_scheduler=decode_scheduler,
        runner=runner,
        total_cores=cfg.total_cores,
    )
    if start:
        engine.start()
    return engine
