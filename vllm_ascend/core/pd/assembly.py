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


def _verify_core_split() -> None:
    """Fail loudly when the AI Core split cannot reach operator tiling.

    A dead bridge is indistinguishable from a working one at runtime, because
    quota 0 is a legal value meaning "unlimited": the engine would schedule two
    phases, report splits, and both would quietly use all cores. Checking once at
    start-up turns that into a log line the operator can act on.
    """
    try:
        from vllm_ascend.core.pd.quota import verify_native

        ok = verify_native()
    except Exception:
        ok = None
    if ok is True:
        return

    from vllm.logger import logger

    if ok is None:
        logger.warning(
            "Concurrent P/D: the set_pd_cores custom op is not available, so operator tiling "
            "will not see the AI Core split. Rebuild the extension (csrc/common/pd_quota.cpp) "
            "and make sure vllm_ascend_C is imported before the first custom op runs."
        )
    else:
        logger.error(
            "Concurrent P/D: set_pd_cores did not round-trip, so the per-phase AI Core budget "
            "is not being applied. Both phases will run on all cores and the split controller "
            "will have no effect."
        )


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

    _verify_core_split()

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
