# SPDX-License-Identifier: Apache-2.0
"""Adapter-level tests: the two bugs that only show up under concurrency."""

from __future__ import annotations

import os
import sys
import threading
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pd_test_support  # noqa: E402,F401

from vllm_ascend.core.pd.handoff import DECODE, PREFILL  # noqa: E402
from vllm_ascend.core.pd.runner import PhaseBundle, PhaseSwitcher, _Handle  # noqa: E402


class _RunnerState:
    """Stands in for the model runner's mutable per-step buffers."""

    def __init__(self) -> None:
        self.req_states = "base"
        self.input_buffers = "base"


class _AsyncOutput:
    def __init__(self, ready: bool) -> None:
        self._ready = ready
        self.block_args = []

    def ready(self) -> bool:
        return self._ready

    def get_output(self, block: bool = True):
        self.block_args.append(block)
        if block:
            raise AssertionError("scheduling loop blocked on the device")
        return {"sampled": True}


class SwitchLockScopeTest(unittest.TestCase):
    """The switch must cover the whole host-side call, not just the swap."""

    def test_phases_never_observe_each_other_buffers(self) -> None:
        runner = _RunnerState()
        switcher = PhaseSwitcher(
            runner,
            {
                PREFILL: PhaseBundle(phase=PREFILL, attributes={"req_states": "prefill"}),
                DECODE: PhaseBundle(phase=DECODE, attributes={"req_states": "decode"}),
            },
        )
        log = []
        barrier = threading.Barrier(2)

        def worker(phase: str) -> None:
            barrier.wait()
            with switcher.activate(phase):
                # This is the window a second core used to be able to steal.
                log.append((phase, "enter", runner.req_states))
                time.sleep(0.05)
                log.append((phase, "exit", runner.req_states))

        threads = [threading.Thread(target=worker, args=(side,)) for side in (PREFILL, DECODE)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(len(log), 4)
        # A phase only ever sees its own buffers, and the two blocks never
        # interleave (first two entries are one phase's enter+exit).
        for phase, _, value in log:
            self.assertEqual(value, phase)
        self.assertEqual(log[0][0], log[1][0])

    def test_nested_activation_is_reentrant(self) -> None:
        runner = _RunnerState()
        switcher = PhaseSwitcher(runner, {PREFILL: PhaseBundle(phase=PREFILL, attributes={"req_states": "prefill"})})
        with switcher.activate(PREFILL):
            self.assertEqual(runner.req_states, "prefill")
            with switcher.activate(PREFILL):
                self.assertEqual(runner.req_states, "prefill")
            self.assertEqual(runner.req_states, "prefill")
        self.assertEqual(runner.req_states, "base")

    def test_state_is_restored_after_an_exception(self) -> None:
        runner = _RunnerState()
        switcher = PhaseSwitcher(
            runner, {DECODE: PhaseBundle(phase=DECODE, attributes={"req_states": "decode", "scratch": 7})}
        )
        with self.assertRaises(RuntimeError):
            with switcher.activate(DECODE):
                raise RuntimeError("forward failed")
        self.assertEqual(runner.req_states, "base")
        self.assertFalse(hasattr(runner, "scratch"))


class MirrorTest(unittest.TestCase):
    """Objects that cached a runner attribute must follow a reassignment."""

    class _Owner:
        def __init__(self, stream) -> None:
            self.update_stream = stream

    def _bundle(self, manager) -> PhaseBundle:
        return PhaseBundle(
            phase=PREFILL,
            attributes={"update_stream": "phase-stream"},
            mirror_owners=(lambda runner: manager,),
            mirrored_attributes=("update_stream",),
        )

    def test_cached_alias_follows_the_bundle(self) -> None:
        runner = _RunnerState()
        runner.update_stream = "shared"
        manager = self._Owner("shared")  # captured at construction, like the real one
        bundle = self._bundle(manager)

        previous = bundle.install(runner)
        self.assertEqual(runner.update_stream, "phase-stream")
        self.assertEqual(manager.update_stream, "phase-stream")

        bundle.restore(runner, previous)
        self.assertEqual(runner.update_stream, "shared")
        self.assertEqual(manager.update_stream, "shared")

    def test_unresolvable_owner_is_skipped(self) -> None:
        runner = _RunnerState()
        runner.update_stream = "shared"

        def boom(_runner):
            raise AttributeError("graph manager not created yet")

        bundle = PhaseBundle(
            phase=PREFILL,
            attributes={"update_stream": "phase-stream"},
            mirror_owners=(boom,),
            mirrored_attributes=("update_stream",),
        )
        previous = bundle.install(runner)
        self.assertEqual(runner.update_stream, "phase-stream")
        bundle.restore(runner, previous)
        self.assertEqual(runner.update_stream, "shared")

    def test_owner_without_the_attribute_gains_it(self) -> None:
        runner = _RunnerState()
        runner.update_stream = "shared"

        class Bare:
            pass

        bare = Bare()
        bundle = PhaseBundle(
            phase=DECODE,
            attributes={"update_stream": "decode-stream"},
            mirror_owners=(lambda _runner: bare,),
            mirrored_attributes=("update_stream",),
        )
        previous = bundle.install(runner)
        self.assertEqual(bare.update_stream, "decode-stream")
        bundle.restore(runner, previous)
        # Nothing to restore: the attribute did not exist before.
        self.assertFalse(hasattr(bare, "update_stream"))


class HandleTest(unittest.TestCase):
    """``get_output`` must forward ``block``; the default blocks the device."""

    def test_pending_output_is_not_resolved(self) -> None:
        output = _AsyncOutput(ready=False)
        handle = _Handle(output, done_event=None, started=None)
        self.assertIsNone(handle.get_output(block=False))
        self.assertEqual(output.block_args, [])

    def test_ready_output_is_resolved_without_blocking(self) -> None:
        output = _AsyncOutput(ready=True)
        handle = _Handle(output, done_event=None, started=None)
        resolved = handle.get_output(block=False)
        self.assertEqual(resolved, {"sampled": True})
        self.assertEqual(output.block_args, [False])

    def test_explicit_block_still_works(self) -> None:
        output = _AsyncOutput(ready=False)
        handle = _Handle(output, done_event=None, started=None)
        # A caller that explicitly asks to block is allowed through the guard.
        with self.assertRaises(AssertionError):
            handle.get_output(block=True)

    def test_plain_output_is_returned_as_is(self) -> None:
        handle = _Handle({"sampled": True}, done_event=None, started=None)
        self.assertEqual(handle.get_output(), {"sampled": True})


if __name__ == "__main__":
    unittest.main()
