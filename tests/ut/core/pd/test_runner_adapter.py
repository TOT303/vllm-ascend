# SPDX-License-Identifier: Apache-2.0
"""Adapter-level tests: concurrent phase state isolation."""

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


class PhaseIsolationTest(unittest.TestCase):
    """Each phase sees only its own bundle, from any thread, without a lock."""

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
        entered = threading.Barrier(2)

        def worker(phase: str) -> None:
            with switcher.activate(phase):
                log.append((phase, "enter", runner.req_states))
                # Both threads must be able to sit inside the activated block
                # at the same time (a lock would deadlock here).
                entered.wait(timeout=5.0)
                log.append((phase, "exit", runner.req_states))

        threads = [threading.Thread(target=worker, args=(side,)) for side in (PREFILL, DECODE)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(len(log), 4)
        for phase, _, value in log:
            self.assertEqual(value, phase)
        self.assertEqual(runner.req_states, "base")

    def test_writes_inside_phase_stay_in_the_bundle(self) -> None:
        runner = _RunnerState()
        switcher = PhaseSwitcher(
            runner,
            {
                PREFILL: PhaseBundle(phase=PREFILL, attributes={"req_states": "prefill"}),
                DECODE: PhaseBundle(phase=DECODE, attributes={"req_states": "decode"}),
            },
        )
        with switcher.activate(DECODE):
            runner.req_states = "decode-step"
            self.assertEqual(runner.req_states, "decode-step")
            with switcher.activate(PREFILL):
                self.assertEqual(runner.req_states, "prefill")
                runner.req_states = "prefill-step"
            self.assertEqual(runner.req_states, "decode-step")
        # Outside any activation the runner's own attribute is untouched.
        self.assertEqual(runner.req_states, "base")
        with switcher.activate(DECODE):
            self.assertEqual(runner.req_states, "decode-step")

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
                self.assertEqual(runner.scratch, 7)
                raise RuntimeError("forward failed")
        self.assertEqual(runner.req_states, "base")
        self.assertFalse(hasattr(runner, "scratch"))

    def test_inactive_thread_uses_runner_attributes(self) -> None:
        runner = _RunnerState()
        runner.input_buffers = "original"
        switcher = PhaseSwitcher(
            runner, {PREFILL: PhaseBundle(phase=PREFILL, attributes={"input_buffers": "prefill"})}
        )
        seen = []
        ready = threading.Event()

        def held() -> None:
            with switcher.activate(PREFILL):
                ready.set()
                time.sleep(0.05)

        thread = threading.Thread(target=held)
        thread.start()
        ready.wait(timeout=5.0)
        # No activation on this thread: the plain runner attribute is visible.
        seen.append(runner.input_buffers)
        thread.join()
        self.assertEqual(seen, ["original"])
        self.assertEqual(runner.input_buffers, "original")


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