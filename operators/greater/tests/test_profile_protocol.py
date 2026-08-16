from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from profile_protocol import run_timed_launches, run_validated_timed_launches


class FakeMstx:
    def __init__(self, events: list[tuple[object, ...]]) -> None:
        self.events = events
        self.active = False

    def range_start(self, name: str, stream) -> int:
        self.events.append(("range_start", name, stream))
        self.active = True
        return 17

    def range_end(self, range_id: int) -> None:
        self.events.append(("range_end", range_id))
        self.active = False


class ProfileProtocolTest(unittest.TestCase):
    def test_correctness_and_warmups_are_outside_selected_range(self) -> None:
        events: list[tuple[object, ...]] = []
        mstx = FakeMstx(events)
        launches = 0

        def operation() -> int:
            nonlocal launches
            launches += 1
            events.append(("launch", launches, mstx.active))
            return launches

        correctness_result, _ = run_validated_timed_launches(
            operation,
            lambda: events.append(("synchronize", mstx.active)),
            lambda result: events.append(("validate", result, mstx.active)),
            warmup=5,
            iterations=1,
            profile_range="ascend_s9_timed",
            mstx_module=mstx,
        )

        self.assertEqual(correctness_result, 1)
        launch_events = [event for event in events if event[0] == "launch"]
        self.assertEqual(len(launch_events), 7)
        self.assertTrue(all(not event[2] for event in launch_events[:6]))
        self.assertEqual(launch_events[6], ("launch", 7, True))
        self.assertIn(("validate", 1, False), events)

    def test_only_timed_launch_is_inside_mstx_range(self) -> None:
        events: list[tuple[object, ...]] = []
        mstx = FakeMstx(events)

        def operation() -> None:
            events.append(("launch", mstx.active))

        def synchronize() -> None:
            events.append(("synchronize", mstx.active))

        run_timed_launches(
            operation,
            synchronize,
            warmup=5,
            iterations=1,
            profile_range="ascend_s9_timed",
            mstx_module=mstx,
        )

        launches = [event for event in events if event[0] == "launch"]
        self.assertEqual(launches, [("launch", False)] * 5 + [("launch", True)])
        self.assertEqual(events[-1], ("range_end", 17))
        self.assertIn(("synchronize", False), events)
        self.assertIn(("synchronize", True), events)

    def test_range_is_closed_when_target_launch_fails(self) -> None:
        events: list[tuple[object, ...]] = []
        mstx = FakeMstx(events)

        def operation() -> None:
            events.append(("launch", mstx.active))
            if mstx.active:
                raise RuntimeError("target failed")

        with self.assertRaisesRegex(RuntimeError, "target failed"):
            run_timed_launches(
                operation,
                lambda: None,
                warmup=1,
                iterations=1,
                profile_range="ascend_s9_timed",
                mstx_module=mstx,
            )
        self.assertEqual(events[-1], ("range_end", 17))
        self.assertFalse(mstx.active)


if __name__ == "__main__":
    unittest.main()
