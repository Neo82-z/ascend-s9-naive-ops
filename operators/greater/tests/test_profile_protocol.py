from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from profile_protocol import (
    run_sampled_launches,
    run_timed_launches,
    run_validated_single_launch,
    run_validated_timed_launches,
)


class ProfileProtocolTest(unittest.TestCase):
    def test_single_launch_profile_launches_and_validates_once(self) -> None:
        events: list[tuple[object, ...]] = []
        launches = 0

        def operation() -> int:
            nonlocal launches
            launches += 1
            events.append(("launch", launches))
            return launches

        correctness_result, _ = run_validated_single_launch(
            operation,
            lambda: events.append(("synchronize",)),
            lambda result: events.append(("validate", result)),
        )

        self.assertEqual(correctness_result, 1)
        self.assertEqual(
            events,
            [("launch", 1), ("synchronize",), ("validate", 1)],
        )

    def test_batched_protocol_keeps_validation_and_warmups_separate(self) -> None:
        events: list[tuple[object, ...]] = []
        launches = 0

        def operation() -> int:
            nonlocal launches
            launches += 1
            events.append(("launch", launches))
            return launches

        result, _ = run_validated_timed_launches(
            operation,
            lambda: events.append(("synchronize",)),
            lambda value: events.append(("validate", value)),
            warmup=2,
            iterations=3,
        )

        self.assertEqual(result, 1)
        self.assertEqual(launches, 6)
        self.assertEqual(events[1:3], [("synchronize",), ("validate", 1)])

    def test_timed_protocol_rejects_invalid_counts(self) -> None:
        events: list[tuple[object, ...]] = []

        with self.assertRaisesRegex(ValueError, "warmup"):
            run_timed_launches(
                lambda: events.append(("launch",)),
                lambda: None,
                warmup=-1,
                iterations=1,
            )
        self.assertEqual(events, [])

    def test_sampled_protocol_synchronizes_every_measured_launch(self) -> None:
        events: list[str] = []

        samples = run_sampled_launches(
            lambda: events.append("launch"),
            lambda: events.append("synchronize"),
            warmup=2,
            iterations=3,
        )

        self.assertEqual(len(samples), 3)
        self.assertEqual(
            events,
            [
                "launch",
                "launch",
                "synchronize",
                "launch",
                "synchronize",
                "launch",
                "synchronize",
                "launch",
                "synchronize",
            ],
        )


if __name__ == "__main__":
    unittest.main()
