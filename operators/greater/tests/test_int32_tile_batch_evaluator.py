#!/usr/bin/env python3
"""Regression tests for the INT32 tile×batch A/B evaluator."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts/evaluate-greater-int32-tile-batch.py"
SPEC = importlib.util.spec_from_file_location("tile_batch_evaluator", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
evaluator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluator)


class Int32TileBatchEvaluatorTests(unittest.TestCase):
    @staticmethod
    def _identity(tile: int, experiment: str) -> dict[str, str]:
        values = {field: "same" for field in evaluator.IDENTITY_MATCH_FIELDS}
        values.update(
            {
                "experiment": experiment,
                "int32_max_tile_elements": str(tile),
                "core_cap": "40",
                "mte3_batch_rows": "8",
                "inner_run_double_buffer": "OFF",
                "int32_reused_row_batch": "ON",
                "int32_max_eq_compare": "ON",
                "int32_ub_broadcast_flat": "ON",
                "materialized_period": "OFF",
                "cross_scalar_period": "OFF",
                "save_kernel_temps": "OFF",
            }
        )
        return values

    @staticmethod
    def _rows(
        target_task: float,
        control_task: float,
        experiment: str,
    ) -> dict[str, dict[str, str]]:
        rows: dict[str, dict[str, str]] = {}
        for label in evaluator.TARGET_LABELS + evaluator.CONTROL_LABELS:
            task = target_task if label in evaluator.TARGET_LABELS else control_task
            row = {field: "same" for field in evaluator.SUMMARY_MATCH_FIELDS}
            row.update(
                {
                    "experiment": experiment,
                    "task_duration_us": str(task),
                    "aiv_core_spread_over_mean": "0.05",
                    "aiv_scalar_time_mean_us": "100",
                    "aiv_mte2_time_mean_us": "80",
                    "aiv_vec_time_mean_us": "60",
                    "aiv_mte3_time_mean_us": "40",
                }
            )
            rows[label] = row
        return rows

    def _evaluate(
        self,
        baseline_target: float = 100.0,
        candidate_target: float = 90.0,
        baseline_control: float = 20.0,
        candidate_control: float = 20.5,
    ) -> dict[str, object]:
        return evaluator.evaluate(
            self._rows(baseline_target, baseline_control, "baseline"),
            self._rows(candidate_target, candidate_control, "candidate"),
            self._identity(0, "baseline"),
            self._identity(2048, "candidate"),
            0.08,
            0.05,
            0.20,
        )

    def test_retain_requires_both_targets_and_controls(self) -> None:
        result = self._evaluate()
        self.assertTrue(result["retain_int32_tile_batch"])
        self.assertEqual(
            result["selected_int32_tile_batch_experiment"], "candidate"
        )

        result = self._evaluate(candidate_target=93.0)
        self.assertFalse(result["retain_int32_tile_batch"])
        self.assertEqual(
            result["selected_int32_tile_batch_experiment"], "baseline"
        )

        result = self._evaluate(candidate_control=21.1)
        self.assertFalse(result["retain_int32_tile_batch"])

    def test_build_identity_binds_only_intended_tile_difference(self) -> None:
        candidate = self._identity(2048, "candidate")
        candidate["hardware_fingerprint"] = "different"
        with self.assertRaisesRegex(ValueError, "build identity mismatch"):
            evaluator.evaluate(
                self._rows(100, 20, "baseline"),
                self._rows(90, 20, "candidate"),
                self._identity(0, "baseline"),
                candidate,
                0.08,
                0.05,
                0.20,
            )


if __name__ == "__main__":
    unittest.main()
