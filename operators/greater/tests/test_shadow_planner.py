#!/usr/bin/env python3
"""Regression tests for the read-only Greater shadow planner."""

from __future__ import annotations

import csv
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from operators.greater.shadow_planner import (
    ROW_EXECUTOR,
    ShadowPolicy,
    UB_FLAT_EXECUTOR,
    _period_chunk_histogram,
    analyze_int32_shadow_layout,
    evaluate_shadow_policy,
    shadow_tile_candidates,
)
from operators.greater.pattern_model import (
    derive_inner_run,
    inner_run_cursor_chunks,
)


class ShadowPlannerTests(unittest.TestCase):
    def test_period_chunk_histogram_matches_exact_cursor_chunks(self) -> None:
        generator = random.Random(910)
        for _ in range(500):
            period_rows = generator.randint(2, 128)
            outer_rows = generator.randint(1, 128)
            total_rows = outer_rows * period_rows
            row_begin = generator.randint(0, total_rows)
            row_end = generator.randint(row_begin, total_rows)
            metadata = derive_inner_run(
                (outer_rows, period_rows, 64),
                (outer_rows, 1, 64),
            )
            assert metadata is not None

            exact: dict[int, int] = {}
            for chunk in inner_run_cursor_chunks(
                metadata, row_begin, row_end
            ):
                exact[chunk.row_count] = (
                    exact.get(chunk.row_count, 0) + 1
                )

            self.assertEqual(
                _period_chunk_histogram(
                    row_begin, row_end, period_rows
                ),
                exact,
            )

    def test_tile_space_is_finite_and_keeps_semantic_boundaries(self) -> None:
        self.assertEqual(shadow_tile_candidates(100), (64, 128))
        self.assertEqual(
            shadow_tile_candidates(9001),
            (64, 128, 256, 512, 1024, 2048, 4096),
        )

    def test_known_period_limited_layout_keeps_current_policy_pareto(self) -> None:
        report = analyze_int32_shadow_layout(
            (2024, 30, 100),
            (2024, 1, 100),
        )

        self.assertTrue(report["eligible"])
        self.assertEqual(
            report["current_policy_id"],
            f"{UB_FLAT_EXECUTOR}:tile=128:batch=30:cores=40",
        )
        self.assertTrue(report["current_policy_pareto"])
        self.assertEqual(report["current_policy_dominated_by"], [])
        self.assertEqual(report["risk_flags"], [])
        current = report["current"]
        self.assertEqual(current["coverage"]["fallback_rows"], 0)
        self.assertEqual(current["coverage"]["segment_count"], 1)
        self.assertGreater(
            current["coverage"]["batch_slot_utilization"], 0.98
        )

    def test_boundary_split_is_visible_without_losing_coverage(self) -> None:
        report = analyze_int32_shadow_layout(
            (41, 3, 100),
            (41, 1, 100),
        )

        current = report["current"]
        coverage = current["coverage"]
        self.assertTrue(coverage["coverage_exact"])
        self.assertEqual(coverage["period_chunk_count"], 43)
        self.assertEqual(coverage["singleton_chunk_count"], 2)
        self.assertEqual(coverage["fallback_rows"], 2)
        self.assertEqual(
            coverage["fast_path_rows"] + coverage["fallback_rows"],
            coverage["row_count"],
        )

    def test_long_run_selects_calibrated_tile_batch_tradeoff(self) -> None:
        report = analyze_int32_shadow_layout(
            (80, 8, 9001),
            (80, 1, 9001),
        )

        self.assertTrue(report["current_policy_pareto"])
        self.assertEqual(
            report["current_policy_id"],
            f"{UB_FLAT_EXECUTOR}:tile=2048:batch=4:cores=40",
        )
        self.assertEqual(report["current_policy_dominated_by"], [])
        current = report["current"]
        legacy = next(
            candidate
            for candidate in report["candidates"]
            if candidate["policy_id"]
            == f"{UB_FLAT_EXECUTOR}:tile=4096:batch=2:cores=40"
        )
        self.assertEqual(current["coverage"]["segment_count"], 5)
        self.assertEqual(legacy["coverage"]["segment_count"], 3)
        self.assertEqual(
            current["cost"]["mte2_calls"],
            legacy["cost"]["mte2_calls"],
        )
        self.assertLess(
            current["cost"]["mte3_calls"],
            legacy["cost"]["mte3_calls"],
        )
        self.assertLess(
            current["cost"]["six_stage_chains"],
            legacy["cost"]["six_stage_chains"],
        )

    def test_non_key9_layout_is_outside_first_shadow_scope(self) -> None:
        report = analyze_int32_shadow_layout(
            (1, 3, 100),
            (1, 1, 100),
        )

        self.assertFalse(report["eligible"])
        self.assertIn("current-key-not-9", report["rejection_reasons"])
        self.assertEqual(report["candidate_count"], 0)
        self.assertNotIn("current", report)

    def test_batch_one_uses_the_real_row_executor(self) -> None:
        report = analyze_int32_shadow_layout(
            (2, 1, 4096),
            (2, 16, 4096),
        )

        self.assertTrue(report["eligible"])
        self.assertEqual(
            report["current_policy_id"],
            f"{ROW_EXECUTOR}:tile=4096:batch=1:cores=32",
        )
        self.assertTrue(report["current"]["legal"])
        self.assertEqual(report["current"]["coverage"]["rowwise_rows"], 32)

    def test_legality_rejects_unaligned_and_over_budget_policy(self) -> None:
        metadata = derive_inner_run((80, 8, 9001), (80, 1, 9001))
        assert metadata is not None
        candidate = evaluate_shadow_policy(
            metadata,
            ShadowPolicy(
                executor=UB_FLAT_EXECUTOR,
                tile_length=4095,
                batch_rows=8,
                block_dim=40,
            ),
            ub_bytes=192 * 1024,
        )

        self.assertFalse(candidate["legal"])
        self.assertIn(
            "tile-not-vector-aligned", candidate["rejection_reasons"]
        )
        self.assertIn("ub-budget", candidate["rejection_reasons"])

    def test_operand_orientation_has_identical_policy_geometry(self) -> None:
        reuse_other = analyze_int32_shadow_layout(
            (80, 8, 9001),
            (80, 1, 9001),
        )
        reuse_self = analyze_int32_shadow_layout(
            (80, 1, 9001),
            (80, 8, 9001),
        )

        ignored = {"self_shape", "other_shape", "normalized_runs"}
        self.assertEqual(
            {
                key: value
                for key, value in reuse_other.items()
                if key not in ignored
            },
            {
                key: value
                for key, value in reuse_self.items()
                if key not in ignored
            },
        )

    def test_seeded_legal_layouts_keep_finite_exact_candidate_space(self) -> None:
        generator = random.Random(910)
        run_values = (17, 64, 100, 128, 2048, 3000, 4097, 9001)
        for _ in range(24):
            outer = generator.randint(2, 96)
            period = generator.randint(2, 100)
            run = generator.choice(run_values)
            if generator.randrange(2):
                self_shape = (outer, period, run)
                other_shape = (outer, 1, run)
            else:
                self_shape = (outer, 1, run)
                other_shape = (outer, period, run)

            report = analyze_int32_shadow_layout(self_shape, other_shape)
            self.assertTrue(report["eligible"])
            self.assertGreater(report["candidate_count"], 0)
            self.assertLess(report["candidate_count"], 100)
            self.assertTrue(report["current"]["coverage"]["coverage_exact"])
            for candidate in report["candidates"]:
                if candidate["legal"]:
                    self.assertTrue(
                        candidate["coverage"]["coverage_exact"]
                    )

    def test_suite_writes_compact_json_and_complete_csv(self) -> None:
        repo_root = Path(__file__).resolve().parents[3]
        script = repo_root / "scripts/report-greater-shadow-layout-suite.py"
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary) / "suite"
            completed = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--output-dir",
                    str(output_dir),
                    "--outer-values",
                    "1,80",
                    "--period-values",
                    "8",
                    "--run-values",
                    "100,9001",
                    "--top",
                    "2",
                ],
                cwd=repo_root,
                check=True,
                capture_output=True,
                text=True,
            )

            self.assertIn("layouts=8", completed.stdout)
            with (output_dir / "shadow-layouts.csv").open(
                newline="", encoding="utf-8"
            ) as file:
                layouts = list(csv.DictReader(file))
            with (output_dir / "shadow-candidates.csv").open(
                newline="", encoding="utf-8"
            ) as file:
                candidates = list(csv.DictReader(file))
            reports = json.loads(
                (output_dir / "shadow-layout-suite.json").read_text(
                    encoding="utf-8"
                )
            )

            self.assertEqual(len(layouts), 8)
            self.assertGreater(len(candidates), 0)
            self.assertEqual(len(reports), 8)
            for item in reports:
                self.assertNotIn("candidates", item["report"])
                self.assertIn("pareto_candidates", item["report"])


if __name__ == "__main__":
    unittest.main()
