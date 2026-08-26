#!/usr/bin/env python3
"""Regression tests for the Host-only Greater layout-policy reporter."""

from __future__ import annotations

import itertools
import math
import random
import unittest

from operators.greater.pattern_model import (
    broadcast_metadata,
    build_pattern_report,
    general_broadcast_cursor_offsets,
)


class PatternModelTests(unittest.TestCase):
    def test_general_cursor_matches_direct_nd_addressing(self) -> None:
        rng = random.Random(20260824)
        for _ in range(500):
            rank = rng.randint(1, 8)
            output = tuple(rng.choice((1, 2, 3, 5)) for _ in range(rank))
            self_shape = tuple(
                extent if rng.choice((False, True)) else 1
                for extent in output
            )
            other_shape = tuple(
                extent if rng.choice((False, True)) else 1
                for extent in output
            )
            output_shape, self_stride, other_stride = broadcast_metadata(
                self_shape, other_shape
            )
            total = math.prod(output_shape)
            begin = rng.randrange(total)
            count = rng.randint(1, total - begin)

            expected = []
            for linear in range(begin, begin + count):
                remaining = linear
                self_offset = 0
                other_offset = 0
                for index in range(rank - 1, -1, -1):
                    coordinate = remaining % output_shape[index]
                    remaining //= output_shape[index]
                    self_offset += coordinate * self_stride[index]
                    other_offset += coordinate * other_stride[index]
                expected.append((self_offset, other_offset))

            self.assertEqual(
                general_broadcast_cursor_offsets(
                    self_shape,
                    other_shape,
                    output_begin=begin,
                    count=count,
                ),
                tuple(expected),
            )

    def test_nonempty_dense_broadcasts_do_not_select_general(self) -> None:
        shapes = [()]
        for rank in range(1, 5):
            shapes.extend(itertools.product((1, 2, 3), repeat=rank))

        legal_pairs = 0
        for self_shape in shapes:
            for other_shape in shapes:
                try:
                    report = build_pattern_report(
                        tuple(self_shape), tuple(other_shape), "float32"
                    )
                except ValueError:
                    continue
                if report["total_length"] == 0:
                    continue
                legal_pairs += 1
                self.assertNotEqual(report["tiling_key"], 4)
                self.assertEqual(
                    report["general_fallback"]["reason"],
                    "classified-fast-path",
                )

        self.assertGreater(legal_pairs, 1000)

    def test_empty_broadcast_general_path_has_no_device_work(self) -> None:
        report = build_pattern_report((0, 3), (1, 3), "float32")

        self.assertEqual(report["tiling_key"], 4)
        self.assertEqual(report["total_length"], 0)
        self.assertEqual(report["general_fallback"], {
            "selected": True,
            "nonempty": False,
            "reason": "empty-output-no-device-work",
        })

    def test_int32_ub_broadcast_report_explains_case2_like_batch(self) -> None:
        row_wise = build_pattern_report(
            (2024, 30, 100),
            (2024, 1, 100),
            "int32",
            int32_reused_row_batch_enabled=True,
            platform_ub_bytes=192 * 1024,
        )["int32_batch_analysis"]
        report = build_pattern_report(
            (2024, 30, 100),
            (2024, 1, 100),
            "int32",
            int32_reused_row_batch_enabled=True,
            int32_ub_broadcast_flat_enabled=True,
            platform_ub_bytes=192 * 1024,
        )

        analysis = report["int32_batch_analysis"]
        self.assertIsNotNone(analysis)
        assert analysis is not None and row_wise is not None
        self.assertEqual(report["tiling_key"], 9)
        self.assertEqual(report["current_policy"],
                         "INT32_UB_BROADCAST_FLAT")
        self.assertEqual(analysis["tile_length"], 128)
        self.assertEqual(analysis["period_row_count"], 30)
        self.assertEqual(analysis["min_rows_per_core"], 1518)
        self.assertEqual(analysis["ub_limit_rows"], 72)
        self.assertEqual(analysis["selected_batch_rows"], 30)
        self.assertEqual(analysis["limiting_factors"], ["periodRowCount"])
        self.assertEqual(analysis["selected_ub_bytes"], 82112)
        self.assertEqual(analysis["fast_path_row_ratio"], 1.0)
        self.assertGreater(analysis["full_batch_row_ratio"], 0.98)
        self.assertEqual(analysis["fallback_rows"], 0)
        self.assertEqual(row_wise["estimated_six_stage_chains"], 60720)
        self.assertEqual(analysis["estimated_six_stage_chains"], 2056)
        compact = report["int32_compact_batch_analysis"]
        assert compact is not None
        self.assertTrue(compact["eligible_for_micro_probe"])
        self.assertFalse(compact["production_eligible"])
        self.assertEqual(compact["padded_period_elements"], 3840)
        self.assertEqual(compact["logical_period_elements"], 3000)
        self.assertEqual(compact["compact_compute_elements"], 3008)
        self.assertEqual(compact["current_ub_bytes"], 82112)
        self.assertEqual(compact["compact_ub_bytes"], 64352)
        self.assertAlmostEqual(
            compact["compute_element_reduction_ratio"],
            0.21324110671936758,
        )
        self.assertEqual(
            compact["device_contract_risks"],
            ["broadcast-inner-bytes-not-32b-aligned"],
        )

    def test_int32_ub_broadcast_report_identifies_ub_limited_batch(self) -> None:
        report = build_pattern_report(
            (80, 8, 9001),
            (80, 1, 9001),
            "int32",
            int32_reused_row_batch_enabled=True,
            int32_ub_broadcast_flat_enabled=True,
            platform_ub_bytes=192 * 1024,
        )

        analysis = report["int32_batch_analysis"]
        assert analysis is not None
        self.assertEqual(report["tile_length"], 2048)
        self.assertEqual(analysis["segment_count"], 5)
        self.assertEqual(analysis["ub_limit_rows"], 4)
        self.assertEqual(analysis["selected_batch_rows"], 4)
        self.assertEqual(analysis["limiting_factors"], ["UB"])
        self.assertGreater(analysis["fast_path_row_ratio"], 0.99)
        self.assertIsNone(report["int32_compact_batch_analysis"])

    def test_int32_joint_tile_requires_strict_call_cost_improvement(self) -> None:
        common = {
            "available_cores": 40,
            "int32_reused_row_batch_enabled": True,
            "int32_ub_broadcast_flat_enabled": True,
            "int32_max_tile_elements": 0,
            "platform_ub_bytes": 192 * 1024,
        }
        for run_length in (2500, 3000, 4096, 8192):
            with self.subTest(run_length=run_length, selected=False):
                report = build_pattern_report(
                    (40, 30, run_length),
                    (40, 1, run_length),
                    "int32",
                    **common,
                )
                self.assertNotEqual(report["tile_length"], 2048)

        for run_length in (4097, 5000, 6144, 8193, 9001):
            with self.subTest(run_length=run_length, selected=True):
                report = build_pattern_report(
                    (40, 30, run_length),
                    (40, 1, run_length),
                    "int32",
                    **common,
                )
                self.assertEqual(report["tile_length"], 2048)

    def test_int32_report_exposes_core_limited_and_singleton_chunks(self) -> None:
        core_limited = build_pattern_report(
            (4, 20, 100),
            (4, 1, 100),
            "int32",
            int32_reused_row_batch_enabled=True,
            int32_ub_broadcast_flat_enabled=True,
        )["int32_batch_analysis"]
        assert core_limited is not None
        self.assertEqual(core_limited["min_rows_per_core"], 2)
        self.assertEqual(core_limited["selected_batch_rows"], 2)
        self.assertEqual(core_limited["limiting_factors"], ["minRowsPerCore"])

        split = build_pattern_report(
            (41, 3, 100),
            (41, 1, 100),
            "int32",
            int32_reused_row_batch_enabled=True,
            int32_ub_broadcast_flat_enabled=True,
        )["int32_batch_analysis"]
        assert split is not None
        self.assertEqual(split["selected_batch_rows"], 3)
        self.assertGreater(split["fallback_rows"], 0)
        self.assertLess(split["fast_path_row_ratio"], 1.0)
        self.assertEqual(
            split["fast_path_rows"] + split["fallback_rows"],
            split["row_count"],
        )

    def test_int32_coverage_details_partition_core_period_and_output(self) -> None:
        analysis = build_pattern_report(
            (41, 3, 100),
            (41, 1, 100),
            "int32",
            int32_reused_row_batch_enabled=True,
            int32_ub_broadcast_flat_enabled=True,
            int32_coverage_details_enabled=True,
        )["int32_batch_analysis"]
        assert analysis is not None

        self.assertEqual(analysis["coverage_detail_level"],
                         "core-period-segment")
        self.assertTrue(analysis["coverage_exact"])
        self.assertEqual(analysis["expected_output_elements"], 41 * 3 * 100)
        self.assertEqual(
            analysis["covered_output_elements"],
            analysis["expected_output_elements"],
        )
        self.assertEqual(analysis["period_chunk_size_histogram"], {
            "1": 2,
            "2": 2,
            "3": 39,
        })
        self.assertEqual(analysis["actual_batch_size_histogram"], {
            "2": 2,
            "3": 39,
        })
        self.assertEqual(analysis["core_boundary_fragment_chunk_count"], 4)
        self.assertEqual(analysis["core_boundary_fragment_rows"], 6)

        cores = analysis["core_coverage"]
        assert cores is not None
        self.assertEqual(len(cores), analysis["block_dim"])
        expected_row_begin = 0
        covered_elements = 0
        for core in cores:
            self.assertEqual(core["row_begin"], expected_row_begin)
            expected_chunk_begin = core["row_begin"]
            for chunk in core["period_chunks"]:
                self.assertEqual(chunk["row_begin"], expected_chunk_begin)
                expected_chunk_begin = chunk["row_end"]
                self.assertEqual(
                    sum(
                        segment["covered_output_elements"]
                        for segment in chunk["segments"]
                    ),
                    chunk["row_count"] * 100,
                )
            self.assertEqual(expected_chunk_begin, core["row_end"])
            expected_row_begin = core["row_end"]
            covered_elements += core["covered_output_elements"]

        self.assertEqual(expected_row_begin, analysis["row_count"])
        self.assertEqual(covered_elements,
                         analysis["expected_output_elements"])
        self.assertEqual(
            sum(core["mte2_calls"] for core in cores),
            analysis["estimated_fast_mte2_calls"]
            + analysis["estimated_fallback_mte2_calls"],
        )
        self.assertEqual(
            sum(core["mte3_calls"] for core in cores),
            analysis["estimated_mte3_calls"],
        )
        self.assertEqual(
            sum(core["ub_broadcast_calls"] for core in cores),
            analysis["estimated_ub_broadcast_calls"],
        )
        self.assertEqual(
            sum(core["six_stage_chains"] for core in cores),
            analysis["estimated_six_stage_chains"],
        )

    def test_int32_segment_coverage_exposes_long_run_tail(self) -> None:
        analysis = build_pattern_report(
            (80, 8, 9001),
            (80, 1, 9001),
            "int32",
            int32_reused_row_batch_enabled=True,
            int32_ub_broadcast_flat_enabled=True,
            int32_coverage_details_enabled=True,
        )["int32_batch_analysis"]
        assert analysis is not None

        segments = analysis["segment_coverage"]
        self.assertEqual(
            [segment["valid_length"] for segment in segments],
            [2048, 2048, 2048, 2048, 809],
        )
        self.assertEqual(
            [segment["segment_offset"] for segment in segments],
            [0, 2048, 4096, 6144, 8192],
        )
        self.assertEqual(
            sum(segment["covered_output_elements"] for segment in segments),
            analysis["expected_output_elements"],
        )
        self.assertEqual(
            sum(
                segment["estimated_fast_mte2_calls"]
                + segment["estimated_fallback_mte2_calls"]
                for segment in segments
            ),
            analysis["estimated_fast_mte2_calls"]
            + analysis["estimated_fallback_mte2_calls"],
        )
        self.assertEqual(
            sum(segment["estimated_mte3_calls"] for segment in segments),
            analysis["estimated_mte3_calls"],
        )
        self.assertEqual(analysis["core_boundary_fragment_chunk_count"], 0)

    def test_int32_coverage_details_are_opt_in(self) -> None:
        analysis = build_pattern_report(
            (41, 3, 100),
            (41, 1, 100),
            "int32",
            int32_reused_row_batch_enabled=True,
            int32_ub_broadcast_flat_enabled=True,
        )["int32_batch_analysis"]
        assert analysis is not None

        self.assertEqual(analysis["coverage_detail_level"], "aggregate")
        self.assertIsNone(analysis["core_coverage"])
        self.assertTrue(analysis["coverage_exact"])

    def test_int32_batch_report_is_operand_symmetric(self) -> None:
        common = {
            "int32_reused_row_batch_enabled": True,
            "int32_ub_broadcast_flat_enabled": True,
        }
        reuse_other = build_pattern_report(
            (2024, 30, 100), (2024, 1, 100), "int32", **common
        )["int32_batch_analysis"]
        reuse_self = build_pattern_report(
            (2024, 1, 100), (2024, 30, 100), "int32", **common
        )["int32_batch_analysis"]
        assert reuse_other is not None and reuse_self is not None
        ignored = {"reused_side", "changing_side"}
        self.assertEqual(
            {k: v for k, v in reuse_other.items() if k not in ignored},
            {k: v for k, v in reuse_self.items() if k not in ignored},
        )

    def test_cross_period_self_scalar_isolated_from_key9(self) -> None:
        baseline = build_pattern_report(
            (2024, 30, 1),
            (1, 30, 100),
            "float16",
            double_buffer_enabled=True,
        )
        candidate = build_pattern_report(
            (2024, 30, 1),
            (1, 30, 100),
            "float16",
            double_buffer_enabled=True,
            cross_scalar_period_enabled=True,
        )

        self.assertEqual(baseline["tiling_key"], 9)
        self.assertEqual(candidate["tiling_key"], 18)
        self.assertEqual(candidate["batch_rows"], 30)
        self.assertEqual(candidate["block_dim"], 40)
        self.assertEqual(candidate["cross_scalar_period_rejections"], [])
        self.assertEqual(candidate["current_cost"]["mte3_calls"], 2024)
        self.assertEqual(candidate["current_cost"]["vector_calls"], 60720)
        self.assertEqual(candidate["current_cost"]["scalar_element_loads"], 0)

    def test_cross_period_other_scalar_is_symmetric(self) -> None:
        report = build_pattern_report(
            (1, 30, 100),
            (2024, 30, 1),
            "float16",
            double_buffer_enabled=True,
            cross_scalar_period_enabled=True,
        )

        self.assertEqual(report["tiling_key"], 19)
        self.assertEqual(report["current_policy"],
                         "CROSS_PERIOD_OTHER_SCALAR")
        self.assertEqual(report["cross_scalar_period_rejections"], [])

    def test_cross_period_long_run_falls_back_on_ub_budget(self) -> None:
        report = build_pattern_report(
            (256, 8, 1),
            (1, 8, 3000),
            "float16",
            double_buffer_enabled=True,
            cross_scalar_period_enabled=True,
        )

        self.assertEqual(report["tiling_key"], 9)
        self.assertIn("ub-budget",
                      report["cross_scalar_period_rejections"])

    def test_cross_period_does_not_collapse_single_period_parallelism(self) -> None:
        report = build_pattern_report(
            (30, 1),
            (30, 100),
            "float16",
            double_buffer_enabled=True,
            cross_scalar_period_enabled=True,
        )

        self.assertEqual(report["tiling_key"], 9)
        self.assertIn(
            "per-core-cost-or-parallelism",
            report["cross_scalar_period_rejections"],
        )

    def test_unaligned_middle_axis_uses_padded_materialized_period(self) -> None:
        report = build_pattern_report(
            (2024, 30, 100),
            (2024, 1, 100),
            "float16",
            double_buffer_enabled=True,
        )

        self.assertEqual(report["raw_rank"], 3)
        self.assertEqual(report["normalized_run_count"], 3)
        self.assertEqual(
            [
                (run["state"], run["extent"])
                for run in report["broadcast_runs"]
            ],
            [("VV", 2024), ("VB", 30), ("VV", 100)],
        )
        self.assertEqual(report["tiling_key"], 11)
        self.assertEqual(
            report["candidate_policy"],
            "PADDED_MATERIALIZED_PERIOD_OTHER",
        )

        suffix_candidates = [
            candidate
            for candidate in report["candidate_costs"]
            if candidate["run_states"] == ["VB", "VV"]
        ]
        self.assertEqual(len(suffix_candidates), 1)
        candidate = suffix_candidates[0]
        self.assertTrue(candidate["eligible"])
        self.assertEqual(candidate["run_states"], ["VB", "VV"])
        self.assertEqual(candidate["tile_elements"], 3000)
        self.assertEqual(candidate["aligned_tile_elements"], 3840)
        self.assertEqual(candidate["materialized_unique_elements"], 100)
        self.assertTrue(candidate["uses_padded_rows"])
        self.assertEqual(candidate["padded_repeat_elements"], 128)
        self.assertEqual(candidate["work_units"], 2024)
        self.assertEqual(candidate["estimated_peak_ub_bytes"], 42720)

    def test_unaligned_middle_axis_operand_order_changes_padded_side(self) -> None:
        report = build_pattern_report(
            (2024, 1, 100),
            (2024, 30, 100),
            "float16",
            double_buffer_enabled=True,
        )

        self.assertEqual(
            [run["state"] for run in report["broadcast_runs"]],
            ["VV", "BV", "VV"],
        )
        self.assertEqual(report["tiling_key"], 10)
        self.assertEqual(
            report["candidate_policy"],
            "PADDED_MATERIALIZED_PERIOD_SELF",
        )

    def test_small_unaligned_repeat_uses_safe_padded_execution_tile(self) -> None:
        report = build_pattern_report(
            (32, 8, 17),
            (32, 1, 17),
            "float16",
            double_buffer_enabled=True,
        )

        self.assertEqual(
            report["candidate_policy"],
            "PADDED_MATERIALIZED_PERIOD_OTHER",
        )
        candidate = next(
            candidate
            for candidate in report["candidate_costs"]
            if candidate["eligible"]
        )
        self.assertEqual(candidate["tile_elements"], 8 * 17)
        self.assertEqual(candidate["padded_repeat_elements"], 128)
        self.assertEqual(candidate["execution_tile_elements"], 8 * 128)

        # Model the exact 2D MTE2/Vector/MTE3 layout contract: every valid GM
        # coordinate maps once to row*pitch+column, while no UB-only tail is
        # part of the packed output.
        valid_ub_offsets = {
            row * candidate["padded_repeat_elements"] + column
            for row in range(8)
            for column in range(17)
        }
        packed_output_offsets = {
            row * 17 + column
            for row in range(8)
            for column in range(17)
        }
        self.assertEqual(len(valid_ub_offsets), 8 * 17)
        self.assertEqual(packed_output_offsets, set(range(8 * 17)))
        self.assertLess(max(valid_ub_offsets),
                        candidate["execution_tile_elements"])

    def test_fp32_unaligned_period_can_fall_back_on_ub_budget(self) -> None:
        report = build_pattern_report(
            (2024, 30, 100),
            (2024, 1, 100),
            "float32",
            double_buffer_enabled=True,
        )

        self.assertEqual(
            report["candidate_policy"],
            "INNER_RUN_REUSED_OTHER_PIPELINE",
        )
        padded = next(
            candidate
            for candidate in report["candidate_costs"]
            if candidate["run_states"] == ["VB", "VV"]
        )
        self.assertTrue(padded["uses_padded_rows"])
        self.assertIn("ub-budget", padded["rejection_reasons"])

    def test_aligned_middle_axis_reports_materialized_period(self) -> None:
        report = build_pattern_report(
            (2024, 30, 96),
            (2024, 1, 96),
            "float16",
            double_buffer_enabled=True,
        )

        self.assertEqual(report["candidate_policy"],
                         "MATERIALIZED_PERIOD_OTHER")
        eligible = [
            candidate
            for candidate in report["candidate_costs"]
            if candidate["eligible"]
        ]
        self.assertEqual(len(eligible), 1)
        candidate = eligible[0]
        self.assertEqual(candidate["run_states"], ["VB", "VV"])
        self.assertEqual(candidate["tile_elements"], 2880)
        self.assertEqual(candidate["aligned_tile_elements"], 2944)
        self.assertEqual(candidate["materialized_unique_elements"], 96)
        self.assertFalse(candidate["uses_padded_rows"])
        self.assertEqual(candidate["padded_repeat_elements"], 0)
        self.assertEqual(candidate["work_units"], 2024)
    def test_repeat_alignment_is_dtype_dependent(self) -> None:
        fp16 = build_pattern_report(
            (2024, 30, 24),
            (2024, 1, 24),
            "float16",
            double_buffer_enabled=True,
        )
        fp32 = build_pattern_report(
            (2024, 30, 24),
            (2024, 1, 24),
            "float32",
            double_buffer_enabled=True,
        )

        self.assertEqual(
            fp16["candidate_policy"],
            "PADDED_MATERIALIZED_PERIOD_OTHER",
        )
        self.assertEqual(fp32["candidate_policy"],
                         "MATERIALIZED_PERIOD_OTHER")

    def test_small_repeat_factor_keeps_existing_inner_run(self) -> None:
        report = build_pattern_report(
            (2, 3, 17),
            (2, 1, 17),
            "float16",
            double_buffer_enabled=True,
        )

        self.assertEqual(report["candidate_policy"], "INNER_RUN_ROW_PERIOD")
        self.assertTrue(
            any(
                "insufficient-repeat-factor-benefit"
                in candidate["rejection_reasons"]
                for candidate in report["candidate_costs"]
            )
        )

    def test_scalar_strip_is_not_a_repeated_contiguous_block(self) -> None:
        report = build_pattern_report(
            (40, 13, 1),
            (1, 13, 17),
            "float16",
            double_buffer_enabled=True,
        )

        self.assertEqual(report["candidate_policy"], "INNER_RUN_ROW_PERIOD")
        self.assertFalse(
            any(
                candidate["eligible"]
                for candidate in report["candidate_costs"]
            )
        )

    def test_single_period_does_not_trade_away_parallelism(self) -> None:
        report = build_pattern_report(
            (2, 30, 100),
            (2, 1, 100),
            "float16",
            double_buffer_enabled=True,
        )

        self.assertNotEqual(
            report["candidate_policy"], "MATERIALIZED_PERIOD_OTHER"
        )
        self.assertTrue(
            any(
                "per-core-cost-or-parallelism"
                in candidate["rejection_reasons"]
                for candidate in report["candidate_costs"]
            )
        )

    def test_dense_rank_six_coalesces_to_one_run(self) -> None:
        shape = (2, 3, 4, 5, 100, 100)
        report = build_pattern_report(shape, shape, "float16")

        self.assertEqual(report["raw_rank"], 6)
        self.assertEqual(report["normalized_run_count"], 1)
        self.assertEqual(
            (report["broadcast_runs"][0]["state"],
             report["broadcast_runs"][0]["extent"]),
            ("VV", 1_200_000),
        )

    def test_rank_eight_alternating_keeps_eight_layout_runs(self) -> None:
        report = build_pattern_report(
            (2, 1, 2, 1, 2, 1, 2, 1),
            (1, 3, 1, 3, 1, 3, 1, 3),
            "float16",
        )

        self.assertEqual(report["raw_rank"], 8)
        self.assertEqual(report["normalized_run_count"], 8)
        self.assertEqual(
            [run["state"] for run in report["broadcast_runs"]],
            ["VB", "BV", "VB", "BV", "VB", "BV", "VB", "BV"],
        )

    def test_reporter_normalizes_rank_above_current_cpp_limit(self) -> None:
        shape = (2, 1, 1, 1, 1, 1, 1, 1, 1)
        report = build_pattern_report(shape, shape, "float16")

        self.assertEqual(report["raw_rank"], 9)
        self.assertEqual(report["normalized_run_count"], 1)
        self.assertFalse(report["current_cpp_rank_supported"])
        self.assertIsNone(report["tiling_key"])
        self.assertEqual(
            report["candidate_policy"], "FUTURE_NORMALIZED_CONTIGUOUS"
        )

    def test_scalar_strip_is_not_mislabeled_as_cheap_repeat_block(self) -> None:
        report = build_pattern_report(
            (2024, 30, 1),
            (1, 30, 100),
            "float16",
            double_buffer_enabled=True,
        )

        self.assertEqual(report["candidate_policy"], "INNER_RUN_ROW_PERIOD")
        self.assertEqual(len(report["candidate_costs"]), 1)
        self.assertIn(
            "materialization-too-fragmented",
            report["candidate_costs"][0]["rejection_reasons"],
        )


if __name__ == "__main__":
    unittest.main()
