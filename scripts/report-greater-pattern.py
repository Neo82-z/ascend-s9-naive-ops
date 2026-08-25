#!/usr/bin/env python3
"""Print the canonical Greater stride pattern for one dense-ND shape pair."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from operators.greater.pattern_model import DTYPE_BYTES, build_pattern_report  # noqa: E402


def parse_shape(value: str) -> tuple[int, ...]:
    if value in ("", "scalar", "()"):
        return ()
    try:
        shape = tuple(int(item) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error
    if any(dimension < 0 for dimension in shape):
        raise argparse.ArgumentTypeError("shape dimensions must be non-negative")
    return shape


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-shape", required=True, type=parse_shape)
    parser.add_argument("--other-shape", required=True, type=parse_shape)
    parser.add_argument("--dtype", choices=DTYPE_BYTES, default="float16")
    parser.add_argument("--cores", type=int, default=40)
    parser.add_argument("--batch-rows", type=int, choices=(1, 4, 8), default=8)
    parser.add_argument("--double-buffer", action="store_true")
    parser.add_argument("--cross-scalar-period", action="store_true")
    parser.add_argument("--int32-row-batch", action="store_true")
    parser.add_argument("--int32-ub-broadcast-flat", action="store_true")
    parser.add_argument(
        "--int32-coverage-details",
        action="store_true",
        help=(
            "include the per-core, per-period-chunk, and per-segment "
            "INT32 coverage map in JSON output"
        ),
    )
    parser.add_argument(
        "--ub-kib",
        type=int,
        default=192,
        help="platform UB capacity used by the Host model (default: 192)",
    )
    parser.add_argument(
        "--format", choices=("json", "summary"), default="json"
    )
    return parser.parse_args()


def print_summary(report: dict) -> None:
    runs = " | ".join(
        f"{run['state']}:{run['extent']}"
        for run in report["broadcast_runs"]
    ) or "identity"
    print(
        f"raw_rank={report['raw_rank']} "
        f"normalized_run_count={report['normalized_run_count']}"
    )
    print(f"runs={runs}")
    print(
        f"current_key={report['tiling_key']} "
        f"current_policy={report['current_policy']}"
    )
    fallback = report["general_fallback"]
    print(
        "general_fallback="
        f"selected:{str(fallback['selected']).lower()},"
        f"nonempty:{str(fallback['nonempty']).lower()},"
        f"reason:{fallback['reason']}"
    )
    current = report["current_cost"]
    if current is not None:
        print(
            "current_cost="
            f"mte2_calls:{current['mte2_calls']},"
            f"vector_calls:{current['vector_calls']},"
            f"mte3_calls:{current['mte3_calls']},"
            f"mte2_bytes:{current['mte2_bytes']},"
            f"mte3_bytes:{current['mte3_bytes']},"
            f"work_units:{current['work_units']},"
            f"per_core:{current['work_units_per_core_min']}.."
            f"{current['work_units_per_core_max']}"
        )
    print(f"candidate_policy={report['candidate_policy']}")
    for candidate in report["candidate_costs"]:
        status = "eligible" if candidate["eligible"] else "rejected"
        print(
            f"candidate={candidate['policy']} status={status} "
            f"runs={','.join(candidate['run_states'])} "
            f"tile={candidate['tile_elements']} "
            f"mte2_calls={candidate['mte2_calls']} "
            f"vector_compare_calls={candidate['vector_compare_calls']} "
            f"vector_materialization_calls="
            f"{candidate['vector_materialization_calls']} "
            f"mte3_calls={candidate['mte3_calls']} "
            f"ub_materialization_bytes="
            f"{candidate['ub_materialization_bytes']} "
            f"peak_ub_bytes={candidate['estimated_peak_ub_bytes']} "
            f"work_units={candidate['work_units']} "
            f"per_core={candidate['work_units_per_core_min']}.."
            f"{candidate['work_units_per_core_max']} "
            f"rejections={','.join(candidate['rejection_reasons']) or 'none'}"
        )
    analysis = report["int32_batch_analysis"]
    if analysis is not None:
        print(
            "int32_batch_selection="
            f"tile:{analysis['tile_length']},"
            f"period:{analysis['period_row_count']},"
            f"min_rows_per_core:{analysis['min_rows_per_core']},"
            f"ub_limit:{analysis['ub_limit_rows']},"
            f"selected:{analysis['selected_batch_rows']},"
            f"limiter:{'+'.join(analysis['limiting_factors']) or 'gate'},"
            f"ub_bytes:{analysis['selected_ub_bytes']},"
            f"ub_headroom:{analysis['ub_headroom_bytes']}"
        )
        print(
            "int32_batch_coverage="
            f"fast_rows:{analysis['fast_path_rows']},"
            f"fallback_rows:{analysis['fallback_rows']},"
            f"fast_ratio:{analysis['fast_path_row_ratio']:.6f},"
            f"full_batch_ratio:{analysis['full_batch_row_ratio']:.6f},"
            f"mean_batch:{analysis['average_actual_batch_rows']:.3f},"
            f"slot_utilization:{analysis['batch_slot_utilization']:.6f},"
            f"chunk_rows:{analysis['period_chunk_rows_min']}.."
            f"{analysis['period_chunk_rows_max']},"
            f"rejections:{','.join(analysis['gate_rejections']) or 'none'}"
        )
        print(
            "int32_batch_partition="
            f"period_chunks:{analysis['period_chunk_count']},"
            f"full_period_chunks:{analysis['full_period_chunk_count']},"
            f"boundary_fragment_chunks:"
            f"{analysis['core_boundary_fragment_chunk_count']},"
            f"boundary_fragment_rows:"
            f"{analysis['core_boundary_fragment_rows']},"
            f"chunk_histogram:"
            f"{json.dumps(analysis['period_chunk_size_histogram'], sort_keys=True)},"
            f"batch_histogram:"
            f"{json.dumps(analysis['actual_batch_size_histogram'], sort_keys=True)},"
            f"coverage_exact:{str(analysis['coverage_exact']).lower()}"
        )
        for segment in analysis["segment_coverage"]:
            print(
                "int32_segment_coverage="
                f"segment:{segment['segment_index']},"
                f"offset:{segment['segment_offset']},"
                f"length:{segment['valid_length']},"
                f"elements:{segment['covered_output_elements']},"
                f"fast_rows:{segment['fast_path_rows']},"
                f"fallback_rows:{segment['fallback_rows']},"
                f"mte2_calls:"
                f"{segment['estimated_fast_mte2_calls'] + segment['estimated_fallback_mte2_calls']},"
                f"mte3_calls:{segment['estimated_mte3_calls']}"
            )
        if analysis["core_coverage"] is not None:
            for core in analysis["core_coverage"]:
                print(
                    "int32_core_coverage="
                    f"core:{core['block_index']},"
                    f"rows:{core['row_begin']}..{core['row_end']},"
                    f"chunks:{core['period_chunk_count']},"
                    f"chunk_histogram:"
                    f"{json.dumps(core['period_chunk_size_histogram'], sort_keys=True)},"
                    f"fast_rows:{core['fast_path_rows']},"
                    f"fallback_rows:{core['fallback_rows']},"
                    f"batches:{core['fast_batch_count']},"
                    f"batch_histogram:"
                    f"{json.dumps(core['actual_batch_size_histogram'], sort_keys=True)},"
                    f"work_units:{core['work_units']},"
                    f"mte2_calls:{core['mte2_calls']},"
                    f"broadcast_calls:{core['ub_broadcast_calls']},"
                    f"six_stage_chains:{core['six_stage_chains']},"
                    f"mte3_calls:{core['mte3_calls']},"
                    f"elements:{core['covered_output_elements']}"
                )

    compact = report["int32_compact_batch_analysis"]
    if compact is not None:
        print(
            "int32_compact_batch="
            f"probe:{str(compact['eligible_for_micro_probe']).lower()},"
            f"row:{compact['logical_row_elements']}->"
            f"{compact['padded_row_elements']},"
            f"period:{compact['logical_period_elements']}->"
            f"{compact['compact_compute_elements']},"
            f"full_period_ratio:{compact['full_period_row_ratio']:.6f},"
            f"compute_reduction:"
            f"{compact['compute_element_reduction_ratio']:.6f},"
            f"broadcast_reduction:"
            f"{compact['broadcast_element_reduction_ratio']:.6f},"
            f"ub_bytes:{compact['current_ub_bytes']}->"
            f"{compact['compact_ub_bytes']},"
            f"risks:{'+'.join(compact['device_contract_risks']) or 'none'},"
            f"rejections:{'+'.join(compact['rejection_reasons']) or 'none'}"
        )


def main() -> int:
    args = parse_args()
    if args.cores <= 0:
        raise SystemExit("--cores must be positive")
    if args.ub_kib < 0:
        raise SystemExit("--ub-kib must be non-negative")
    if args.int32_ub_broadcast_flat and not args.int32_row_batch:
        raise SystemExit(
            "--int32-ub-broadcast-flat requires --int32-row-batch"
        )
    if args.int32_coverage_details and not args.int32_row_batch:
        raise SystemExit(
            "--int32-coverage-details requires --int32-row-batch"
        )
    if args.int32_coverage_details and args.dtype != "int32":
        raise SystemExit(
            "--int32-coverage-details requires --dtype int32"
        )
    report = build_pattern_report(
        args.self_shape,
        args.other_shape,
        args.dtype,
        available_cores=args.cores,
        configured_batch_rows=args.batch_rows,
        double_buffer_enabled=args.double_buffer,
        cross_scalar_period_enabled=args.cross_scalar_period,
        int32_reused_row_batch_enabled=args.int32_row_batch,
        int32_ub_broadcast_flat_enabled=args.int32_ub_broadcast_flat,
        int32_coverage_details_enabled=args.int32_coverage_details,
        platform_ub_bytes=args.ub_kib * 1024,
    )
    if args.format == "summary":
        print_summary(report)
    else:
        print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
