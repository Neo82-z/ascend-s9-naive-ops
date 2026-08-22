#!/usr/bin/env python3
"""Enumerate Host-selected INT32 batch geometry for one-side-reused layouts."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from operators.greater.pattern_model import build_pattern_report  # noqa: E402


def parse_values(value: str) -> tuple[int, ...]:
    try:
        values = tuple(int(item) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error
    if not values or any(item <= 0 for item in values):
        raise argparse.ArgumentTypeError(
            "values must be a comma-separated list of positive integers"
        )
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--outer-values",
        type=parse_values,
        default=parse_values("1,2,8,40,80,2024"),
    )
    parser.add_argument(
        "--period-values",
        type=parse_values,
        default=parse_values("2,3,4,8,16,30,64,100"),
    )
    parser.add_argument(
        "--run-values",
        type=parse_values,
        default=parse_values("17,64,100,128,256,512,1024,2048,3000,4096"),
    )
    parser.add_argument("--cores", type=int, default=40)
    parser.add_argument("--ub-kib", type=int, default=192)
    parser.add_argument(
        "--orientation",
        choices=("reuse-self", "reuse-other", "both"),
        default="both",
    )
    parser.add_argument(
        "--max-numel",
        type=int,
        default=0,
        help="skip larger outputs; zero disables the limit",
    )
    return parser.parse_args()


CSV_FIELDS = (
    "orientation",
    "outer",
    "period_rows",
    "run_length",
    "total_length",
    "pattern",
    "tiling_key",
    "tile_length",
    "segment_count",
    "block_dim",
    "min_rows_per_core",
    "max_rows_per_core",
    "ub_limit_rows",
    "selected_batch_rows",
    "limiting_factors",
    "selected_ub_bytes",
    "ub_headroom_bytes",
    "fast_path_rows",
    "fallback_rows",
    "fast_path_row_ratio",
    "full_batch_row_ratio",
    "average_actual_batch_rows",
    "batch_slot_utilization",
    "period_chunk_rows_min",
    "period_chunk_rows_max",
    "period_chunk_size_histogram",
    "full_period_chunk_count",
    "core_boundary_fragment_chunk_count",
    "core_boundary_fragment_rows",
    "fast_batch_count",
    "actual_batch_size_histogram",
    "estimated_fast_mte2_calls",
    "estimated_fallback_mte2_calls",
    "estimated_ub_broadcast_calls",
    "estimated_six_stage_chains",
    "estimated_mte3_calls",
    "coverage_exact",
    "gate_rejections",
)


def shapes(
    orientation: str, outer: int, period: int, run: int
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if orientation == "reuse-self":
        return (outer, 1, run), (outer, period, run)
    return (outer, period, run), (outer, 1, run)


def main() -> int:
    args = parse_args()
    if args.cores <= 0:
        raise SystemExit("--cores must be positive")
    if args.ub_kib <= 0:
        raise SystemExit("--ub-kib must be positive")
    if args.max_numel < 0:
        raise SystemExit("--max-numel must be non-negative")
    args.output_dir.mkdir(parents=True, exist_ok=False)

    orientations = (
        ("reuse-self", "reuse-other")
        if args.orientation == "both"
        else (args.orientation,)
    )
    rows: list[dict[str, object]] = []
    reports: list[dict[str, object]] = []
    for orientation in orientations:
        for outer in args.outer_values:
            for period in args.period_values:
                for run in args.run_values:
                    total = outer * period * run
                    if args.max_numel and total > args.max_numel:
                        continue
                    self_shape, other_shape = shapes(
                        orientation, outer, period, run
                    )
                    report = build_pattern_report(
                        self_shape,
                        other_shape,
                        "int32",
                        available_cores=args.cores,
                        int32_reused_row_batch_enabled=True,
                        int32_ub_broadcast_flat_enabled=True,
                        platform_ub_bytes=args.ub_kib * 1024,
                    )
                    analysis = report["int32_batch_analysis"]
                    if analysis is None:
                        analysis = {
                            "segment_count": report["segment_count"],
                            "min_rows_per_core": 0,
                            "max_rows_per_core": 0,
                            "ub_limit_rows": 0,
                            "selected_batch_rows": 1,
                            "limiting_factors": [],
                            "selected_ub_bytes": 0,
                            "ub_headroom_bytes": args.ub_kib * 1024,
                            "fast_path_rows": 0,
                            "fallback_rows": 0,
                            "fast_path_row_ratio": 0.0,
                            "full_batch_row_ratio": 0.0,
                            "average_actual_batch_rows": 0.0,
                            "batch_slot_utilization": 0.0,
                            "period_chunk_rows_min": 0,
                            "period_chunk_rows_max": 0,
                            "period_chunk_size_histogram": {},
                            "full_period_chunk_count": 0,
                            "core_boundary_fragment_chunk_count": 0,
                            "core_boundary_fragment_rows": 0,
                            "fast_batch_count": 0,
                            "actual_batch_size_histogram": {},
                            "estimated_fast_mte2_calls": 0,
                            "estimated_fallback_mte2_calls": 0,
                            "estimated_ub_broadcast_calls": 0,
                            "estimated_six_stage_chains": 0,
                            "estimated_mte3_calls": 0,
                            "coverage_exact": None,
                            "gate_rejections": [
                                f"current-pattern-{report['pattern']}"
                            ],
                        }
                    row = {
                        "orientation": orientation,
                        "outer": outer,
                        "period_rows": period,
                        "run_length": run,
                        "total_length": total,
                        "pattern": report["pattern"],
                        "tiling_key": report["tiling_key"],
                        "tile_length": report["tile_length"],
                        "segment_count": analysis["segment_count"],
                        "block_dim": report["block_dim"],
                        "min_rows_per_core": analysis["min_rows_per_core"],
                        "max_rows_per_core": analysis["max_rows_per_core"],
                        "ub_limit_rows": analysis["ub_limit_rows"],
                        "selected_batch_rows": analysis[
                            "selected_batch_rows"
                        ],
                        "limiting_factors": "+".join(
                            analysis["limiting_factors"]
                        ),
                        "selected_ub_bytes": analysis[
                            "selected_ub_bytes"
                        ],
                        "ub_headroom_bytes": analysis[
                            "ub_headroom_bytes"
                        ],
                        "fast_path_rows": analysis["fast_path_rows"],
                        "fallback_rows": analysis["fallback_rows"],
                        "fast_path_row_ratio": analysis[
                            "fast_path_row_ratio"
                        ],
                        "full_batch_row_ratio": analysis[
                            "full_batch_row_ratio"
                        ],
                        "average_actual_batch_rows": analysis[
                            "average_actual_batch_rows"
                        ],
                        "batch_slot_utilization": analysis[
                            "batch_slot_utilization"
                        ],
                        "period_chunk_rows_min": analysis[
                            "period_chunk_rows_min"
                        ],
                        "period_chunk_rows_max": analysis[
                            "period_chunk_rows_max"
                        ],
                        "period_chunk_size_histogram": json.dumps(
                            analysis["period_chunk_size_histogram"],
                            sort_keys=True,
                            separators=(",", ":"),
                        ),
                        "full_period_chunk_count": analysis[
                            "full_period_chunk_count"
                        ],
                        "core_boundary_fragment_chunk_count": analysis[
                            "core_boundary_fragment_chunk_count"
                        ],
                        "core_boundary_fragment_rows": analysis[
                            "core_boundary_fragment_rows"
                        ],
                        "fast_batch_count": analysis["fast_batch_count"],
                        "actual_batch_size_histogram": json.dumps(
                            analysis["actual_batch_size_histogram"],
                            sort_keys=True,
                            separators=(",", ":"),
                        ),
                        "estimated_fast_mte2_calls": analysis[
                            "estimated_fast_mte2_calls"
                        ],
                        "estimated_fallback_mte2_calls": analysis[
                            "estimated_fallback_mte2_calls"
                        ],
                        "estimated_ub_broadcast_calls": analysis[
                            "estimated_ub_broadcast_calls"
                        ],
                        "estimated_six_stage_chains": analysis[
                            "estimated_six_stage_chains"
                        ],
                        "estimated_mte3_calls": analysis[
                            "estimated_mte3_calls"
                        ],
                        "coverage_exact": analysis["coverage_exact"],
                        "gate_rejections": "+".join(
                            analysis["gate_rejections"]
                        ),
                    }
                    rows.append(row)
                    reports.append(
                        {
                            "self_shape": self_shape,
                            "other_shape": other_shape,
                            "report": report,
                        }
                    )

    csv_path = args.output_dir / "int32-batch-space.csv"
    json_path = args.output_dir / "int32-batch-space.json"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(
        json.dumps(reports, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    limiter_counts = Counter(
        str(row["limiting_factors"] or row["gate_rejections"] or "none")
        for row in rows
    )
    selected_counts = Counter(
        int(row["selected_batch_rows"]) for row in rows
    )
    print(f"rows={len(rows)}")
    print(
        "selected_batch_rows="
        + ",".join(
            f"{batch}:{count}"
            for batch, count in sorted(selected_counts.items())
        )
    )
    print(
        "limiters="
        + ",".join(
            f"{limiter}:{count}"
            for limiter, count in sorted(limiter_counts.items())
        )
    )
    print(f"INT32_BATCH_SPACE_CSV={csv_path.resolve()}")
    print(f"INT32_BATCH_SPACE_JSON={json_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
