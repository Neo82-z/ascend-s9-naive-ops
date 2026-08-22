#!/usr/bin/env python3
"""Rank INT32 key-9 layout risks and emit finite shadow-policy frontiers."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from operators.greater.shadow_planner import (  # noqa: E402
    analyze_int32_shadow_layout,
)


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
        default=parse_values(
            "17,64,100,128,256,512,1024,2048,3000,4096,4097,9001"
        ),
    )
    parser.add_argument("--cores", type=int, default=40)
    parser.add_argument("--ub-kib", type=int, default=192)
    parser.add_argument(
        "--orientation",
        choices=("reuse-self", "reuse-other", "both"),
        default="both",
    )
    parser.add_argument("--top", type=int, default=12)
    parser.add_argument(
        "--progress-every",
        type=int,
        default=100,
        help="print Host-side progress every N layouts; zero disables it",
    )
    parser.add_argument(
        "--max-numel",
        type=int,
        default=0,
        help="skip larger outputs; zero disables the limit",
    )
    return parser.parse_args()


LAYOUT_FIELDS = (
    "layout_id",
    "orientation",
    "outer",
    "period_rows",
    "run_length",
    "total_elements",
    "tiling_key",
    "eligible",
    "rejection_reasons",
    "current_policy_id",
    "current_policy_pareto",
    "dominator_count",
    "risk_flags",
    "segment_count",
    "period_chunk_count",
    "singleton_chunk_count",
    "singleton_chunk_ratio",
    "fallback_rows",
    "fallback_output_elements",
    "fallback_row_ratio",
    "rowwise_rows",
    "batch_slot_utilization",
    "unused_batch_slots",
    "unused_batch_slot_elements",
    "core_work_spread_over_mean",
    "scalar_work_units",
    "mte2_calls",
    "mte3_calls",
    "six_stage_chains",
    "candidate_count",
    "legal_candidate_count",
    "pareto_candidate_count",
)


CANDIDATE_FIELDS = (
    "layout_id",
    "is_current",
    "is_pareto",
    "policy_id",
    "executor",
    "tile_length",
    "batch_rows",
    "block_dim",
    "legal",
    "rejection_reasons",
    "peak_ub_bytes",
    "ub_headroom_bytes",
    "segment_count",
    "fallback_rows",
    "rowwise_rows",
    "batch_slot_utilization",
    "mte2_bytes",
    "mte3_bytes",
    "mte2_calls",
    "mte3_calls",
    "six_stage_chains",
    "ub_broadcast_calls",
    "ub_materialization_elements",
    "ub_materialization_bytes",
    "six_stage_elements",
    "scalar_work_units",
    "core_work_spread_over_mean",
)


def shapes(
    orientation: str, outer: int, period: int, run: int
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if orientation == "reuse-self":
        return (outer, 1, run), (outer, period, run)
    return (outer, period, run), (outer, 1, run)


def _layout_row(
    layout_id: str,
    orientation: str,
    outer: int,
    period: int,
    run: int,
    report: dict[str, Any],
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "layout_id": layout_id,
        "orientation": orientation,
        "outer": outer,
        "period_rows": period,
        "run_length": run,
        "total_elements": outer * period * run,
        "tiling_key": report["tiling_key"],
        "eligible": report["eligible"],
        "rejection_reasons": "+".join(report["rejection_reasons"]),
        "current_policy_id": report["current_policy_id"] or "",
        "current_policy_pareto": report["current_policy_pareto"],
        "dominator_count": len(report["current_policy_dominated_by"]),
        "risk_flags": "+".join(report["risk_flags"]),
        "candidate_count": report["candidate_count"],
        "legal_candidate_count": report["legal_candidate_count"],
        "pareto_candidate_count": report["pareto_candidate_count"],
    }
    current = report.get("current")
    if current is None:
        row.update(
            {
                "segment_count": 0,
                "period_chunk_count": 0,
                "singleton_chunk_count": 0,
                "singleton_chunk_ratio": 0.0,
                "fallback_rows": 0,
                "fallback_output_elements": 0,
                "fallback_row_ratio": 0.0,
                "rowwise_rows": 0,
                "batch_slot_utilization": 0.0,
                "unused_batch_slots": 0,
                "unused_batch_slot_elements": 0,
                "core_work_spread_over_mean": 0.0,
                "scalar_work_units": 0,
                "mte2_calls": 0,
                "mte3_calls": 0,
                "six_stage_chains": 0,
            }
        )
        return row

    coverage = current["coverage"]
    cost = current["cost"]
    row.update(
        {
            "segment_count": coverage["segment_count"],
            "period_chunk_count": coverage["period_chunk_count"],
            "singleton_chunk_count": coverage["singleton_chunk_count"],
            "singleton_chunk_ratio": coverage["singleton_chunk_ratio"],
            "fallback_rows": coverage["fallback_rows"],
            "fallback_output_elements": coverage[
                "fallback_output_elements"
            ],
            "fallback_row_ratio": coverage["fallback_row_ratio"],
            "rowwise_rows": coverage["rowwise_rows"],
            "batch_slot_utilization": coverage[
                "batch_slot_utilization"
            ],
            "unused_batch_slots": coverage["unused_batch_slots"],
            "unused_batch_slot_elements": coverage[
                "unused_batch_slot_elements"
            ],
            "core_work_spread_over_mean": cost[
                "core_work_spread_over_mean"
            ],
            "scalar_work_units": cost["scalar_work_units"],
            "mte2_calls": cost["mte2_calls"],
            "mte3_calls": cost["mte3_calls"],
            "six_stage_chains": cost["six_stage_chains"],
        }
    )
    return row


def _candidate_row(
    layout_id: str, candidate: dict[str, Any]
) -> dict[str, Any]:
    coverage = candidate["coverage"]
    resources = candidate["resources"]
    cost = candidate["cost"]
    return {
        "layout_id": layout_id,
        "is_current": candidate["is_current"],
        "is_pareto": candidate["is_pareto"],
        "policy_id": candidate["policy_id"],
        "executor": candidate["executor"],
        "tile_length": candidate["tile_length"],
        "batch_rows": candidate["batch_rows"],
        "block_dim": candidate["block_dim"],
        "legal": candidate["legal"],
        "rejection_reasons": "+".join(candidate["rejection_reasons"]),
        "peak_ub_bytes": resources["peak_ub_bytes"],
        "ub_headroom_bytes": resources["ub_headroom_bytes"],
        "segment_count": coverage["segment_count"],
        "fallback_rows": coverage["fallback_rows"],
        "rowwise_rows": coverage["rowwise_rows"],
        "batch_slot_utilization": coverage["batch_slot_utilization"],
        "mte2_bytes": cost["mte2_bytes"],
        "mte3_bytes": cost["mte3_bytes"],
        "mte2_calls": cost["mte2_calls"],
        "mte3_calls": cost["mte3_calls"],
        "six_stage_chains": cost["six_stage_chains"],
        "ub_broadcast_calls": cost["ub_broadcast_calls"],
        "ub_materialization_elements": cost[
            "ub_materialization_elements"
        ],
        "ub_materialization_bytes": cost["ub_materialization_bytes"],
        "six_stage_elements": cost["six_stage_elements"],
        "scalar_work_units": cost["scalar_work_units"],
        "core_work_spread_over_mean": cost[
            "core_work_spread_over_mean"
        ],
    }


def _print_facet(
    name: str,
    rows: list[dict[str, Any]],
    key: Callable[[dict[str, Any]], tuple[Any, ...]],
    top: int,
) -> None:
    print(f"===== {name} =====")
    for row in sorted(rows, key=key, reverse=True)[:top]:
        print(
            f"{row['layout_id']} total={row['total_elements']} "
            f"segments={row['segment_count']} "
            f"fallback={row['fallback_rows']} "
            f"rowwise={row['rowwise_rows']} "
            f"singleton={row['singleton_chunk_count']} "
            f"slot={float(row['batch_slot_utilization']):.4f} "
            f"spread={float(row['core_work_spread_over_mean']):.4f} "
            f"dominated={row['dominator_count']}"
        )


def main() -> int:
    args = parse_args()
    if args.cores <= 0:
        raise SystemExit("--cores must be positive")
    if args.ub_kib <= 0:
        raise SystemExit("--ub-kib must be positive")
    if args.top <= 0:
        raise SystemExit("--top must be positive")
    if args.progress_every < 0:
        raise SystemExit("--progress-every must be non-negative")
    if args.max_numel < 0:
        raise SystemExit("--max-numel must be non-negative")
    args.output_dir.mkdir(parents=True, exist_ok=False)

    orientations = (
        ("reuse-self", "reuse-other")
        if args.orientation == "both"
        else (args.orientation,)
    )
    layout_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    reports: list[dict[str, Any]] = []
    started_at = time.monotonic()
    for orientation in orientations:
        for outer in args.outer_values:
            for period in args.period_values:
                for run in args.run_values:
                    total = outer * period * run
                    if args.max_numel and total > args.max_numel:
                        continue
                    layout_id = (
                        f"{orientation}:outer={outer}:"
                        f"period={period}:run={run}"
                    )
                    self_shape, other_shape = shapes(
                        orientation, outer, period, run
                    )
                    report = analyze_int32_shadow_layout(
                        self_shape,
                        other_shape,
                        available_cores=args.cores,
                        ub_bytes=args.ub_kib * 1024,
                    )
                    layout_rows.append(
                        _layout_row(
                            layout_id,
                            orientation,
                            outer,
                            period,
                            run,
                            report,
                        )
                    )
                    candidate_rows.extend(
                        _candidate_row(layout_id, candidate)
                        for candidate in report["candidates"]
                    )
                    compact_report = {
                        key: value
                        for key, value in report.items()
                        if key != "candidates"
                    }
                    reports.append({
                        "layout_id": layout_id,
                        "report": compact_report,
                    })
                    if (
                        args.progress_every
                        and len(layout_rows) % args.progress_every == 0
                    ):
                        elapsed = time.monotonic() - started_at
                        print(
                            "shadow_progress "
                            f"layouts={len(layout_rows)} "
                            f"candidates={len(candidate_rows)} "
                            f"elapsed_s={elapsed:.2f}",
                            file=sys.stderr,
                            flush=True,
                        )

    layout_csv = args.output_dir / "shadow-layouts.csv"
    candidate_csv = args.output_dir / "shadow-candidates.csv"
    json_path = args.output_dir / "shadow-layout-suite.json"
    with layout_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=LAYOUT_FIELDS)
        writer.writeheader()
        writer.writerows(layout_rows)
    with candidate_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CANDIDATE_FIELDS)
        writer.writeheader()
        writer.writerows(candidate_rows)
    json_path.write_text(
        json.dumps(reports, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    eligible = [row for row in layout_rows if row["eligible"]]
    flag_counts = Counter(
        flag
        for row in eligible
        for flag in str(row["risk_flags"]).split("+")
        if flag
    )
    print(f"layouts={len(layout_rows)}")
    print(f"eligible_key9_layouts={len(eligible)}")
    print(f"shadow_candidates={len(candidate_rows)}")
    print(
        "risk_flags="
        + ",".join(
            f"{flag}:{count}"
            for flag, count in sorted(flag_counts.items())
        )
    )
    print(
        "current_policy_dominated_layouts="
        f"{sum(int(row['dominator_count']) > 0 for row in eligible)}"
    )
    _print_facet(
        "fallback output elements",
        eligible,
        lambda row: (
            int(row["fallback_output_elements"]),
            float(row["fallback_row_ratio"]),
            int(row["total_elements"]),
        ),
        args.top,
    )
    _print_facet(
        "singleton chunks",
        eligible,
        lambda row: (
            int(row["singleton_chunk_count"]),
            float(row["singleton_chunk_ratio"]),
            int(row["total_elements"]),
        ),
        args.top,
    )
    _print_facet(
        "multi-segment pressure",
        eligible,
        lambda row: (
            int(row["segment_count"]),
            int(row["scalar_work_units"]),
            int(row["total_elements"]),
        ),
        args.top,
    )
    _print_facet(
        "unused batch slots",
        eligible,
        lambda row: (
            int(row["unused_batch_slot_elements"]),
            1.0 - float(row["batch_slot_utilization"]),
            int(row["total_elements"]),
        ),
        args.top,
    )
    print(f"SHADOW_LAYOUT_CSV={layout_csv.resolve()}")
    print(f"SHADOW_CANDIDATE_CSV={candidate_csv.resolve()}")
    print(f"SHADOW_LAYOUT_JSON={json_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
