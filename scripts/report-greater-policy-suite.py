#!/usr/bin/env python3
"""Emit a compact layout-policy report for representative Greater classes."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from operators.greater.pattern_model import build_pattern_report  # noqa: E402


@dataclass(frozen=True)
class PolicyProbe:
    name: str
    self_shape: tuple[int, ...]
    other_shape: tuple[int, ...]
    dtype: str = "float16"


SCORE_PROXIES = (
    PolicyProbe(
        "middle-axis-reuse-other",
        (2024, 30, 100),
        (2024, 1, 100),
    ),
    PolicyProbe(
        "middle-axis-reuse-self",
        (2024, 1, 100),
        (2024, 30, 100),
    ),
    PolicyProbe(
        "middle-axis-aligned-materialized-other",
        (2024, 30, 96),
        (2024, 1, 96),
    ),
    PolicyProbe(
        "middle-axis-aligned-materialized-self",
        (2024, 1, 96),
        (2024, 30, 96),
    ),
    PolicyProbe(
        "scalar-strip-self",
        (2024, 30, 1),
        (1, 30, 100),
    ),
    PolicyProbe(
        "scalar-strip-other",
        (1, 30, 100),
        (2024, 30, 1),
    ),
    PolicyProbe("two-sided", (2024, 1), (1, 3000)),
    PolicyProbe("two-sided-reverse", (1, 3000), (2024, 1)),
    PolicyProbe("multi-period-two-segment", (3, 1, 9001), (1, 100, 1)),
    PolicyProbe(
        "rank8-alternating",
        (2, 1, 2, 1, 2, 1, 2, 1),
        (1, 3, 1, 3, 1, 3, 1, 3),
    ),
    PolicyProbe(
        "dense-rank6",
        (2, 3, 4, 5, 100, 100),
        (2, 3, 4, 5, 100, 100),
    ),
    PolicyProbe(
        "middle-axis-reuse-other-fp32",
        (2024, 30, 100),
        (2024, 1, 100),
        "float32",
    ),
)


CSV_FIELDS = (
    "probe",
    "dtype",
    "raw_rank",
    "normalized_run_count",
    "run_states",
    "run_extents",
    "current_key",
    "current_policy",
    "candidate_policy",
    "current_mte2_calls",
    "current_vector_calls",
    "current_mte3_calls",
    "current_mte2_bytes",
    "current_mte3_bytes",
    "current_work_units",
    "current_work_units_per_core",
    "candidate_mte2_calls",
    "candidate_vector_compare_calls",
    "candidate_vector_materialization_calls",
    "candidate_mte3_calls",
    "candidate_ub_materialization_bytes",
    "candidate_peak_ub_bytes",
    "candidate_execution_tile_elements",
    "candidate_uses_padded_rows",
    "candidate_padded_repeat_elements",
    "candidate_work_units",
    "candidate_work_units_per_core",
    "candidate_issue_reduction_ratio",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--cores", type=int, default=40)
    parser.add_argument("--batch-rows", type=int, choices=(1, 4, 8), default=8)
    parser.add_argument("--double-buffer", action="store_true")
    return parser.parse_args()


def selected_candidate(report: dict) -> dict | None:
    candidates = [
        candidate
        for candidate in report["candidate_costs"]
        if candidate["eligible"]
    ]
    return min(
        candidates,
        key=lambda candidate: candidate["estimated_issue_count"],
        default=None,
    )


def csv_row(probe: PolicyProbe, report: dict) -> dict[str, object]:
    current = report["current_cost"] or {}
    candidate = selected_candidate(report) or {}
    runs = report["broadcast_runs"]
    return {
        "probe": probe.name,
        "dtype": probe.dtype,
        "raw_rank": report["raw_rank"],
        "normalized_run_count": report["normalized_run_count"],
        "run_states": "|".join(run["state"] for run in runs),
        "run_extents": "|".join(str(run["extent"]) for run in runs),
        "current_key": report["tiling_key"],
        "current_policy": report["current_policy"],
        "candidate_policy": report["candidate_policy"],
        "current_mte2_calls": current.get("mte2_calls", ""),
        "current_vector_calls": current.get("vector_calls", ""),
        "current_mte3_calls": current.get("mte3_calls", ""),
        "current_mte2_bytes": current.get("mte2_bytes", ""),
        "current_mte3_bytes": current.get("mte3_bytes", ""),
        "current_work_units": current.get("work_units", ""),
        "current_work_units_per_core": (
            f"{current.get('work_units_per_core_min', '')}.."
            f"{current.get('work_units_per_core_max', '')}"
        ),
        "candidate_mte2_calls": candidate.get("mte2_calls", ""),
        "candidate_vector_compare_calls": candidate.get(
            "vector_compare_calls", ""
        ),
        "candidate_vector_materialization_calls": candidate.get(
            "vector_materialization_calls", ""
        ),
        "candidate_mte3_calls": candidate.get("mte3_calls", ""),
        "candidate_ub_materialization_bytes": candidate.get(
            "ub_materialization_bytes", ""
        ),
        "candidate_peak_ub_bytes": candidate.get(
            "estimated_peak_ub_bytes", ""
        ),
        "candidate_execution_tile_elements": candidate.get(
            "execution_tile_elements", ""
        ),
        "candidate_uses_padded_rows": candidate.get(
            "uses_padded_rows", ""
        ),
        "candidate_padded_repeat_elements": candidate.get(
            "padded_repeat_elements", ""
        ),
        "candidate_work_units": candidate.get("work_units", ""),
        "candidate_work_units_per_core": (
            f"{candidate.get('work_units_per_core_min', '')}.."
            f"{candidate.get('work_units_per_core_max', '')}"
            if candidate
            else ""
        ),
        "candidate_issue_reduction_ratio": candidate.get(
            "estimated_issue_reduction_ratio", ""
        ),
    }


def main() -> int:
    args = parse_args()
    if args.cores <= 0:
        raise SystemExit("--cores must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=False)

    reports: list[dict] = []
    rows: list[dict[str, object]] = []
    for probe in SCORE_PROXIES:
        report = build_pattern_report(
            probe.self_shape,
            probe.other_shape,
            probe.dtype,
            available_cores=args.cores,
            configured_batch_rows=args.batch_rows,
            double_buffer_enabled=args.double_buffer,
        )
        reports.append(
            {
                "probe": probe.name,
                "self_shape": probe.self_shape,
                "other_shape": probe.other_shape,
                "report": report,
            }
        )
        rows.append(csv_row(probe, report))

    json_path = args.output_dir / "layout-policy-reports.json"
    csv_path = args.output_dir / "layout-policy-summary.csv"
    json_path.write_text(
        json.dumps(reports, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"LAYOUT_POLICY_JSON={json_path.resolve()}")
    print(f"LAYOUT_POLICY_CSV={csv_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
