#!/usr/bin/env python3
"""Join Greater path identity, static coverage and same-device measurements."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from operators.greater.case2_attribution import CASE2_ATTRIBUTION_PROBES  # noqa: E402
from operators.greater.pattern_model import DTYPE_BYTES, build_pattern_report  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--profile-csv", type=Path)
    parser.add_argument("--event-jsonl", type=Path)
    parser.add_argument("--call-counts", type=Path)
    parser.add_argument("--capability-json", type=Path)
    parser.add_argument("--cores", type=int, required=True)
    parser.add_argument("--ub-kib", type=int, required=True)
    parser.add_argument("--int32-tile-elements", type=int, default=4096)
    return parser.parse_args()


def load_csv(path: Path | None) -> list[dict[str, str]]:
    if path is None:
        return []
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def load_jsonl(path: Path | None) -> list[dict]:
    if path is None:
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def one_by_label(rows: list[dict], label: str, source: str) -> dict | None:
    matches = [row for row in rows if row.get("probe_label", row.get("label")) == label]
    if len(matches) > 1:
        raise ValueError(f"multiple {source} rows for {label}")
    return matches[0] if matches else None


def shape_text(shape: tuple[int, ...]) -> str:
    return "x".join(map(str, shape)) if shape else "scalar"


def numeric(row: dict | None, field: str) -> str:
    if row is None:
        return ""
    value = row.get(field, "")
    return "" if value in (None, "", "NA") else str(value)


def main() -> int:
    args = parse_args()
    if args.cores <= 0 or args.ub_kib <= 0 or args.int32_tile_elements < 0:
        raise ValueError("cores/UB must be positive and tile must be non-negative")

    profiles = load_csv(args.profile_csv)
    events = load_jsonl(args.event_jsonl)
    capability = (
        json.loads(args.capability_json.read_text())
        if args.capability_json else {}
    )
    counts = {row["label"]: int(row["call_count"]) for row in load_csv(args.call_counts)}
    event_groups: dict[str, list[dict]] = {}
    for row in events:
        event_groups.setdefault(row["probe_label"], []).append(row)

    output_rows = []
    for probe in CASE2_ATTRIBUTION_PROBES:
        report = build_pattern_report(
            probe.self_shape,
            probe.other_shape,
            probe.dtype,
            available_cores=args.cores,
            int32_reused_row_batch_enabled=True,
            int32_ub_broadcast_flat_enabled=True,
            int32_max_tile_elements=args.int32_tile_elements,
            platform_ub_bytes=args.ub_kib * 1024,
        )
        profile = one_by_label(profiles, probe.label, "profile")
        measurements = event_groups.get(probe.label) or [None]
        inner = report["inner_run"]
        batch = report["int32_batch_analysis"]
        current = report["current_cost"] or {}
        output_elements = math.prod(report["output_shape"])
        footprint = (
            math.prod(probe.self_shape) * DTYPE_BYTES[probe.dtype]
            + math.prod(probe.other_shape) * DTYPE_BYTES[probe.dtype]
            + output_elements
        )
        call_count = counts.get(probe.label, 1)
        for event in measurements:
            profile_task = numeric(profile, "task_duration_us")
            # A torch_npu event queued before the host custom-op call includes
            # any idle stream gap spent in host tiling/dispatch. Only msprof's
            # selected Greater task duration is a kernel task measurement.
            task_us = profile_task
            output_rows.append(
                {
                    "label": probe.label,
                    "strategy_hypothesis": probe.strategy_class,
                    "self_shape": shape_text(probe.self_shape),
                    "other_shape": shape_text(probe.other_shape),
                    "dtype": probe.dtype,
                    "broadcast_pattern": report["pattern"],
                    "model_key": report["tiling_key"],
                    "profiled_key": numeric(profile, "tiling_key"),
                    "key_identity_matches": (
                        "" if profile is None else str(
                            int(profile["tiling_key"]) == report["tiling_key"]
                        ).lower()
                    ),
                    "block_dim": numeric(profile, "block_dim") or report["block_dim"],
                    "inner_run_elements": inner["run_length"] if inner else 0,
                    "inner_run_bytes": (
                        inner["run_length"] * DTYPE_BYTES[probe.dtype] if inner else 0
                    ),
                    "logical_rows": inner["run_count"] if inner else 0,
                    "period_rows": inner["period_rows"] if inner else 0,
                    "segment_count": report["segment_count"],
                    "tile_elements": report["tile_length"],
                    "selected_batch_rows": batch["selected_batch_rows"] if batch else 1,
                    "ub_limited_batch_rows": batch["ub_limit_rows"] if batch else 0,
                    "fast_path_row_ratio": batch["fast_path_row_ratio"] if batch else "",
                    "full_batch_row_ratio": batch["full_batch_row_ratio"] if batch else "",
                    "estimated_mte2_calls": current.get("mte2_calls", ""),
                    "estimated_vector_calls": current.get("vector_calls", ""),
                    "estimated_mte3_calls": current.get("mte3_calls", ""),
                    "logical_footprint_bytes": footprint,
                    "cache_state": event.get("cache_state", "unmeasured") if event else "unmeasured",
                    "task_us": task_us,
                    "stream_event_us": numeric(event, "task_event_median_us"),
                    "stream_event_mad_us": numeric(event, "task_event_mad_us"),
                    "call_count": call_count,
                    "call_count_source": "provided" if probe.label in counts else "default-one",
                    "cumulative_task_us": float(task_us) * call_count if task_us else "",
                    "scalar_us": numeric(profile, "aiv_scalar_time_mean_us"),
                    "mte2_us": numeric(profile, "aiv_mte2_time_mean_us"),
                    "vector_us": numeric(profile, "aiv_vec_time_mean_us"),
                    "mte3_us": numeric(profile, "aiv_mte3_time_mean_us"),
                    "l2_read_hit_pct": numeric(profile, "l2_read_hit_pct"),
                    "physical_soc": numeric(profile, "physical_soc"),
                    "available_aiv": capability.get("vector_core_num", args.cores),
                    "l2_size_bytes": capability.get("l2_size_bytes", ""),
                    "cann_version": numeric(profile, "cann_version"),
                    "build_commit": numeric(profile, "build_commit"),
                }
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "case2-attribution.csv"
    json_path = args.output_dir / "case2-attribution.json"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    json_path.write_text(json.dumps(output_rows, indent=2, sort_keys=True) + "\n")

    print(f"rows={len(output_rows)}")
    for row in output_rows:
        print(
            f"{row['label']} cache={row['cache_state']} key="
            f"{row['profiled_key'] or row['model_key']} "
            f"run={row['inner_run_elements']} rows={row['logical_rows']} "
            f"period={row['period_rows']} tile={row['tile_elements']} "
            f"batch={row['selected_batch_rows']} task_us={row['task_us'] or 'NA'}"
        )
    print(f"CASE2_ATTRIBUTION_CSV={csv_path.resolve()}")
    print(f"CASE2_ATTRIBUTION_JSON={json_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
