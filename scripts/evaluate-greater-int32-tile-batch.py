#!/usr/bin/env python3
"""Evaluate the isolated INT32 tile4096/batch2 vs tile2048/batch4 A/B."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


TARGET_LABELS = (
    "int32-tile-batch-reuse-other",
    "int32-tile-batch-reuse-self",
)
CONTROL_LABELS = (
    "int32-tile-batch-proxy-other-control",
    "int32-tile-batch-proxy-self-control",
)
EXPECTED_CASES = {
    "int32-tile-batch-reuse-other":
        "int32-tile-batch-reuse-other-80x8x9001",
    "int32-tile-batch-reuse-self":
        "int32-tile-batch-reuse-self-80x8x9001",
    "int32-tile-batch-proxy-other-control":
        "middle-axis-2024x30x100",
    "int32-tile-batch-proxy-self-control":
        "reverse-middle-axis-2024x30x100",
}
IDENTITY_MATCH_FIELDS = (
    "commit",
    "cann_version",
    "ops_version",
    "physical_soc",
    "physical_chip_version",
    "hardware_fingerprint",
    "toolchain_fingerprint",
    "core_cap",
    "mte3_batch_rows",
    "inner_run_double_buffer",
    "int32_reused_row_batch",
    "int32_max_eq_compare",
    "int32_ub_broadcast_flat",
    "materialized_period",
    "cross_scalar_period",
    "save_kernel_temps",
)
SUMMARY_MATCH_FIELDS = (
    "commit",
    "build_commit",
    "profile_protocol",
    "profile_scope",
    "profile_range",
    "physical_soc",
    "physical_chip_version",
    "pcie_bus_id",
    "compile_target",
    "cann_version",
    "ops_version",
    "driver_version",
    "hardware_fingerprint",
    "toolchain_fingerprint",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-summary", type=Path, required=True)
    parser.add_argument("--candidate-summary", type=Path, required=True)
    parser.add_argument("--baseline-build-identity", type=Path, required=True)
    parser.add_argument("--candidate-build-identity", type=Path, required=True)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--minimum-target-improvement", type=float, default=0.08)
    parser.add_argument("--maximum-control-regression", type=float, default=0.05)
    parser.add_argument("--maximum-core-spread", type=float, default=0.20)
    return parser.parse_args()


def read_identity(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        key, separator, value = line.partition("=")
        if not separator or not key:
            raise ValueError(f"invalid build identity line in {path}: {line!r}")
        if key in result:
            raise ValueError(f"duplicate build identity field {key!r} in {path}")
        result[key] = value
    return result


def read_summary(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"empty median summary: {path}")
    labels = [row.get("label", "") for row in rows]
    if len(labels) != len(set(labels)):
        raise ValueError(f"duplicate labels in {path}: {labels}")
    expected = set(TARGET_LABELS + CONTROL_LABELS)
    if set(labels) != expected:
        raise ValueError(
            f"unexpected labels in {path}: {sorted(labels)} != {sorted(expected)}"
        )
    result = {row["label"]: row for row in rows}
    for label, row in result.items():
        if row.get("case") != EXPECTED_CASES[label]:
            raise ValueError(f"unexpected case for {label}: {row.get('case')}")
        if row.get("dtype") != "int32":
            raise ValueError(f"unexpected dtype for {label}: {row.get('dtype')}")
        if row.get("tiling_key") != "9":
            raise ValueError(f"unexpected tiling key for {label}: {row.get('tiling_key')}")
        if row.get("block_dim") != "40" or row.get("profiled_core_count") != "40":
            raise ValueError(f"expected 40 AIVs for {label}: {row.get('block_dim')}")
        if row.get("repeat") != "median(5)":
            raise ValueError(f"expected five repeats for {label}: {row.get('repeat')}")
        for field in (
            "task_duration_us",
            "aiv_core_spread_over_mean",
            "aiv_scalar_time_mean_us",
            "aiv_mte2_time_mean_us",
            "aiv_vec_time_mean_us",
            "aiv_mte3_time_mean_us",
        ):
            value = float(row[field])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid {field} for {label}: {row[field]!r}")
    return result


def require_matching_fields(
    baseline: dict[str, str],
    candidate: dict[str, str],
    fields: tuple[str, ...],
    context: str,
) -> None:
    differences = {
        field: (baseline.get(field), candidate.get(field))
        for field in fields
        if baseline.get(field) != candidate.get(field)
    }
    if differences:
        raise ValueError(f"{context} identity mismatch: {differences}")


def evaluate(
    baseline_rows: dict[str, dict[str, str]],
    candidate_rows: dict[str, dict[str, str]],
    baseline_identity: dict[str, str],
    candidate_identity: dict[str, str],
    minimum_target_improvement: float,
    maximum_control_regression: float,
    maximum_core_spread: float,
) -> dict[str, object]:
    require_matching_fields(
        baseline_identity, candidate_identity, IDENTITY_MATCH_FIELDS, "build"
    )
    expected_configuration = {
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
    configuration_mismatches = {
        field: baseline_identity.get(field)
        for field, expected in expected_configuration.items()
        if baseline_identity.get(field) != expected
    }
    if configuration_mismatches:
        raise ValueError(
            "unexpected common build configuration: "
            f"{configuration_mismatches}"
        )
    if baseline_identity.get("int32_max_tile_elements") != "0":
        raise ValueError("baseline must use int32_max_tile_elements=0")
    if candidate_identity.get("int32_max_tile_elements") != "2048":
        raise ValueError("candidate must use int32_max_tile_elements=2048")

    changes: dict[str, dict[str, float]] = {}
    for label in TARGET_LABELS + CONTROL_LABELS:
        baseline = baseline_rows[label]
        candidate = candidate_rows[label]
        if baseline.get("experiment") != baseline_identity.get("experiment"):
            raise ValueError(f"baseline experiment mismatch for {label}")
        if candidate.get("experiment") != candidate_identity.get("experiment"):
            raise ValueError(f"candidate experiment mismatch for {label}")
        require_matching_fields(
            baseline, candidate, SUMMARY_MATCH_FIELDS, f"summary {label}"
        )
        baseline_task = float(baseline["task_duration_us"])
        candidate_task = float(candidate["task_duration_us"])
        if baseline_task <= 0:
            raise ValueError(f"non-positive baseline task for {label}")
        changes[label] = {
            "baseline_task_us": baseline_task,
            "candidate_task_us": candidate_task,
            "task_change": candidate_task / baseline_task - 1.0,
            "scalar_change": (
                float(candidate["aiv_scalar_time_mean_us"])
                / max(float(baseline["aiv_scalar_time_mean_us"]), 1e-12)
                - 1.0
            ),
            "mte2_change": (
                float(candidate["aiv_mte2_time_mean_us"])
                / max(float(baseline["aiv_mte2_time_mean_us"]), 1e-12)
                - 1.0
            ),
            "vector_change": (
                float(candidate["aiv_vec_time_mean_us"])
                / max(float(baseline["aiv_vec_time_mean_us"]), 1e-12)
                - 1.0
            ),
            "mte3_change": (
                float(candidate["aiv_mte3_time_mean_us"])
                / max(float(baseline["aiv_mte3_time_mean_us"]), 1e-12)
                - 1.0
            ),
            "candidate_core_spread": float(
                candidate["aiv_core_spread_over_mean"]
            ),
        }

    targets_pass = all(
        changes[label]["task_change"] <= -minimum_target_improvement
        for label in TARGET_LABELS
    )
    controls_pass = all(
        changes[label]["task_change"] <= maximum_control_regression
        for label in CONTROL_LABELS
    )
    spread_pass = all(
        changes[label]["candidate_core_spread"] <= maximum_core_spread
        for label in TARGET_LABELS
    )
    retain = targets_pass and controls_pass and spread_pass
    return {
        "schema_version": 1,
        "baseline_experiment": baseline_identity.get("experiment", ""),
        "candidate_experiment": candidate_identity.get("experiment", ""),
        "minimum_target_improvement": minimum_target_improvement,
        "maximum_control_regression": maximum_control_regression,
        "maximum_core_spread": maximum_core_spread,
        "changes": changes,
        "targets_pass": targets_pass,
        "controls_pass": controls_pass,
        "spread_pass": spread_pass,
        "retain_int32_tile_batch": retain,
        "selected_int32_tile_batch_experiment": (
            candidate_identity.get("experiment", "")
            if retain
            else baseline_identity.get("experiment", "")
        ),
    }


def main() -> int:
    args = parse_args()
    if not 0 < args.minimum_target_improvement < 1:
        raise ValueError("minimum target improvement must be in (0, 1)")
    if not 0 <= args.maximum_control_regression < 1:
        raise ValueError("maximum control regression must be in [0, 1)")
    if not 0 < args.maximum_core_spread < 1:
        raise ValueError("maximum core spread must be in (0, 1)")

    result = evaluate(
        read_summary(args.baseline_summary),
        read_summary(args.candidate_summary),
        read_identity(args.baseline_build_identity),
        read_identity(args.candidate_build_identity),
        args.minimum_target_improvement,
        args.maximum_control_regression,
        args.maximum_core_spread,
    )
    output = json.dumps(result, indent=2, sort_keys=True)
    print(output)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(output + "\n", encoding="utf-8")
    print(f"retain_int32_tile_batch={str(result['retain_int32_tile_batch']).lower()}")
    print(
        "selected_int32_tile_batch_experiment="
        f"{result['selected_int32_tile_batch_experiment']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
