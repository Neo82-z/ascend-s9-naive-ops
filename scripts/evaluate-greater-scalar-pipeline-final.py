#!/usr/bin/env python3
"""Evaluate the fixed mono-r8 / mono-r4 / pipelined-r8c4 experiment."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


CONFIGS = ("mono-r8", "mono-r4", "pipe-r8c4")
PASSES = ("forward", "reverse")
EXPECTED_POSITIONS = {
    ("mono-r8", "forward"): "1",
    ("mono-r4", "forward"): "2",
    ("pipe-r8c4", "forward"): "3",
    ("pipe-r8c4", "reverse"): "1",
    ("mono-r4", "reverse"): "2",
    ("mono-r8", "reverse"): "3",
}
EXPECTED_BUILD_IDENTITIES = {
    "mono-r8": {
        "configuration": "core0-mte3r8-db1-rb1-r8",
        "core_cap": "0",
        "mte3_batch_rows": "8",
        "inner_run_double_buffer": "ON",
        "scalar_row_batch": "ON",
        "scalar_row_batch_rows": "8",
        "scalar_row_pipeline": "OFF",
        "save_kernel_temps": "ON",
    },
    "mono-r4": {
        "configuration": "core0-mte3r8-db1-rb1-r4",
        "core_cap": "0",
        "mte3_batch_rows": "8",
        "inner_run_double_buffer": "ON",
        "scalar_row_batch": "ON",
        "scalar_row_batch_rows": "4",
        "scalar_row_pipeline": "OFF",
        "save_kernel_temps": "ON",
    },
    "pipe-r8c4": {
        "configuration": "core0-mte3r8-db1-rb1-r8-pipe2x4",
        "core_cap": "0",
        "mte3_batch_rows": "8",
        "inner_run_double_buffer": "ON",
        "scalar_row_batch": "ON",
        "scalar_row_batch_rows": "8",
        "scalar_row_pipeline": "ON",
        "save_kernel_temps": "ON",
    },
}
PROBE_IDENTITIES = {
    "fp16-scalar-row-batch-self": (
        "scalar-row-middle-2024x30x100", "float16", "12", "6072000"
    ),
    "fp16-scalar-row-batch-other": (
        "reverse-scalar-row-middle-2024x30x100",
        "float16",
        "13",
        "6072000",
    ),
    "fp16-scalar-row-batch-self-long": (
        "scalar-row-long-256x8x3000", "float16", "12", "6144000"
    ),
    "fp16-scalar-row-batch-other-long": (
        "reverse-scalar-row-long-256x8x3000",
        "float16",
        "13",
        "6144000",
    ),
    "fp16-rb-control-two-sided-3000": (
        "two-sided-2024x3000", "float16", "9", "6072000"
    ),
    "fp16-rb-control-reverse-3000": (
        "reverse-two-sided-2024x3000", "float16", "9", "6072000"
    ),
    "fp16-rb-control-db-reuse-other": (
        "middle-axis-2024x30x100", "float16", "11", "6072000"
    ),
}
CANDIDATE_KEYS = {
    probe: identity[2]
    for probe, identity in PROBE_IDENTITIES.items()
    if "control" not in probe
}
CONTROL_KEYS = {
    probe: identity[2]
    for probe, identity in PROBE_IDENTITIES.items()
    if "control" in probe
}
PATH_PROBES = {
    "key12": (
        "fp16-scalar-row-batch-self",
        "fp16-scalar-row-batch-self-long",
    ),
    "key13": (
        "fp16-scalar-row-batch-other",
        "fp16-scalar-row-batch-other-long",
    ),
}
MAX_CONTROL_DRIFT = 0.03
STABLE_CONTROL = "fp16-rb-control-db-reuse-other"
MANIFEST_FIELDS = {
    "pass",
    "position",
    "config",
    "build_experiment",
    "build_identity",
    "profile_experiment",
    "commit",
    "worktree",
    "profile_repeats",
    "summary",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--expected-commit")
    return parser.parse_args()


def number(row: dict[str, str], field: str) -> float:
    value = row.get(field, "")
    if not value:
        raise ValueError(
            f"missing {field} for {row.get('experiment')}/{row.get('label')}"
        )
    return float(value)


def positive_integer(row: dict[str, str], field: str) -> int:
    value = number(row, field)
    if not value.is_integer() or value <= 0:
        raise ValueError(
            f"invalid {field} for {row.get('experiment')}/"
            f"{row.get('label')}: {value}"
        )
    return int(value)


def geometric_mean(left: float, right: float) -> float:
    return math.sqrt(left * right)


def _summary_path(manifest_path: Path, value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = manifest_path.parent / path
    return path.resolve()


def _read_build_identity(path: Path) -> dict[str, str]:
    identity: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" not in line:
            continue
        field, value = line.split("=", 1)
        if field in identity:
            raise ValueError(f"duplicate build identity field {field}: {path}")
        identity[field] = value
    return identity


def read_results(
    manifest_path: Path,
    expected_commit: str | None = None,
) -> dict[tuple[str, str, str], dict[str, str]]:
    with manifest_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        fields = set(reader.fieldnames or ())
        manifest = list(reader)
    missing_fields = MANIFEST_FIELDS - fields
    if missing_fields:
        raise ValueError(
            f"manifest is missing fields: {sorted(missing_fields)}"
        )

    expected_states = {
        (config, run_pass) for config in CONFIGS for run_pass in PASSES
    }
    observed_states = {(row["config"], row["pass"]) for row in manifest}
    if observed_states != expected_states or len(manifest) != len(expected_states):
        raise ValueError(
            "manifest states differ: expected "
            f"{sorted(expected_states)}, got {sorted(observed_states)}"
        )

    commits = {row["commit"] for row in manifest}
    repeats = {row["profile_repeats"] for row in manifest}
    worktrees = {row["worktree"] for row in manifest}
    if len(commits) != 1 or not next(iter(commits), ""):
        raise ValueError(f"manifest commit identity differs: {sorted(commits)}")
    manifest_commit = next(iter(commits))
    if expected_commit is not None and manifest_commit != expected_commit:
        raise ValueError(
            f"manifest commit mismatch: expected {expected_commit}, "
            f"got {manifest_commit}"
        )
    if worktrees != {"clean"}:
        raise ValueError(f"manifest worktree must be clean, got {sorted(worktrees)}")
    if len(repeats) != 1:
        raise ValueError(f"profile repeat identity differs: {sorted(repeats)}")
    try:
        expected_repeats = int(next(iter(repeats)))
    except ValueError as exc:
        raise ValueError(f"invalid profile_repeats: {sorted(repeats)}") from exc
    if not 1 <= expected_repeats <= 20:
        raise ValueError(f"invalid profile_repeats: {expected_repeats}")

    build_by_config: dict[str, str] = {}
    build_identity_by_config: dict[str, Path] = {}
    summary_paths: set[Path] = set()
    indexed: dict[tuple[str, str, str], dict[str, str]] = {}
    static_identity: dict[str, tuple[str, ...]] = {}
    for state in manifest:
        config = state["config"]
        run_pass = state["pass"]
        if state["position"] != EXPECTED_POSITIONS[(config, run_pass)]:
            raise ValueError(
                f"unexpected position for {config}/{run_pass}: "
                f"{state['position']}"
            )
        build_experiment = state["build_experiment"]
        if not build_experiment or f"-{config}-" not in build_experiment:
            raise ValueError(
                f"build experiment does not identify {config}: "
                f"{build_experiment or 'missing'}"
            )
        previous_build = build_by_config.setdefault(config, build_experiment)
        if previous_build != build_experiment:
            raise ValueError(
                f"build experiment changed across passes for {config}: "
                f"{previous_build}, {build_experiment}"
            )
        build_identity_path = _summary_path(
            manifest_path, state["build_identity"]
        )
        previous_build_identity = build_identity_by_config.setdefault(
            config, build_identity_path
        )
        if previous_build_identity != build_identity_path:
            raise ValueError(
                f"build identity changed across passes for {config}: "
                f"{previous_build_identity}, {build_identity_path}"
            )
        if build_experiment not in build_identity_path.parts:
            raise ValueError(
                f"build identity path does not belong to {build_experiment}: "
                f"{build_identity_path}"
            )
        build_identity = _read_build_identity(build_identity_path)
        expected_build_identity = {
            "commit": manifest_commit,
            "experiment": build_experiment,
            **EXPECTED_BUILD_IDENTITIES[config],
        }
        for field, expected_value in expected_build_identity.items():
            if build_identity.get(field, "") != expected_value:
                raise ValueError(
                    f"build {field} mismatch for {config}: expected "
                    f"{expected_value}, got "
                    f"{build_identity.get(field, '') or 'missing'}"
                )
        profile_experiment = state["profile_experiment"]
        expected_profile_experiment = f"{build_experiment}-{run_pass}"
        if profile_experiment != expected_profile_experiment:
            raise ValueError(
                f"profile experiment mismatch for {config}/{run_pass}: "
                f"expected {expected_profile_experiment}, got "
                f"{profile_experiment or 'missing'}"
            )

        summary = _summary_path(manifest_path, state["summary"])
        if summary in summary_paths:
            raise ValueError(f"summary reused by multiple states: {summary}")
        summary_paths.add(summary)
        if profile_experiment not in summary.parts:
            raise ValueError(
                f"summary path is outside profile experiment "
                f"{profile_experiment}: {summary}"
            )
        with summary.open(newline="", encoding="utf-8-sig") as file:
            rows = list(csv.DictReader(file))
        labels = {row.get("label", "") for row in rows}
        if labels != set(PROBE_IDENTITIES) or len(rows) != len(PROBE_IDENTITIES):
            raise ValueError(
                f"summary probes differ for {config}/{run_pass}: "
                f"{sorted(labels)}"
            )

        for row in rows:
            probe = row["label"]
            expected_case, expected_dtype, expected_key, expected_elements = (
                PROBE_IDENTITIES[probe]
            )
            expected_row_identity = {
                "experiment": profile_experiment,
                "repeat": f"median({expected_repeats})",
                "commit": manifest_commit,
                "worktree": "clean",
                "case": expected_case,
                "dtype": expected_dtype,
                "tiling_key": expected_key,
                "output_elements": expected_elements,
            }
            for field, expected_value in expected_row_identity.items():
                if row.get(field, "") != expected_value:
                    raise ValueError(
                        f"{field} mismatch for {config}/{run_pass}/{probe}: "
                        f"expected {expected_value}, got "
                        f"{row.get(field, '') or 'missing'}"
                    )
            kernel_name = row.get("kernel_name", "")
            if kernel_name.rsplit("_", 1)[-1] != expected_key:
                raise ValueError(
                    f"kernel identity mismatch for {config}/{run_pass}/{probe}: "
                    f"{kernel_name or 'missing'}"
                )
            block_dim = positive_integer(row, "block_dim")
            profiled_cores = positive_integer(row, "profiled_core_count")
            if profiled_cores != block_dim:
                raise ValueError(
                    f"profiled core count differs from block dim for "
                    f"{config}/{run_pass}/{probe}: "
                    f"{profiled_cores} != {block_dim}"
                )
            pipe_paths = row.get("pipe_csv", "").split(";")
            if len(pipe_paths) != expected_repeats or any(
                not path for path in pipe_paths
            ):
                raise ValueError(
                    f"PipeUtilization evidence count mismatch for "
                    f"{config}/{run_pass}/{probe}"
                )
            if len(set(pipe_paths)) != len(pipe_paths) or any(
                profile_experiment not in Path(path).parts
                for path in pipe_paths
            ):
                raise ValueError(
                    f"PipeUtilization evidence identity mismatch for "
                    f"{config}/{run_pass}/{probe}"
                )

            identity = (
                row["case"],
                row["dtype"],
                row["kernel_name"],
                row["tiling_key"],
                row["output_elements"],
                row["block_dim"],
                row["profiled_core_count"],
            )
            previous_identity = static_identity.setdefault(probe, identity)
            if previous_identity != identity:
                raise ValueError(
                    f"static probe identity changed for {probe}: "
                    f"{previous_identity} != {identity}"
                )
            key = (config, run_pass, probe)
            if key in indexed:
                raise ValueError(f"duplicate result: {key}")
            indexed[key] = row

    if len(set(build_by_config.values())) != len(CONFIGS):
        raise ValueError("build experiments must be unique per configuration")
    if len(set(build_identity_by_config.values())) != len(CONFIGS):
        raise ValueError("build identity files must be unique per configuration")
    return indexed


def balanced_metric(
    indexed: dict[tuple[str, str, str], dict[str, str]],
    config: str,
    probe: str,
    field: str,
) -> float:
    return geometric_mean(
        number(indexed[(config, "forward", probe)], field),
        number(indexed[(config, "reverse", probe)], field),
    )


def control_drift(
    indexed: dict[tuple[str, str, str], dict[str, str]],
    config: str,
) -> tuple[float, float]:
    balanced_changes = [
        balanced_metric(indexed, config, probe, "task_duration_us")
        / balanced_metric(indexed, "mono-r8", probe, "task_duration_us")
        - 1.0
        for probe in CONTROL_KEYS
    ]
    stable_pass_changes = [
        number(indexed[(config, run_pass, STABLE_CONTROL)], "task_duration_us")
        / number(
            indexed[("mono-r8", run_pass, STABLE_CONTROL)],
            "task_duration_us",
        )
        - 1.0
        for run_pass in PASSES
    ]
    return (
        max(abs(change) for change in balanced_changes),
        max(abs(change) for change in stable_pass_changes),
    )


def evaluate(
    indexed: dict[tuple[str, str, str], dict[str, str]],
) -> None:
    print(
        "probe,config,forward_task_us,reverse_task_us,balanced_task_us,"
        "forward_task_vs_r8,reverse_task_vs_r8,balanced_task_vs_r8,"
        "balanced_scalar_vs_r8,balanced_overlap_delta_vs_r8"
    )
    for probe in CANDIDATE_KEYS:
        baseline_forward = number(
            indexed[("mono-r8", "forward", probe)], "task_duration_us"
        )
        baseline_reverse = number(
            indexed[("mono-r8", "reverse", probe)], "task_duration_us"
        )
        baseline_task = geometric_mean(baseline_forward, baseline_reverse)
        baseline_scalar = balanced_metric(
            indexed, "mono-r8", probe, "aiv_scalar_time_mean_us"
        )
        baseline_overlap = balanced_metric(
            indexed, "mono-r8", probe, "data_stage_sum_over_aiv_mean"
        )
        for config in CONFIGS:
            forward = number(
                indexed[(config, "forward", probe)], "task_duration_us"
            )
            reverse = number(
                indexed[(config, "reverse", probe)], "task_duration_us"
            )
            task = geometric_mean(forward, reverse)
            scalar = balanced_metric(
                indexed, config, probe, "aiv_scalar_time_mean_us"
            )
            overlap = balanced_metric(
                indexed, config, probe, "data_stage_sum_over_aiv_mean"
            )
            print(
                f"{probe},{config},{forward:.6f},{reverse:.6f},{task:.6f},"
                f"{forward / baseline_forward - 1.0:.6f},"
                f"{reverse / baseline_reverse - 1.0:.6f},"
                f"{task / baseline_task - 1.0:.6f},"
                f"{scalar / baseline_scalar - 1.0:.6f},"
                f"{overlap - baseline_overlap:.6f}"
            )

    print(
        "control,config,forward_change,reverse_change,balanced_change"
    )
    control_limits: dict[str, tuple[float, float]] = {}
    for config in CONFIGS[1:]:
        for probe in CONTROL_KEYS:
            forward_change = (
                number(indexed[(config, "forward", probe)], "task_duration_us")
                / number(
                    indexed[("mono-r8", "forward", probe)],
                    "task_duration_us",
                )
                - 1.0
            )
            reverse_change = (
                number(indexed[(config, "reverse", probe)], "task_duration_us")
                / number(
                    indexed[("mono-r8", "reverse", probe)],
                    "task_duration_us",
                )
                - 1.0
            )
            balanced_change = (
                balanced_metric(indexed, config, probe, "task_duration_us")
                / balanced_metric(
                    indexed, "mono-r8", probe, "task_duration_us"
                )
                - 1.0
            )
            print(
                f"{probe},{config},{forward_change:.6f},"
                f"{reverse_change:.6f},{balanced_change:.6f}"
            )
        control_limits[config] = control_drift(indexed, config)

    print(
        "path,config,short_forward_change,short_reverse_change,"
        "long_forward_change,long_reverse_change,max_scalar_change,"
        "short_overlap_delta,max_abs_control_change,"
        "max_abs_stable_control_pass_change,control_gate,"
        "mechanism_candidate"
    )
    recommendations: dict[str, str] = {}
    for path, (short_probe, long_probe) in PATH_PROBES.items():
        accepted: list[tuple[float, str]] = []
        for config in CONFIGS[1:]:
            changes: dict[str, float] = {}
            for label, probe in (("short", short_probe), ("long", long_probe)):
                for run_pass in PASSES:
                    changes[f"{label}_{run_pass}"] = (
                        number(
                            indexed[(config, run_pass, probe)],
                            "task_duration_us",
                        )
                        / number(
                            indexed[("mono-r8", run_pass, probe)],
                            "task_duration_us",
                        )
                        - 1.0
                    )
            scalar_changes = [
                balanced_metric(
                    indexed, config, probe, "aiv_scalar_time_mean_us"
                )
                / balanced_metric(
                    indexed, "mono-r8", probe, "aiv_scalar_time_mean_us"
                )
                - 1.0
                for probe in (short_probe, long_probe)
            ]
            overlap_delta = balanced_metric(
                indexed, config, short_probe, "data_stage_sum_over_aiv_mean"
            ) - balanced_metric(
                indexed, "mono-r8", short_probe, "data_stage_sum_over_aiv_mean"
            )
            max_control_change, max_stable_pass_change = control_limits[config]
            control_gate = (
                max_control_change <= MAX_CONTROL_DRIFT
                and max_stable_pass_change <= MAX_CONTROL_DRIFT
            )
            keep = (
                changes["short_forward"] < 0.0
                and changes["short_reverse"] < 0.0
                and max(changes["long_forward"], changes["long_reverse"])
                <= 0.03
                and max(scalar_changes) <= 0.10
                and overlap_delta > 0.0
                and control_gate
            )
            if keep:
                score = balanced_metric(
                    indexed, config, short_probe, "task_duration_us"
                ) + balanced_metric(
                    indexed, config, long_probe, "task_duration_us"
                )
                accepted.append((score, config))
            print(
                f"{path},{config},{changes['short_forward']:.6f},"
                f"{changes['short_reverse']:.6f},"
                f"{changes['long_forward']:.6f},"
                f"{changes['long_reverse']:.6f},{max(scalar_changes):.6f},"
                f"{overlap_delta:.6f},{max_control_change:.6f},"
                f"{max_stable_pass_change:.6f},{str(control_gate).lower()},"
                f"{str(keep).lower()}"
            )
        recommendations[path] = min(accepted)[1] if accepted else "none"

    print(f"recommended_key12_config={recommendations['key12']}")
    print(f"recommended_key13_config={recommendations['key13']}")
    print("submission_decision=requires-comparison-with-key9")


def main() -> int:
    args = parse_args()
    indexed = read_results(args.manifest, args.expected_commit)
    evaluate(indexed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
