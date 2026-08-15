#!/usr/bin/env python3
"""Evaluate the fixed mono-r8 / mono-r4 / pipelined-r8c4 experiment."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


CONFIGS = ("mono-r8", "mono-r4", "pipe-r8c4")
PASSES = ("forward", "reverse")
CANDIDATE_KEYS = {
    "fp16-scalar-row-batch-self": "12",
    "fp16-scalar-row-batch-other": "13",
    "fp16-scalar-row-batch-self-long": "12",
    "fp16-scalar-row-batch-other-long": "13",
}
CONTROL_KEYS = {
    "fp16-rb-control-two-sided-3000": "9",
    "fp16-rb-control-reverse-3000": "9",
    "fp16-rb-control-db-reuse-other": "11",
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    return parser.parse_args()


def number(row: dict[str, str], field: str) -> float:
    value = row.get(field, "")
    if not value:
        raise ValueError(
            f"missing {field} for {row.get('experiment')}/{row.get('label')}"
        )
    return float(value)


def geometric_mean(left: float, right: float) -> float:
    return math.sqrt(left * right)


def read_results(
    manifest_path: Path,
) -> dict[tuple[str, str, str], dict[str, str]]:
    with manifest_path.open(newline="", encoding="utf-8-sig") as file:
        manifest = list(csv.DictReader(file))
    expected = {(config, run_pass) for config in CONFIGS for run_pass in PASSES}
    observed = {(row["config"], row["pass"]) for row in manifest}
    if observed != expected or len(manifest) != len(expected):
        raise ValueError(
            f"manifest states differ: expected {sorted(expected)}, got {sorted(observed)}"
        )

    indexed: dict[tuple[str, str, str], dict[str, str]] = {}
    for state in manifest:
        summary = Path(state["summary"])
        with summary.open(newline="", encoding="utf-8-sig") as file:
            rows = list(csv.DictReader(file))
        if not rows:
            raise ValueError(f"empty summary: {summary}")
        for row in rows:
            if not row.get("repeat", "").startswith("median("):
                raise ValueError(f"not a median summary: {summary}")
            key = (state["config"], state["pass"], row["label"])
            if key in indexed:
                raise ValueError(f"duplicate result: {key}")
            indexed[key] = row
    return indexed


def validate_keys(
    indexed: dict[tuple[str, str, str], dict[str, str]],
) -> None:
    for config in CONFIGS:
        for run_pass in PASSES:
            for probe, expected_key in {**CANDIDATE_KEYS, **CONTROL_KEYS}.items():
                row = indexed.get((config, run_pass, probe))
                if row is None:
                    raise ValueError(f"missing {config}/{run_pass}/{probe}")
                observed_key = row.get("tiling_key", "")
                if observed_key != expected_key:
                    raise ValueError(
                        f"unexpected key for {config}/{run_pass}/{probe}: "
                        f"expected {expected_key}, got {observed_key or 'missing'}"
                    )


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
        "path,config,short_forward_change,short_reverse_change,"
        "long_forward_change,long_reverse_change,max_scalar_change,"
        "short_overlap_delta,mechanism_candidate"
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
            keep = (
                changes["short_forward"] < 0.0
                and changes["short_reverse"] < 0.0
                and max(changes["long_forward"], changes["long_reverse"])
                <= 0.03
                and max(scalar_changes) <= 0.10
                and overlap_delta > 0.0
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
                f"{overlap_delta:.6f},{str(keep).lower()}"
            )
        recommendations[path] = (
            min(accepted)[1] if accepted else "none"
        )

    print(f"recommended_key12_config={recommendations['key12']}")
    print(f"recommended_key13_config={recommendations['key13']}")
    print("submission_decision=requires-comparison-with-key9")


def main() -> int:
    indexed = read_results(parse_args().manifest)
    validate_keys(indexed)
    evaluate(indexed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
