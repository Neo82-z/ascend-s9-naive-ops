#!/usr/bin/env python3
"""Apply the recorded Greater experiment acceptance rules."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path


CORE_LABEL = re.compile(
    r"^core(?P<cores>[0-9]+)-mte3r(?P<rows>[148])"
    r"(?:-[A-Za-z0-9._-]+)?$"
)
LARGE_CORE_PROBES = (
    "fp16-two-sided-51rows-core",
    "fp16-two-sided-3000-padding",
)
MTE3_CANDIDATE_PROBES = (
    "fp16-two-sided-3000-padding",
    "fp16-reverse-two-sided-3000-padding",
)
MTE3_CONTROL = "fp16-two-sided-3072-control"
BALANCE_PROBES = (
    "fp16-two-sided-8193-two-segments",
    "fp16-two-sided-10000-two-segments",
)
DOUBLE_BUFFER_CANDIDATE_KEYS = {
    "fp16-middle-axis-reuse-other": "11",
    "fp16-middle-axis-reuse-self": "10",
}
DOUBLE_BUFFER_CONTROLS = (
    "fp16-db-control-two-sided-3000",
    "fp16-db-control-reverse-3000",
    "fp16-db-control-3072",
)
SCALAR_ROW_BATCH_CANDIDATE_KEYS = {
    "fp16-scalar-row-batch-self": "12",
    "fp16-scalar-row-batch-other": "13",
    "fp16-scalar-row-batch-self-long": "12",
    "fp16-scalar-row-batch-other-long": "13",
}
SCALAR_ROW_BATCH_CONTROL_KEYS = {
    "fp16-rb-control-two-sided-3000": "9",
    "fp16-rb-control-reverse-3000": "9",
    "fp16-rb-control-db-reuse-other": "11",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        choices=(
            "equivalence",
            "balance",
            "core",
            "mte3",
            "double-buffer",
            "scalar-row-batch",
        ),
    )
    parser.add_argument("summary_csv", nargs="+", type=Path)
    return parser.parse_args()


def read_rows(paths: list[Path]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in paths:
        with path.open(newline="", encoding="utf-8-sig") as file:
            current = list(csv.DictReader(file))
        if not current:
            raise ValueError(f"no rows in {path}")
        for row in current:
            if not row.get("repeat", "").startswith("median("):
                raise ValueError(f"{path} is not a median summary")
        rows.extend(current)
    return rows


def index_rows(rows: list[dict[str, str]]) -> dict[tuple[str, str], dict[str, str]]:
    indexed: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        key = (row["experiment"], row["label"])
        if key in indexed:
            raise ValueError(f"duplicate experiment/probe row: {key}")
        indexed[key] = row
    return indexed


def number(row: dict[str, str], field: str) -> float:
    value = row.get(field, "")
    if not value:
        raise ValueError(f"{field} is empty for {row.get('experiment')}/{row.get('label')}")
    return float(value)


def experiment_config(experiment: str) -> tuple[int, int]:
    match = CORE_LABEL.fullmatch(experiment)
    if not match:
        raise ValueError(f"unexpected experiment label: {experiment}")
    return int(match.group("cores")), int(match.group("rows"))


def experiments_by_config(
    experiments: set[str],
) -> dict[tuple[int, int], str]:
    """Require one uniquely named experiment for every tested configuration."""
    indexed: dict[tuple[int, int], str] = {}
    for experiment in sorted(experiments):
        config = experiment_config(experiment)
        if config in indexed:
            raise ValueError(
                "duplicate experiment configuration "
                f"{config}: {indexed[config]} and {experiment}"
            )
        indexed[config] = experiment
    return indexed


def evaluate_balance(rows: list[dict[str, str]]) -> int:
    indexed = index_rows(rows)
    experiments = sorted({row["experiment"] for row in rows})
    failed = False
    print("experiment,probe,task_us,core_spread,status")
    for experiment in experiments:
        for probe in BALANCE_PROBES:
            row = indexed.get((experiment, probe))
            if row is None:
                raise ValueError(f"missing {experiment}/{probe}")
            spread = number(row, "aiv_core_spread_over_mean")
            status = "PASS" if spread <= 0.20 else "FAIL"
            failed |= status == "FAIL"
            print(
                f"{experiment},{probe},{number(row, 'task_duration_us'):.6f},"
                f"{spread:.6f},{status}"
            )
    return int(failed)


def evaluate_equivalence(rows: list[dict[str, str]]) -> int:
    indexed = index_rows(rows)
    experiments = {row["experiment"] for row in rows}
    by_config = experiments_by_config(experiments)
    baseline = by_config.get((0, 1))
    explicit = by_config.get((40, 1))
    if baseline is None or explicit is None:
        raise ValueError(
            "equivalence requires one core0-mte3r1 and one "
            "core40-mte3r1 experiment"
        )
    probes = sorted(
        label for experiment, label in indexed if experiment == baseline
    )
    if not probes:
        raise ValueError(f"missing {baseline} rows")
    identity_fields = (
        "case",
        "dtype",
        "kernel_name",
        "tiling_key",
        "output_elements",
        "block_dim",
        "profiled_core_count",
    )
    failed = False
    print("probe,identity_equal,core0_task_us,core40_task_us,task_change")
    for probe in probes:
        left = indexed[(baseline, probe)]
        right = indexed.get((explicit, probe))
        if right is None:
            raise ValueError(f"missing {explicit}/{probe}")
        equal = all(left[field] == right[field] for field in identity_fields)
        failed |= not equal
        left_task = number(left, "task_duration_us")
        right_task = number(right, "task_duration_us")
        print(
            f"{probe},{str(equal).lower()},{left_task:.6f},{right_task:.6f},"
            f"{right_task / left_task - 1.0:.6f}"
        )
    return int(failed)


def evaluate_core(rows: list[dict[str, str]]) -> int:
    indexed = index_rows(rows)
    scores: list[tuple[float, int, str]] = []
    experiments = {row["experiment"] for row in rows}
    by_config = experiments_by_config(experiments)
    for (cores, batch_rows), experiment in sorted(by_config.items()):
        if cores == 0:
            raise ValueError(
                "core0 is the default-equivalence control, not a selectable cap"
            )
        if batch_rows != 1:
            raise ValueError(f"core selection requires mte3r1: {experiment}")
        task_sum = sum(
            number(indexed[(experiment, probe)], "task_duration_us")
            for probe in LARGE_CORE_PROBES
        )
        scores.append((task_sum, cores, experiment))
    fastest = min(score for score, _, _ in scores)
    eligible = [item for item in scores if item[0] <= fastest * 1.03]
    selected = min(eligible, key=lambda item: (item[1], item[0]))
    print("experiment,large_probe_task_sum_us,within_3_percent,selected")
    for score, _, experiment in sorted(scores, key=lambda item: item[1]):
        print(
            f"{experiment},{score:.6f},{str(score <= fastest * 1.03).lower()},"
            f"{str(experiment == selected[2]).lower()}"
        )
    print(f"selected_core_experiment={selected[2]}")
    return 0


def evaluate_mte3(rows: list[dict[str, str]]) -> int:
    indexed = index_rows(rows)
    experiments = {row["experiment"] for row in rows}
    by_config = experiments_by_config(experiments)
    configs = {experiment: config for config, experiment in by_config.items()}
    core_counts = {cores for cores, _ in configs.values()}
    if len(core_counts) != 1:
        raise ValueError("MTE3 comparison must use one fixed core cap")
    baseline = next(
        (experiment for experiment, (_, batch) in configs.items() if batch == 1),
        None,
    )
    if baseline is None:
        raise ValueError("MTE3 comparison is missing the mte3r1 baseline")

    retained: list[tuple[float, int, str]] = []
    print("experiment,both_3000_task_down,both_3000_mte3_down,control_regression,retain")
    for experiment, (_, batch_rows) in sorted(
        configs.items(), key=lambda item: item[1][1]
    ):
        if experiment == baseline:
            continue
        task_down = all(
            number(indexed[(experiment, probe)], "task_duration_us")
            < number(indexed[(baseline, probe)], "task_duration_us")
            for probe in MTE3_CANDIDATE_PROBES
        )
        mte3_down = all(
            number(indexed[(experiment, probe)], "aiv_mte3_time_mean_us")
            < number(indexed[(baseline, probe)], "aiv_mte3_time_mean_us")
            for probe in MTE3_CANDIDATE_PROBES
        )
        control_ratio = (
            number(indexed[(experiment, MTE3_CONTROL)], "task_duration_us")
            / number(indexed[(baseline, MTE3_CONTROL)], "task_duration_us")
            - 1.0
        )
        keep = task_down and mte3_down and control_ratio <= 0.05
        if keep:
            score = sum(
                number(indexed[(experiment, probe)], "task_duration_us")
                for probe in MTE3_CANDIDATE_PROBES
            )
            retained.append((score, batch_rows, experiment))
        print(
            f"{experiment},{str(task_down).lower()},{str(mte3_down).lower()},"
            f"{control_ratio:.6f},{str(keep).lower()}"
        )
    selected = min(retained, default=(0.0, 1, baseline), key=lambda item: (item[0], item[1]))
    print(f"selected_mte3_experiment={selected[2]}")
    return 0


def evaluate_feature(
    rows: list[dict[str, str]],
    *,
    feature_name: str,
    candidate_keys: dict[str, str],
    control_keys: dict[str, str],
    require_scalar_reduction: bool = False,
    max_candidate_spread_allowed: float | None = None,
) -> int:
    indexed = index_rows(rows)
    experiments = sorted({row["experiment"] for row in rows})
    if len(experiments) != 2:
        raise ValueError(
            f"{feature_name} comparison requires exactly two experiments"
        )

    baseline_candidates = []
    enabled_candidates = []
    for experiment in experiments:
        observed_candidates = {
            probe: indexed[(experiment, probe)].get("tiling_key", "")
            for probe in candidate_keys
        }
        observed_controls = {
            probe: indexed[(experiment, probe)].get("tiling_key", "")
            for probe in control_keys
        }
        if (
            set(observed_candidates.values()) == {"9"}
            and observed_controls == control_keys
        ):
            baseline_candidates.append(experiment)
        if (
            observed_candidates == candidate_keys
            and observed_controls == control_keys
        ):
            enabled_candidates.append(experiment)
    if len(baseline_candidates) != 1 or len(enabled_candidates) != 1:
        raise ValueError(
            "could not identify one key-9 baseline and one "
            f"{feature_name} candidate"
        )
    baseline = baseline_candidates[0]
    candidate = enabled_candidates[0]

    all_candidate_tasks_down = all(
        number(indexed[(candidate, probe)], "task_duration_us")
        < number(indexed[(baseline, probe)], "task_duration_us")
        for probe in candidate_keys
    )
    all_candidate_scalars_down = all(
        number(indexed[(candidate, probe)], "aiv_scalar_time_mean_us")
        < number(indexed[(baseline, probe)], "aiv_scalar_time_mean_us")
        for probe in candidate_keys
    )
    max_candidate_spread = max(
        number(indexed[(candidate, probe)], "aiv_core_spread_over_mean")
        for probe in candidate_keys
    )
    control_regressions = {
        probe: (
            number(indexed[(candidate, probe)], "task_duration_us")
            / number(indexed[(baseline, probe)], "task_duration_us")
            - 1.0
        )
        for probe in control_keys
    }
    max_control_regression = max(control_regressions.values())
    retain = (
        all_candidate_tasks_down
        and (all_candidate_scalars_down or not require_scalar_reduction)
        and (
            max_candidate_spread_allowed is None
            or max_candidate_spread <= max_candidate_spread_allowed
        )
        and max_control_regression <= 0.03
    )

    print(
        "probe,baseline_key,candidate_key,baseline_task_us,"
        "candidate_task_us,task_change,scalar_change,stage_overlap_change"
    )
    for probe in (*candidate_keys, *control_keys):
        baseline_row = indexed[(baseline, probe)]
        candidate_row = indexed[(candidate, probe)]
        baseline_task = number(baseline_row, "task_duration_us")
        candidate_task = number(candidate_row, "task_duration_us")
        scalar_change = (
            number(candidate_row, "aiv_scalar_time_mean_us")
            / number(baseline_row, "aiv_scalar_time_mean_us")
            - 1.0
        )
        overlap_change = (
            number(candidate_row, "data_stage_sum_over_aiv_mean")
            - number(baseline_row, "data_stage_sum_over_aiv_mean")
        )
        print(
            f"{probe},{baseline_row.get('tiling_key', '')},"
            f"{candidate_row.get('tiling_key', '')},{baseline_task:.6f},"
            f"{candidate_task:.6f},{candidate_task / baseline_task - 1.0:.6f},"
            f"{scalar_change:.6f},{overlap_change:.6f}"
        )
    print(
        f"all_candidate_tasks_down={str(all_candidate_tasks_down).lower()}"
    )
    print(
        f"all_candidate_scalars_down={str(all_candidate_scalars_down).lower()}"
    )
    print(f"max_candidate_core_spread={max_candidate_spread:.6f}")
    print(f"max_control_regression={max_control_regression:.6f}")
    normalized_name = feature_name.replace("-", "_")
    print(f"retain_{normalized_name}={str(retain).lower()}")
    print(
        f"selected_{normalized_name}_experiment="
        f"{candidate if retain else baseline}"
    )
    return 0


def evaluate_double_buffer(rows: list[dict[str, str]]) -> int:
    return evaluate_feature(
        rows,
        feature_name="double-buffer",
        candidate_keys=DOUBLE_BUFFER_CANDIDATE_KEYS,
        control_keys={probe: "9" for probe in DOUBLE_BUFFER_CONTROLS},
    )


def evaluate_scalar_row_batch(rows: list[dict[str, str]]) -> int:
    return evaluate_feature(
        rows,
        feature_name="scalar-row-batch",
        candidate_keys=SCALAR_ROW_BATCH_CANDIDATE_KEYS,
        control_keys=SCALAR_ROW_BATCH_CONTROL_KEYS,
        require_scalar_reduction=True,
        max_candidate_spread_allowed=0.20,
    )


def main() -> int:
    args = parse_args()
    rows = read_rows(args.summary_csv)
    if args.mode == "equivalence":
        return evaluate_equivalence(rows)
    if args.mode == "balance":
        return evaluate_balance(rows)
    if args.mode == "core":
        return evaluate_core(rows)
    if args.mode == "mte3":
        return evaluate_mte3(rows)
    if args.mode == "double-buffer":
        return evaluate_double_buffer(rows)
    return evaluate_scalar_row_batch(rows)


if __name__ == "__main__":
    raise SystemExit(main())
