#!/usr/bin/env python3
"""Print a compact decision table from a Greater pipeline profile CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def value(row: dict[str, str], field: str) -> float:
    raw = row.get(field, "")
    return float(raw) if raw else float("nan")


def percent(raw: float) -> str:
    return "n/a" if raw != raw else f"{100.0 * raw:.1f}%"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("summary_csv", type=Path)
    args = parser.parse_args()

    with args.summary_csv.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"no profile rows in {args.summary_csv}")

    print("# Greater pipeline profile summary")
    print()
    print(
        "| Label | Key | Elements | Task (us) | ns/element | AIV mean (us) | "
        "Core spread | Scalar | MTE2 | Vector | MTE3 | Stage sum / AIV |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    by_label = {}
    for row in rows:
        by_label[row["label"]] = row
        print(
            f"| {row['label']} | {row.get('tiling_key', '')} | "
            f"{row.get('output_elements', '')} | "
            f"{value(row, 'task_duration_us'):.3f} | "
            f"{value(row, 'task_ns_per_element'):.6f} | "
            f"{value(row, 'aiv_time_mean_us'):.3f} | "
            f"{percent(value(row, 'aiv_core_spread_over_mean'))} | "
            f"{percent(value(row, 'aiv_scalar_ratio_mean'))} | "
            f"{percent(value(row, 'aiv_mte2_ratio_mean'))} | "
            f"{percent(value(row, 'aiv_vec_ratio_mean'))} | "
            f"{percent(value(row, 'aiv_mte3_ratio_mean'))} | "
            f"{value(row, 'data_stage_sum_over_aiv_mean'):.3f} |"
        )

    print()
    print("## Boundary checks")
    print()
    pairs = (
        (
            "fp16-two-sided-8192-one-segment",
            "fp16-two-sided-8193-two-segments",
            "8192 -> 8193 segment boundary",
        ),
        (
            "fp16-two-sided-1row-core",
            "fp16-two-sided-2rows-core",
            "about 1 -> 2 rows per core",
        ),
    )
    for before_label, after_label, description in pairs:
        before = by_label.get(before_label)
        after = by_label.get(after_label)
        if before is None or after is None:
            print(f"- {description}: missing one or both probes")
            continue
        before_task = value(before, "task_duration_us")
        after_task = value(after, "task_duration_us")
        task_change = after_task / before_task - 1.0
        before_elements = value(before, "output_elements")
        after_elements = value(after, "output_elements")
        element_change = after_elements / before_elements - 1.0
        print(
            f"- {description}: Task {percent(task_change)}, elements "
            f"{percent(element_change)}, after-core-spread "
            f"{percent(value(after, 'aiv_core_spread_over_mean'))}."
        )

    print()
    print(
        "A large 8193/10000 core spread points to unequal-segment scheduling, "
        "not double buffering. A high Scalar ratio points to control/address "
        "work. Consider double buffering only after both are under control and "
        "the instruction trace still shows repeated MTE/Vector/MTE3 serialization."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
