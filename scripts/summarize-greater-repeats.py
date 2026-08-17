#!/usr/bin/env python3
"""Reduce repeated Greater profile rows to one median row per probe.

The input is the append-only CSV emitted by profile-greater-case2.sh. Static
identity fields must agree across repeats; every measured numeric field is
reduced independently with statistics.median.
"""

from __future__ import annotations

import argparse
import csv
import statistics
from collections import OrderedDict
from pathlib import Path


GROUP_FIELDS = ("experiment", "label", "case", "dtype")
STATIC_FIELDS = (
    "timestamp_utc",
    "commit",
    "worktree",
    "experiment",
    "label",
    "case",
    "dtype",
    "kernel_name",
    "tiling_key",
    "output_elements",
    "block_dim",
    "profiled_core_count",
)
OPTIONAL_STATIC_FIELDS = (
    "profile_protocol",
    "profile_scope",
    "profile_range",
    "application_warmup",
    "application_iterations",
    "msprof_warmup",
    "selected_op_count",
    "physical_soc",
    "physical_chip_version",
    "pcie_bus_id",
    "npu_device_id",
    "npu_chip_id",
    "compile_target",
    "simulator_target",
    "cann_version",
    "ops_version",
    "ascend_opp_path",
    "driver_version",
    "hardware_fingerprint",
    "toolchain_fingerprint",
    "runtime_device_id",
    "runtime_device_count",
    "runtime_device_name",
    "torch_version",
    "torch_npu_version",
    "build_commit",
    "custom_opapi_sha256",
)
PATH_FIELDS = {"basic_csv", "pipe_csv"}
NON_NUMERIC_FIELDS = (
    set(STATIC_FIELDS) | set(OPTIONAL_STATIC_FIELDS) | {"repeat"} | PATH_FIELDS
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("output_csv", type=Path)
    parser.add_argument("expected_repeats", type=int, nargs="?")
    return parser.parse_args()


def median_text(values: list[str]) -> str:
    present = [float(value) for value in values if value not in ("", "NA")]
    if not present:
        return ""
    return f"{statistics.median(present):.9f}".rstrip("0").rstrip(".")


def main() -> int:
    args = parse_args()
    if args.expected_repeats is not None and args.expected_repeats < 1:
        raise ValueError("expected_repeats must be positive")

    with args.input_csv.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        fieldnames = reader.fieldnames
        rows = list(reader)
    if not fieldnames or not rows:
        raise ValueError(f"no profile rows in {args.input_csv}")
    required = set(GROUP_FIELDS + STATIC_FIELDS + ("repeat", "pipe_csv"))
    missing = required - set(fieldnames)
    if missing:
        raise ValueError(f"profile CSV is missing fields: {sorted(missing)}")

    groups: OrderedDict[tuple[str, ...], list[dict[str, str]]] = OrderedDict()
    for row in rows:
        key = tuple(row[field] for field in GROUP_FIELDS)
        groups.setdefault(key, []).append(row)

    output_rows: list[dict[str, str]] = []
    for key, group in groups.items():
        repeats = [row["repeat"] for row in group]
        if len(repeats) != len(set(repeats)):
            raise ValueError(f"duplicate repeats for {key}: {repeats}")
        if args.expected_repeats is not None and len(group) != args.expected_repeats:
            raise ValueError(
                f"expected {args.expected_repeats} repeats for {key}, got {len(group)}"
            )
        for field in (*STATIC_FIELDS, *OPTIONAL_STATIC_FIELDS):
            if field not in fieldnames:
                continue
            values = {row[field] for row in group}
            if len(values) != 1:
                raise ValueError(f"{field} changed across repeats for {key}: {values}")

        reduced = dict(group[0])
        reduced["repeat"] = f"median({len(group)})"
        for field in PATH_FIELDS:
            if field in fieldnames:
                reduced[field] = ";".join(row[field] for row in group)
        for field in fieldnames:
            if field not in NON_NUMERIC_FIELDS:
                reduced[field] = median_text([row[field] for row in group])
        output_rows.append(reduced)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)
    print(f"wrote {len(output_rows)} median rows to {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
