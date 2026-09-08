#!/usr/bin/env python3
"""Summarize per-task L2 counters from an msprof op_summary CSV."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path


CHANNELS = {
    "r0": ("read_cache_hit", "read_cache_miss_allocate"),
    "r1": ("read_cache_hit", "read_cache_miss_allocate"),
    "write": ("write_cache_hit", "write_cache_miss_allocate"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("op_summary", type=Path)
    parser.add_argument("--op-name", required=True)
    parser.add_argument("--core", choices=("aiv", "aic"), default="aiv")
    parser.add_argument("--skip-rows", type=int, default=0)
    return parser.parse_args()


def number(row: dict[str, str], column: str) -> float:
    value = row.get(column, "").strip()
    return float(value) if value else 0.0


def main() -> int:
    args = parse_args()
    if args.skip_rows < 0:
        raise ValueError("--skip-rows must be non-negative")

    with args.op_summary.open(newline="", encoding="utf-8-sig") as stream:
        rows = [
            row
            for row in csv.DictReader(stream)
            if row.get("Op Name") == args.op_name
        ]
    rows.sort(key=lambda row: number(row, "Task Start Time(us)"))
    selected = rows[args.skip_rows :]
    if not selected:
        raise ValueError(
            f"no rows remain for {args.op_name!r} after skipping {args.skip_rows}"
        )

    result: dict[str, object] = {
        "source": str(args.op_summary),
        "op_name": args.op_name,
        "core": args.core,
        "matched_rows": len(rows),
        "skipped_rows": args.skip_rows,
        "selected_rows": len(selected),
        "task_duration_median_us": statistics.median(
            number(row, "Task Duration(us)") for row in selected
        ),
    }
    for channel, suffixes in CHANNELS.items():
        if channel in {"r0", "r1"}:
            hit_suffix, miss_suffix = suffixes
            hit_column = f"{args.core}_{channel}_{hit_suffix}"
            miss_column = f"{args.core}_{channel}_{miss_suffix}"
        else:
            hit_column = f"{args.core}_{suffixes[0]}"
            miss_column = f"{args.core}_{suffixes[1]}"
        hit = sum(number(row, hit_column) for row in selected)
        miss = sum(number(row, miss_column) for row in selected)
        total = hit + miss
        result[channel] = {
            "hit": int(hit),
            "miss_allocate": int(miss),
            "hit_percent": 100.0 * hit / total if total else None,
        }

    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
