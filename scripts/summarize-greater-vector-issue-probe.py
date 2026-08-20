#!/usr/bin/env python3
"""Compare dynamic simulator counts for Greater vector issue probes."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def summarize(path: Path) -> tuple[int, int, int, int, int, float, float]:
    summary = json.loads(path.read_text(encoding="utf-8"))
    instructions = summary["lanes"]["VECTOR"]["instruction_counts"]
    compare_count = sum(
        count for name, count in instructions.items() if name.startswith("VCMP")
    )
    select_count = sum(
        count for name, count in instructions.items() if name.startswith("VSEL")
    )
    cast_count = sum(
        count for name, count in instructions.items() if name.startswith("VCONV")
    )
    max_count = sum(
        count for name, count in instructions.items() if name.startswith("VMAX")
    )
    sync_count = sum(summary["sync_counts"].values())
    return (
        compare_count,
        select_count,
        cast_count,
        max_count,
        sync_count,
        float(summary["lanes"]["VECTOR"]["active_union_us"]),
        float(summary["phases"]["kernel_span_us"]),
    )


def main() -> None:
    if len(sys.argv) != 7:
        raise SystemExit(
            "usage: summarize-greater-vector-issue-probe.py "
            "ROW_LOOP_JSON REPEAT_STRIDE_JSON FLAT_COUNT_JSON "
            "INT32_ROW_LOOP_JSON INT32_FLAT_MATERIALIZED_JSON "
            "INT32_UB_BROADCAST_FLAT_JSON"
        )
    labels = (
        "row_loop",
        "repeat_stride",
        "flat_count",
        "int32_row_loop",
        "int32_flat_materialized",
        "int32_ub_broadcast_flat",
    )
    print(
        "variant,vcmp_events,vsel_events,vconv_events,vmax_events,sync_events,"
        "vector_active_us,kernel_span_us"
    )
    for label, value in zip(labels, sys.argv[1:]):
        fields = summarize(Path(value))
        print(label + "," + ",".join(str(field) for field in fields))


if __name__ == "__main__":
    main()
