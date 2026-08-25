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
    if len(sys.argv) < 2:
        raise SystemExit(
            "usage: summarize-greater-vector-issue-probe.py "
            "ANALYSIS_JSON [ANALYSIS_JSON ...]"
        )
    print(
        "variant,vcmp_events,vsel_events,vconv_events,vmax_events,sync_events,"
        "vector_active_us,kernel_span_us"
    )
    for value in sys.argv[1:]:
        path = Path(value)
        label = path.parent.name
        fields = summarize(path)
        print(label + "," + ",".join(str(field) for field in fields))


if __name__ == "__main__":
    main()
