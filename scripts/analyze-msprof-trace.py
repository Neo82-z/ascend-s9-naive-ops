#!/usr/bin/env python3
"""Summarize one msprof op simulator core trace without third-party packages."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any, Iterable


PIPE_ORDER = (
    "SCALAR",
    "SCALARLDST",
    "MTE2",
    "VECTOR",
    "MTE3",
    "FLOWCTRL",
    "ALL",
)
VECTOR_COMPUTE_PREFIXES = ("VCMP", "VSEL", "VCONV")


def union_duration(intervals: Iterable[tuple[float, float]]) -> float:
    merged: list[list[float]] = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return sum(end - start for start, end in merged)


def interval(events: list[dict[str, Any]]) -> tuple[float, float] | None:
    if not events:
        return None
    return (
        min(float(event["ts"]) for event in events),
        max(float(event["ts"]) + float(event.get("dur", 0.0)) for event in events),
    )


def relative_event(event: dict[str, Any], kernel_start: float) -> dict[str, Any]:
    args = event.get("args", {})
    return {
        "name": event["name"],
        "start_us": round(float(event["ts"]) - kernel_start, 6),
        "duration_us": round(float(event.get("dur", 0.0)), 6),
        "detail": args.get("detail", ""),
    }


def analyze(trace_path: Path) -> dict[str, Any]:
    document = json.loads(trace_path.read_text(encoding="utf-8"))
    events = document.get("traceEvents", [])

    process_names = {
        int(event["pid"]): event.get("args", {}).get("name", "")
        for event in events
        if event.get("ph") == "M" and event.get("name") == "process_name"
    }
    execution_events = [event for event in events if event.get("ph") == "X"]
    core_events = [
        event
        for event in execution_events
        if process_names.get(int(event.get("pid", -1))) in PIPE_ORDER
    ]
    core_interval = interval(core_events)
    if core_interval is None:
        raise ValueError("trace contains no recognized core execution events")
    kernel_start, kernel_end = core_interval

    lane_summaries: dict[str, Any] = {}
    for lane in PIPE_ORDER:
        lane_events = [
            event
            for event in core_events
            if process_names.get(int(event["pid"])) == lane
        ]
        instruction_counts = collections.Counter(event["name"] for event in lane_events)
        lane_summaries[lane] = {
            "event_count": len(lane_events),
            "active_union_us": round(
                union_duration(
                    (
                        float(event["ts"]),
                        float(event["ts"]) + float(event.get("dur", 0.0)),
                    )
                    for event in lane_events
                ),
                6,
            ),
            "instruction_counts": dict(sorted(instruction_counts.items())),
        }

    def lane_events(lane: str) -> list[dict[str, Any]]:
        return [
            event
            for event in core_events
            if process_names.get(int(event["pid"])) == lane
        ]

    mte2_moves = [
        event
        for event in lane_events("MTE2")
        if event["name"].startswith("MOV")
    ]
    input_moves = [
        event
        for event in mte2_moves
        if "Src:OUT,Dst:UB" in event.get("args", {}).get("detail", "")
        and event["name"] == "MOV_SRC_TO_DST_ALIGN"
    ]
    mte3_moves = [
        event
        for event in lane_events("MTE3")
        if event["name"].startswith("MOV")
        and "Src:UB,Dst:OUT" in event.get("args", {}).get("detail", "")
    ]
    vector_compute = [
        event
        for event in lane_events("VECTOR")
        if event["name"].startswith(VECTOR_COMPUTE_PREFIXES)
    ]

    input_interval = interval(input_moves)
    output_interval = interval(mte3_moves)
    compute_interval = interval(vector_compute)

    phases: dict[str, float | None] = {
        "kernel_span_us": round(kernel_end - kernel_start, 6),
        "setup_before_main_input_us": None,
        "main_input_window_us": None,
        "vector_compute_window_us": None,
        "output_window_us": None,
        "main_data_path_window_us": None,
        "drain_after_output_us": None,
    }
    if input_interval is not None:
        phases["setup_before_main_input_us"] = round(
            input_interval[0] - kernel_start, 6
        )
        phases["main_input_window_us"] = round(
            input_interval[1] - input_interval[0], 6
        )
    if compute_interval is not None:
        phases["vector_compute_window_us"] = round(
            compute_interval[1] - compute_interval[0], 6
        )
    if output_interval is not None:
        phases["output_window_us"] = round(
            output_interval[1] - output_interval[0], 6
        )
        phases["drain_after_output_us"] = round(kernel_end - output_interval[1], 6)
    if input_interval is not None and output_interval is not None:
        phases["main_data_path_window_us"] = round(
            output_interval[1] - input_interval[0], 6
        )

    flow_endpoints: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for event in events:
        if event.get("ph") not in ("s", "t"):
            continue
        key = (str(event.get("cat", "")), str(event.get("id", "")))
        flow_endpoints.setdefault(key, {})[event["ph"]] = event

    flows = []
    for (category, flow_id), endpoints in sorted(flow_endpoints.items()):
        if "s" not in endpoints or "t" not in endpoints:
            continue
        source = endpoints["s"]
        target = endpoints["t"]
        flows.append(
            {
                "category": category,
                "id": flow_id,
                "source_lane": process_names.get(int(source["pid"]), str(source["pid"])),
                "target_lane": process_names.get(int(target["pid"]), str(target["pid"])),
                "source_us": round(float(source["ts"]) - kernel_start, 6),
                "target_us": round(float(target["ts"]) - kernel_start, 6),
                "distance_us": round(float(target["ts"]) - float(source["ts"]), 6),
            }
        )

    sync_events = [
        event
        for event in core_events
        if event["name"] in ("SET_FLAG", "WAIT_FLAG", "BAR")
    ]
    sync_counts = collections.Counter(
        (
            process_names.get(int(event["pid"]), str(event["pid"])),
            event["name"],
        )
        for event in sync_events
    )

    sync_event_details = []
    for event in sorted(sync_events, key=lambda item: float(item["ts"])):
        detail = relative_event(event, kernel_start)
        detail["lane"] = process_names.get(
            int(event["pid"]), str(event["pid"])
        )
        sync_event_details.append(detail)

    return {
        "schema_version": 2,
        "trace_file": trace_path.name,
        "trace_display_time_unit": document.get("displayTimeUnit"),
        "phases": phases,
        "lanes": lane_summaries,
        "main_input_moves": [
            relative_event(event, kernel_start)
            for event in sorted(input_moves, key=lambda item: float(item["ts"]))
        ],
        "vector_compute": [
            relative_event(event, kernel_start)
            for event in sorted(vector_compute, key=lambda item: float(item["ts"]))
        ],
        "output_moves": [
            relative_event(event, kernel_start)
            for event in sorted(mte3_moves, key=lambda item: float(item["ts"]))
        ],
        "sync_counts": {
            f"{lane}:{instruction}": count
            for (lane, instruction), count in sorted(sync_counts.items())
        },
        "sync_events": sync_event_details,
        "flows": flows,
        "source_mapped_event_count": sum(
            bool(event.get("args", {}).get("code")) for event in core_events
        ),
    }


def render_markdown(summary: dict[str, Any]) -> str:
    phases = summary["phases"]
    lines = [
        "# msprof simulator trace summary",
        "",
        "## Phase windows",
        "",
        "| Metric | Time (us) |",
        "| --- | ---: |",
    ]
    for name, value in phases.items():
        lines.append(f"| `{name}` | {value if value is not None else 'n/a'} |")

    lines.extend(
        [
            "",
            "## Lane activity",
            "",
            "Union time measures intervals where at least one event on the lane is active; "
            "it must not be added across lanes.",
            "",
            "| Lane | Events | Active union (us) |",
            "| --- | ---: | ---: |",
        ]
    )
    for lane in PIPE_ORDER:
        lane_summary = summary["lanes"][lane]
        lines.append(
            f"| {lane} | {lane_summary['event_count']} | "
            f"{lane_summary['active_union_us']} |"
        )

    lines.extend(["", "## Main vector instructions", ""])
    for event in summary["vector_compute"]:
        lines.append(
            f"- `{event['name']}` starts at {event['start_us']} us and runs for "
            f"{event['duration_us']} us."
        )
    lines.extend(
        [
            "",
            f"Source-mapped events: {summary['source_mapped_event_count']}",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="core*.veccore*/trace.json")
    parser.add_argument(
        "--format", choices=("markdown", "json"), default="markdown"
    )
    args = parser.parse_args()

    summary = analyze(args.trace)
    if args.format == "json":
        print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(render_markdown(summary))


if __name__ == "__main__":
    main()
