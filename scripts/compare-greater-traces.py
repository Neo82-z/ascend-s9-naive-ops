#!/usr/bin/env python3
"""Compare paired Greater msprof simulator summaries core by core."""

from __future__ import annotations

import argparse
import collections
import json
import statistics
from pathlib import Path
from typing import Any, Iterable


LANES = ("SCALAR", "SCALARLDST", "MTE2", "VECTOR", "MTE3", "FLOWCTRL")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="key-9 trace evidence root")
    parser.add_argument("candidate", type=Path, help="key-10/11 trace evidence root")
    parser.add_argument("--baseline-label", default="key9")
    parser.add_argument("--candidate-label", default="candidate")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def load_summaries(root: Path) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for path in sorted(root.rglob("*-summary.json")):
        name = path.name.removesuffix("-summary.json")
        if name in result:
            raise ValueError(f"duplicate core summary {name!r} under {root}")
        document = json.loads(path.read_text(encoding="utf-8"))
        if int(document.get("schema_version", 0)) < 2:
            raise ValueError(f"trace summary is too old: {path}")
        result[name] = document
    if not result:
        raise ValueError(f"no *-summary.json files found under {root}")
    return result


def number(document: dict[str, Any], *keys: str) -> float | None:
    value: Any = document
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return None if value is None else float(value)


def median(values: Iterable[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return statistics.median(present) if present else None


def merge_intervals(events: Iterable[dict[str, Any]]) -> list[tuple[float, float]]:
    intervals = sorted(
        (
            float(event["start_us"]),
            float(event["start_us"]) + float(event.get("duration_us", 0.0)),
        )
        for event in events
        if float(event.get("duration_us", 0.0)) > 0.0
    )
    merged: list[list[float]] = []
    for start, end in intervals:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def overlap_duration(
    left_events: Iterable[dict[str, Any]],
    right_events: Iterable[dict[str, Any]],
) -> float:
    left = merge_intervals(left_events)
    right = merge_intervals(right_events)
    left_index = 0
    right_index = 0
    overlap = 0.0
    while left_index < len(left) and right_index < len(right):
        left_start, left_end = left[left_index]
        right_start, right_end = right[right_index]
        overlap += max(0.0, min(left_end, right_end) - max(left_start, right_start))
        if left_end <= right_end:
            left_index += 1
        else:
            right_index += 1
    return overlap


def event_overlap(document: dict[str, Any], left: str, right: str) -> float:
    return overlap_duration(document.get(left, []), document.get(right, []))


def sync_duration(document: dict[str, Any], instruction: str) -> float:
    return sum(
        float(event.get("duration_us", 0.0))
        for event in document.get("sync_events", [])
        if event.get("name") == instruction
    )


def flow_distance(document: dict[str, Any]) -> float | None:
    distances = [
        float(flow["distance_us"])
        for flow in document.get("flows", [])
        if flow.get("distance_us") is not None
    ]
    return statistics.median(distances) if distances else None


def aggregate_instruction_counts(
    documents: Iterable[dict[str, Any]],
) -> collections.Counter[tuple[str, str]]:
    counts: collections.Counter[tuple[str, str]] = collections.Counter()
    for document in documents:
        for lane in LANES:
            instructions = document.get("lanes", {}).get(lane, {}).get(
                "instruction_counts", {}
            )
            for instruction, count in instructions.items():
                counts[(lane, instruction)] += int(count)
    return counts


def aggregate_sync_counts(
    documents: Iterable[dict[str, Any]],
) -> collections.Counter[str]:
    counts: collections.Counter[str] = collections.Counter()
    for document in documents:
        for instruction, count in document.get("sync_counts", {}).items():
            counts[instruction] += int(count)
    return counts


def format_number(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.6f}"


def format_change(baseline: float | None, candidate: float | None) -> str:
    if baseline is None or candidate is None or baseline == 0.0:
        return "n/a"
    return f"{(candidate / baseline - 1.0) * 100.0:+.3f}%"


def render_report(
    baseline_root: Path,
    candidate_root: Path,
    baseline_label: str,
    candidate_label: str,
) -> str:
    baseline = load_summaries(baseline_root)
    candidate = load_summaries(candidate_root)
    common = sorted(set(baseline) & set(candidate))
    if not common:
        raise ValueError("baseline and candidate have no common core summaries")
    if set(baseline) != set(candidate):
        missing_candidate = sorted(set(baseline) - set(candidate))
        missing_baseline = sorted(set(candidate) - set(baseline))
        raise ValueError(
            "trace core sets differ: "
            f"missing_candidate={missing_candidate}, "
            f"missing_baseline={missing_baseline}"
        )

    baseline_spans = {
        core: number(baseline[core], "phases", "kernel_span_us")
        for core in common
    }
    span_values = [value for value in baseline_spans.values() if value is not None]
    if not span_values:
        raise ValueError("baseline summaries do not contain kernel spans")
    median_span = statistics.median(span_values)
    representative = min(
        common,
        key=lambda core: abs((baseline_spans[core] or 0.0) - median_span),
    )
    slowest = max(common, key=lambda core: baseline_spans[core] or 0.0)
    paired_span_changes = []
    for core in common:
        baseline_span = baseline_spans[core]
        candidate_span = number(candidate[core], "phases", "kernel_span_us")
        if (
            baseline_span is not None
            and baseline_span > 0.0
            and candidate_span is not None
        ):
            paired_span_changes.append(candidate_span / baseline_span - 1.0)
    if not paired_span_changes:
        raise ValueError("paired summaries do not contain comparable kernel spans")

    metric_rows: list[tuple[str, list[float | None], list[float | None]]] = []

    def phase_values(documents: dict[str, dict[str, Any]], field: str) -> list[float | None]:
        return [number(documents[core], "phases", field) for core in common]

    def lane_values(documents: dict[str, dict[str, Any]], lane: str) -> list[float | None]:
        return [
            number(documents[core], "lanes", lane, "active_union_us")
            for core in common
        ]

    metric_rows.extend(
        [
            (
                "kernel span",
                phase_values(baseline, "kernel_span_us"),
                phase_values(candidate, "kernel_span_us"),
            ),
            (
                "main data path",
                phase_values(baseline, "main_data_path_window_us"),
                phase_values(candidate, "main_data_path_window_us"),
            ),
        ]
    )
    for lane in ("SCALAR", "SCALARLDST", "MTE2", "VECTOR", "MTE3"):
        metric_rows.append(
            (f"{lane} active union", lane_values(baseline, lane), lane_values(candidate, lane))
        )

    overlap_specs = (
        ("MTE2∩Vector overlap", "main_input_moves", "vector_compute"),
        ("Vector∩MTE3 overlap", "vector_compute", "output_moves"),
        ("MTE2∩MTE3 overlap", "main_input_moves", "output_moves"),
    )
    for label, left, right in overlap_specs:
        metric_rows.append(
            (
                label,
                [event_overlap(baseline[core], left, right) for core in common],
                [event_overlap(candidate[core], left, right) for core in common],
            )
        )
    for instruction in ("WAIT_FLAG", "SET_FLAG", "BAR"):
        metric_rows.append(
            (
                f"{instruction} duration",
                [sync_duration(baseline[core], instruction) for core in common],
                [sync_duration(candidate[core], instruction) for core in common],
            )
        )
    metric_rows.append(
        (
            "flow distance",
            [flow_distance(baseline[core]) for core in common],
            [flow_distance(candidate[core]) for core in common],
        )
    )

    lines = [
        "# Greater instruction trace comparison",
        "",
        f"- Baseline: `{baseline_label}` from `{baseline_root}`",
        f"- Candidate: `{candidate_label}` from `{candidate_root}`",
        f"- Paired cores: {len(common)}",
        f"- Faster candidate cores: "
        f"{sum(change < 0.0 for change in paired_span_changes)}/{len(paired_span_changes)}",
        "- Paired kernel-span change (min/median/max): "
        f"{min(paired_span_changes) * 100.0:+.3f}% / "
        f"{statistics.median(paired_span_changes) * 100.0:+.3f}% / "
        f"{max(paired_span_changes) * 100.0:+.3f}%",
        f"- Representative baseline-median core: `{representative}`",
        f"- Slowest baseline core: `{slowest}`",
        "",
        "## Median paired-core metrics",
        "",
        "Overlap is the intersection of source-to-UB moves, vector compute, and "
        "UB-to-output move intervals. Larger overlap is useful only when kernel span "
        "does not regress.",
        "",
        f"| Metric (us) | {baseline_label} | {candidate_label} | Change |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label, baseline_values, candidate_values in metric_rows:
        baseline_median = median(baseline_values)
        candidate_median = median(candidate_values)
        lines.append(
            f"| {label} | {format_number(baseline_median)} | "
            f"{format_number(candidate_median)} | "
            f"{format_change(baseline_median, candidate_median)} |"
        )

    lines.extend(
        [
            "",
            "## Representative and slowest cores",
            "",
            f"| Core | {baseline_label} span (us) | {candidate_label} span (us) | Change |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for core in dict.fromkeys((representative, slowest)):
        baseline_value = baseline_spans[core]
        candidate_value = number(candidate[core], "phases", "kernel_span_us")
        lines.append(
            f"| `{core}` | {format_number(baseline_value)} | "
            f"{format_number(candidate_value)} | "
            f"{format_change(baseline_value, candidate_value)} |"
        )

    baseline_documents = [baseline[core] for core in common]
    candidate_documents = [candidate[core] for core in common]
    baseline_lane_counts = collections.Counter(
        {
            lane: sum(
                int(document.get("lanes", {}).get(lane, {}).get("event_count", 0))
                for document in baseline_documents
            )
            for lane in LANES
        }
    )
    candidate_lane_counts = collections.Counter(
        {
            lane: sum(
                int(document.get("lanes", {}).get(lane, {}).get("event_count", 0))
                for document in candidate_documents
            )
            for lane in LANES
        }
    )
    lines.extend(
        [
            "",
            "## Total lane event counts",
            "",
            f"| Lane | {baseline_label} | {candidate_label} | Delta |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for lane in LANES:
        lines.append(
            f"| {lane} | {baseline_lane_counts[lane]} | "
            f"{candidate_lane_counts[lane]} | "
            f"{candidate_lane_counts[lane] - baseline_lane_counts[lane]:+d} |"
        )

    baseline_sync = aggregate_sync_counts(baseline_documents)
    candidate_sync = aggregate_sync_counts(candidate_documents)
    lines.extend(
        [
            "",
            "## Synchronization counts",
            "",
            f"| Lane/instruction | {baseline_label} | {candidate_label} | Delta |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for instruction in sorted(set(baseline_sync) | set(candidate_sync)):
        lines.append(
            f"| `{instruction}` | {baseline_sync[instruction]} | "
            f"{candidate_sync[instruction]} | "
            f"{candidate_sync[instruction] - baseline_sync[instruction]:+d} |"
        )
    if not baseline_sync and not candidate_sync:
        lines.append("| _none_ | 0 | 0 | 0 |")

    baseline_instructions = aggregate_instruction_counts(baseline_documents)
    candidate_instructions = aggregate_instruction_counts(candidate_documents)
    changed = []
    for key in set(baseline_instructions) | set(candidate_instructions):
        delta = candidate_instructions[key] - baseline_instructions[key]
        if delta:
            changed.append((abs(delta), key, delta))
    changed.sort(key=lambda item: (-item[0], item[1]))
    lines.extend(
        [
            "",
            "## Largest instruction-count deltas",
            "",
            f"| Lane/instruction | {baseline_label} | {candidate_label} | Delta |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for _, (lane, instruction), delta in changed[:20]:
        lines.append(
            f"| `{lane}:{instruction}` | {baseline_instructions[(lane, instruction)]} | "
            f"{candidate_instructions[(lane, instruction)]} | {delta:+d} |"
        )
    if not changed:
        lines.append("| _no changed instruction counts_ | 0 | 0 | 0 |")

    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    report = render_report(
        args.baseline,
        args.candidate,
        args.baseline_label,
        args.candidate_label,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    print(report, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
