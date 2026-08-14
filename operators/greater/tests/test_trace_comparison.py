#!/usr/bin/env python3
"""Unit tests for Greater simulator trace analysis and paired comparison."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import ModuleType


REPO_ROOT = Path(__file__).resolve().parents[3]


def load_script(name: str, relative_path: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / relative_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {relative_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


analyzer = load_script("analyze_msprof_trace", "scripts/analyze-msprof-trace.py")
comparator = load_script("compare_greater_traces", "scripts/compare-greater-traces.py")


def summary(kernel_span: float, overlap_shift: float) -> dict:
    lanes = {}
    for lane in comparator.LANES:
        lanes[lane] = {
            "event_count": 2,
            "active_union_us": kernel_span / 2,
            "instruction_counts": {f"{lane}_OP": 2},
        }
    return {
        "schema_version": 2,
        "phases": {
            "kernel_span_us": kernel_span,
            "main_data_path_window_us": kernel_span - 1,
        },
        "lanes": lanes,
        "main_input_moves": [
            {"name": "MOV", "start_us": 1.0, "duration_us": 4.0}
        ],
        "vector_compute": [
            {
                "name": "VCMP",
                "start_us": 3.0 - overlap_shift,
                "duration_us": 4.0,
            }
        ],
        "output_moves": [
            {
                "name": "MOV",
                "start_us": 6.0 - overlap_shift,
                "duration_us": 3.0,
            }
        ],
        "sync_counts": {"SCALAR:WAIT_FLAG": 2},
        "sync_events": [
            {
                "name": "WAIT_FLAG",
                "lane": "SCALAR",
                "start_us": 2.0,
                "duration_us": 1.0,
            }
        ],
        "flows": [{"distance_us": 1.5}],
    }


class TraceAnalysisTest(unittest.TestCase):
    def test_analyzer_preserves_sync_event_duration_and_lane(self) -> None:
        trace = {
            "displayTimeUnit": "us",
            "traceEvents": [
                {"ph": "M", "name": "process_name", "pid": 1, "args": {"name": "SCALAR"}},
                {"ph": "M", "name": "process_name", "pid": 2, "args": {"name": "MTE2"}},
                {"ph": "M", "name": "process_name", "pid": 3, "args": {"name": "VECTOR"}},
                {"ph": "M", "name": "process_name", "pid": 4, "args": {"name": "MTE3"}},
                {"ph": "X", "pid": 1, "name": "WAIT_FLAG", "ts": 0.0, "dur": 1.25},
                {
                    "ph": "X",
                    "pid": 2,
                    "name": "MOV_SRC_TO_DST_ALIGN",
                    "ts": 1.0,
                    "dur": 2.0,
                    "args": {"detail": "Src:OUT,Dst:UB"},
                },
                {"ph": "X", "pid": 3, "name": "VCMP", "ts": 2.0, "dur": 2.0},
                {
                    "ph": "X",
                    "pid": 4,
                    "name": "MOV_OUT",
                    "ts": 3.0,
                    "dur": 2.0,
                    "args": {"detail": "Src:UB,Dst:OUT"},
                },
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.json"
            path.write_text(json.dumps(trace), encoding="utf-8")
            result = analyzer.analyze(path)
        self.assertEqual(result["schema_version"], 2)
        self.assertEqual(result["sync_events"][0]["lane"], "SCALAR")
        self.assertEqual(result["sync_events"][0]["duration_us"], 1.25)

    def test_overlap_uses_interval_union(self) -> None:
        left = [
            {"start_us": 0.0, "duration_us": 3.0},
            {"start_us": 2.0, "duration_us": 3.0},
        ]
        right = [{"start_us": 4.0, "duration_us": 3.0}]
        self.assertEqual(comparator.overlap_duration(left, right), 1.0)

    def test_report_pairs_identical_core_sets(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baseline = root / "baseline"
            candidate = root / "candidate"
            baseline.mkdir()
            candidate.mkdir()
            for core, baseline_span, candidate_span in (
                ("core0", 10.0, 8.0),
                ("core1", 12.0, 9.0),
            ):
                (baseline / f"{core}-summary.json").write_text(
                    json.dumps(summary(baseline_span, 0.0)), encoding="utf-8"
                )
                (candidate / f"{core}-summary.json").write_text(
                    json.dumps(summary(candidate_span, 1.0)), encoding="utf-8"
                )
            report = comparator.render_report(
                baseline, candidate, "key9/OFF", "key11/ON"
            )
        self.assertIn("Paired cores: 2", report)
        self.assertIn("key9/OFF", report)
        self.assertIn("key11/ON", report)
        self.assertIn("MTE2∩Vector overlap", report)


if __name__ == "__main__":
    unittest.main()
