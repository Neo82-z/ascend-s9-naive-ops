#!/usr/bin/env python3
"""Tests for the fixed scalar pipeline experiment evaluator."""

from __future__ import annotations

import contextlib
import csv
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts/evaluate-greater-scalar-pipeline-final.py"
SPEC = importlib.util.spec_from_file_location("scalar_pipeline_evaluator", SCRIPT)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"cannot load {SCRIPT}")
evaluator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluator)


class ScalarPipelineEvaluatorTest(unittest.TestCase):
    def test_key12_and_key13_are_selected_independently(self) -> None:
        fields = (
            "experiment",
            "label",
            "repeat",
            "tiling_key",
            "task_duration_us",
            "aiv_scalar_time_mean_us",
            "data_stage_sum_over_aiv_mean",
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.csv"
            manifest_rows = []
            for config in evaluator.CONFIGS:
                for run_pass in evaluator.PASSES:
                    summary = root / f"{config}-{run_pass}.csv"
                    rows = []
                    for probe, key in {
                        **evaluator.CANDIDATE_KEYS,
                        **evaluator.CONTROL_KEYS,
                    }.items():
                        task = 100.0
                        scalar = 100.0
                        overlap = 1.2
                        if probe in evaluator.CANDIDATE_KEYS:
                            is_key12 = key == "12"
                            is_long = probe.endswith("-long")
                            if config == "mono-r4":
                                task = 90.0 if is_key12 and not is_long else 110.0
                                scalar = 105.0
                                overlap = 1.3
                            elif config == "pipe-r8c4":
                                task = 95.0 if is_key12 else 90.0
                                task = 101.0 if is_long and is_key12 else task
                                scalar = 100.0
                                overlap = 1.4
                        rows.append(
                            {
                                "experiment": f"{config}-{run_pass}",
                                "label": probe,
                                "repeat": "median(5)",
                                "tiling_key": key,
                                "task_duration_us": str(task),
                                "aiv_scalar_time_mean_us": str(scalar),
                                "data_stage_sum_over_aiv_mean": str(overlap),
                            }
                        )
                    with summary.open("w", newline="", encoding="utf-8") as file:
                        writer = csv.DictWriter(file, fieldnames=fields)
                        writer.writeheader()
                        writer.writerows(rows)
                    manifest_rows.append(
                        {
                            "pass": run_pass,
                            "position": "1",
                            "config": config,
                            "build_experiment": config,
                            "profile_experiment": f"{config}-{run_pass}",
                            "summary": str(summary),
                        }
                    )
            with manifest.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=(
                        "pass",
                        "position",
                        "config",
                        "build_experiment",
                        "profile_experiment",
                        "summary",
                    ),
                )
                writer.writeheader()
                writer.writerows(manifest_rows)

            indexed = evaluator.read_results(manifest)
            evaluator.validate_keys(indexed)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                evaluator.evaluate(indexed)

        report = output.getvalue()
        self.assertIn("recommended_key12_config=pipe-r8c4", report)
        self.assertIn("recommended_key13_config=pipe-r8c4", report)
        self.assertIn("submission_decision=requires-comparison-with-key9", report)


if __name__ == "__main__":
    unittest.main()
