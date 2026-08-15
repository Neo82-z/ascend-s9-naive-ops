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

COMMIT = "a" * 40
SUMMARY_FIELDS = (
    "commit",
    "worktree",
    "experiment",
    "repeat",
    "label",
    "case",
    "dtype",
    "kernel_name",
    "tiling_key",
    "output_elements",
    "task_duration_us",
    "block_dim",
    "profiled_core_count",
    "aiv_scalar_time_mean_us",
    "data_stage_sum_over_aiv_mean",
    "pipe_csv",
)
MANIFEST_FIELDS = (
    "pass",
    "position",
    "config",
    "build_experiment",
    "build_identity",
    "profile_experiment",
    "commit",
    "worktree",
    "profile_repeats",
    "summary",
)


def write_fixture(root: Path, *, pipe_control_scale: float = 1.0) -> Path:
    manifest = root / "manifest.csv"
    manifest_rows = []
    for config in evaluator.CONFIGS:
        build_experiment = f"build-{config}-20260815T000000Z-p1"
        build_dir = root / build_experiment / "build"
        build_dir.mkdir(parents=True)
        build_identity = build_dir / "build-identity.txt"
        identity = {
            "commit": COMMIT,
            "experiment": build_experiment,
            **evaluator.EXPECTED_BUILD_IDENTITIES[config],
        }
        build_identity.write_text(
            "".join(f"{field}={value}\n" for field, value in identity.items()),
            encoding="utf-8",
        )
        for run_pass in evaluator.PASSES:
            profile_experiment = f"{build_experiment}-{run_pass}"
            summary_dir = root / profile_experiment
            summary_dir.mkdir()
            summary = summary_dir / "profile-summary-medians.csv"
            rows = []
            for probe, identity in evaluator.PROBE_IDENTITIES.items():
                benchmark_case, dtype, key, output_elements = identity
                task = 100.0
                scalar = 100.0
                overlap = 1.2
                if probe in evaluator.CANDIDATE_KEYS:
                    is_key12 = key == "12"
                    is_long = probe.endswith("-long")
                    if config == "pipe-r8c4":
                        task = 95.0 if is_key12 else 90.0
                        task = 101.0 if is_long and is_key12 else task
                        scalar = 95.0
                        overlap = 1.4
                elif config == "pipe-r8c4":
                    task *= pipe_control_scale
                pipe_paths = []
                for repeat in range(1, 6):
                    pipe_paths.append(
                        str(
                            root
                            / profile_experiment
                            / probe
                            / f"repeat-{repeat}"
                            / "PipeUtilization.csv"
                        )
                    )
                rows.append(
                    {
                        "commit": COMMIT,
                        "worktree": "clean",
                        "experiment": profile_experiment,
                        "repeat": "median(5)",
                        "label": probe,
                        "case": benchmark_case,
                        "dtype": dtype,
                        "kernel_name": f"Greater_{key}",
                        "tiling_key": key,
                        "output_elements": output_elements,
                        "task_duration_us": str(task),
                        "block_dim": "40",
                        "profiled_core_count": "40",
                        "aiv_scalar_time_mean_us": str(scalar),
                        "data_stage_sum_over_aiv_mean": str(overlap),
                        "pipe_csv": ";".join(pipe_paths),
                    }
                )
            with summary.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=SUMMARY_FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            manifest_rows.append(
                {
                    "pass": run_pass,
                    "position": evaluator.EXPECTED_POSITIONS[(config, run_pass)],
                    "config": config,
                    "build_experiment": build_experiment,
                    "build_identity": str(build_identity),
                    "profile_experiment": profile_experiment,
                    "commit": COMMIT,
                    "worktree": "clean",
                    "profile_repeats": "5",
                    "summary": str(summary),
                }
            )
    with manifest.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(manifest_rows)
    return manifest


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_csv(
    path: Path, rows: list[dict[str, str]], fields: tuple[str, ...]
) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class ScalarPipelineEvaluatorTest(unittest.TestCase):
    def evaluate_fixture(self, manifest: Path) -> str:
        indexed = evaluator.read_results(manifest, COMMIT)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            evaluator.evaluate(indexed)
        return output.getvalue()

    def test_key12_and_key13_are_selected_independently(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            report = self.evaluate_fixture(write_fixture(Path(directory)))
        self.assertIn("recommended_key12_config=pipe-r8c4", report)
        self.assertIn("recommended_key13_config=pipe-r8c4", report)
        self.assertIn("baseline_config=mono-r4", report)
        self.assertIn("submission_decision=requires-comparison-with-key9", report)

    def test_control_drift_rejects_apparent_candidate_speedup(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = write_fixture(Path(directory), pipe_control_scale=0.5)
            report = self.evaluate_fixture(manifest)
        self.assertIn("pipe-r8c4,-0.500000,-0.500000,-0.500000", report)
        self.assertIn("recommended_key12_config=none", report)
        self.assertIn("recommended_key13_config=none", report)

    def test_reused_summary_cannot_represent_four_states(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = write_fixture(Path(directory))
            rows = read_csv(manifest)
            for row in rows[1:]:
                row["summary"] = rows[0]["summary"]
            write_csv(manifest, rows, MANIFEST_FIELDS)
            with self.assertRaisesRegex(ValueError, "summary path|summary reused"):
                evaluator.read_results(manifest, COMMIT)

    def test_manifest_and_summary_experiment_must_match(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = write_fixture(Path(directory))
            manifest_rows = read_csv(manifest)
            summary = Path(manifest_rows[0]["summary"])
            rows = read_csv(summary)
            rows[0]["experiment"] = "wrong-experiment"
            write_csv(summary, rows, SUMMARY_FIELDS)
            with self.assertRaisesRegex(ValueError, "experiment mismatch"):
                evaluator.read_results(manifest, COMMIT)

    def test_expected_commit_is_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = write_fixture(Path(directory))
            with self.assertRaisesRegex(ValueError, "commit mismatch"):
                evaluator.read_results(manifest, "b" * 40)

    def test_build_configuration_is_bound_to_manifest_state(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = write_fixture(Path(directory))
            manifest_rows = read_csv(manifest)
            pipe_row = next(
                row for row in manifest_rows if row["config"] == "pipe-r8c4"
            )
            build_identity = Path(pipe_row["build_identity"])
            text = build_identity.read_text(encoding="utf-8")
            build_identity.write_text(
                text.replace("scalar_row_pipeline=ON", "scalar_row_pipeline=OFF"),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                ValueError, "scalar_row_pipeline mismatch"
            ):
                evaluator.read_results(manifest, COMMIT)


if __name__ == "__main__":
    unittest.main()
