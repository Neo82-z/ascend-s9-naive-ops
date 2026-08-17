from __future__ import annotations

import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).parents[3]
REDUCER = REPO_ROOT / "scripts" / "summarize-greater-repeats.py"


class ProfileSummaryReducerTest(unittest.TestCase):
    def _run_reducer(
        self, rows: list[dict[str, str]], fieldnames: list[str]
    ) -> tuple[subprocess.CompletedProcess[str], list[dict[str, str]]]:
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "input.csv"
            output_path = Path(directory) / "output.csv"
            with input_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
            completed = subprocess.run(
                [sys.executable, str(REDUCER), str(input_path), str(output_path), "2"],
                check=False,
                capture_output=True,
                text=True,
            )
            output_rows: list[dict[str, str]] = []
            if output_path.is_file():
                with output_path.open(newline="", encoding="utf-8") as file:
                    output_rows = list(csv.DictReader(file))
            return completed, output_rows

    @staticmethod
    def _base_row(repeat: str, task_duration: str) -> dict[str, str]:
        return {
            "timestamp_utc": "20260816T000000Z",
            "commit": "abc123",
            "worktree": "clean",
            "experiment": "gate-test",
            "repeat": repeat,
            "label": "probe",
            "case": "same-2024x3000",
            "dtype": "float16",
            "kernel_name": "Greater_hash_0",
            "tiling_key": "0",
            "output_elements": "6072000",
            "block_dim": "40",
            "profiled_core_count": "40",
            "task_duration_us": task_duration,
            "pipe_csv": f"repeat-{repeat}/PipeUtilization.csv",
        }

    def test_legacy_schema_remains_reducible(self) -> None:
        rows = [self._base_row("1", "10"), self._base_row("2", "14")]
        completed, output = self._run_reducer(rows, list(rows[0]))
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(output[0]["task_duration_us"], "12")
        self.assertEqual(output[0]["repeat"], "median(2)")

    def test_v2_identity_is_static_and_paths_are_preserved(self) -> None:
        rows = [self._base_row("1", "10"), self._base_row("2", "14")]
        for row in rows:
            row.update(
                {
                    "profile_protocol": "greater-msprof-single-launch-v2",
                    "physical_soc": "Ascend910B4",
                    "application_warmup": "0",
                    "msprof_warmup": "5",
                    "selected_op_count": "1",
                    "basic_csv": f"repeat-{row['repeat']}/OpBasicInfo.csv",
                }
            )
        completed, output = self._run_reducer(rows, list(rows[0]))
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(output[0]["physical_soc"], "Ascend910B4")
        self.assertIn("repeat-1/OpBasicInfo.csv", output[0]["basic_csv"])
        self.assertIn("repeat-2/OpBasicInfo.csv", output[0]["basic_csv"])

        rows[1]["physical_soc"] = "Ascend910B1"
        completed, _ = self._run_reducer(rows, list(rows[0]))
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("physical_soc changed", completed.stderr)


if __name__ == "__main__":
    unittest.main()
