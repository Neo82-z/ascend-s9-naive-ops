"""Host-only checks for the compact-Gather 512-byte request census."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "report-greater-physical-transfers.py"
SPEC = importlib.util.spec_from_file_location("physical_transfer_report", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class PhysicalTransferReportTest(unittest.TestCase):
    def test_one_period_per_core_offsets_match_packed_geometry(self) -> None:
        requests, metadata = MODULE.build_requests(
            (40, 1, 100), (40, 30, 100), 40, 4
        )
        self.assertEqual(metadata["run_elements"], 100)
        self.assertEqual(metadata["period_rows"], 30)
        self.assertEqual(metadata["period_count"], 40)
        self.assertFalse(metadata["resident_self"])
        by_kind = {
            kind: [request for request in requests if request.operand == kind]
            for kind in ("self", "other", "output")
        }
        self.assertEqual(
            [request.start_byte for request in by_kind["self"][:3]], [0, 400, 800]
        )
        self.assertEqual(
            [request.start_byte for request in by_kind["other"][:3]], [0, 12000, 24000]
        )
        self.assertEqual(
            [request.start_byte for request in by_kind["output"][:3]], [0, 3000, 6000]
        )
        self.assertTrue(all(request.byte_count == 12000 for request in by_kind["other"]))
        self.assertTrue(all(request.byte_count == 3000 for request in by_kind["output"]))

    def test_resident_shape_reuses_self_within_each_core_range(self) -> None:
        requests, metadata = MODULE.build_requests(
            (32, 1, 1, 100), (1, 64, 30, 100), 40, 4
        )
        self.assertEqual(metadata["period_count"], 2048)
        self.assertTrue(metadata["resident_self"])
        self_requests = [request for request in requests if request.operand == "self"]
        self.assertTrue(40 <= len(self_requests) <= 80)
        core_zero = [request for request in self_requests if request.core_id == 0]
        core_one = [request for request in self_requests if request.core_id == 1]
        self.assertEqual([(request.period_id, request.start_byte) for request in core_zero], [(0, 0)])
        self.assertEqual(
            [(request.period_id, request.start_byte) for request in core_one],
            [(52, 0), (64, 400)],
        )

    def test_collision_census_counts_shared_self_window(self) -> None:
        requests, _ = MODULE.build_requests((40, 1, 100), (40, 30, 100), 40, 4)
        _rows, summary = MODULE.collision_rows(requests)
        self.assertGreater(summary["self"]["colliding_requests"], 0)
