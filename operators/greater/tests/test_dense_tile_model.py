from __future__ import annotations

import unittest

from operators.greater.dense_tile_model import (
    analyze_dense_tiles,
    estimate_dense_ub_bytes,
)


class DenseTileModelTest(unittest.TestCase):
    def test_80_tile_control_halves_issue_count_without_changing_cores(self) -> None:
        baseline = analyze_dense_tiles(80 * 4096, 4096)
        candidate = analyze_dense_tiles(80 * 4096, 8192)

        self.assertEqual(baseline["activeCores"], 40)
        self.assertEqual(candidate["activeCores"], 40)
        self.assertEqual(baseline["totalTiles"], 80)
        self.assertEqual(candidate["totalTiles"], 40)
        self.assertEqual(candidate["tailFraction"], 0)

    def test_large_shape_reports_per_core_tails(self) -> None:
        baseline = analyze_dense_tiles(6_072_000, 4096)
        candidate = analyze_dense_tiles(6_072_000, 8192)

        self.assertEqual(baseline["activeCores"], 40)
        self.assertEqual(baseline["totalTiles"], 1519)
        self.assertEqual(baseline["minTilesPerCore"], 37)
        self.assertEqual(baseline["maxTilesPerCore"], 38)
        self.assertEqual(candidate["totalTiles"], 760)
        self.assertEqual(candidate["minTilesPerCore"], 19)
        self.assertEqual(candidate["maxTilesPerCore"], 19)
        self.assertLess(candidate["estimatedUbBytes"], 192 * 1024)

    def test_4096_double_buffer_budget_and_pipeline_coverage(self) -> None:
        report = analyze_dense_tiles(6_072_000, 4096)

        self.assertEqual(estimate_dense_ub_bytes(4096, 1), 53_760)
        self.assertEqual(estimate_dense_ub_bytes(4096, 2), 90_624)
        self.assertEqual(report["densePipelineCores"], 40)
        self.assertEqual(report["densePipelineElementFraction"], 1)
        self.assertLess(report["estimatedDoubleBufferUbBytes"], 192 * 1024)

    def test_small_shape_uses_its_aligned_logical_length(self) -> None:
        report = analyze_dense_tiles(4097, 8192)

        self.assertEqual(report["tileElements"], 4160)
        self.assertEqual(report["totalTiles"], 1)
        self.assertEqual(report["activeCores"], 1)

    def test_rejects_invalid_inputs(self) -> None:
        with self.assertRaisesRegex(ValueError, "positive"):
            analyze_dense_tiles(0, 4096)
        with self.assertRaisesRegex(ValueError, "4096 or 8192"):
            analyze_dense_tiles(4096, 2048)


if __name__ == "__main__":
    unittest.main()
