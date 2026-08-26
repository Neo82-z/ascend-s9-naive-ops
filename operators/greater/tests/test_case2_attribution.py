from __future__ import annotations

import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from case2_attribution import CASE2_ATTRIBUTION_PROBES


class Case2AttributionTest(unittest.TestCase):
    def test_catalog_has_both_key9_physical_hypotheses(self) -> None:
        strategies = {probe.strategy_class for probe in CASE2_ATTRIBUTION_PROBES}
        self.assertIn("9A-short-inner-many-rows", strategies)
        self.assertIn("9B-long-inner-few-rows", strategies)
        self.assertIn("9B-long-inner-multi-segment", strategies)

    def test_catalog_covers_fp16_fp32_and_int32(self) -> None:
        self.assertEqual(
            {probe.dtype for probe in CASE2_ATTRIBUTION_PROBES},
            {"float16", "float32", "int32"},
        )

    def test_labels_are_unique(self) -> None:
        labels = [probe.label for probe in CASE2_ATTRIBUTION_PROBES]
        self.assertEqual(len(labels), len(set(labels)))


if __name__ == "__main__":
    unittest.main()
