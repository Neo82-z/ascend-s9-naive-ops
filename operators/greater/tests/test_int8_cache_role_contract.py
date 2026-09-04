#!/usr/bin/env python3

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[3]


class Int8CompactGroupContractTest(unittest.TestCase):
    def test_compact_gather_host_budget_matches_device_alignment_group(self):
        host = (
            ROOT / "operators/greater/op_host/greater.cpp"
        ).read_text(encoding="utf-8")
        int8_compact = host.split(
            "bool ConfigureInt8CompactGather", 1
        )[1].split("bool HasAdjacentPeriodReuse", 1)[0]
        kernel = (
            ROOT / "operators/greater/op_kernel/greater.cpp"
        ).read_text(encoding="utf-8")
        self.assertIn(
            "const uint32_t computeGroupRows = std::min<uint32_t>(\n"
            "        periodRows,",
            int8_compact,
        )
        self.assertIn(
            "const uint32_t compactComputeGroupRows =\n"
            "            alignedGroupRows < innerRunMetadata.batchRows",
            kernel,
        )
        self.assertIn(
            "compactComputeGroupRows * rowLength",
            kernel,
        )


if __name__ == "__main__":
    unittest.main()
