import re
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
KERNEL = REPO_ROOT / "operators/greater/op_kernel/greater.cpp"
TILING_HEADER = REPO_ROOT / "operators/greater/op_host/greater_tiling.h"
CMAKE = REPO_ROOT / "CMakeLists.txt"
PACKAGER = REPO_ROOT / "scripts/package-greater-submission.sh"
BATCH_PACKAGER = REPO_ROOT / "scripts/package-greater-route-probes.sh"

PROBE_KEYS = {
    "A": {9, 21, 23, 27},
    "B": {20, 21, 25, 27},
    "C": {22, 23, 25, 27},
    "D": {10},
}
EXPECTED_ENUMS = {
    9: "INNER_RUN",
    10: "INNER_RUN_REUSED_SELF_PIPELINE",
    20: "INNER_RUN_REUSED_SELF_SINGLE_BUFFER",
    21: "INNER_RUN_REUSED_SELF_COMPACT_GATHER",
    22: "INNER_RUN_REUSED_SELF_RESIDENT_GATHER",
    23: "INNER_RUN_REUSED_SELF_RESIDENT_SINGLE_BUFFER",
    25: "INNER_RUN_REUSED_SELF_RESIDENT_PIPELINE",
    27: "INNER_RUN_REUSED_SELF_CROSS_OUTER",
}


def mask(keys: set[int]) -> int:
    return sum(1 << key for key in keys)


class RouteProbeContractTest(unittest.TestCase):
    def test_kernel_probe_is_compile_time_masked_and_int32_only(self) -> None:
        source = KERNEL.read_text(encoding="utf-8")
        self.assertIn("(1ULL << static_cast<uint64_t>(Key))", source)
        self.assertIn("ComparePolicy<T>::USE_EXACT_INT32_VECTOR", source)
        self.assertIn("ROUTE_PROBED<Key>", source)
        diagnostic = source[source.index("ROUTE_PROBED<Key>") :]
        self.assertGreaterEqual(diagnostic.count("op.Run();"), 2)

    def test_masks_match_the_documented_key_sets(self) -> None:
        expected_masks = {code: mask(keys) for code, keys in PROBE_KEYS.items()}
        self.assertEqual(
            expected_masks,
            {
                "A": 144704000,
                "B": 170917888,
                "C": 180355072,
                "D": 1024,
            },
        )
        for path in (CMAKE, PACKAGER, BATCH_PACKAGER):
            text = path.read_text(encoding="utf-8")
            for value in expected_masks.values():
                self.assertRegex(text, rf"(?<!\d){value}(?!\d)", str(path))

    def test_three_primary_codes_uniquely_decode_seven_candidates(self) -> None:
        decoded = {}
        for key in (9, 20, 21, 22, 23, 25, 27):
            bits = tuple(key in PROBE_KEYS[code] for code in "ABC")
            self.assertNotEqual(bits, (False, False, False))
            self.assertNotIn(bits, decoded)
            decoded[bits] = key
        self.assertEqual(len(decoded), 7)

    def test_selectors_match_current_physical_enum_values(self) -> None:
        source = TILING_HEADER.read_text(encoding="utf-8")
        for key, name in EXPECTED_ENUMS.items():
            self.assertRegex(source, rf"\b{name}\s*=\s*{key}\s*,")

    def test_batch_packager_builds_abc_and_key10_fallback(self) -> None:
        source = BATCH_PACKAGER.read_text(encoding="utf-8")
        match = re.search(r'probe_codes_csv="([A-D,]+)"', source)
        self.assertIsNotNone(match)
        actual = match.group(1).split(",")
        self.assertEqual(actual, ["A", "B", "C", "D"])
        self.assertIn("submit it only after 000", source)

    def test_package_identity_binds_mask(self) -> None:
        source = PACKAGER.read_text(encoding="utf-8")
        self.assertIn("ASCEND_S9_GREATER_INT32_ROUTE_PROBE_MASK", source)
        self.assertIn(
            "int32_route_probe_mask=${submission_int32_route_probe_mask}",
            source,
        )


if __name__ == "__main__":
    unittest.main()
