import re
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
KERNEL = REPO_ROOT / "operators/greater/op_kernel/greater.cpp"
TILING_HEADER = REPO_ROOT / "operators/greater/op_host/greater_tiling.h"
CMAKE = REPO_ROOT / "CMakeLists.txt"
PACKAGER = REPO_ROOT / "scripts/package-greater-submission.sh"
BATCH_PACKAGER = REPO_ROOT / "scripts/package-greater-route-probes.sh"
EXPECTED_KEYS = {20, 21, 22, 23, 25, 27}
EXPECTED_ENUMS = {
    20: "INNER_RUN_REUSED_SELF_SINGLE_BUFFER",
    21: "INNER_RUN_REUSED_SELF_COMPACT_GATHER",
    22: "INNER_RUN_REUSED_SELF_RESIDENT_GATHER",
    23: "INNER_RUN_REUSED_SELF_RESIDENT_SINGLE_BUFFER",
    25: "INNER_RUN_REUSED_SELF_RESIDENT_PIPELINE",
    27: "INNER_RUN_REUSED_SELF_CROSS_OUTER",
}


class RouteProbeContractTest(unittest.TestCase):
    def test_kernel_selector_is_exact_and_int32_only(self) -> None:
        source = KERNEL.read_text(encoding="utf-8")
        self.assertIn("static_cast<uint64_t>(Key) == INT32_ROUTE_PROBE_KEY", source)
        self.assertIn("ComparePolicy<T>::USE_EXACT_INT32_VECTOR", source)
        self.assertIn("INT32_ROUTE_PROBE_CYCLES = 1000", source)

    def test_all_layers_accept_the_same_six_keys(self) -> None:
        for path in (CMAKE, PACKAGER, BATCH_PACKAGER):
            text = path.read_text(encoding="utf-8")
            for key in EXPECTED_KEYS:
                self.assertRegex(text, rf"(?<!\d){key}(?!\d)", str(path))

    def test_selectors_match_current_physical_enum_values(self) -> None:
        source = TILING_HEADER.read_text(encoding="utf-8")
        for key, name in EXPECTED_ENUMS.items():
            self.assertRegex(source, rf"\b{name}\s*=\s*{key}\s*,")

    def test_batch_packager_has_one_default_entry_per_key(self) -> None:
        source = BATCH_PACKAGER.read_text(encoding="utf-8")
        match = re.search(r'probe_keys_csv="([0-9,]+)"', source)
        self.assertIsNotNone(match)
        actual = [int(value) for value in match.group(1).split(",")]
        self.assertEqual(len(actual), len(set(actual)))
        self.assertEqual(set(actual), EXPECTED_KEYS)

    def test_package_identity_binds_selector(self) -> None:
        source = PACKAGER.read_text(encoding="utf-8")
        self.assertIn("ASCEND_S9_GREATER_INT32_ROUTE_PROBE_KEY", source)
        self.assertIn("int32_route_probe_key=${submission_int32_route_probe_key}", source)


if __name__ == "__main__":
    unittest.main()
