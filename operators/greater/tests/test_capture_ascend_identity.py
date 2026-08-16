from __future__ import annotations

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock


SCRIPT = Path(__file__).parents[3] / "scripts" / "capture_ascend_identity.py"
SPEC = importlib.util.spec_from_file_location("capture_ascend_identity", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
identity = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(identity)


class CaptureAscendIdentityTest(unittest.TestCase):
    def test_parses_physical_device_separately_from_targets(self) -> None:
        board = """
        NPU ID                         : 7
        Chip ID                        : 0
        Chip Type                      : Ascend
        Chip Name                      : 910B4
        Chip Version                   : V1
        """
        chip_type = identity.parse_key_value(board, "Chip Type")
        chip_name = identity.parse_key_value(board, "Chip Name")
        self.assertEqual(
            identity.normalize_physical_soc(chip_type, chip_name),
            "Ascend910B4",
        )
        self.assertEqual(identity.parse_key_value(board, "Chip Version"), "V1")

    def test_single_visible_device_is_auto_detected(self) -> None:
        listing = """
        Total Count                    : 1
        NPU ID                         : 7
        Chip Count                     : 1
        """
        self.assertEqual(identity.parse_npu_ids(listing), [7])
        self.assertEqual(identity.select_single_npu_id([7], None), 7)

    def test_multiple_physical_devices_are_rejected(self) -> None:
        with self.assertRaisesRegex(identity.IdentityError, "exactly one"):
            identity.select_single_npu_id([0, 1], 0)
        with self.assertRaisesRegex(identity.IdentityError, "does not match"):
            identity.select_single_npu_id([7], 0)

    def test_expected_physical_soc_is_a_hard_gate(self) -> None:
        with self.assertRaisesRegex(identity.IdentityError, "mismatch"):
            identity.validate_identity(
                "Ascend910B4", "8.5.0", "Ascend910B1", "8.5.0"
            )

    def test_cann_version_is_a_hard_gate(self) -> None:
        with self.assertRaisesRegex(identity.IdentityError, "CANN version"):
            identity.validate_identity(
                "Ascend910B4", "9.0.0", "Ascend910B4", "8.5.0"
            )

    def test_compile_and_ops_targets_are_hard_gates(self) -> None:
        with self.assertRaisesRegex(identity.IdentityError, "compile target"):
            identity.validate_software_target(
                "ascend910b1",
                "Ascend-cann-910b-ops",
                "ascend910b",
                "Ascend-cann-910b-ops",
            )
        with self.assertRaisesRegex(identity.IdentityError, "ops package"):
            identity.validate_software_target(
                "ascend910b",
                "Ascend-cann-310p-ops",
                "ascend910b",
                "Ascend-cann-910b-ops",
            )

    def test_build_identity_requires_cmake_cache(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(identity.IdentityError, "CMakeCache"):
                identity.read_compile_target(directory)

    def test_ops_package_info_is_required_separately(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "aarch64-linux").mkdir()
            info = root / "aarch64-linux" / "ascend_ops_install.info"
            info.write_text("version=8.5.0\n", encoding="utf-8")
            self.assertEqual(identity.find_ops_info(root), info)

    def test_opp_path_must_resolve_under_selected_cann(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "cann"
            opp = root / "opp"
            outside = Path(directory) / "old-opp"
            opp.mkdir(parents=True)
            outside.mkdir()
            with mock.patch.dict(os.environ, {"ASCEND_OPP_PATH": str(outside)}):
                with self.assertRaisesRegex(identity.IdentityError, "outside"):
                    identity.resolve_opp_path(root)
            with mock.patch.dict(os.environ, {"ASCEND_OPP_PATH": str(opp)}):
                self.assertEqual(identity.resolve_opp_path(root), opp.resolve())


if __name__ == "__main__":
    unittest.main()
