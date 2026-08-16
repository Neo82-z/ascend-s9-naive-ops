from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).parents[3] / "scripts" / "verify-installed-artifacts.py"
SPEC = importlib.util.spec_from_file_location("verify_installed_artifacts", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
inventory = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(inventory)


class InstalledArtifactInventoryTest(unittest.TestCase):
    def test_verifies_exact_file_set_and_contents(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "installed-opp"
            root.mkdir()
            first = root / "vendors" / "customize" / "lib.so"
            first.parent.mkdir(parents=True)
            first.write_bytes(b"first")
            manifest = Path(directory) / "installed-files.sha256"
            manifest.write_text(inventory.render_inventory(root), encoding="utf-8")
            self.assertRegex(inventory.verify_inventory(root, manifest), r"^[0-9a-f]{64}$")

            first.write_bytes(b"changed")
            with self.assertRaisesRegex(inventory.InventoryError, "hashes changed"):
                inventory.verify_inventory(root, manifest)

    def test_rejects_added_or_removed_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "installed-opp"
            root.mkdir()
            original = root / "original.json"
            original.write_text("{}", encoding="utf-8")
            manifest = Path(directory) / "installed-files.sha256"
            manifest.write_text(inventory.render_inventory(root), encoding="utf-8")

            (root / "extra.o").write_bytes(b"extra")
            with self.assertRaisesRegex(inventory.InventoryError, "file set changed"):
                inventory.verify_inventory(root, manifest)
            (root / "extra.o").unlink()
            original.unlink()
            with self.assertRaisesRegex(inventory.InventoryError, "file set changed"):
                inventory.verify_inventory(root, manifest)


if __name__ == "__main__":
    unittest.main()
