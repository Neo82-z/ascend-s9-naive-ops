#!/usr/bin/env python3
"""Write or verify a complete, relocatable installed-OPP file inventory."""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path


class InventoryError(RuntimeError):
    """Raised when an installed artifact tree does not match its inventory."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def regular_files(root: Path, *, require_nonempty: bool = True) -> dict[str, Path]:
    resolved_root = root.resolve()
    if not resolved_root.is_dir():
        raise InventoryError(f"installed OPP root is not a directory: {root}")
    result: dict[str, Path] = {}
    for candidate in sorted(root.rglob("*")):
        if not candidate.is_file():
            continue
        resolved = candidate.resolve()
        try:
            resolved.relative_to(resolved_root)
        except ValueError as error:
            raise InventoryError(
                f"installed artifact resolves outside the OPP root: {candidate}"
            ) from error
        relative = candidate.relative_to(root).as_posix()
        if relative in result:
            raise InventoryError(f"duplicate installed artifact path: {relative}")
        result[relative] = candidate
    if require_nonempty and not result:
        raise InventoryError(f"installed OPP tree has no files: {root}")
    return result


def render_inventory(root: Path) -> str:
    return "".join(
        f"{sha256_file(path)}  {relative}\n"
        for relative, path in regular_files(root).items()
    )


def parse_inventory(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", raw_line)
        if not match:
            raise InventoryError(
                f"invalid inventory line {line_number} in {path}: {raw_line!r}"
            )
        digest, relative = match.groups()
        relative_path = Path(relative)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise InventoryError(f"unsafe inventory path: {relative!r}")
        normalized = relative_path.as_posix()
        if normalized in result:
            raise InventoryError(f"duplicate inventory path: {normalized}")
        result[normalized] = digest
    if not result:
        raise InventoryError(f"artifact inventory is empty: {path}")
    return result


def verify_inventory(root: Path, inventory_path: Path) -> str:
    recorded = parse_inventory(inventory_path)
    current_files = regular_files(root, require_nonempty=False)
    recorded_paths = set(recorded)
    current_paths = set(current_files)
    if recorded_paths != current_paths:
        raise InventoryError(
            "installed OPP file set changed: "
            f"missing={sorted(recorded_paths - current_paths)} "
            f"added={sorted(current_paths - recorded_paths)}"
        )
    mismatches: dict[str, tuple[str, str]] = {}
    for relative in sorted(recorded):
        actual = sha256_file(current_files[relative])
        if recorded[relative] != actual:
            mismatches[relative] = (recorded[relative], actual)
    if mismatches:
        raise InventoryError(f"installed OPP hashes changed: {mismatches}")
    canonical = "".join(
        f"{recorded[relative]}  {relative}\n" for relative in sorted(recorded)
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    write_parser = subparsers.add_parser("write")
    write_parser.add_argument("root", type=Path)
    write_parser.add_argument("inventory", type=Path)
    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("root", type=Path)
    verify_parser.add_argument("inventory", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.command == "write":
        content = render_inventory(args.root)
        args.inventory.parent.mkdir(parents=True, exist_ok=True)
        args.inventory.write_text(content, encoding="utf-8")
    fingerprint = verify_inventory(args.root, args.inventory)
    print(f"installed_file_count={len(parse_inventory(args.inventory))}")
    print(f"installed_tree_fingerprint={fingerprint}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except InventoryError as error:
        raise SystemExit(f"installed artifact gate failed: {error}") from error
