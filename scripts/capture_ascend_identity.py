#!/usr/bin/env python3
"""Capture and validate the physical Ascend device identity for evidence runs.

The physical chip reported by ``npu-smi`` is deliberately kept separate from
the generic package compile target and from any simulator target.  Evidence
consumers can therefore reject cross-device comparisons instead of inferring a
physical model from a compiler flag such as ``Ascend910B1``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
from pathlib import Path


class IdentityError(RuntimeError):
    """Raised when a required identity field cannot be established."""


def parse_npu_ids(text: str) -> list[int]:
    return sorted(
        {
            int(match.group(1))
            for match in re.finditer(
                r"^\s*NPU\s+ID\s*:\s*([0-9]+)\s*$", text, re.MULTILINE
            )
        }
    )


def select_single_npu_id(
    detected_ids: list[int], configured_device: int | None
) -> int:
    if len(detected_ids) != 1:
        raise IdentityError(
            "verified evidence requires exactly one npu-smi-visible NPU; "
            f"detected {detected_ids}. Isolate the intended card first."
        )
    device_id = detected_ids[0]
    if configured_device is not None and configured_device != device_id:
        raise IdentityError(
            f"configured NPU id {configured_device} does not match the sole "
            f"npu-smi-visible id {device_id}"
        )
    return device_id


def parse_key_value(text: str, key: str) -> str:
    match = re.search(
        rf"^\s*{re.escape(key)}\s*:\s*(.*?)\s*$", text, re.MULTILINE
    )
    return match.group(1).strip() if match else ""


def normalize_physical_soc(chip_type: str, chip_name: str) -> str:
    compact_type = re.sub(r"\s+", "", chip_type)
    compact_name = re.sub(r"\s+", "", chip_name)
    if not compact_name:
        raise IdentityError("npu-smi board output has no Chip Name")
    if compact_name.lower().startswith("ascend"):
        return compact_name
    return f"{compact_type or 'Ascend'}{compact_name}"


def parse_assignment(text: str, key: str) -> str:
    match = re.search(rf"^{re.escape(key)}=(.*?)\s*$", text, re.MULTILINE)
    return match.group(1).strip() if match else ""


def parse_cmake_cache(text: str, key: str) -> str:
    match = re.search(
        rf"^{re.escape(key)}:[^=]+=(.*?)\s*$", text, re.MULTILINE
    )
    return match.group(1).strip() if match else ""


def validate_identity(
    physical_soc: str,
    cann_version: str,
    expected_physical_soc: str | None,
    expected_cann_version: str,
) -> None:
    if not re.fullmatch(r"Ascend910B(?:[1-4]|2C)?", physical_soc):
        raise IdentityError(
            f"physical SoC is outside the Ascend 910B family: {physical_soc}"
        )
    if expected_physical_soc and physical_soc != expected_physical_soc:
        raise IdentityError(
            "physical SoC mismatch: expected "
            f"{expected_physical_soc}, found {physical_soc}"
        )
    if cann_version != expected_cann_version:
        raise IdentityError(
            f"CANN version mismatch: expected {expected_cann_version}, "
            f"found {cann_version or 'unknown'}"
        )


def validate_software_target(
    compile_target: str,
    ops_package_name: str,
    expected_compile_target: str,
    expected_ops_package: str,
) -> None:
    if compile_target != expected_compile_target:
        raise IdentityError(
            f"compile target mismatch: expected {expected_compile_target}, "
            f"found {compile_target or 'unknown'}"
        )
    if ops_package_name != expected_ops_package:
        raise IdentityError(
            f"CANN ops package mismatch: expected {expected_ops_package}, "
            f"found {ops_package_name or 'unknown'}"
        )


def run_command(command: list[str]) -> tuple[int, str]:
    completed = subprocess.run(
        command,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return completed.returncode, completed.stdout


def run_required(command: list[str], label: str) -> str:
    returncode, output = run_command(command)
    if returncode != 0:
        raise IdentityError(
            f"{label} failed with exit code {returncode}:\n{output.rstrip()}"
        )
    return output


def run_npu_detail(
    npu_smi: str,
    detail: str,
    device_id: int,
    chip_id: int,
) -> tuple[list[str], str]:
    with_chip = [
        npu_smi,
        "info",
        "-t",
        detail,
        "-i",
        str(device_id),
        "-c",
        str(chip_id),
    ]
    returncode, output = run_command(with_chip)
    if returncode == 0:
        return with_chip, output

    # Some npu-smi releases accept only the NPU id for these detail queries.
    without_chip = [
        npu_smi,
        "info",
        "-t",
        detail,
        "-i",
        str(device_id),
    ]
    fallback_code, fallback_output = run_command(without_chip)
    if fallback_code == 0:
        return without_chip, fallback_output
    raise IdentityError(
        f"npu-smi {detail} query failed with and without -c; "
        f"first output:\n{output.rstrip()}\n"
        f"fallback output:\n{fallback_output.rstrip()}"
    )


def detect_cann_root(configured: str | None) -> Path:
    candidates = [
        configured,
        os.environ.get("ASCEND_CANN_PACKAGE_PATH"),
        os.environ.get("ASCEND_HOME_PATH"),
        os.environ.get("ASCEND_TOOLKIT_HOME"),
        "/home/ma-user/Ascend/cann-8.5.0",
        "/usr/local/Ascend/ascend-toolkit/latest",
        "/usr/local/Ascend/cann",
        "/usr/local/Ascend/latest",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_dir():
            return Path(candidate).resolve()
    raise IdentityError("CANN root was not found")


def find_install_info(cann_root: Path, filename: str) -> Path:
    direct_candidates = (
        cann_root / "aarch64-linux" / filename,
        cann_root / "x86_64-linux" / filename,
        cann_root / filename,
    )
    for candidate in direct_candidates:
        if candidate.is_file():
            return candidate
    matches = sorted(cann_root.glob(f"*/{filename}"))
    if matches:
        return matches[0]
    raise IdentityError(f"{filename} was not found under {cann_root}")


def find_toolkit_info(cann_root: Path) -> Path:
    return find_install_info(cann_root, "ascend_toolkit_install.info")


def find_ops_info(cann_root: Path) -> Path:
    return find_install_info(cann_root, "ascend_ops_install.info")


def read_compile_target(build_dir: str | None) -> tuple[str, str]:
    configured = os.environ.get("ASCEND_S9_COMPILE_TARGET", "")
    if build_dir:
        cache = Path(build_dir) / "CMakeCache.txt"
        if not cache.is_file():
            raise IdentityError(
                f"build identity requested but CMakeCache.txt is missing: {cache}"
            )
        target = parse_cmake_cache(
            cache.read_text(encoding="utf-8", errors="replace"),
            "ASCEND_COMPUTE_UNIT",
        )
        if not target:
            raise IdentityError(f"ASCEND_COMPUTE_UNIT is missing from {cache}")
        return target, str(cache.resolve())
    if configured:
        return configured, "environment:ASCEND_S9_COMPILE_TARGET"
    # This is the checked-in CMake preset's package target, not a claim about
    # the physical chip subtype.
    return "ascend910b", "repository-default"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(fields: dict[str, str]) -> str:
    payload = json.dumps(fields, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def resolve_cann_tool(name: str, cann_root: Path) -> Path:
    configured = shutil.which(name)
    if not configured:
        raise IdentityError(f"{name} was not found in PATH")
    resolved = Path(configured).resolve()
    selected_root = cann_root.resolve()
    try:
        resolved.relative_to(selected_root)
    except ValueError as error:
        raise IdentityError(
            f"{name} resolves outside the selected CANN root: "
            f"{resolved} (root {selected_root})"
        ) from error
    return resolved


def resolve_opp_path(cann_root: Path) -> Path:
    configured = os.environ.get("ASCEND_OPP_PATH", "")
    if not configured:
        raise IdentityError(
            "ASCEND_OPP_PATH is unset; source the selected CANN set_env.sh"
        )
    if os.pathsep in configured:
        raise IdentityError(
            "ASCEND_OPP_PATH must identify one CANN OPP root, not a path list"
        )
    resolved = Path(configured).resolve()
    selected_root = cann_root.resolve()
    if not resolved.is_dir():
        raise IdentityError(f"ASCEND_OPP_PATH is not a directory: {resolved}")
    try:
        resolved.relative_to(selected_root)
    except ValueError as error:
        raise IdentityError(
            "ASCEND_OPP_PATH resolves outside the selected CANN root: "
            f"{resolved} (root {selected_root})"
        ) from error
    return resolved


def validate_cann_environment(cann_root: Path) -> dict[str, str]:
    selected_root = cann_root.resolve()
    result: dict[str, str] = {}
    for name in (
        "ASCEND_CANN_PACKAGE_PATH",
        "ASCEND_HOME_PATH",
        "ASCEND_TOOLKIT_HOME",
        "ASCEND_AICPU_PATH",
    ):
        configured = os.environ.get(name, "")
        if not configured:
            continue
        if os.pathsep in configured:
            raise IdentityError(f"{name} must identify one CANN root")
        resolved = Path(configured).resolve()
        try:
            resolved.relative_to(selected_root)
        except ValueError as error:
            raise IdentityError(
                f"{name} resolves outside the selected CANN root: "
                f"{resolved} (root {selected_root})"
            ) from error
        result[name] = str(resolved)
    if not ({"ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"} & set(result)):
        raise IdentityError(
            "source the selected CANN set_env.sh; ASCEND_HOME_PATH or "
            "ASCEND_TOOLKIT_HOME is required"
        )
    strict_root = os.environ.get("ASCEND_S9_STRICT_CANN_ROOT", "")
    if not strict_root or Path(strict_root).resolve() != selected_root:
        raise IdentityError(
            "the strict CANN path filter was not applied to the selected root"
        )
    return result


def tool_version(path: Path) -> str:
    returncode, output = run_command([str(path), "--version"])
    first_line = next((line.strip() for line in output.splitlines() if line.strip()), "")
    if returncode != 0:
        return f"unavailable(exit={returncode})"
    return first_line or "unknown"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device-id", type=int)
    parser.add_argument("--chip-id", type=int)
    parser.add_argument("--cann-root")
    parser.add_argument("--build-dir")
    parser.add_argument("--expected-physical-soc")
    parser.add_argument(
        "--expected-cann-version",
        default=os.environ.get("ASCEND_S9_EXPECTED_CANN_VERSION", "8.5.0"),
    )
    parser.add_argument(
        "--expected-compile-target",
        default=os.environ.get("ASCEND_S9_EXPECTED_COMPILE_TARGET", "ascend910b"),
    )
    parser.add_argument(
        "--expected-ops-package",
        default=os.environ.get(
            "ASCEND_S9_EXPECTED_OPS_PACKAGE", "Ascend-cann-910b-ops"
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    npu_smi = shutil.which("npu-smi")
    if not npu_smi:
        raise IdentityError("npu-smi was not found in PATH")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    info_command = [npu_smi, "info"]
    list_command = [npu_smi, "info", "-l"]
    info_output = run_required(info_command, "npu-smi info")
    list_output = run_required(list_command, "npu-smi info -l")
    (args.output_dir / "npu-smi-info.txt").write_text(
        info_output, encoding="utf-8"
    )
    (args.output_dir / "npu-smi-list.txt").write_text(
        list_output, encoding="utf-8"
    )

    configured_device = args.device_id
    if configured_device is None and os.environ.get("ASCEND_S9_DEVICE_ID"):
        configured_device = int(os.environ["ASCEND_S9_DEVICE_ID"])
    detected_ids = parse_npu_ids(list_output)
    device_id = select_single_npu_id(detected_ids, configured_device)

    chip_id = args.chip_id
    if chip_id is None:
        chip_id = int(os.environ.get("ASCEND_S9_CHIP_ID", "0"))
    if device_id < 0 or chip_id < 0:
        raise IdentityError("device and chip ids must be non-negative")

    board_command, board_output = run_npu_detail(
        npu_smi, "board", device_id, chip_id
    )
    common_command, common_output = run_npu_detail(
        npu_smi, "common", device_id, chip_id
    )
    (args.output_dir / "npu-smi-board.txt").write_text(
        board_output, encoding="utf-8"
    )
    (args.output_dir / "npu-smi-common.txt").write_text(
        common_output, encoding="utf-8"
    )

    chip_type = parse_key_value(board_output, "Chip Type")
    chip_name = parse_key_value(board_output, "Chip Name")
    chip_version = parse_key_value(board_output, "Chip Version")
    pcie_bus_id = parse_key_value(board_output, "PCIe Bus Info")
    physical_soc = normalize_physical_soc(chip_type, chip_name)
    if not chip_version or chip_version == "NA":
        raise IdentityError("npu-smi board output has no usable Chip Version")
    if not pcie_bus_id or pcie_bus_id == "NA":
        raise IdentityError("npu-smi board output has no usable PCIe Bus Info")

    cann_root = detect_cann_root(args.cann_root)
    toolkit_info = find_toolkit_info(cann_root)
    ops_info = find_ops_info(cann_root)
    toolkit_text = toolkit_info.read_text(encoding="utf-8", errors="replace")
    ops_text = ops_info.read_text(encoding="utf-8", errors="replace")
    cann_version = parse_assignment(toolkit_text, "version")
    ops_version = parse_assignment(ops_text, "version")
    ops_package_name = parse_assignment(ops_text, "package_name")
    if not cann_version:
        raise IdentityError(f"CANN version missing from {toolkit_info}")
    if not ops_version:
        raise IdentityError(f"CANN ops version missing from {ops_info}")
    if ops_version != args.expected_cann_version:
        raise IdentityError(
            f"CANN ops version mismatch: expected {args.expected_cann_version}, "
            f"found {ops_version}"
        )

    expected_soc = args.expected_physical_soc or os.environ.get(
        "ASCEND_S9_EXPECTED_PHYSICAL_SOC"
    )
    validate_identity(
        physical_soc,
        cann_version,
        expected_soc,
        args.expected_cann_version,
    )

    compile_target, compile_target_source = read_compile_target(args.build_dir)
    validate_software_target(
        compile_target,
        ops_package_name,
        args.expected_compile_target,
        args.expected_ops_package,
    )
    ccec_path = resolve_cann_tool("ccec", cann_root)
    msprof_path = resolve_cann_tool("msprof", cann_root)
    ascend_opp_path = resolve_opp_path(cann_root)
    cann_environment = validate_cann_environment(cann_root)
    removed_cann_paths = os.environ.get("ASCEND_S9_REMOVED_CANN_PATHS", "")
    cmake_cache_path: Path | None = None
    cmake_cache_sha256 = ""
    asc_cmake_dir = ""
    if args.build_dir:
        candidate_cache = Path(args.build_dir) / "CMakeCache.txt"
        # read_compile_target already proved that this cache exists.
        cmake_cache_path = candidate_cache.resolve()
        cache_text = candidate_cache.read_text(
            encoding="utf-8", errors="replace"
        )
        cmake_cache_sha256 = sha256_file(candidate_cache)
        asc_cmake_dir = parse_cmake_cache(cache_text, "ASC_DIR")
        if not asc_cmake_dir:
            raise IdentityError(f"ASC_DIR is missing from {candidate_cache}")
        resolved_asc = Path(asc_cmake_dir).resolve()
        try:
            resolved_asc.relative_to(cann_root)
        except ValueError as error:
            raise IdentityError(
                "CMake ASC_DIR resolves outside the selected CANN root: "
                f"{resolved_asc} (root {cann_root})"
            ) from error
        asc_cmake_dir = str(resolved_asc)
    driver_info = Path("/usr/local/Ascend/driver/version.info")
    if not driver_info.is_file():
        raise IdentityError(f"driver version file was not found: {driver_info}")
    driver_version = parse_assignment(
        driver_info.read_text(encoding="utf-8", errors="replace"),
        "Version",
    )
    if not driver_version:
        raise IdentityError(f"driver Version is missing from {driver_info}")

    install_info_sha256 = sha256_file(toolkit_info)
    ops_info_sha256 = sha256_file(ops_info)
    hardware_fingerprint = fingerprint(
        {
            "physical_soc": physical_soc,
            "physical_chip_version": chip_version,
            "pcie_bus_id": pcie_bus_id,
            "driver_version": driver_version,
        }
    )
    toolchain_fingerprint = fingerprint(
        {
            "cann_root": str(cann_root),
            "cann_version": cann_version,
            "cann_install_info_sha256": install_info_sha256,
            "ops_version": ops_version,
            "ops_package_name": ops_package_name,
            "ops_install_info_sha256": ops_info_sha256,
            "ascend_opp_path": str(ascend_opp_path),
            "cann_environment": json.dumps(cann_environment, sort_keys=True),
            "ccec_realpath": str(ccec_path),
            "msprof_realpath": str(msprof_path),
            "compile_target": compile_target,
            "asc_cmake_dir": asc_cmake_dir,
        }
    )

    identity = {
        "schema_version": 2,
        "captured_at_utc": dt.datetime.now(dt.timezone.utc)
        .replace(microsecond=0)
        .isoformat(),
        "hostname": socket.gethostname(),
        "device_id": device_id,
        "chip_id": chip_id,
        "device_mapping_status": "single-visible-npu-smi-and-acl-required",
        "physical_soc": physical_soc,
        "physical_chip_name": chip_name,
        "physical_chip_version": chip_version or "unknown",
        "pcie_bus_id": pcie_bus_id or "unknown",
        "compile_target": compile_target,
        "compile_target_source": compile_target_source,
        "simulator_target": None,
        "cann_root": str(cann_root),
        "cann_version": cann_version,
        "cann_install_info": str(toolkit_info.resolve()),
        "cann_install_info_sha256": install_info_sha256,
        "ops_version": ops_version,
        "ops_package_name": ops_package_name,
        "ops_install_info": str(ops_info.resolve()),
        "ops_install_info_sha256": ops_info_sha256,
        "ascend_opp_path": str(ascend_opp_path),
        "cann_environment": cann_environment,
        "removed_stale_cann_paths": removed_cann_paths,
        "ccec_realpath": str(ccec_path),
        "ccec_version": tool_version(ccec_path),
        "msprof_realpath": str(msprof_path),
        "msprof_version": tool_version(msprof_path),
        "cmake_cache": str(cmake_cache_path) if cmake_cache_path else None,
        "cmake_cache_sha256": cmake_cache_sha256 or None,
        "asc_cmake_dir": asc_cmake_dir or None,
        "driver_version": driver_version or "unknown",
        "hardware_fingerprint": hardware_fingerprint,
        "toolchain_fingerprint": toolchain_fingerprint,
        "expected_physical_soc": expected_soc,
        "expected_cann_version": args.expected_cann_version,
        "expected_compile_target": args.expected_compile_target,
        "expected_ops_package": args.expected_ops_package,
        "commands": {
            "info": info_command,
            "list": list_command,
            "board": board_command,
            "common": common_command,
        },
    }
    json_path = args.output_dir / "device-identity.json"
    json_path.write_text(
        json.dumps(identity, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    shell_values = {
        "ASCEND_S9_CAPTURED_DEVICE_ID": str(device_id),
        "ASCEND_S9_CAPTURED_CHIP_ID": str(chip_id),
        "ASCEND_S9_CAPTURED_DEVICE_MAPPING_STATUS": (
            "single-visible-npu-smi-and-acl-required"
        ),
        "ASCEND_S9_CAPTURED_PHYSICAL_SOC": physical_soc,
        "ASCEND_S9_CAPTURED_CHIP_VERSION": chip_version or "unknown",
        "ASCEND_S9_CAPTURED_PCIE_BUS_ID": pcie_bus_id or "unknown",
        "ASCEND_S9_CAPTURED_COMPILE_TARGET": compile_target,
        "ASCEND_S9_CAPTURED_CANN_VERSION": cann_version,
        "ASCEND_S9_CAPTURED_CANN_ROOT": str(cann_root),
        "ASCEND_S9_CAPTURED_CANN_INFO_SHA256": install_info_sha256,
        "ASCEND_S9_CAPTURED_OPS_VERSION": ops_version,
        "ASCEND_S9_CAPTURED_OPS_PACKAGE": ops_package_name,
        "ASCEND_S9_CAPTURED_OPS_INFO_SHA256": ops_info_sha256,
        "ASCEND_S9_CAPTURED_OPP_PATH": str(ascend_opp_path),
        "ASCEND_S9_CAPTURED_REMOVED_CANN_PATHS": removed_cann_paths,
        "ASCEND_S9_CAPTURED_CCEC_REALPATH": str(ccec_path),
        "ASCEND_S9_CAPTURED_MSPROF_REALPATH": str(msprof_path),
        "ASCEND_S9_CAPTURED_DRIVER_VERSION": driver_version or "unknown",
        "ASCEND_S9_CAPTURED_HARDWARE_FINGERPRINT": hardware_fingerprint,
        "ASCEND_S9_CAPTURED_TOOLCHAIN_FINGERPRINT": toolchain_fingerprint,
        "ASCEND_S9_CAPTURED_IDENTITY_JSON": str(json_path.resolve()),
    }
    env_path = args.output_dir / "device-identity.env"
    env_path.write_text(
        "".join(
            f"export {key}={shlex.quote(value)}\n"
            for key, value in shell_values.items()
        ),
        encoding="utf-8",
    )

    print(f"physical_soc={physical_soc}")
    print(f"physical_chip_version={chip_version or 'unknown'}")
    print(f"pcie_bus_id={pcie_bus_id or 'unknown'}")
    print(f"npu_device_id={device_id}")
    print(f"npu_chip_id={chip_id}")
    print(f"compile_target={compile_target}")
    print("simulator_target=none")
    print(f"cann_version={cann_version}")
    print(f"ops_version={ops_version}")
    print(f"ops_package_name={ops_package_name}")
    print(f"cann_root={cann_root}")
    print(f"ascend_opp_path={ascend_opp_path}")
    print(f"removed_stale_cann_paths={removed_cann_paths or 'none'}")
    print(f"ccec={ccec_path}")
    print(f"msprof={msprof_path}")
    print(f"driver_version={driver_version or 'unknown'}")
    print(f"hardware_fingerprint={hardware_fingerprint}")
    print(f"toolchain_fingerprint={toolchain_fingerprint}")
    print(f"device_identity={json_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except IdentityError as error:
        raise SystemExit(f"device identity gate failed: {error}") from error
