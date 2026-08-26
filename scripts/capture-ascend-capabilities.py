#!/usr/bin/env python3
"""Query schedulable Ascend cores and L2 bytes through CANN ACL."""

from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import json
from pathlib import Path


CAPABILITIES = {
    "ai_core_num": 0,
    "vector_core_num": 1,
    "l2_size_bytes": 2,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--expected-soc")
    parser.add_argument(
        "--allow-unavailable",
        action="store_true",
        help=(
            "write query statuses and succeed when this runtime does not "
            "expose one or more optional capability values"
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.device_id < 0:
        raise ValueError("device id must be non-negative")

    acl = ctypes.CDLL("libascendcl.so")
    acl.aclInit.argtypes = [ctypes.c_char_p]
    acl.aclInit.restype = ctypes.c_int
    acl.aclFinalize.argtypes = []
    acl.aclFinalize.restype = ctypes.c_int
    acl.aclrtGetSocName.argtypes = []
    acl.aclrtGetSocName.restype = ctypes.c_char_p
    acl.aclGetDeviceCapability.argtypes = [
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
    ]
    acl.aclGetDeviceCapability.restype = ctypes.c_int

    init_status = acl.aclInit(None)
    if init_status != 0:
        raise RuntimeError(f"aclInit failed: {init_status}")
    try:
        raw_soc = acl.aclrtGetSocName()
        soc = raw_soc.decode() if raw_soc else ""
        if not soc:
            raise RuntimeError("aclrtGetSocName returned no SoC")
        if args.expected_soc and soc != args.expected_soc:
            raise RuntimeError(f"SoC mismatch: expected {args.expected_soc}, found {soc}")

        values = {}
        statuses = {}
        for name, capability_id in CAPABILITIES.items():
            value = ctypes.c_int64()
            status = acl.aclGetDeviceCapability(
                args.device_id, capability_id, ctypes.byref(value)
            )
            statuses[name] = status
            if status == 0:
                values[name] = value.value
    finally:
        finalize_status = acl.aclFinalize()
        if finalize_status != 0:
            raise RuntimeError(f"aclFinalize failed: {finalize_status}")

    payload = {
        "schema_version": 1,
        "captured_at_utc": dt.datetime.now(dt.timezone.utc).replace(
            microsecond=0
        ).isoformat(),
        "query_api": "aclGetDeviceCapability",
        "device_id": args.device_id,
        "soc": soc,
        **values,
        "query_status": statuses,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"physical_soc={soc}")
    for name in CAPABILITIES:
        if name in values:
            print(f"{name}={values[name]}")
        else:
            print(f"{name}=unavailable status={statuses[name]}")
    print(f"device_capabilities={args.output.resolve()}")
    failed = {name: status for name, status in statuses.items() if status != 0}
    if failed and not args.allow_unavailable:
        details = ", ".join(f"{name}={status}" for name, status in failed.items())
        raise RuntimeError(f"aclGetDeviceCapability failed: {details}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
