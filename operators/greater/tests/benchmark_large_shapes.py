#!/usr/bin/env python3
"""Large-shape Greater accuracy and batched wall-time probe for Ascend NPU.

The reported latency is an end-to-end batched wall-time average, not the
official AI Core score. Use msprof around this script to obtain kernel time and
Block Dim under the same input shape.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch_npu  # noqa: F401 - registers the NPU backend


@dataclass(frozen=True)
class BenchmarkCase:
    name: str
    self_shape: tuple[int, ...]
    other_shape: tuple[int, ...]


CASES = {
    case.name: case
    for case in (
        BenchmarkCase("same-2024x3000", (2024, 3000), (2024, 3000)),
        BenchmarkCase("row-2024x3000", (2024, 3000), (3000,)),
        BenchmarkCase("scalar-2024x3000", (2024, 3000), ()),
        BenchmarkCase("two-sided-2024x3000", (2024, 1), (1, 3000)),
        BenchmarkCase(
            "same-6d-1m2",
            (2, 3, 4, 5, 100, 100),
            (2, 3, 4, 5, 100, 100),
        ),
    )
}

DTYPES = {
    "float16": torch.float16,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "int32": torch.int32,
    "int8": torch.int8,
}


def load_custom_opapi() -> ctypes.CDLL:
    configured_path = os.environ.get("ASCEND_S9_CUSTOM_OPAPI", "")
    candidates = [Path(configured_path)] if configured_path else []
    for root in os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(os.pathsep):
        if root:
            candidates.append(
                Path(root) / "op_api" / "lib" / "libcust_opapi.so"
            )

    for candidate in candidates:
        if candidate.is_file():
            return ctypes.CDLL(str(candidate), mode=ctypes.RTLD_GLOBAL)
    raise RuntimeError(f"libcust_opapi.so not found; searched: {candidates}")


def load_case_extension():
    case_dir = Path.cwd()
    candidates = list(case_dir.glob("custom_ops_lib*.so"))
    build_dir = case_dir / "build"
    if build_dir.is_dir():
        candidates.extend(build_dir.rglob("custom_ops_lib*.so"))
    if candidates:
        extension_path = max(candidates, key=lambda path: path.stat().st_mtime)
        sys.path.insert(0, str(extension_path.parent))
    return importlib.import_module("custom_ops_lib")


def make_tensor(shape: tuple[int, ...], dtype: torch.dtype, seed: int):
    generator = torch.Generator().manual_seed(seed)
    if dtype.is_floating_point:
        return torch.randn(shape, dtype=torch.float32, generator=generator).to(dtype)
    return torch.randint(-64, 64, shape, dtype=dtype, generator=generator)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=(*CASES, "all"), default="same-2024x3000")
    parser.add_argument("--dtype", choices=DTYPES, default="float16")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=30)
    return parser.parse_args()


def run_case(custom_ops_lib, case: BenchmarkCase, dtype: torch.dtype, warmup: int, iterations: int):
    self_cpu = make_tensor(case.self_shape, dtype, seed=17)
    other_cpu = make_tensor(case.other_shape, dtype, seed=29)
    expected = torch.gt(self_cpu, other_cpu)
    self_npu = self_cpu.npu()
    other_npu = other_cpu.npu()

    actual_npu = custom_ops_lib.custom_op(self_npu, other_npu)
    torch.npu.synchronize()
    actual = actual_npu.cpu()
    if not torch.equal(actual, expected):
        mismatch = int(torch.count_nonzero(actual != expected))
        raise AssertionError(f"{case.name}: correctness failed, mismatches={mismatch}")

    for _ in range(warmup):
        custom_ops_lib.custom_op(self_npu, other_npu)
    torch.npu.synchronize()

    start_ns = time.perf_counter_ns()
    for _ in range(iterations):
        custom_ops_lib.custom_op(self_npu, other_npu)
    torch.npu.synchronize()
    elapsed_us = (time.perf_counter_ns() - start_ns) / 1_000.0

    output_elements = math.prod(actual.shape)
    print(
        f"case={case.name} self_shape={case.self_shape} "
        f"other_shape={case.other_shape} dtype={dtype} "
        f"output_elements={output_elements} "
        f"warmup={warmup} iterations={iterations} "
        f"batched_wall_mean_us={elapsed_us / iterations:.6f} accuracy=pass"
    )


def main() -> int:
    args = parse_args()
    if args.warmup < 0 or args.iterations <= 0:
        raise ValueError("warmup must be >= 0 and iterations must be > 0")

    custom_opapi = load_custom_opapi()
    custom_ops_lib = load_case_extension()
    print(f"custom_opapi={custom_opapi._name}")
    print(f"custom_ops_lib={getattr(custom_ops_lib, '__file__', 'unknown')}")

    selected = CASES.values() if args.case == "all" else (CASES[args.case],)
    for case in selected:
        run_case(
            custom_ops_lib,
            case,
            DTYPES[args.dtype],
            args.warmup,
            args.iterations,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
