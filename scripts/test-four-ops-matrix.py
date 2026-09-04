#!/usr/bin/env python3
"""Run small semantic matrices against one freshly installed custom operator.

Each operator must be launched in a separate process because every official
PyBind harness exports a module named ``custom_ops_lib``.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "operator",
        choices=("concat", "index_add", "transpose", "square_sum_v1"),
    )
    parser.add_argument("--extension-dir", required=True, type=Path)
    parser.add_argument("--opapi", required=True, type=Path)
    return parser.parse_args()


def load_extension(extension_dir: Path, opapi: Path):
    ctypes.CDLL(str(opapi), mode=ctypes.RTLD_GLOBAL)
    sys.path.insert(0, str(extension_dir))
    import custom_ops_lib  # type: ignore

    return custom_ops_lib


def assert_tensor(actual: torch.Tensor, expected: torch.Tensor, label: str) -> None:
    try:
        if expected.dtype in (torch.int8, torch.int32, torch.bool):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        elif expected.dtype == torch.float32:
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4, equal_nan=True)
        else:
            torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2, equal_nan=True)
    except AssertionError:
        print(f"[DIAG] {label} expected={expected}")
        print(f"[DIAG] {label} actual={actual}")
        raise
    print(f"[PASS] {label} shape={tuple(expected.shape)} dtype={expected.dtype}")


def values(
    shape: tuple[int, ...], dtype: torch.dtype, seed: int, *, special: bool = True
) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    if dtype in (torch.int8, torch.int32):
        return torch.randint(-7, 8, shape, dtype=dtype, generator=generator)
    result = torch.randn(shape, dtype=torch.float32, generator=generator).to(dtype)
    if special and result.numel() >= 4 and dtype != torch.bfloat16:
        flat = result.reshape(-1)
        flat[0], flat[1], flat[2] = float("inf"), float("-inf"), float("nan")
    return result


def run_concat(module) -> int:
    dtypes = (torch.float16, torch.float32, torch.int32, torch.int8)
    cases = (
        (((2, 3), (0, 3), (4, 3)), 0),
        (((2, 3, 5), (2, 3, 7)), 2),
        (((3, 4), (3, 2)), -1),
        (tuple((2, 1) for _ in range(8)), 1),
        # Runtime-limit dense TensorList. Every 32-input group owns an
        # independently aligned output interval for all supported dtypes.
        (tuple((1,) for _ in range(256)), 0),
        # Every segment is at least one 32B GM block even for INT8. Host can
        # safely expose independent (outer,input) tasks.
        (((8, 128), (16, 128)), 0),
    )
    count = 0
    for dtype in dtypes:
        for case_index, (shapes, dim) in enumerate(cases):
            inputs = [values(shape, dtype, 100 + case_index * 16 + i) for i, shape in enumerate(shapes)]
            expected = torch.cat(inputs, dim=dim)
            actual = module.custom_op(
                [tensor.npu() for tensor in inputs], dim, tuple(expected.shape)
            ).cpu()
            assert_tensor(actual, expected, f"concat dim={dim}")
            count += 1
    return count


def run_index_add(module) -> int:
    dtypes = (torch.float16, torch.float32, torch.bfloat16, torch.int32, torch.int8)
    cases = (
        ((32, 128), 0, (120,), 32),
        ((3, 5, 7), 1, (9,), 5),
        ((2, 4, 3), -1, (7,), 3),
        ((1, 17), 0, (6,), 1),
        ((3, 4), 0, (0,), 3),
        ((0, 4), 0, (0,), 0),
    )
    count = 0
    for dtype in dtypes:
        for case_index, (self_shape, dim, index_shape, axis_extent) in enumerate(cases):
            normalized_dim = dim % len(self_shape)
            if 0 in index_shape:
                index = torch.empty(index_shape, dtype=torch.int32)
            else:
                index = torch.randint(
                    0,
                    axis_extent,
                    index_shape,
                    dtype=torch.int32,
                    generator=torch.Generator().manual_seed(400 + case_index),
                )
            source_shape = list(self_shape)
            source_shape[normalized_dim] = index.numel()
            # The published IndexAdd value ranges are finite. Greater is the
            # challenge operator that explicitly requires inf/-inf/NaN.
            self_tensor = values(self_shape, dtype, 500 + case_index, special=False)
            source = values(tuple(source_shape), dtype, 600 + case_index, special=False)
            expected = torch.index_add(self_tensor, dim, index, source)
            actual = module.custom_op(
                self_tensor.npu(), index.npu(), source.npu(), dim
            ).cpu()
            assert_tensor(actual, expected, f"index_add dim={dim} duplicates")
            count += 1
    return count


def run_transpose(module) -> int:
    dtypes = (torch.float16, torch.float32, torch.int32, torch.int8)
    cases = (
        ((128, 256), (1, 0)),
        ((2, 3, 5), (2, 0, 1)),
        ((3, 1, 4, 2), (0, 3, 1, 2)),
        # Key 3: non-cyclic permutation with a contiguous input suffix.
        ((2, 3, 5), (1, 0, 2)),
        # Key 1: no contiguous suffix; exercises the division-free odometer.
        ((2, 3, 4, 5), (2, 0, 3, 1)),
        ((33,), (0,)),
        ((0, 3, 2), (2, 0, 1)),
    )
    count = 0
    for dtype in dtypes:
        for case_index, (shape, dims) in enumerate(cases):
            input_tensor = values(shape, dtype, 700 + case_index)
            expected = input_tensor.permute(dims).contiguous()
            actual = module.custom_op(
                input_tensor.npu(), dims, tuple(expected.shape)
            ).cpu()
            assert_tensor(actual, expected, f"transpose dims={dims}")
            count += 1
    return count


def run_square_sum(module) -> int:
    dtypes = (torch.float16, torch.float32, torch.bfloat16)
    cases = (
        ((123, 31), (-1,), True),
        ((2, 3, 4), (1,), False),
        # CONTIGUOUS_AXES multi-tile reductions.  These make the key-0 UB
        # planner cross both reduction-tile and surviving-inner boundaries.
        ((2, 257, 1024), (1,), False),
        ((1, 10000, 257), (1,), False),
        ((3, 65, 4097), (1,), False),
        ((2, 3, 4), (0, 2), True),
        # GENERAL_AXES with a surviving inner run.
        ((2, 3, 4, 5), (0, 2), False),
        # Scalar-inner GENERAL_AXES with a reduction run larger than one
        # UB-filled tile for every supported dtype.
        ((2, 129, 50000), (0, 2), False),
        # Two reduced prefix axes around a surviving prefix dimension.
        ((2, 3, 4, 5), (0, 1, 3), True),
        # The aclnn IntArray bridge rejects a zero-length attribute even
        # though PyTorch's Python API accepts dim=(). Spell out all axes.
        ((7, 5, 3), (0, 1, 2), False),
        ((2, 0, 3), (0, 1), False),
    )
    count = 0
    for dtype in dtypes:
        for case_index, (shape, axes, keep_dims) in enumerate(cases):
            input_tensor = values(shape, dtype, 800 + case_index)
            expected = torch.sum(torch.square(input_tensor), axes, keepdim=keep_dims)
            actual = module.custom_op(
                input_tensor.npu(), axes, keep_dims, tuple(expected.shape)
            ).cpu()
            assert_tensor(actual, expected, f"square_sum axes={axes} keep={keep_dims}")
            count += 1
    return count


def main() -> int:
    args = parse_args()
    if not args.extension_dir.is_dir():
        raise FileNotFoundError(args.extension_dir)
    if not args.opapi.is_file():
        raise FileNotFoundError(args.opapi)
    torch.npu.config.allow_internal_format = False
    module = load_extension(args.extension_dir, args.opapi)
    runners = {
        "concat": run_concat,
        "index_add": run_index_add,
        "transpose": run_transpose,
        "square_sum_v1": run_square_sum,
    }
    count = runners[args.operator](module)
    print(f"{args.operator} correctness matrix passed: {count} cases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
