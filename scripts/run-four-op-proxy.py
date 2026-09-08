#!/usr/bin/env python3
"""Launch one official-bridge call for a configurable SquareSum/IndexAdd proxy.

The contest bridge intentionally performs its Mul precondition and 30 custom
operator launches. Run this helper under msprof and select only the requested
operator rows from op_summary; wall-clock time is not the kernel measurement.
"""

import argparse
import ctypes
import importlib
import sys
import time

import torch
import torch_npu


DTYPES = {
    "fp16": torch.float16,
    "fp32": torch.float32,
    "bf16": torch.bfloat16,
    "int8": torch.int8,
    "int32": torch.int32,
}


def parse_ints(text):
    return tuple(int(value) for value in text.split(",") if value != "")


def load_bridge(extension_dir):
    sys.path.insert(0, extension_dir)
    return importlib.import_module("custom_ops_lib")


def square_output_shape(shape, axes, keep_dims):
    rank = len(shape)
    normalized = sorted({axis + rank if axis < 0 else axis for axis in axes})
    if keep_dims:
        return [1 if axis in normalized else extent for axis, extent in enumerate(shape)]
    return [extent for axis, extent in enumerate(shape) if axis not in normalized]


def make_tensor(shape, dtype):
    if dtype in (torch.int8, torch.int32):
        return torch.randint(-4, 5, shape, dtype=dtype).npu()
    return torch.randn(shape, dtype=dtype).npu()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("operator", choices=("square_sum_v1", "index_add"))
    parser.add_argument("--extension-dir", required=True)
    parser.add_argument("--opapi")
    parser.add_argument("--dtype", choices=DTYPES, required=True)
    parser.add_argument("--shape", help="SquareSum input shape, comma-separated")
    parser.add_argument("--axes", default="0", help="SquareSum axes, comma-separated")
    parser.add_argument("--keep-dims", action="store_true")
    parser.add_argument("--outer", type=int, default=1)
    parser.add_argument("--axis-elements", type=int, default=1)
    parser.add_argument("--inner", type=int, default=1)
    parser.add_argument("--index-elements", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=1)
    args = parser.parse_args()

    if args.opapi:
        ctypes.CDLL(args.opapi, mode=ctypes.RTLD_GLOBAL)
    bridge = load_bridge(args.extension_dir)
    dtype = DTYPES[args.dtype]
    if args.operator == "square_sum_v1":
        if not args.shape:
            parser.error("--shape is required for square_sum_v1")
        shape = parse_ints(args.shape)
        axes = parse_ints(args.axes)
        output_shape = square_output_shape(shape, axes, args.keep_dims)
        input_tensor = make_tensor(shape, dtype)
        launch = lambda: bridge.custom_op(
            input_tensor, axes, args.keep_dims, output_shape)
    else:
        self_shape = (args.outer, args.axis_elements, args.inner)
        source_shape = (args.outer, args.index_elements, args.inner)
        self_tensor = make_tensor(self_shape, dtype)
        source_tensor = make_tensor(source_shape, dtype)
        index = torch.arange(args.index_elements, dtype=torch.int32)
        index = (index * 17 + 3).remainder(args.axis_elements).npu()
        launch = lambda: bridge.custom_op(self_tensor, index, source_tensor, 1)
    result = None
    for _ in range(args.warmup):
        result = launch()
    torch.npu.synchronize()
    started = time.perf_counter()
    for _ in range(args.iterations):
        result = launch()
    torch.npu.synchronize()
    elapsed_us = (time.perf_counter() - started) * 1e6 / args.iterations
    assert result is not None
    print(tuple(result.shape), result.dtype, f"mean_us={elapsed_us:.3f}")


if __name__ == "__main__":
    main()
