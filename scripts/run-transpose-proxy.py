#!/usr/bin/env python3
"""Launch one official-bridge Transpose call for a configurable proxy."""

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
    "int8": torch.int8,
    "int32": torch.int32,
}


def parse_ints(text):
    return tuple(int(value) for value in text.split(",") if value != "")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extension-dir", required=True)
    parser.add_argument("--opapi")
    parser.add_argument("--dtype", choices=DTYPES, required=True)
    parser.add_argument("--shape", required=True)
    parser.add_argument("--dims", required=True)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=1)
    args = parser.parse_args()

    if args.opapi:
        ctypes.CDLL(args.opapi, mode=ctypes.RTLD_GLOBAL)
    sys.path.insert(0, args.extension_dir)
    bridge = importlib.import_module("custom_ops_lib")
    shape = parse_ints(args.shape)
    dims = parse_ints(args.dims)
    dtype = DTYPES[args.dtype]
    if dtype in (torch.int8, torch.int32):
        input_tensor = torch.randint(-4, 5, shape, dtype=dtype).npu()
    else:
        input_tensor = torch.randn(shape, dtype=dtype).npu()
    output_shape = tuple(input_tensor.shape[axis] for axis in dims)
    result = None
    for _ in range(args.warmup):
        result = bridge.custom_op(input_tensor, dims, output_shape)
    torch.npu.synchronize()
    started = time.perf_counter()
    for _ in range(args.iterations):
        result = bridge.custom_op(input_tensor, dims, output_shape)
    torch.npu.synchronize()
    elapsed_us = (time.perf_counter() - started) * 1e6 / args.iterations
    assert result is not None
    print(tuple(result.shape), result.dtype, f"mean_us={elapsed_us:.3f}")


if __name__ == "__main__":
    main()
