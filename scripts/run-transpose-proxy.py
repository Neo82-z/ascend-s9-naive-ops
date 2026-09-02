#!/usr/bin/env python3
"""Launch one official-bridge Transpose call for a configurable proxy."""

import argparse
import importlib
import sys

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
    parser.add_argument("--dtype", choices=DTYPES, required=True)
    parser.add_argument("--shape", required=True)
    parser.add_argument("--dims", required=True)
    args = parser.parse_args()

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
    result = bridge.custom_op(input_tensor, dims, output_shape)
    torch.npu.synchronize()
    print(tuple(result.shape), result.dtype)


if __name__ == "__main__":
    main()
