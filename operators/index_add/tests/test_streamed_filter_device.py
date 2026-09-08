#!/usr/bin/env python3
"""Large device checks for the streamed-index vector-filter executor."""

import argparse
import ctypes
import importlib
import sys

import torch
import torch_npu  # noqa: F401


DTYPES = {
    "fp16": torch.float16,
    "fp32": torch.float32,
    "bf16": torch.bfloat16,
    "int8": torch.int8,
    "int32": torch.int32,
}


def values(shape, dtype, seed):
    generator = torch.Generator().manual_seed(seed)
    if dtype in (torch.int8, torch.int32):
        return torch.randint(-3, 4, shape, dtype=dtype, generator=generator)
    return torch.randn(shape, dtype=torch.float32, generator=generator).to(dtype)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extension-dir", required=True)
    parser.add_argument("--opapi", required=True)
    parser.add_argument("--dtype", choices=DTYPES, required=True)
    parser.add_argument("--outer", type=int, default=1)
    parser.add_argument("--axis", type=int, required=True)
    parser.add_argument("--inner", type=int, required=True)
    parser.add_argument("--index-elements", type=int, required=True)
    args = parser.parse_args()

    ctypes.CDLL(args.opapi, mode=ctypes.RTLD_GLOBAL)
    sys.path.insert(0, args.extension_dir)
    bridge = importlib.import_module("custom_ops_lib")

    dtype = DTYPES[args.dtype]
    self_cpu = values((args.outer, args.axis, args.inner), dtype, 901)
    source_cpu = values(
        (args.outer, args.index_elements, args.inner), dtype, 902)
    index_cpu = (
        torch.arange(args.index_elements, dtype=torch.int64) * 17 + 3
    ).remainder(args.axis).to(torch.int32)
    expected = torch.index_add(self_cpu, 1, index_cpu, source_cpu)
    actual = bridge.custom_op(
        self_cpu.npu(), index_cpu.npu(), source_cpu.npu(), 1
    ).cpu()

    if dtype in (torch.int8, torch.int32):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif dtype == torch.float32:
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
    else:
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
    print(
        "PASS",
        args.dtype,
        f"outer={args.outer}",
        f"axis={args.axis}",
        f"inner={args.inner}",
        f"Q={args.index_elements}",
    )


if __name__ == "__main__":
    main()
