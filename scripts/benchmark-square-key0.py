#!/usr/bin/env python3
"""Benchmark the major physical regimes of SquareSumV1 key 0."""

import argparse
import ctypes
import gc
import importlib
import sys
import time

import torch
import torch_npu  # noqa: F401


CASES = (
    ("fp16-reduce16384-inner8192", (1, 16384, 8192), (1,), torch.float16),
    ("fp32-reduce8192-inner8192", (1, 8192, 8192), (1,), torch.float32),
    ("bf16-reduce16384-inner8192", (1, 16384, 8192), (1,), torch.bfloat16),
    ("fp16-outer32-reduce16384-inner256", (32, 16384, 256), (1,), torch.float16),
    ("fp16-reduce1024-inner131072", (1, 1024, 131072), (1,), torch.float16),
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--extension-dir", required=True)
    parser.add_argument("--opapi", required=True)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=5)
    args = parser.parse_args()

    ctypes.CDLL(args.opapi, mode=ctypes.RTLD_GLOBAL)
    sys.path.insert(0, args.extension_dir)
    bridge = importlib.import_module("custom_ops_lib")
    torch.npu.config.allow_internal_format = False

    for case_index, (label, shape, axes, dtype) in enumerate(CASES):
        generator = torch.Generator().manual_seed(12000 + case_index)
        host = torch.randn(shape, dtype=dtype, generator=generator)
        source = host.npu()
        output_shape = tuple(
            extent for axis, extent in enumerate(shape) if axis not in axes)
        for _ in range(args.warmup):
            result = bridge.custom_op(source, axes, False, output_shape)
        torch.npu.synchronize()
        started = time.perf_counter()
        for _ in range(args.iterations):
            result = bridge.custom_op(source, axes, False, output_shape)
        torch.npu.synchronize()
        mean_us = (time.perf_counter() - started) * 1e6 / args.iterations
        print(
            f"{label},mean_us={mean_us:.3f},elements={host.numel()},"
            f"shape={shape},axes={axes},dtype={dtype}")
        del host, source, result
        gc.collect()
        torch.npu.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
