#!/usr/bin/env python3
"""Benchmark aligned and unaligned physical key-3 Transpose suffix runs."""

import argparse
import ctypes
import importlib
import sys
import time

import torch
import torch_npu  # noqa: F401


CASES = (
    ("unaligned-fp16-run3", (1, 256, 257, 3), (0, 2, 1, 3), torch.float16),
    ("unaligned-fp16-run17", (2, 127, 129, 17), (0, 2, 1, 3), torch.float16),
    ("unaligned-fp32-run5", (2, 127, 129, 5), (0, 2, 1, 3), torch.float32),
    ("unaligned-int8-run31", (2, 127, 129, 31), (0, 2, 1, 3), torch.int8),
    ("aligned-int8-run128", (64, 257, 128), (1, 0, 2), torch.int8),
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--extension-dir", required=True)
    parser.add_argument("--opapi", required=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=7)
    args = parser.parse_args()

    ctypes.CDLL(args.opapi, mode=ctypes.RTLD_GLOBAL)
    sys.path.insert(0, args.extension_dir)
    bridge = importlib.import_module("custom_ops_lib")
    torch.npu.config.allow_internal_format = False

    for case_index, (label, shape, dims, dtype) in enumerate(CASES):
        generator = torch.Generator().manual_seed(9000 + case_index)
        if dtype == torch.int8:
            host = torch.randint(-20, 21, shape, dtype=dtype, generator=generator)
        else:
            host = torch.randn(shape, dtype=dtype, generator=generator)
        expected = host.permute(dims).contiguous()
        source = host.npu()
        output_shape = tuple(expected.shape)
        for _ in range(args.warmup):
            result = bridge.custom_op(source, dims, output_shape)
        torch.npu.synchronize()
        started = time.perf_counter()
        for _ in range(args.iterations):
            result = bridge.custom_op(source, dims, output_shape)
        torch.npu.synchronize()
        mean_us = (time.perf_counter() - started) * 1e6 / args.iterations
        actual = result.cpu()
        if not torch.equal(actual, expected):
            raise AssertionError(
                f"{label}: {(actual != expected).sum().item()} mismatches")
        print(
            f"{label},mean_us={mean_us:.3f},elements={host.numel()},"
            f"shape={shape},dims={dims},dtype={dtype}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
