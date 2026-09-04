#!/usr/bin/env python3
"""Benchmark dense TensorList Concat regimes with a selected custom OPP.

The cases deliberately cross the 32-input physical ownership boundary.  The
script prints both NPU-event latency and exact correctness; under msprof the
Concat rows can be used for task-only timing without counting Python/ACL host
submission gaps.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib
import statistics
import sys

import torch
import torch_npu  # noqa: F401


DTYPES = {
    "fp16": torch.float16,
    "fp32": torch.float32,
    "int32": torch.int32,
    "int8": torch.int8,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--extension-dir", required=True)
    parser.add_argument("--opapi", required=True)
    parser.add_argument("--inputs", type=int, required=True)
    parser.add_argument("--outer", type=int, default=1)
    parser.add_argument("--width", type=int, default=1)
    parser.add_argument("--dtype", choices=DTYPES, default="int8")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=5)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.inputs <= 0 or args.inputs > 256:
        raise ValueError("--inputs must be in [1, 256]")
    if args.outer <= 0:
        raise ValueError("--outer must be positive")
    if args.width <= 0:
        raise ValueError("--width must be positive")

    ctypes.CDLL(args.opapi, mode=ctypes.RTLD_GLOBAL)
    sys.path.insert(0, args.extension_dir)
    bridge = importlib.import_module("custom_ops_lib")
    torch.npu.config.allow_internal_format = False

    dtype = DTYPES[args.dtype]
    if args.outer == 1:
        host_inputs = [
            torch.full((args.width,), (index % 17) - 8, dtype=dtype)
            for index in range(args.inputs)
        ]
        dim = 0
    else:
        host_inputs = [
            torch.full(
                (args.outer, args.width),
                (index % 17) - 8,
                dtype=dtype,
            )
            for index in range(args.inputs)
        ]
        dim = 1
    expected = torch.cat(host_inputs, dim=dim)
    inputs = [tensor.npu() for tensor in host_inputs]
    output_shape = tuple(expected.shape)

    result = None
    for _ in range(args.warmup):
        result = bridge.custom_op(inputs, dim, output_shape)
    torch.npu.synchronize()

    samples_us = []
    for _ in range(args.repeats):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        for _ in range(args.iterations):
            result = bridge.custom_op(inputs, dim, output_shape)
        end.record()
        end.synchronize()
        samples_us.append(start.elapsed_time(end) * 1000 / args.iterations)

    if result is None:
        raise AssertionError("Concat was not launched")
    actual = result.cpu()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    print(
        f"inputs={args.inputs} outer={args.outer} width={args.width} "
        f"dtype={args.dtype} "
        f"median_event_us={statistics.median(samples_us):.3f} "
        f"samples_us={','.join(f'{sample:.3f}' for sample in samples_us)} "
        "accuracy=pass"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
