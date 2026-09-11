#!/usr/bin/env python3
"""Run an explicit proxy through the supplied bridge and verify every byte.

With the unchanged official bridge, one call emits 30 Mul -> Transpose pairs.
Application msprof timestamps, rather than Python wall time, are the score.
"""
import argparse
import ctypes
import importlib
import json
import sys

import torch
import torch_npu


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--extension-dir", required=True)
    p.add_argument("--opapi", required=True)
    p.add_argument("--dtype", choices=("fp16", "fp32", "int32", "int8"), required=True)
    p.add_argument("--shape", required=True)
    p.add_argument("--dims", required=True)
    p.add_argument("--seed", type=int, default=20260905)
    args = p.parse_args()
    dtype = {"fp16": torch.float16, "fp32": torch.float32,
             "int32": torch.int32, "int8": torch.int8}[args.dtype]
    shape = tuple(map(int, args.shape.split(",")))
    dims = tuple(map(int, args.dims.split(",")))
    generator = torch.Generator().manual_seed(args.seed)
    # Preserve arbitrary integer bit patterns, signed zero and NaN payloads.
    raw_dtype = {torch.float16: torch.int16, torch.float32: torch.int32}.get(dtype, dtype)
    bits = torch.iinfo(raw_dtype)
    cpu = torch.randint(bits.min, bits.max, shape, dtype=raw_dtype,
                        generator=generator).view(dtype)
    expected = cpu.permute(dims).contiguous()
    ctypes.CDLL(args.opapi, mode=ctypes.RTLD_GLOBAL)
    sys.path.insert(0, args.extension_dir)
    bridge = importlib.import_module("custom_ops_lib")
    actual = bridge.custom_op(cpu.npu(), dims, tuple(expected.shape)).cpu()
    actual_bytes = actual.reshape(-1).view(torch.uint8)
    expected_bytes = expected.reshape(-1).view(torch.uint8)
    if not torch.equal(actual_bytes, expected_bytes):
        mismatches = (actual_bytes != expected_bytes).sum().item()
        raise AssertionError(f"byte mismatch count={mismatches}")
    print(json.dumps({"shape": shape, "dims": dims, "dtype": args.dtype,
                      "elements": cpu.numel(), "accuracy": "bit-exact",
                      "torch": torch.__version__, "torch_npu": torch_npu.__version__,
                      "device": torch.npu.get_device_name(0)}), flush=True)


if __name__ == "__main__":
    main()
