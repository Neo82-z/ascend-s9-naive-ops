#!/usr/bin/env python3
"""Target-device exact checks for rectangle tails and preserved fallbacks."""
import argparse
import ctypes
import importlib
import itertools
import json
import sys

import torch
import torch_npu


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extension-dir", required=True)
    parser.add_argument("--opapi", required=True)
    parser.add_argument("--large", action="store_true")
    args = parser.parse_args()
    ctypes.CDLL(args.opapi, mode=ctypes.RTLD_GLOBAL)
    sys.path.insert(0, args.extension_dir)
    bridge = importlib.import_module("custom_ops_lib")
    cases = [((64, 17, 35), (2, 1, 0)), ((272, 3, 129), (2, 1, 0)),
             ((8, 3, 65), (2, 1, 0)), ((32, 7, 129), (2, 1, 0)),
             ((3, 32, 5, 33), (2, 0, 3, 1)),
             ((3, 17, 5, 35), (2, 0, 3, 1)),
             ((2, 257, 3, 65), (2, 0, 3, 1)),
             ((2, 3, 7, 33, 35), (1, 2, 0, 4, 3)),
             ((65, 3, 35), (2, 1, 0)),  # nonadjacent unaligned fallback
             ((0, 32, 35), (2, 1, 0))]
    for shape in ((32, 3, 17), (2, 16, 3, 17)):
        cases.extend((shape, perm) for perm in itertools.permutations(range(len(shape))))
    if args.large:
        cases.extend([((64, 257, 128), (2, 1, 0)),
                      ((16, 257, 64, 65), (2, 0, 3, 1)),
                      ((512, 3, 4097), (2, 1, 0)),
                      ((2, 513, 3, 131), (2, 0, 3, 1)),
                      ((3, 4097, 8192), (0, 2, 1))])
    count = 0
    for dtype in (torch.float16, torch.float32, torch.int32, torch.int8):
        raw = {torch.float16: torch.int16, torch.float32: torch.int32}.get(dtype, dtype)
        limits = torch.iinfo(raw)
        for shape, perm in cases:
            g = torch.Generator().manual_seed(4000 + count)
            cpu = torch.randint(limits.min, limits.max, shape, dtype=raw, generator=g).view(dtype)
            expected = cpu.permute(perm).contiguous()
            npu = cpu.npu()
            for repeat in range(2):
                actual = bridge.custom_op(npu, perm, tuple(expected.shape)).cpu()
                if not torch.equal(actual.reshape(-1).view(torch.uint8),
                                   expected.reshape(-1).view(torch.uint8)):
                    raise AssertionError(f"mismatch dtype={dtype} shape={shape} perm={perm} repeat={repeat}")
            count += 1
            print(json.dumps({"dtype": str(dtype), "shape": shape, "dims": perm,
                              "accuracy": "bit-exact", "case": count}), flush=True)
    print(f"rectangle device matrix passed: {count} cases, two launches each", flush=True)


if __name__ == "__main__":
    main()
