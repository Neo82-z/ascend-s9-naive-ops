#!/usr/bin/env python3
"""Print the canonical Greater stride pattern for one dense-ND shape pair."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from operators.greater.pattern_model import DTYPE_BYTES, build_pattern_report  # noqa: E402


def parse_shape(value: str) -> tuple[int, ...]:
    if value in ("", "scalar", "()"):
        return ()
    try:
        shape = tuple(int(item) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error
    if any(dimension < 0 for dimension in shape):
        raise argparse.ArgumentTypeError("shape dimensions must be non-negative")
    return shape


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-shape", required=True, type=parse_shape)
    parser.add_argument("--other-shape", required=True, type=parse_shape)
    parser.add_argument("--dtype", choices=DTYPE_BYTES, default="float16")
    parser.add_argument("--cores", type=int, default=40)
    parser.add_argument("--batch-rows", type=int, choices=(1, 4, 8), default=8)
    parser.add_argument(
        "--scalar-row-batch-rows", type=int, choices=(4, 8), default=8
    )
    parser.add_argument("--double-buffer", action="store_true")
    parser.add_argument("--scalar-row-batch", action="store_true")
    parser.add_argument("--scalar-row-pipeline", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.cores <= 0:
        raise SystemExit("--cores must be positive")
    report = build_pattern_report(
        args.self_shape,
        args.other_shape,
        args.dtype,
        available_cores=args.cores,
        configured_batch_rows=args.batch_rows,
        configured_scalar_batch_rows=args.scalar_row_batch_rows,
        double_buffer_enabled=args.double_buffer,
        scalar_row_batch_enabled=args.scalar_row_batch,
        scalar_row_pipeline_enabled=args.scalar_row_pipeline,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
