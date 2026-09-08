#!/usr/bin/env python3
"""Device correctness matrix for Greater, including PyTorch broadcasting.

Run this from the organizer's Greater case directory so its built
``custom_ops_lib`` module is importable. This is an accuracy probe, not a
benchmark; the official runner remains authoritative for timing.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
import torch_npu  # noqa: F401 - registers the NPU backend


def load_custom_opapi():
    """Load the project-local custom ACLNN API without global LD_PRELOAD."""
    configured_path = os.environ.get("ASCEND_S9_CUSTOM_OPAPI", "")
    candidates = [Path(configured_path)] if configured_path else []
    for root in os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(os.pathsep):
        if root:
            candidates.append(
                Path(root) / "op_api" / "lib" / "libcust_opapi.so"
            )

    for candidate in candidates:
        if candidate.is_file():
            return ctypes.CDLL(str(candidate), mode=ctypes.RTLD_GLOBAL)

    searched = ", ".join(str(path) for path in candidates) or "no paths"
    raise RuntimeError(f"libcust_opapi.so not found; searched: {searched}")


def load_case_extension():
    """Prefer the extension built inside the selected Greater case directory."""
    case_dir = Path.cwd()
    candidates = list(case_dir.glob("custom_ops_lib*.so"))
    build_dir = case_dir / "build"
    if build_dir.is_dir():
        candidates.extend(build_dir.rglob("custom_ops_lib*.so"))

    if candidates:
        extension_path = max(candidates, key=lambda path: path.stat().st_mtime)
        sys.path.insert(0, str(extension_path.parent))

    return importlib.import_module("custom_ops_lib")


custom_opapi = load_custom_opapi()
custom_ops_lib = load_case_extension()


@dataclass(frozen=True)
class MatrixCase:
    name: str
    self_shape: tuple[int, ...]
    other_shape: tuple[int, ...]
    dtypes: tuple[torch.dtype, ...] | None = None


SAME_SHAPE_CASES = (
    MatrixCase("scalar", (), ()),
    MatrixCase("empty-1d", (0,), (0,)),
    MatrixCase("empty-3d", (2, 0, 3), (2, 0, 3)),
    MatrixCase("visible-case", (32, 64), (32, 64)),
    MatrixCase("multi-rank", (2, 3, 5, 7), (2, 3, 5, 7)),
)

BROADCAST_CASES = (
    MatrixCase("self-rank0-scalar", (), (33,)),
    MatrixCase("other-rank0-scalar", (33,), ()),
    MatrixCase("self-size1-scalar", (1,), (33,)),
    MatrixCase("other-size1-scalar", (33,), (1,)),
    MatrixCase("row-vector", (32, 64), (64,)),
    MatrixCase("reverse-row-vector", (64,), (32, 64)),
    # Both operands are already a flat one-to-one mapping to the output.  The
    # singleton/rank spelling difference must use the continuous multicore
    # path instead of collapsing one very long INNER_RUN onto one AIV.
    MatrixCase("shape-alias-long-contiguous", (1, 16385), (16385,)),
    # The int32 input generator fills this pair with exact boundary cases that
    # would fail under a lossy int32 -> FP32 comparison implementation.
    MatrixCase("int32-edge-row-vector", (2, 8), (8,)),
    MatrixCase("unaligned-row-vector", (5, 33), (33,)),
    MatrixCase("reverse-unaligned-row-vector", (33,), (5, 33)),
    # 9001 exceeds the FP16/FP32 input tile length and is not 32-byte aligned
    # for any supported dtype. These cases exercise both a period split and a
    # core whose block starts in the middle of the repeated input.
    MatrixCase("long-unaligned-row-vector", (3, 9001), (9001,)),
    MatrixCase("reverse-long-unaligned-row-vector", (9001,), (3, 9001)),
    MatrixCase("multi-tile-row-vector", (200, 48), (48,)),
    MatrixCase("column-vector", (32, 1), (1, 64)),
    MatrixCase("column-broadcast", (32, 64), (32, 1)),
    MatrixCase("reverse-column-broadcast", (32, 1), (32, 64)),
    # key9 scalar-contiguous CompareScalar paths in both operand orders.
    # Include a 3000-element non-vector-aligned run so the device must compute
    # only the aligned tail (FP16: 3072, FP32: 3008), not a full 16KiB tile.
    MatrixCase("inner-run-self-scalar-3000", (5, 1), (1, 3000)),
    MatrixCase("inner-run-other-scalar-3000", (1, 3000), (5, 1)),
    MatrixCase("middle-axis-broadcast", (2, 3, 17), (2, 1, 17)),
    MatrixCase("reverse-middle-axis-broadcast", (2, 1, 17), (2, 3, 17)),
    # Scalar-strip x row-contiguous patterns remain on the general key-9
    # INNER_RUN implementation in both operand orders.
    MatrixCase("scalar-row-middle", (32, 8, 1), (1, 8, 17)),
    MatrixCase("reverse-scalar-row-middle", (1, 8, 17), (32, 8, 1)),
    # A run longer than one UB tile must be split into independent segments;
    # the scheduler should still cover every output exactly once.
    MatrixCase("long-two-sided-inner-run", (3, 1), (1, 9001)),
    # Regression for periodCount>1 with two unequal segments. Every AIV must
    # keep each logical row's full and tail segments together.
    MatrixCase(
        "multi-period-long-inner-run", (3, 1, 9001), (1, 100, 1)
    ),
    # Explicitly exercise trailing-axis alignment. Missing leading dimensions
    # behave as size-one dimensions under PyTorch broadcasting.
    MatrixCase("right-aligned-vector", (5,), (2, 3, 1)),
    MatrixCase("right-aligned-rank-expansion", (3, 1), (2, 1, 5)),
    MatrixCase("right-aligned-leading-repeat", (3, 5), (2, 1, 1)),
    MatrixCase("rank-mismatch", (2, 3, 1), (1, 4)),
    MatrixCase("two-sided", (1, 3, 1), (2, 1, 5)),
    MatrixCase("alternating", (2, 1, 4), (1, 3, 1)),
    # Mixed-radix INNER_RUN cursor regressions.  A single fixed period carry
    # fails when the immediately higher axis has extent 1 or when a farther
    # axis wraps after several periods; the first failure can read past self GM.
    MatrixCase(
        "inner-run-cursor-size1-carry", (1, 1, 3, 4), (2, 1, 1, 4)
    ),
    MatrixCase(
        "inner-run-cursor-multilevel-carry", (2, 1, 3, 4), (1, 5, 1, 4)
    ),
    MatrixCase(
        "rank-8-alternating",
        (2, 1, 2, 1, 2, 1, 2, 1),
        (1, 3, 1, 3, 1, 3, 1, 3),
    ),
    MatrixCase("empty-self", (0, 3), (1, 3)),
    MatrixCase("empty-other", (1, 3), (0, 3)),
)

# These lengths cross output 32-byte alignment, vector repeat boundaries, and
# the FP32 (4096 elements) / FP16 (8192 elements) tile boundaries.
BOUNDARY_LENGTHS = (
    1,
    7,
    8,
    15,
    16,
    31,
    32,
    33,
    63,
    64,
    65,
    127,
    128,
    129,
    2047,
    2048,
    2049,
    4095,
    4096,
    4097,
    8191,
    8192,
    8193,
    16383,
    16384,
    16385,
    16387,
)

# Optional device-heavy cases modeled after the public specification. Keep
# these out of the default matrix so the fast correctness loop stays useful.
LARGE_CASES = (
    MatrixCase("large-same-2024x3000", (2024, 3000), (2024, 3000)),
    MatrixCase("large-row-broadcast", (2024, 3000), (3000,)),
    MatrixCase("large-scalar-broadcast", (2024, 3000), ()),
    MatrixCase("large-two-sided-broadcast", (2024, 1), (1, 3000)),
    # Non-32B compact repeats use key17/16's padded UB rows when the independent
    # whole-period experiment is ON.  OFF retains key11/10.  These are direct
    # regressions for the CANN Broadcast<T,2,0> source-inner-span contract.
    MatrixCase(
        "double-buffer-reuse-other", (32, 8, 17), (32, 1, 17)
    ),
    MatrixCase(
        "double-buffer-reuse-self", (32, 1, 17), (32, 8, 17)
    ),
    # repeat=96 is 32B aligned for FP16 and FP32.  With materialized-period ON
    # these exercise key 15/14; OFF retains the key 11/10 baseline.
    MatrixCase(
        "materialized-period-aligned-other",
        (32, 8, 96),
        (32, 1, 96),
        (torch.float16, torch.float32),
    ),
    MatrixCase(
        "materialized-period-aligned-self",
        (32, 1, 96),
        (32, 8, 96),
        (torch.float16, torch.float32),
    ),
    # FP16/FP32 key 10/11 and INT32 key-9 batch-2 executors: full batches,
    # odd tails, and a core partition beginning inside a period.  INT32 stays
    # on key 9 but uses a two-row single-buffer slot when that feature is ON.
    MatrixCase(
        "period-tile-reuse-other-tail5",
        (40, 13, 17),
        (40, 1, 17),
        (torch.float16, torch.float32, torch.int32),
    ),
    MatrixCase(
        "period-tile-reuse-self-tail5",
        (40, 1, 17),
        (40, 13, 17),
        (torch.float16, torch.float32, torch.int32),
    ),
    MatrixCase(
        "period-tile-reuse-other-tail6",
        (40, 14, 17),
        (40, 1, 17),
        (torch.float16, torch.float32, torch.int32),
    ),
    MatrixCase(
        "period-tile-reuse-self-tail6",
        (40, 1, 17),
        (40, 14, 17),
        (torch.float16, torch.float32, torch.int32),
    ),
    MatrixCase(
        "period-tile-reuse-other-tail7",
        (40, 15, 17),
        (40, 1, 17),
        (torch.float16, torch.float32, torch.int32),
    ),
    MatrixCase(
        "period-tile-reuse-self-tail7",
        (40, 1, 17),
        (40, 15, 17),
        (torch.float16, torch.float32, torch.int32),
    ),
    MatrixCase(
        "period-tile-reuse-other-core-period-split",
        (41, 13, 17),
        (41, 1, 17),
        (torch.float16, torch.float32, torch.int32),
    ),
    MatrixCase(
        "period-tile-reuse-self-core-period-split",
        (41, 1, 17),
        (41, 13, 17),
        (torch.float16, torch.float32, torch.int32),
    ),
    # INT32 UB-broadcast flat candidate: tileLength=128 equals the row pitch,
    # period 31 admits a full batch plus core/period tails, and both operand
    # orders exercise the same compile-time executor.
    MatrixCase(
        "int32-ub-broadcast-flat-reuse-other-period31",
        (41, 31, 100),
        (41, 1, 100),
        (torch.int32,),
    ),
    MatrixCase(
        "int32-ub-broadcast-flat-reuse-self-period31",
        (41, 1, 100),
        (41, 31, 100),
        (torch.int32,),
    ),
    # P2 tile×batch calibration point.  Production selects tile2048/batch4;
    # an explicit 4096 override reproduces the former tile4096/batch2 plan
    # without changing key, executor, blockDim or operand semantics.
    MatrixCase(
        "int32-tile-batch-reuse-other-80x8x9001",
        (80, 8, 9001),
        (80, 1, 9001),
        (torch.int32,),
    ),
    MatrixCase(
        "int32-tile-batch-reuse-self-80x8x9001",
        (80, 1, 9001),
        (80, 8, 9001),
        (torch.int32,),
    ),
    # One full 30-row period fits in a single compact INT32 batch. With
    # double buffering enabled, key10/11 prefetch the next outer period's
    # changing rectangle while the current zero-stride Min/Max executes.
    MatrixCase(
        "int32-cross-period-pipeline-reuse-other-2024x30x100",
        (2024, 30, 100),
        (2024, 1, 100),
        (torch.int32,),
    ),
    MatrixCase(
        "int32-cross-period-pipeline-reuse-self-2024x30x100",
        (2024, 1, 100),
        (2024, 30, 100),
        (torch.int32,),
    ),
    # Probe E controls share physical key10 but deliberately select opposite
    # leaves.  run256 fits the complete 30-row period in one batch; run1024
    # is still single-segment but the UB planner limits it to eight rows.
    MatrixCase(
        "int32-key10-full-period-probe-control",
        (80, 1, 256),
        (80, 30, 256),
        (torch.int32,),
    ),
    MatrixCase(
        "int32-key10-multi-batch-probe-control",
        (80, 1, 1024),
        (80, 30, 1024),
        (torch.int32,),
    ),
    # Compact-gather coverage beyond the former 27-phase proxy limit. run300
    # owns 75 lookup phases; run500 owns 125 and also requires the compact UB
    # planner to reduce the row batch below the row-pitched maximum.
    MatrixCase(
        "int32-compact-gather-reuse-self-run300",
        (2024, 1, 300),
        (2024, 30, 300),
        (torch.int32,),
    ),
    MatrixCase(
        "int32-compact-gather-reuse-other-run300",
        (2024, 30, 300),
        (2024, 1, 300),
        (torch.int32,),
    ),
    MatrixCase(
        "int32-compact-gather-reuse-self-run500",
        (256, 1, 500),
        (256, 30, 500),
        (torch.int32,),
    ),
    MatrixCase(
        "int32-compact-gather-reuse-other-run500",
        (256, 30, 500),
        (256, 1, 500),
        (torch.int32,),
    ),
    # Reused-SELF zero-repeat-stride regressions. These row lengths select
    # different UB-limited batch sizes and cover both sides of dav-c220's
    # 8-bit repeat-stride boundary (1984 is legal, 2048 must materialize).
    MatrixCase(
        "int32-strided-max-reuse-self-run512",
        (80, 1, 512),
        (80, 30, 512),
        (torch.int32,),
    ),
    MatrixCase(
        "int32-strided-max-reuse-self-run1024",
        (80, 1, 1024),
        (80, 30, 1024),
        (torch.int32,),
    ),
    MatrixCase(
        "int32-strided-max-reuse-self-run1984",
        (80, 1, 1984),
        (80, 30, 1984),
        (torch.int32,),
    ),
    MatrixCase(
        "int32-strided-max-reuse-self-run2048-fallback",
        (80, 1, 2048),
        (80, 30, 2048),
        (torch.int32,),
    ),
    MatrixCase(
        "int32-strided-min-reuse-other-run512",
        (80, 30, 512),
        (80, 1, 512),
        (torch.int32,),
    ),
    MatrixCase(
        "int32-strided-min-reuse-other-run1024",
        (80, 30, 1024),
        (80, 1, 1024),
        (torch.int32,),
    ),
    MatrixCase(
        "int32-strided-min-reuse-other-run1984",
        (80, 30, 1984),
        (80, 1, 1984),
        (torch.int32,),
    ),
    MatrixCase(
        "int32-strided-min-reuse-other-run2048-fallback",
        (80, 30, 2048),
        (80, 1, 2048),
        (torch.int32,),
    ),
    # The same reused SELF row spans many adjacent outer periods.  This shape
    # guards any executor that extends reuse lifetime beyond one period.
    MatrixCase(
        "int32-cross-period-resident-reuse-self",
        (32, 1, 1, 100),
        (1, 64, 30, 100),
        (torch.int32,),
    ),
    MatrixCase(
        "int32-adjacent-period-resident-reuse-self",
        (32, 1, 1, 100),
        (32, 64, 30, 100),
        (torch.int32,),
    ),
    MatrixCase(
        "int32-adjacent-period-resident-reuse-other",
        (32, 64, 30, 100),
        (32, 1, 1, 100),
        (torch.int32,),
    ),
    # Cross-outer loop interchange keeps one changing period resident and
    # streams the 32 reused rows.  Cover both operand orders and both direct
    # strided-Max row pitches selected by the production planner.
    MatrixCase(
        "int32-cross-outer-reuse-self-run512",
        (32, 1, 1, 512),
        (1, 64, 30, 512),
        (torch.int32,),
    ),
    MatrixCase(
        "int32-cross-outer-reuse-other-run512",
        (1, 64, 30, 512),
        (32, 1, 1, 512),
        (torch.int32,),
    ),
    MatrixCase(
        "int32-cross-outer-reuse-self-run1024",
        (32, 1, 1, 1024),
        (1, 64, 30, 1024),
        (torch.int32,),
    ),
    MatrixCase(
        "int32-cross-outer-reuse-other-run1024",
        (1, 64, 30, 1024),
        (32, 1, 1, 1024),
        (torch.int32,),
    ),
    # run256 first satisfies the full-period key10/11 pipeline gates. The
    # reused-SELF direction may then be promoted to key27 when the changing
    # period is invariant across the outer axis; reused-OTHER deliberately
    # remains on key11 until it has an independent positive performance A/B.
    MatrixCase(
        "int32-key10-cross-outer-promotion-reuse-self",
        (2024, 1, 1, 256),
        (1, 1, 30, 256),
        (torch.int32,),
    ),
    MatrixCase(
        "int32-key11-cross-outer-promotion-control",
        (1, 1, 30, 256),
        (2024, 1, 1, 256),
        (torch.int32,),
    ),
    # group=2 builds promote these K=3 layouts from key10/key11 to the
    # bounded output-local key27/key28 executor. group=1 remains the exact
    # production control on the original multi-batch paths.
    MatrixCase(
        "int32-bounded-cross-outer-reuse-self",
        (96, 1, 1, 1024),
        (1, 1, 30, 1024),
        (torch.int32,),
    ),
    MatrixCase(
        "int32-bounded-cross-outer-reuse-other",
        (1, 1, 30, 1024),
        (96, 1, 1, 1024),
        (torch.int32,),
    ),
    # Narrow compact cross-outer keeps the one 30 x 100 changing period in UB
    # while streaming all 2024 reused rows.  Both exact narrow lowerings and
    # both Greater operand orders must preserve their established semantics.
    MatrixCase(
        "narrow-compact-cross-outer-reuse-self",
        (2024, 1, 1, 100),
        (1, 1, 30, 100),
        (torch.bfloat16, torch.int8),
    ),
    MatrixCase(
        "narrow-compact-cross-outer-reuse-other",
        (1, 1, 30, 100),
        (2024, 1, 1, 100),
        (torch.bfloat16, torch.int8),
    ),
    # The lookup describes one 30 x 100 period and must remain valid when the
    # shared changing operand supplies several adjacent period bases.
    MatrixCase(
        "narrow-compact-cross-outer-multiperiod-reuse-self",
        (512, 1, 1, 100),
        (1, 4, 30, 100),
        (torch.bfloat16, torch.int8),
    ),
    MatrixCase(
        "narrow-compact-cross-outer-multiperiod-reuse-other",
        (1, 4, 30, 100),
        (512, 1, 1, 100),
        (torch.bfloat16, torch.int8),
    ),
    # INT8 compact gather needs a 16-row group here so each 126-byte row group
    # begins at a 32-byte UB address.  Host allocation and Device execution
    # must consume the same planned group.  Keep both operand orientations
    # because they dispatch to independent keys 29 and 21.
    MatrixCase(
        "int8-compact-planned-group-reuse-other-run126",
        (2024, 30, 126),
        (2024, 1, 126),
        (torch.int8,),
    ),
    MatrixCase(
        "int8-compact-planned-group-reuse-self-run126",
        (2024, 1, 126),
        (2024, 30, 126),
        (torch.int8,),
    ),
    MatrixCase(
        "int32-cross-period-resident-reuse-self-multisegment",
        (4, 1, 1, 13000),
        (1, 32, 30, 13000),
        (torch.int32,),
    ),
    MatrixCase(
        "int32-cross-period-resident-reuse-other-multisegment",
        (1, 32, 30, 13000),
        (4, 1, 1, 13000),
        (torch.int32,),
    ),
    # Scalar-strip key9 fallback / key18-19 cross-period shapes.  Feature OFF
    # keeps key9; feature ON assigns complete periods and retains the dense side
    # across all periods owned by one core.  Period 13/14/15/16 and outer 40/41
    # cover both operand orders and unequal per-core period counts.
    MatrixCase(
        "inner-run-scalar-strip-self-period16",
        (40, 16, 1),
        (1, 16, 17),
        (torch.float16, torch.float32),
    ),
    MatrixCase(
        "inner-run-scalar-strip-other-period16",
        (1, 16, 17),
        (40, 16, 1),
        (torch.float16, torch.float32),
    ),
    MatrixCase(
        "inner-run-scalar-strip-self-period13",
        (40, 13, 1),
        (1, 13, 17),
        (torch.float16, torch.float32),
    ),
    MatrixCase(
        "inner-run-scalar-strip-other-period13",
        (1, 13, 17),
        (40, 13, 1),
        (torch.float16, torch.float32),
    ),
    MatrixCase(
        "inner-run-scalar-strip-self-period14",
        (40, 14, 1),
        (1, 14, 17),
        (torch.float16, torch.float32),
    ),
    MatrixCase(
        "inner-run-scalar-strip-other-period14",
        (1, 14, 17),
        (40, 14, 1),
        (torch.float16, torch.float32),
    ),
    MatrixCase(
        "inner-run-scalar-strip-self-period15",
        (40, 15, 1),
        (1, 15, 17),
        (torch.float16, torch.float32),
    ),
    MatrixCase(
        "inner-run-scalar-strip-other-period15",
        (1, 15, 17),
        (40, 15, 1),
        (torch.float16, torch.float32),
    ),
    MatrixCase(
        "inner-run-scalar-strip-self-core-period-split",
        (41, 13, 1),
        (1, 13, 17),
        (torch.float16, torch.float32),
    ),
    MatrixCase(
        "inner-run-scalar-strip-other-core-period-split",
        (1, 13, 17),
        (41, 13, 1),
        (torch.float16, torch.float32),
    ),
    MatrixCase(
        "large-nd-same",
        (2, 3, 4, 5, 100, 100),
        (2, 3, 4, 5, 100, 100),
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--quick",
        action="store_true",
        help="run a smoke subset before the full correctness matrix",
    )
    parser.add_argument(
        "--large",
        action="store_true",
        help="append large-shape cases from the public specification",
    )
    parser.add_argument(
        "--case",
        action="append",
        default=[],
        metavar="NAME",
        help="run only the named case; may be repeated",
    )
    parser.add_argument(
        "--dtype",
        action="append",
        default=[],
        choices=("float16", "float32", "bfloat16", "int32", "int8"),
        help="run only the named dtype; may be repeated",
    )
    return parser.parse_args()


def selected_cases(quick: bool, large: bool) -> Iterable[MatrixCase]:
    if quick:
        yield MatrixCase("visible-case", (32, 64), (32, 64))
        yield MatrixCase("scalar", (), ())
        yield MatrixCase("empty-broadcast", (0, 3), (1, 3))
        yield MatrixCase("unaligned", (33,), (33,))
        yield MatrixCase("self-scalar", (), (33,))
        yield MatrixCase("other-scalar", (33,), ())
        yield MatrixCase("row-vector", (32, 64), (64,))
        yield MatrixCase(
            "shape-alias-long-contiguous", (1, 16385), (16385,)
        )
        yield MatrixCase("int32-edge-row-vector", (2, 8), (8,))
        yield MatrixCase("unaligned-row-vector", (5, 33), (33,))
        yield MatrixCase("reverse-unaligned-row-vector", (33,), (5, 33))
        yield MatrixCase("multi-tile-row-vector", (200, 48), (48,))
        yield MatrixCase("column-broadcast", (32, 64), (32, 1))
        yield MatrixCase(
            "inner-run-self-scalar-3000", (5, 1), (1, 3000)
        )
        yield MatrixCase(
            "inner-run-other-scalar-3000", (1, 3000), (5, 1)
        )
        yield MatrixCase("middle-axis-broadcast", (2, 3, 17), (2, 1, 17))
        yield MatrixCase("long-two-sided-inner-run", (3, 1), (1, 9001))
        yield MatrixCase(
            "multi-period-long-inner-run", (3, 1, 9001), (1, 100, 1)
        )
        yield MatrixCase("two-sided", (1, 3, 1), (2, 1, 5))
        yield MatrixCase(
            "inner-run-cursor-size1-carry",
            (1, 1, 3, 4),
            (2, 1, 1, 4),
        )
        yield MatrixCase("fp32-tile-tail", (4097,), (4097,))
        yield MatrixCase("fp16-tile-tail", (8193,), (8193,))
        if large:
            yield from LARGE_CASES
        return

    yield from SAME_SHAPE_CASES
    yield from BROADCAST_CASES
    for length in BOUNDARY_LENGTHS:
        yield MatrixCase(f"length-{length}", (length,), (length,))
    if large:
        yield from LARGE_CASES


def element_count(shape: tuple[int, ...]) -> int:
    count = 1
    for dim in shape:
        count *= dim
    return count


def make_tensor(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    multiplier: int,
    offset: int,
) -> torch.Tensor:
    count = element_count(shape)
    if count == 0:
        return torch.empty(shape, dtype=dtype)

    base = torch.arange(count, dtype=torch.float32).reshape(shape)
    tensor = (((base * multiplier + offset) % 97) - 48).to(dtype)
    flat = tensor.reshape(-1)
    if tensor.is_floating_point() and count > 3:
        flat[1] = float("inf")
        flat[2] = float("-inf")
        flat[3] = float("nan")
    elif dtype == torch.int32 and count > 7:
        # These pairs detect an incorrect int32 -> FP32 comparison path: FP32
        # cannot distinguish every adjacent integer above 2^24.
        flat[1] = torch.iinfo(torch.int32).min
        flat[2] = torch.iinfo(torch.int32).max
        flat[3] = 2**24
        flat[4] = 2**24 + 1
        flat[5] = -(2**24)
        flat[6] = -(2**24) - 1
    elif dtype == torch.int8 and count > 3:
        flat[1] = torch.iinfo(torch.int8).min
        flat[2] = torch.iinfo(torch.int8).max
    return tensor


def make_inputs(
    self_shape: tuple[int, ...],
    other_shape: tuple[int, ...],
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    self_cpu = make_tensor(self_shape, dtype, multiplier=5, offset=3)
    other_cpu = make_tensor(other_shape, dtype, multiplier=7, offset=11)

    if dtype == torch.int32:
        # These pairs cover opposite signs, INT_MIN/INT_MAX, adjacent values
        # above FP32's exact integer range, negative adjacent values, and zero.
        # The vector kernel must match torch.gt without int32 -> FP32 loss.
        left_edges = (
            torch.iinfo(torch.int32).min,
            torch.iinfo(torch.int32).max,
            2**24 + 1,
            2**24,
            -(2**24),
            -(2**24) - 1,
            -1,
            0,
        )
        right_edges = (
            torch.iinfo(torch.int32).max,
            torch.iinfo(torch.int32).min,
            2**24,
            2**24 + 1,
            -(2**24) - 1,
            -(2**24),
            0,
            -1,
        )
        self_flat = self_cpu.reshape(-1)
        other_flat = other_cpu.reshape(-1)
        self_count = element_count(self_shape)
        other_count = element_count(other_shape)
        if self_shape == other_shape and self_count > 8:
            self_flat[1:9] = torch.tensor(left_edges, dtype=dtype)
            other_flat[1:9] = torch.tensor(right_edges, dtype=dtype)
        elif self_count > 7 and other_count > 7:
            # In int32-edge-row-vector these positions form the first output
            # row, so all eight exact pairs also exercise a repeat/broadcast.
            self_flat[:8] = torch.tensor(left_edges, dtype=dtype)
            other_flat[:8] = torch.tensor(right_edges, dtype=dtype)
        elif self_count == 1 and other_count > 7:
            self_cpu.fill_(2**24 + 1)
            other_flat[:8] = torch.tensor(right_edges, dtype=dtype)
        elif other_count == 1 and self_count > 7:
            self_flat[:8] = torch.tensor(left_edges, dtype=dtype)
            other_cpu.fill_(2**24)

    # Exercise equality in the same-shape path without mutating broadcast
    # inputs whose first elements may cover many output positions.
    if self_shape == other_shape and element_count(self_shape) > 0:
        self_cpu.reshape(-1)[0] = other_cpu.reshape(-1)[0]
    return self_cpu, other_cpu


def run_case(case: MatrixCase, dtype: torch.dtype) -> None:
    self_cpu, other_cpu = make_inputs(case.self_shape, case.other_shape, dtype)
    expected = torch.gt(self_cpu, other_cpu)

    actual_npu = custom_ops_lib.custom_op(self_cpu.npu(), other_cpu.npu())
    torch.npu.synchronize()
    actual = actual_npu.cpu()

    if actual.dtype != torch.bool:
        raise AssertionError(f"dtype mismatch: expected bool, got {actual.dtype}")
    if tuple(actual.shape) != tuple(expected.shape):
        raise AssertionError(
            f"shape mismatch: expected {tuple(expected.shape)}, got {tuple(actual.shape)}"
        )
    if not torch.equal(actual, expected):
        mismatch = torch.nonzero(actual != expected, as_tuple=False)
        first = mismatch[0].tolist() if mismatch.numel() else []
        raise AssertionError(
            f"value mismatch: count={mismatch.shape[0]}, first_index={first}"
        )


def main() -> int:
    args = parse_args()
    print(f"custom op-api loaded: {custom_opapi._name}")
    print(f"custom_ops_lib origin: {getattr(custom_ops_lib, '__file__', 'unknown')}")
    selected = tuple(selected_cases(args.quick, args.large))
    if args.case:
        requested_cases = set(args.case)
        available_cases = {case.name for case in selected}
        missing_cases = sorted(requested_cases - available_cases)
        if missing_cases:
            raise ValueError(
                "requested case is not enabled by --quick/--large: "
                + ", ".join(missing_cases)
            )
        cases = tuple(case for case in selected if case.name in requested_cases)
    else:
        cases = selected

    dtype_by_name = {
        "float16": torch.float16,
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "int32": torch.int32,
        "int8": torch.int8,
    }
    if args.dtype:
        dtypes = tuple(dtype_by_name[name] for name in args.dtype)
    else:
        dtypes = tuple(dtype_by_name.values())
    passed = 0

    case_dtype_pairs = tuple(
        (case, dtype)
        for dtype in dtypes
        for case in cases
        if case.dtypes is None or dtype in case.dtypes
    )
    for case, dtype in case_dtype_pairs:
        label = (
            f"{dtype} {case.name} "
            f"self={case.self_shape} other={case.other_shape}"
        )
        try:
            run_case(case, dtype)
        except Exception as exc:
            print(f"[FAIL] {label}: {exc}")
            raise
        print(f"[PASS] {label}")
        passed += 1

    expected_count = len(case_dtype_pairs)
    print(f"Greater correctness matrix passed: {passed}/{expected_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
