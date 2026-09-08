#!/usr/bin/env python3
"""Large-shape Greater accuracy and batched wall-time probe for Ascend NPU.

The reported latency is an end-to-end batched wall-time average, not the
official AI Core score. Use msprof around this script to obtain kernel time and
Block Dim under the same input shape.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib
import importlib.metadata
import json
import math
import os
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch_npu  # registers the NPU backend and supplies runtime version

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from case2_attribution import CASE2_ATTRIBUTION_PROBES  # noqa: E402
from profile_protocol import (
    run_sampled_launches,
    run_task_event_samples,
    run_validated_single_launch,
    run_validated_timed_launches,
)


@dataclass(frozen=True)
class BenchmarkCase:
    name: str
    self_shape: tuple[int, ...]
    other_shape: tuple[int, ...]
    expected_path: str


CASES = {
    case.name: case
    for case in (
        BenchmarkCase(
            "same-2024x3000",
            (2024, 3000),
            (2024, 3000),
            "same-shape",
        ),
        BenchmarkCase(
            "row-2024x3000",
            (2024, 3000),
            (3000,),
            "other-repeat(alignment-is-dtype-dependent)",
        ),
        BenchmarkCase(
            "reverse-row-2024x3000",
            (3000,),
            (2024, 3000),
            "self-repeat(alignment-is-dtype-dependent)",
        ),
        BenchmarkCase(
            "same-2024x3008",
            (2024, 3008),
            (2024, 3008),
            "same-shape-alignment-control",
        ),
        # FP32 key0/1 controls. 4096 elements is one complete 16 KiB input
        # tile and selects key1; 4097 selects key0 on one core. The 80/160
        # tile cases keep 40 active cores if a later candidate doubles the
        # FP32 tile to 8192, isolating issue-count changes from blockDim.
        BenchmarkCase(
            "fp32-dense-key1-4096",
            (4096,),
            (4096,),
            "fp32-aligned-one-tile-key1-control",
        ),
        BenchmarkCase(
            "fp32-dense-key0-tail-4097",
            (4097,),
            (4097,),
            "fp32-contiguous-key0-one-core-tail",
        ),
        BenchmarkCase(
            "fp32-dense-key0-80tiles",
            (80, 4096),
            (80, 4096),
            "fp32-contiguous-key0-40core-tile-control",
        ),
        BenchmarkCase(
            "fp32-dense-key0-160tiles",
            (160, 4096),
            (160, 4096),
            "fp32-contiguous-key0-40core-large-control",
        ),
        BenchmarkCase(
            "fp32-dense-key0-256tiles",
            (256, 4096),
            (256, 4096),
            "fp32-contiguous-key0-9mib-working-set-control",
        ),
        BenchmarkCase(
            "fp32-dense-key0-512tiles",
            (512, 4096),
            (512, 4096),
            "fp32-contiguous-key0-18mib-working-set-control",
        ),
        BenchmarkCase(
            "fp32-dense-key0-1024tiles",
            (1024, 4096),
            (1024, 4096),
            "fp32-contiguous-key0-36mib-working-set-control",
        ),
        BenchmarkCase(
            "fp32-dense-key0-large-tail",
            (6072001,),
            (6072001,),
            "fp32-contiguous-key0-large-tail",
        ),
        BenchmarkCase(
            "fp32-dense-key0-l2-capacity",
            (16384, 1024),
            (16384, 1024),
            "fp32-contiguous-key0-two-inputs-exceed-b4-l2",
        ),
        BenchmarkCase(
            "row-aligned-2024x3008",
            (2024, 3008),
            (3008,),
            "other-flat-repeat",
        ),
        BenchmarkCase(
            "reverse-row-aligned-2024x3008",
            (3008,),
            (2024, 3008),
            "self-flat-repeat",
        ),
        BenchmarkCase(
            "scalar-2024x3000",
            (2024, 3000),
            (),
            "other-scalar",
        ),
        BenchmarkCase(
            "reverse-scalar-2024x3000",
            (),
            (2024, 3000),
            "self-scalar",
        ),
        BenchmarkCase(
            "column-2024x3000",
            (2024, 3000),
            (2024, 1),
            "inner-run(self-contiguous,other-scalar)",
        ),
        BenchmarkCase(
            "reverse-column-2024x3000",
            (2024, 1),
            (2024, 3000),
            "inner-run(self-scalar,other-contiguous)",
        ),
        BenchmarkCase(
            "middle-axis-2024x30x100",
            (2024, 30, 100),
            (2024, 1, 100),
            "inner-run(both-contiguous)",
        ),
        BenchmarkCase(
            "reverse-middle-axis-2024x30x100",
            (2024, 1, 100),
            (2024, 30, 100),
            "inner-run(both-contiguous)",
        ),
        # Operand-symmetric compact gather routes these one-period-per-AIV
        # short-run shapes to isolated key29/key21 executors.
        BenchmarkCase(
            "middle-axis-40x30x100",
            (40, 30, 100),
            (40, 1, 100),
            "inner-run(reused-other,key29-compact-gather)",
        ),
        BenchmarkCase(
            "reverse-middle-axis-40x30x100",
            (40, 1, 100),
            (40, 30, 100),
            "inner-run(reused-self,key21-compact-gather)",
        ),
        # Compact-gather setup/steady-state decomposition.  The compact
        # period iterator keeps blockDim at 40 while each AIV receives
        # exactly 1/2/4/8/16 complete periods.  Kernel-global setup cost is
        # therefore the intercept of Task versus periods-per-AIV; the slope
        # measures steady complete-period work without changing run length,
        # period geometry, queue depth, or physical executor.
        BenchmarkCase(
            "reverse-middle-axis-80x30x100",
            (80, 1, 100),
            (80, 30, 100),
            "inner-run(reused-self,key21-compact-gather;2-periods-per-aiv)",
        ),
        BenchmarkCase(
            "reverse-middle-axis-160x30x100",
            (160, 1, 100),
            (160, 30, 100),
            "inner-run(reused-self,key21-compact-gather;4-periods-per-aiv)",
        ),
        BenchmarkCase(
            "reverse-middle-axis-320x30x100",
            (320, 1, 100),
            (320, 30, 100),
            "inner-run(reused-self,key21-compact-gather;8-periods-per-aiv)",
        ),
        BenchmarkCase(
            "reverse-middle-axis-640x30x100",
            (640, 1, 100),
            (640, 30, 100),
            "inner-run(reused-self,key21-compact-gather;16-periods-per-aiv)",
        ),
        # Route census for the former non-9A key9 space. Production selects
        # key20 for long/multi-segment reused-self work and key21 for the
        # small-period compact case.
        BenchmarkCase(
            "reverse-middle-axis-40x30x320",
            (40, 1, 320),
            (40, 30, 320),
            "inner-run(reused-self,key20-long-run)",
        ),
        BenchmarkCase(
            "reverse-middle-axis-40x4x100",
            (40, 1, 100),
            (40, 4, 100),
            "inner-run(reused-self,key21-small-period)",
        ),
        BenchmarkCase(
            "reverse-middle-axis-40x30x16000",
            (40, 1, 16000),
            (40, 30, 16000),
            "inner-run(reused-self,key20-multisegment)",
        ),
        # CANN 8.5 Broadcast<T,2,0> requires the compact inner span to be
        # 32-byte aligned.  repeat=96 is legal for both FP16 and FP32 and is
        # the isolated whole-period materialization performance probe.
        BenchmarkCase(
            "middle-axis-aligned-2024x30x96",
            (2024, 30, 96),
            (2024, 1, 96),
            "materialized-period-other(aligned-repeat)",
        ),
        BenchmarkCase(
            "reverse-middle-axis-aligned-2024x30x96",
            (2024, 1, 96),
            (2024, 30, 96),
            "materialized-period-self(aligned-repeat)",
        ),
        # Boundary control for compact-gather route priority.  run=64 is
        # legal for whole-period materialization but intentionally fails the
        # compact-gather runElements > 64 admission gate.
        BenchmarkCase(
            "middle-axis-aligned-2024x30x64",
            (2024, 30, 64),
            (2024, 1, 64),
            "materialized-period-other(compact-ineligible-boundary)",
        ),
        BenchmarkCase(
            "reverse-middle-axis-aligned-2024x30x64",
            (2024, 1, 64),
            (2024, 30, 64),
            "materialized-period-self(compact-ineligible-boundary)",
        ),
        # INT8 padding-cost envelope.  All four logical runs are unaligned to
        # the 256-element Vector repeat, but their materialization inflation
        # falls from 3.76x to 1.02x.  These cases prevent route priority from
        # treating every padded materialization as equally expensive.
        BenchmarkCase(
            "middle-axis-2024x30x68",
            (2024, 30, 68),
            (2024, 1, 68),
            "int8-route-envelope-other(pad-3.76x)",
        ),
        BenchmarkCase(
            "reverse-middle-axis-2024x30x68",
            (2024, 1, 68),
            (2024, 30, 68),
            "int8-route-envelope-self(pad-3.76x)",
        ),
        BenchmarkCase(
            "middle-axis-2024x30x124",
            (2024, 30, 124),
            (2024, 1, 124),
            "int8-route-envelope-other(pad-2.06x)",
        ),
        BenchmarkCase(
            "reverse-middle-axis-2024x30x124",
            (2024, 1, 124),
            (2024, 30, 124),
            "int8-route-envelope-self(pad-2.06x)",
        ),
        BenchmarkCase(
            "middle-axis-2024x30x126",
            (2024, 30, 126),
            (2024, 1, 126),
            "int8-compact-group-boundary-other(required-group-16)",
        ),
        BenchmarkCase(
            "middle-axis-2024x30x252",
            (2024, 30, 252),
            (2024, 1, 252),
            "int8-compact-group-boundary-other(group-8)",
        ),
        BenchmarkCase(
            "middle-axis-2024x30x250",
            (2024, 30, 250),
            (2024, 1, 250),
            "int8-route-envelope-other(pad-1.02x)",
        ),
        BenchmarkCase(
            "reverse-middle-axis-2024x30x250",
            (2024, 1, 250),
            (2024, 30, 250),
            "int8-route-envelope-self(pad-1.02x)",
        ),
        BenchmarkCase(
            "scalar-row-middle-2024x30x100",
            (2024, 30, 1),
            (1, 30, 100),
            "inner-run(self-scalar-strip,other-row-contiguous)",
        ),
        BenchmarkCase(
            "reverse-scalar-row-middle-2024x30x100",
            (1, 30, 100),
            (2024, 30, 1),
            "inner-run(self-row-contiguous,other-scalar-strip)",
        ),
        # Compact key9/key18-19 instruction-trace probes. Keeping run=17
        # reduces simulator output by more than 500x relative to the
        # 2024x30x100 performance probes.
        BenchmarkCase(
            "inner-run-scalar-strip-self-period16",
            (40, 16, 1),
            (1, 16, 17),
            "inner-run(self-scalar-strip,other-row-contiguous;trace)",
        ),
        BenchmarkCase(
            "inner-run-scalar-strip-other-period16",
            (1, 16, 17),
            (40, 16, 1),
            "inner-run(self-row-contiguous,other-scalar-strip;trace)",
        ),
        BenchmarkCase(
            "scalar-row-long-256x8x3000",
            (256, 8, 1),
            (1, 8, 3000),
            "inner-run(self-scalar-strip,other-row-contiguous;long-run)",
        ),
        BenchmarkCase(
            "reverse-scalar-row-long-256x8x3000",
            (1, 8, 3000),
            (256, 8, 1),
            "inner-run(self-row-contiguous,other-scalar-strip;long-run)",
        ),
        BenchmarkCase(
            "two-sided-2024x3000",
            (2024, 1),
            (1, 3000),
            "inner-run(self-scalar,other-contiguous)",
        ),
        BenchmarkCase(
            "reverse-two-sided-2024x3000",
            (1, 3000),
            (2024, 1),
            "inner-run(self-contiguous,other-scalar)",
        ),
        # Pipeline controls.  The 40/80/2024-row cases keep the same inner
        # run while changing the approximate rows handled by each of 40 AIVs
        # from 1 to 2 to about 51.  The 8192/8193 pair crosses the FP16 16KiB
        # input-tile boundary with almost the same number of output elements.
        BenchmarkCase(
            "two-sided-40x3072",
            (40, 1),
            (1, 3072),
            "inner-run(self-scalar,other-contiguous;about-1-row/core)",
        ),
        BenchmarkCase(
            "two-sided-80x3072",
            (80, 1),
            (1, 3072),
            "inner-run(self-scalar,other-contiguous;about-2-rows/core)",
        ),
        BenchmarkCase(
            "two-sided-2024x3072",
            (2024, 1),
            (1, 3072),
            "inner-run(self-scalar,other-contiguous;about-51-rows/core)",
        ),
        BenchmarkCase(
            "two-sided-760x8192",
            (760, 1),
            (1, 8192),
            "inner-run(self-scalar,other-contiguous;one-full-segment)",
        ),
        BenchmarkCase(
            "two-sided-760x8193",
            (760, 1),
            (1, 8193),
            "inner-run(self-scalar,other-contiguous;two-segments)",
        ),
        BenchmarkCase(
            "two-sided-608x10000",
            (608, 1),
            (1, 10000),
            "inner-run(self-scalar,other-contiguous;two-large-segments)",
        ),
        BenchmarkCase(
            "multi-period-3x100x9001",
            (3, 1, 9001),
            (1, 100, 1),
            "inner-run(period-count-3;all-segments-stay-with-row)",
        ),
        BenchmarkCase(
            "int32-tile-batch-reuse-other-80x8x9001",
            (80, 8, 9001),
            (80, 1, 9001),
            "inner-run(int32,reuse-other;tile-batch-calibration)",
        ),
        BenchmarkCase(
            "int32-tile-batch-reuse-self-80x8x9001",
            (80, 1, 9001),
            (80, 8, 9001),
            "inner-run(int32,reuse-self;tile-batch-calibration)",
        ),
        BenchmarkCase(
            "int32-joint-reuse-other-40x30x4097",
            (40, 30, 4097),
            (40, 1, 4097),
            "inner-run(int32,reuse-other;joint-tile-batch-calibration)",
        ),
        BenchmarkCase(
            "int32-joint-reuse-self-40x30x4097",
            (40, 1, 4097),
            (40, 30, 4097),
            "inner-run(int32,reuse-self;joint-tile-batch-calibration)",
        ),
        BenchmarkCase(
            "int32-compact-gather-reuse-self-run300",
            (2024, 1, 300),
            (2024, 30, 300),
            "inner-run(int32,reuse-self;compact-gather-75-phases)",
        ),
        BenchmarkCase(
            "int32-compact-gather-reuse-other-run300",
            (2024, 30, 300),
            (2024, 1, 300),
            "inner-run(int32,reuse-other;compact-gather-75-phases)",
        ),
        BenchmarkCase(
            "int32-compact-gather-reuse-self-run500",
            (256, 1, 500),
            (256, 30, 500),
            "inner-run(int32,reuse-self;compact-gather-125-phases)",
        ),
        BenchmarkCase(
            "int32-full-tile-reuse-self-run512",
            (80, 1, 512),
            (80, 30, 512),
            "inner-run(int32,reuse-self;full-tile-8-phases)",
        ),
        BenchmarkCase(
            "int32-full-tile-reuse-self-run1024",
            (80, 1, 1024),
            (80, 30, 1024),
            "inner-run(int32,reuse-self;full-tile-16-phases)",
        ),
        # Architecture-tax controls for physical key10.  The long cases keep
        # the same period and per-batch geometry as their short counterparts;
        # only the number of complete outer periods increases.  run3000 makes
        # the row stride too wide for the direct repeat-stride leaf, while
        # run13000 exercises the same key10 executor over multiple segments.
        BenchmarkCase(
            "int32-key10-direct-long-1280x30x1024",
            (1280, 1, 1024),
            (1280, 30, 1024),
            "inner-run(int32,reuse-self;key10-direct-long-steady)",
        ),
        BenchmarkCase(
            "int32-key10-materialized-short-80x30x3000",
            (80, 1, 3000),
            (80, 30, 3000),
            "inner-run(int32,reuse-self;key10-materialized-short)",
        ),
        BenchmarkCase(
            "int32-key10-materialized-long-400x30x3000",
            (400, 1, 3000),
            (400, 30, 3000),
            "inner-run(int32,reuse-self;key10-materialized-long-steady)",
        ),
        BenchmarkCase(
            "int32-key10-multisegment-80x30x13000",
            (80, 1, 13000),
            (80, 30, 13000),
            "inner-run(int32,reuse-self;key10-multisegment)",
        ),
        BenchmarkCase(
            "int32-key11-direct-mirror-80x30x1024",
            (80, 30, 1024),
            (80, 1, 1024),
            "inner-run(int32,reuse-other;key11-mirror-control)",
        ),
        BenchmarkCase(
            "int32-key11-direct-long-1280x30x1024",
            (1280, 30, 1024),
            (1280, 1, 1024),
            "inner-run(int32,reuse-other;key11-mirror-long-steady)",
        ),
        BenchmarkCase(
            "int32-key10-full-period-control-80x30x256",
            (80, 1, 256),
            (80, 30, 256),
            "inner-run(int32,reuse-self;key10-full-period-control)",
        ),
        BenchmarkCase(
            "int32-key10-cross-outer-reuse-self-run256",
            (2024, 1, 1, 256),
            (1, 1, 30, 256),
            "inner-run(int32,reuse-self;key10-cross-outer-candidate)",
        ),
        BenchmarkCase(
            "int32-key10-cross-outer-group-self-1280x30x1024",
            (1280, 1, 1, 1024),
            (1, 1, 30, 1024),
            "inner-run(int32,reuse-self;key10-to-bounded-key27)",
        ),
        BenchmarkCase(
            "int32-key11-cross-outer-group-other-1280x30x1024",
            (1, 1, 30, 1024),
            (1280, 1, 1, 1024),
            "inner-run(int32,reuse-other;key11-to-bounded-key28)",
        ),
        BenchmarkCase(
            "int32-full-tile-reuse-self-run1984",
            (80, 1, 1984),
            (80, 30, 1984),
            "inner-run(int32,reuse-self;full-tile-31-phases)",
        ),
        BenchmarkCase(
            "int32-resident-reuse-self-32x64x30x100",
            (32, 1, 1, 100),
            (1, 64, 30, 100),
            "inner-run(int32,reuse-self;cross-period-resident)",
        ),
        BenchmarkCase(
            "int32-adjacent-resident-reuse-self-32x64x30x100",
            (32, 1, 1, 100),
            (32, 64, 30, 100),
            "inner-run(int32,reuse-self;adjacent-period-resident)",
        ),
        BenchmarkCase(
            "int32-adjacent-resident-reuse-other-32x64x30x100",
            (32, 64, 30, 100),
            (32, 1, 1, 100),
            "inner-run(int32,reuse-other;adjacent-period-resident)",
        ),
        BenchmarkCase(
            "int32-single-period-cross-outer-self-2024x30x100",
            (2024, 1, 1, 100),
            (1, 1, 30, 100),
            "inner-run(int32,reuse-self;single-period-cross-outer)",
        ),
        BenchmarkCase(
            "int32-single-period-cross-outer-other-2024x30x100",
            (1, 1, 30, 100),
            (2024, 1, 1, 100),
            "inner-run(int32,reuse-other;single-period-cross-outer)",
        ),
        BenchmarkCase(
            "narrow-multiperiod-cross-outer-self-512x4x30x100",
            (512, 1, 1, 100),
            (1, 4, 30, 100),
            "inner-run(narrow,reuse-self;multiperiod-cross-outer)",
        ),
        BenchmarkCase(
            "narrow-multiperiod-cross-outer-other-512x4x30x100",
            (1, 4, 30, 100),
            (512, 1, 1, 100),
            "inner-run(narrow,reuse-other;multiperiod-cross-outer)",
        ),
        BenchmarkCase(
            "int32-resident-reuse-self-32x64x30x512",
            (32, 1, 1, 512),
            (1, 64, 30, 512),
            "inner-run(int32,reuse-self;cross-period-resident-aligned)",
        ),
        BenchmarkCase(
            "int32-resident-reuse-other-32x64x30x512",
            (1, 64, 30, 512),
            (32, 1, 1, 512),
            "inner-run(int32,reuse-other;cross-period-resident-aligned)",
        ),
        *(
            case
            for width in (448, 576, 640, 768, 896, 1280)
            for case in (
                BenchmarkCase(
                    f"int32-resident-reuse-self-32x64x30x{width}",
                    (32, 1, 1, width),
                    (1, 64, 30, width),
                    "inner-run(int32,reuse-self;cross-period-resident-aligned-sweep)",
                ),
                BenchmarkCase(
                    f"int32-resident-reuse-other-32x64x30x{width}",
                    (1, 64, 30, width),
                    (32, 1, 1, width),
                    "inner-run(int32,reuse-other;cross-period-resident-aligned-sweep)",
                ),
            )
        ),
        BenchmarkCase(
            "int32-resident-reuse-self-32x64x30x1024",
            (32, 1, 1, 1024),
            (1, 64, 30, 1024),
            "inner-run(int32,reuse-self;cross-period-resident-aligned)",
        ),
        BenchmarkCase(
            "int32-resident-reuse-other-32x64x30x1024",
            (1, 64, 30, 1024),
            (32, 1, 1, 1024),
            "inner-run(int32,reuse-other;cross-period-resident-aligned)",
        ),
        BenchmarkCase(
            "int32-resident-reuse-self-multisegment-run13000",
            (4, 1, 1, 13000),
            (1, 32, 30, 13000),
            "inner-run(int32,reuse-self;cross-period-resident-multisegment)",
        ),
        BenchmarkCase(
            "int32-resident-reuse-other-multisegment-run13000",
            (1, 32, 30, 13000),
            (4, 1, 1, 13000),
            "inner-run(int32,reuse-other;cross-period-resident-multisegment)",
        ),
        BenchmarkCase(
            "same-6d-1m2",
            (2, 3, 4, 5, 100, 100),
            (2, 3, 4, 5, 100, 100),
            "same-shape",
        ),
    )
}

# Keep the main matrix output fixed at 2024 * 3000 while changing only the
# broadcast pattern. The neighboring N=3008 cases isolate the 32-byte repeat
# alignment rule with only a 0.27% element-count difference. Running the suite
# for FP16 and INT32 separates the expensive GENERAL_BROADCAST address path
# from INT32's exact Scalar compare path.
CASE2_DIAGNOSTIC_CASES = (
    "same-2024x3000",
    "row-2024x3000",
    "reverse-row-2024x3000",
    "same-2024x3008",
    "row-aligned-2024x3008",
    "reverse-row-aligned-2024x3008",
    "scalar-2024x3000",
    "reverse-scalar-2024x3000",
    "column-2024x3000",
    "reverse-column-2024x3000",
    "middle-axis-2024x30x100",
    "reverse-middle-axis-2024x30x100",
    "middle-axis-aligned-2024x30x96",
    "reverse-middle-axis-aligned-2024x30x96",
    "middle-axis-aligned-2024x30x64",
    "reverse-middle-axis-aligned-2024x30x64",
    "scalar-row-middle-2024x30x100",
    "reverse-scalar-row-middle-2024x30x100",
    "scalar-row-long-256x8x3000",
    "reverse-scalar-row-long-256x8x3000",
    "two-sided-2024x3000",
    "reverse-two-sided-2024x3000",
)

# This suite is deliberately small enough to profile in one server session,
# but each case has a specific attribution role.  It must not be interpreted
# as a reconstruction of the hidden official Case2.
PIPELINE_DIAGNOSTIC_CASES = (
    "same-2024x3000",
    "scalar-2024x3000",
    "reverse-scalar-2024x3000",
    "middle-axis-2024x30x100",
    "two-sided-40x3072",
    "two-sided-80x3072",
    "two-sided-2024x3000",
    "two-sided-2024x3072",
    "reverse-two-sided-2024x3000",
    "two-sided-760x8192",
    "two-sided-760x8193",
    "two-sided-608x10000",
    "multi-period-3x100x9001",
)

DTYPES = {
    "float16": torch.float16,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "int32": torch.int32,
    "int8": torch.int8,
}


def load_custom_opapi() -> ctypes.CDLL:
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
    raise RuntimeError(f"libcust_opapi.so not found; searched: {candidates}")


def load_case_extension():
    case_dir = Path.cwd()
    configured = os.environ.get("ASCEND_S9_CASE_EXTENSION", "")
    if configured:
        extension_path = Path(configured).resolve()
        if not extension_path.is_file():
            raise RuntimeError(
                f"configured case extension is missing: {extension_path}"
            )
        try:
            extension_path.relative_to(case_dir.resolve())
        except ValueError as error:
            raise RuntimeError(
                f"configured case extension is outside {case_dir}: {extension_path}"
            ) from error
        sys.path.insert(0, str(extension_path.parent))
        module = importlib.import_module("custom_ops_lib")
        loaded = Path(getattr(module, "__file__", "")).resolve()
        if loaded != extension_path:
            raise RuntimeError(
                f"loaded case extension {loaded} != configured {extension_path}"
            )
        return module

    candidates = list(case_dir.glob("custom_ops_lib*.so"))
    build_dir = case_dir / "build"
    if build_dir.is_dir():
        candidates.extend(build_dir.rglob("custom_ops_lib*.so"))
    if candidates:
        extension_path = max(candidates, key=lambda path: path.stat().st_mtime)
        sys.path.insert(0, str(extension_path.parent))
    return importlib.import_module("custom_ops_lib")


def make_tensor(shape: tuple[int, ...], dtype: torch.dtype, seed: int):
    generator = torch.Generator().manual_seed(seed)
    if dtype.is_floating_point:
        return torch.randn(shape, dtype=torch.float32, generator=generator).to(dtype)
    return torch.randint(-64, 64, shape, dtype=dtype, generator=generator)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case",
        choices=(
            *CASES,
            "all",
            "case2-diagnostic",
            "pipeline-diagnostic",
            "case2-attribution",
        ),
        default="same-2024x3000",
    )
    parser.add_argument(
        "--dtype",
        choices=(*DTYPES, "case2-diagnostic"),
        default="float16",
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument(
        "--single-launch-profile",
        action="store_true",
        help=(
            "launch Greater exactly once and validate that result; msprof "
            "must provide any required device warmup"
        ),
    )
    parser.add_argument(
        "--sample-each-launch",
        action="store_true",
        help="emit synchronized per-launch wall samples in one steady process",
    )
    parser.add_argument(
        "--task-event-samples",
        action="store_true",
        help="measure Greater-only device event time for every launch",
    )
    parser.add_argument(
        "--cache-state",
        choices=("greater-only", "mul-precondition", "both"),
        default="greater-only",
        help="enqueue no precondition or one broadcast Mul before Greater",
    )
    parser.add_argument("--jsonl-output", type=Path)
    return parser.parse_args()


def run_case(
    custom_ops_lib,
    case: BenchmarkCase,
    dtype: torch.dtype,
    warmup: int,
    iterations: int,
    single_launch_profile: bool = False,
    sample_each_launch: bool = False,
    task_event_samples: bool = False,
    cache_state: str = "greater-only",
    probe_label: str | None = None,
):
    self_cpu = make_tensor(case.self_shape, dtype, seed=17)
    other_cpu = make_tensor(case.other_shape, dtype, seed=29)
    expected = torch.gt(self_cpu, other_cpu)
    self_npu = self_cpu.npu()
    other_npu = other_cpu.npu()

    precondition = None
    if cache_state == "mul-precondition":
        precondition = lambda: torch.mul(self_npu, other_npu)

    def validate(actual_npu) -> None:
        actual = actual_npu.cpu()
        if not torch.equal(actual, expected):
            mismatch = int(torch.count_nonzero(actual != expected))
            raise AssertionError(
                f"{case.name}: correctness failed, mismatches={mismatch}"
            )

    wall_samples_us = None
    task_samples_us = None
    if single_launch_profile:
        cache_guard = precondition() if precondition else None
        actual_npu, elapsed_us = run_validated_single_launch(
            lambda: custom_ops_lib.custom_op(self_npu, other_npu),
            torch.npu.synchronize,
            validate,
        )
        del cache_guard
        reported_warmup = 0
        reported_iterations = 1
        profile_scope = "single-launch"
    elif task_event_samples:
        validation_result = custom_ops_lib.custom_op(self_npu, other_npu)
        torch.npu.synchronize()
        validate(validation_result)
        actual_npu, task_samples_us = run_task_event_samples(
            lambda: custom_ops_lib.custom_op(self_npu, other_npu),
            torch.npu.synchronize,
            lambda: torch.npu.Event(enable_timing=True),
            warmup,
            iterations,
            precondition,
        )
        validate(actual_npu)
        elapsed_us = sum(task_samples_us)
        reported_warmup = warmup
        reported_iterations = iterations
        profile_scope = "task-event-samples"
    elif sample_each_launch:
        actual_npu = custom_ops_lib.custom_op(self_npu, other_npu)
        torch.npu.synchronize()
        validate(actual_npu)
        wall_samples_us = run_sampled_launches(
            lambda: custom_ops_lib.custom_op(self_npu, other_npu),
            torch.npu.synchronize,
            warmup,
            iterations,
        )
        elapsed_us = sum(wall_samples_us)
        reported_warmup = warmup
        reported_iterations = iterations
        profile_scope = "sample-each-launch"
    else:
        actual_npu, elapsed_us = run_validated_timed_launches(
            lambda: custom_ops_lib.custom_op(self_npu, other_npu),
            torch.npu.synchronize,
            validate,
            warmup,
            iterations,
        )
        reported_warmup = warmup
        reported_iterations = iterations
        profile_scope = "none"

    output_elements = math.prod(actual_npu.shape)
    task_median_us = (
        statistics.median(task_samples_us) if task_samples_us else None
    )
    task_mad_us = (
        statistics.median(abs(value - task_median_us) for value in task_samples_us)
        if task_samples_us else None
    )
    print(
        f"probe_label={probe_label or case.name} "
        f"case={case.name} self_shape={case.self_shape} "
        f"other_shape={case.other_shape} dtype={dtype} "
        f"expected_path={case.expected_path} "
        f"output_elements={output_elements} "
        f"cache_state={cache_state} "
        f"warmup={reported_warmup} iterations={reported_iterations} "
        f"profile_scope={profile_scope} profile_range=none "
        f"batched_wall_mean_us={elapsed_us / reported_iterations:.6f} "
        f"task_event_median_us={task_median_us if task_median_us is not None else 'NA'} "
        f"task_event_mad_us={task_mad_us if task_mad_us is not None else 'NA'} "
        "accuracy=pass"
    )
    if wall_samples_us is not None:
        print(
            "wall_samples_us="
            + json.dumps(wall_samples_us, separators=(",", ":"))
        )
    if task_samples_us is not None:
        print(
            "task_event_samples_us="
            + json.dumps(task_samples_us, separators=(",", ":"))
        )
    return {
        "probe_label": probe_label or case.name,
        "case": case.name,
        "self_shape": list(case.self_shape),
        "other_shape": list(case.other_shape),
        "dtype": str(dtype).removeprefix("torch."),
        "cache_state": cache_state,
        "warmup": reported_warmup,
        "iterations": reported_iterations,
        "profile_scope": profile_scope,
        "output_elements": output_elements,
        "task_event_median_us": task_median_us,
        "task_event_mad_us": task_mad_us,
        "task_event_samples_us": task_samples_us,
        "wall_mean_us": elapsed_us / reported_iterations,
        "accuracy": "pass",
    }


def main() -> int:
    args = parse_args()
    if args.warmup < 0 or args.iterations <= 0:
        raise ValueError("warmup must be >= 0 and iterations must be > 0")
    if args.single_launch_profile and (args.warmup != 0 or args.iterations != 1):
        raise ValueError(
            "--single-launch-profile requires --warmup 0 --iterations 1"
        )
    if args.single_launch_profile and args.sample_each_launch:
        raise ValueError(
            "--single-launch-profile and --sample-each-launch are mutually exclusive"
        )
    if args.task_event_samples and (
        args.single_launch_profile or args.sample_each_launch
    ):
        raise ValueError("task event sampling is mutually exclusive with other protocols")
    if (
        args.cache_state != "greater-only"
        and not args.task_event_samples
        and not args.single_launch_profile
    ):
        raise ValueError(
            "Mul cache preconditioning requires --task-event-samples "
            "or --single-launch-profile"
        )

    custom_opapi = load_custom_opapi()
    custom_ops_lib = load_case_extension()
    print(f"custom_opapi={custom_opapi._name}")
    print(f"custom_ops_lib={getattr(custom_ops_lib, '__file__', 'unknown')}")
    torch_npu_version = str(getattr(torch_npu, "__version__", ""))
    if not torch_npu_version:
        for distribution in ("torch-npu", "torch_npu"):
            try:
                torch_npu_version = importlib.metadata.version(distribution)
                break
            except importlib.metadata.PackageNotFoundError:
                continue
    if not torch_npu_version:
        torch_npu_version = "unknown"
    runtime_device_id = int(torch.npu.current_device())
    runtime_identity = {
        "device_count": int(torch.npu.device_count()),
        "logical_device_id": runtime_device_id,
        "device_name": str(torch.npu.get_device_name(runtime_device_id)),
        "torch_version": str(torch.__version__),
        "torch_npu_version": torch_npu_version,
    }
    print(
        "runtime_identity="
        + json.dumps(runtime_identity, separators=(",", ":"), sort_keys=True)
    )

    attribution = args.case == "case2-attribution"
    if args.case == "all":
        selected_cases = tuple(CASES.values())
    elif args.case == "case2-diagnostic":
        selected_cases = tuple(CASES[name] for name in CASE2_DIAGNOSTIC_CASES)
    elif args.case == "pipeline-diagnostic":
        selected_cases = tuple(
            CASES[name] for name in PIPELINE_DIAGNOSTIC_CASES
        )
    elif args.case == "case2-attribution":
        selected_cases = ()
    else:
        selected_cases = (CASES[args.case],)

    if attribution:
        tasks = tuple(
            (CASES[probe.case], probe.dtype, probe.label)
            for probe in CASE2_ATTRIBUTION_PROBES
        )
    else:
        selected_dtypes = (
            ("float16", "int32")
            if args.dtype == "case2-diagnostic"
            else (args.dtype,)
        )
        tasks = tuple(
            (case, dtype_name, None)
            for dtype_name in selected_dtypes
            for case in selected_cases
        )
    cache_states = (
        ("greater-only", "mul-precondition")
        if args.cache_state == "both"
        else (args.cache_state,)
    )
    records = []
    for cache_state in cache_states:
        for case, dtype_name, probe_label in tasks:
            records.append(run_case(
                custom_ops_lib,
                case,
                DTYPES[dtype_name],
                args.warmup,
                args.iterations,
                args.single_launch_profile,
                args.sample_each_launch,
                args.task_event_samples,
                cache_state,
                probe_label,
            ))
    if args.jsonl_output:
        args.jsonl_output.parent.mkdir(parents=True, exist_ok=True)
        args.jsonl_output.write_text(
            "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
