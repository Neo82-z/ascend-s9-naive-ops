---
name: optimize-ascend-s9-op
description: Implement, validate, benchmark, profile, optimize, or package an Ascend C operator in the Ascend Operator Challenge S9 repository. Use for changes under operators/, CANN 8.5.0 CMake/device builds, official S9 runner measurements, UB/tiling/pipeline optimization, performance regressions, or submission staging. Do not use for general CUDA, ROCm, or non-S9 work.
---

# Optimize an Ascend S9 operator

Follow an evidence-first loop. Preserve a correct generic path while changing one performance variable at a time.

## Establish the task

1. Read `AGENTS.md`.
2. Read the selected operator's `README.md`, CMake files, host code, kernel code, tests, and latest result log.
3. Read `docs/benchmark-protocol.md` for performance work and `docs/submission.md` for release work.
4. State the target operator, dtype/shape classes, CANN version, hardware, and whether target-device execution is available.

Do not infer target-device correctness or performance from macOS metadata checks.

## Implement the correctness version

1. Confirm operator semantics, broadcasting, dtype, output dtype, special values, tails, and alignment from official S9 materials.
2. Implement host inference and tiling without encoding individual test cases.
3. Implement the initial GM → UB → compute → GM path with `TPipe` and `TQue`.
4. Add tests for ordinary data, boundary values, special floating-point values, tails, and non-aligned lengths.
5. Run `./scripts/doctor.sh` and the `metadata` preset before device work.

## Validate on the target

On the Linux 910B host:

1. Run `./scripts/doctor.sh --device`.
2. Build with `./scripts/build.sh <operator>`.
3. Install the generated `.run` through the established CANN workflow.
4. Run every available official accuracy case.
5. Stop and fix correctness before optimizing.

Report the exact command and log when target execution is unavailable or fails.

## Benchmark and optimize

1. Record a baseline with `scripts/benchmark.sh`.
2. Inspect the profile and classify the bottleneck: launch/Scalar, MTE, Vector/Cube, synchronization, occupancy, or tail overhead.
3. Form one falsifiable hypothesis.
4. Change one dimension such as core split, tile size, queue depth, data layout, vector algorithm, or synchronization.
5. Re-run accuracy and the same benchmark.
6. Keep the change only when the evidence supports it; record regressions and variance.

Require profiling evidence before adding manual barriers, raw events, or cross-core synchronization. Retain a generic fallback for specialized paths.

## Stage a submission

1. Require a clean commit and a `.run` built from it.
2. Run `scripts/stage-submission.sh`.
3. Verify `MANIFEST.txt`, source directories, and package hash.
4. Use the organizer-provided tool for the final ZIP.
