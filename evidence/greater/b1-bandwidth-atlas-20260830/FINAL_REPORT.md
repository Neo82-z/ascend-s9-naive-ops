# B1 bandwidth-atlas final report (2026-08-30)

## Baseline and submission points

- Known B4/OJ baseline: `f5256948c6c0a37933fa5a225a18c80cf01f16cc`
  - Case1 4.070 us, Case2 417.3185 us, Case3 56.981 us,
    Case4 74.311 us, Case5 198.674 us, sum 751.3545 us.
- INT32-only next candidate: `5b3e44856c2d16fd1203549c5e793303920ac503`
  - includes guarded compact group8, cross-outer aligned groups and the
    reused-OTHER key28 admission;
  - excludes the subsequent INT8 lowering, allowing clean OJ attribution.
- Preferred combined candidate: `39281e156e5ed92712458536df7572c26693b882`
  - adds exact non-scalar INT8 `SubReluCast` fusion;
  - complete large correctness matrix passed 441/441;
  - current production operator tree at `e3c4f79` is byte-identical to this
    candidate; later commits only record and revert rejected experiments.

## Accepted production changes after `f525694`

| commit | change | B1 result | correctness |
|---|---|---:|---:|
| `a48f33d` | guarded INT32 compact aligned group8 | run300 86.50 -> 66.34 us (-23.31%) | 441/441 |
| `ceb519d` | reuse aligned groups in key27 cross-outer cells | 49.12 -> 41.22 us (-16.08%) | 441/441 |
| `e7855b8` | admit reused-OTHER cross-outer to key28 | 463.70 -> 67.46 us (-85.45%) | 441/441 |
| `39281e1` | fuse exact non-scalar INT8 compare | -4.15% to -11.91% across four proxies | 441/441 |

The key28 gain removes a real generic-key9 cliff but is not claimed as hidden
Case2. The INT8 fusion is expected to improve a narrow hidden case by only a
few microseconds; it is kept because it is dtype-local, route-free and fully
validated.

## Rejected final INT8 experiments

Global removal of the logically dead INT8 mask/ones/select allocations moved
the UB phase and regressed every proxy by 1.33%--3.80%. It was recorded and
reverted.

Scoping the release to dense executors and increasing their physical input tile
from 16 KiB to 24 KiB preserved INNER_RUN, but produced only:

| path | fused baseline | 24 KiB candidate | change |
|---|---:|---:|---:|
| dense | 18.94 us | 18.58 us | -1.90% |
| row-repeat | 19.52 us | 18.62 us | -4.61% |
| reused-other control | 77.92 us | 77.44 us | -0.62% |
| reused-self control | 76.56 us | 77.54 us | +1.28% |

This did not meet the 8--10% structural admission gate and was also reverted.
No further tuning follows in this session.

## Submission order

1. Package and submit `39281e1` as the preferred combined candidate.
2. If OJ regresses unexpectedly, submit `5b3e448` to separate INT8 from the
   accepted INT32/cross-outer work.
3. Keep `f525694` as the known B4/OJ rollback point.

Build submission artifacts on the required EulerOS 2.10.7 / Python 3.9 /
CANN 8.5.0 / 910B ops 8.5.0 environment. The B1 results in this evidence tree
are development evidence, not a substitute for the required packaging OS.
