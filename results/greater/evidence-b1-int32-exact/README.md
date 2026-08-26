# B1 INT32 exact / reused-row optimization evidence

This directory records the 2026-08-27 (Asia/Shanghai) B1 validation of the
INT32 Greater changes. The tested device was Ascend910B1 V1 with 48 AIV,
CANN/ops 9.0.0 and driver 25.5.1. The complete identity is in
`device-identity.json`.

This is implementation and relative-performance evidence, not an OJ-equivalent
B4/CANN 8.5 result. The Gitee CANN 9.0 image did not contain the built-in Mul
binary used by the official extension to evict L2. A private copy of the
runner therefore skipped only that Mul prelude; every recorded sample has
`cache_state=greater-only`. The repository's official-case sources were not
changed.

## Changes under test

The changes are deliberately split into reviewable commits:

1. `050a67e` reduces exact signed INT32 Greater to `Max + Compare(EQ) +
   Select + Cast`. It uses `a > b <=> max(a, b) != b` and applies to every
   exact INT32 shape, independent of the key9 route.
2. `4dccfa2` makes Host UB accounting match the compact Max/EQ allocation.
3. `1edf64b` adds cost-based 8192/4096/2048 reused-row tile selection.
4. `8c9dda6` removes the Max/EQ ones tensor and its Duplicate by selecting a
   scalar one from the existing zero tensor. It also accounts for the fact
   that batchRows=1 does not allocate a materialized reused input.
5. `62c4efa` evaluates UB-tier candidates 10752/4864/4096/2560/2048 and keeps
   a candidate only when exact-Vector, MTE2 and MTE3 issue counts are Pareto
   no worse.
6. `8dab2db` enables the 10752 search cap in clean submission builds.

The three new source-level UB tiers leave explicit headroom below 192 KiB:

| Intended batch | Tile elements | Estimated explicit UB | Headroom |
|---:|---:|---:|---:|
| 1 | 10752 | 184128 B | 12480 B |
| 2 | 4864 | 186048 B | 10560 B |
| about 4 | 2560 | 185600 B | 11008 B |

The Host still derives the actual batch from period, per-core rows and UB; the
table is not a hard route split.

## Device-event A/B

The private official extension invokes Greater 30 times per call. The values
below divide each 100-sample device-event median by 30. FP16/FP32 short-inner
controls stayed flat, supporting attribution to the INT32 changes.

| Probe (reused-self) | Old exact | Compact chain | Full UB-tier | Total delta |
|---|---:|---:|---:|---:|
| short, run=100 | 69.797 us | 65.799 us | 65.247 us | -6.5% |
| medium, run=4097 | 36.997 us | 31.609 us | 22.064 us | -40.4% |
| long, run=9001 | 34.168 us | 29.363 us | 21.422 us | -37.3% |
| scalar key9 control | 32.469 us | 28.257 us | 27.570 us | -15.1% |
| FP16 short control | 57.912 us | 57.874 us | 57.857 us | -0.1% |
| FP32 short control | 102.003 us | 101.984 us | 101.993 us | 0.0% |

Raw samples are retained in `baseline-task-events.jsonl`,
`exact-compact-task-events.jsonl`, and `tiered-10752-task-events.jsonl`.

## Single-launch msprof A/B

The median of three single-launch profiles compares the compact chain at the
old production tile policy with the full UB-tier version:

| Probe | Compact task | UB-tier task | Scalar mean | VEC mean | MTE2 mean | MTE3 mean |
|---|---:|---:|---:|---:|---:|---:|
| medium reused-self | 34.82 us | 26.12 us | 9.76 -> 5.97 | 14.58 -> 7.04 | 14.24 -> 13.63 | 6.72 -> 5.25 |
| long reused-self | 36.20 us | 28.08 us | 8.74 -> 5.34 | 11.64 -> 5.35 | 18.34 -> 16.67 | 6.65 -> 4.24 |
| scalar key9 control | 29.52 us | 29.72 us | noise | noise | noise | noise |
| FP16 short control | 72.88 us | 71.76 us | control | control | control | control |

The main gain is exactly where intended: fewer multi-segment Vector chains and
lower per-segment scalar/MTE3 overhead, without changing the scalar key9 or
FP16 paths. See `exact-msprof-medians.csv` and `tiered-msprof-medians.csv` for
the complete per-pipe data.

## Correctness

The final 10752-cap build passed the large matrix on B1: 422/422 across FP16,
FP32, BF16, INT32 and INT8, including INT32 extrema, 4097/8193 tails, both
reused sides, period tails and the 9001-element multi-segment shapes. The
Max/EQ identity was also checked locally over the INT32 edge cross-product and
one million random pairs. The complete device-side matrix output is retained
in `final-correctness.log`.

The remaining release gate is a B4/CANN 8.5 package run with the original Mul
precondition and the official five cases.
