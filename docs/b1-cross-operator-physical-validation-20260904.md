# 910B1 cross-operator physical validation (2026-09-04)

## Scope and protocol

This round deliberately did not create OJ packages.  It used the long-lived
910B1 development machine to validate structural candidates before spending
B4 time.  Builds used CANN 8.5.0, Ascend 910B ops 8.5.0 and GCC 10.3.  Every
candidate was checked through the official Python bridge and its public NPU
correctness matrix before timing.

Wall-clock/Event A/B results were interleaved.  Selected-launch stage data was
collected with `msprof op`, `PipeUtilization`, five profiler warm-ups and one
selected kernel launch.  Raw profiles remain under
`/data/codex/b1-cross-line-profiles` on the B1 host.

## Concat: dense TensorList grouping is a strong candidate

Production candidate: `91d3c9d` (physical key isolation), built on the dense
grouping series `d6522cc`, `738599a`, `5c5650a`.

The specialization assigns disjoint input groups to AIVs when the concatenated
segments are individually small, rather than making one core walk the entire
TensorList.  The final physical key removes a hot runtime branch from the
fallback executor.

| proxy | baseline | isolated candidate | delta |
|---|---:|---:|---:|
| n=128, outer=1, INT8 | 41.36 us | 15.05 us | -63.6% |
| n=256, outer=1, INT8 | 81.07 us | 18.16 us | -77.6% |
| n=256, outer=8, INT8 | 92.98 us | 33.48 us | -64.0% |
| n=256, outer=32, INT8 | 90.24 us | 70.42 us | -22.0% |
| n=256, outer=40, INT8 | 92.39 us | 81.22 us | -12.1% |
| n=256, outer=64 fallback | 103.44 us | 103.20 us | neutral |

An aligned 32-byte segment control remained neutral (9.28 vs 9.31 us).  The
isolated version passed 56/56 real NPU cases.  At n=256, outer=1, isolating the
specialization into a physical key improved 19.24 to 18.16 us beyond the
dynamic-branch version.

Decision: retain as a high-confidence candidate.  The per-core-work gate is
hardware-aware: n=256, outer=40 is accepted on 48-AIV B1 but would be rejected
on 40-AIV B4 if the same per-core threshold is not profitable.

## IndexAdd: key5 is real, but must remain narrow

Production resident/vector-filter key5 (`a57d7ee`, source tree `7d52bec`) is
strong on sparse ownership:

| exact proxy: outer=1, axis=2048, inner=128, Q=4096 | key1 control | key5 | delta |
|---|---:|---:|---:|
| FP16 | 50.36 us | 30.99 us | -38.5% |
| INT8 | 85.88 us | 64.68 us | -24.7% |

For `outer=64`, however, production correctly remains on key1.  Replacing the
gate with `min(taskRows, tileAxis)` (`c47f7a6`) forced key5 and regressed INT8
from about 3210 to 3427 us (+6.7%).  Raising the filtered UB budget to 184 KiB
(`31b4db4`) produced about 3429 us and did not recover the loss.  Both
experiments passed 30/30 correctness cases.

Decision: reject the expanded gate and wider-UB experiment.  Profitability
must count selected bytes and filtering work across the complete per-core
task, not only one physical axis tile.

## SquareSumV1: Case5 is a physical short-block problem

Two FP16 `CONTIGUOUS_AXES` proxies carry exactly the same 134,217,728 input
elements:

| proxy | Task | mean MTE2 | mean Vector | active MTE2 BW | blockDim |
|---|---:|---:|---:|---:|---:|
| Case4-like `[1,1024,131072]`, axis=1 | 223.34 us | 93.50 us | 109.32 us | 56.83 GB/s | 48 |
| Case5-like `[1,16384,8192]`, axis=1 | 349.50 us | 201.26 us | 113.87 us | 33.90 GB/s | 47 |

Vector work is nearly equal.  With output ownership split over 47 AIVs, the
Case5-like MTE2 has roughly 176 FP16 elements (352 B) per row block, versus
about 2736 elements (5.3 KiB) for the Case4-like proxy.

A diagnostic 24-core cap (`dd36536`) increased active MTE2 bandwidth from
33.90 to 45.96 GB/s, confirming the burst diagnosis, but Task regressed from
349.50 to 521.46 us.  Per-core Vector work doubled and the larger per-core byte
share outweighed the efficiency gain.  Correctness was 33/33.

Decision: reject the core cap and stop the 12/8-core sweep.  The current
one-core-per-output decomposition cannot obtain wide source blocks without
giving each core more work.  A credible next step requires two-stage partial
reduction/cross-core aggregation while retaining near-full parallelism.

## Transpose: current key2 is MTE2-dominated, but high-level knobs are closed

For FP16 `[4097,8192] -> [8192,4097]` on production `1f377d7`:

| Task | mean MTE2 | mean Vector | mean MTE3 | active MTE2 BW | blockDim |
|---:|---:|---:|---:|---:|---:|
| 158.18 us | 91.31 us | 29.73 us | 26.30 us | 33.77 GB/s | 48 |

This confirms a transport-dominated key2, but earlier B4 experiments already
closed the obvious high-level variants: balanced tiles (-1.08% only), input L2
bypass (+20.8%), output bypass, address-template caching (+4.8%), row-major or
balanced cut changes, and guarded prefetch.  Repeating them on B1 would not
create useful evidence.

Decision: keep production.  The next credible key2 work needs a joint
MTE2/MTE3 transaction model or a lower-level transpose primitive, not another
tile/cut/cache-hint sweep.

## Cross-operator implications for Greater

The round reinforces four planner rules that apply directly to Greater:

1. One high-level 2-D `DataCopyPad` is not one efficient physical transfer;
   `blockLen`, block count and per-core ownership still determine the burst.
2. Improving active bandwidth is insufficient if it is achieved by reducing
   parallelism and increasing per-core Vector work.  The cost model must price
   both transaction efficiency and critical-path work per core.
3. Specialization benefits are often nonlinear in total per-core ownership.
   A tile-local gate can select a locally efficient executor that is globally
   slower.
4. Physical-key isolation can be material: Concat gained another 5.6% after
   removing a hot dynamic branch even though the algorithm was unchanged.

These observations support keeping Greater's successful role-aware L2 policy
and compact physical layouts, while requiring any future super-panel/repack
plan to prove both wider transactions and unchanged effective parallelism.

