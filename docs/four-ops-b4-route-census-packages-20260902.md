# Four-operator B4 route-census package round

Date: 2026-09-02. Source commit: `d1ad50f`. This round deliberately does not
tune tile sizes or add another generic executor. It closes Concat's most likely
hidden correctness boundary and creates physical-key census packages for the
three operators whose first OJ scores are dominated by one or two hidden cases.

## Why this round exists

The first OJ baseline is too concentrated for proxy-first optimization:

- IndexAdd Case2 and Case5 account for 97.852% of its measured total.
- SquareSumV1 Case4 and Case5 account for 99.587%.
- Transpose Case3 and Case5 account for 93.833%.
- Concat still has a failing Case5, so performance work there is premature.

The current source already contains structurally different executors. Before
specializing the dominant cases, OJ must identify which executor family owns
them. A route probe therefore repeats the already-selected final executor two
additional times. It does not change Host tiling, blockDim, partitioning, queue
allocation, DMA geometry, or numerical semantics.

## Changes and source identity

| Commit | Change |
|---|---|
| `3fd19e2` | Raise Concat's dynamic input capacity from 64 to the measured CANN 8.5 TensorList ceiling of 256; compress two per-input arrays into one `N+1` prefix array so the tiling payload remains below 16 KiB. |
| `3b770ab` | Add compile-time physical-route masks for IndexAdd keys 0/1, SquareSumV1 keys 0/1/2, and Transpose keys 0/1/2/3. |
| `d1ad50f` | Mark route-repeat helpers as AICore-callable; this is required by the real CANN 8.5 compiler although host metadata tests cannot expose it. |

All archives were freshly built on Ascend 910B4 with CANN 8.5.0 and GCC 10.
Packaging fails if the build log contains a compiler error or if the public
kernel differs byte-for-byte from the source embedded in the generated `.run`.

## B4 validation

The strongest reentrancy gate compiled every route bit at once, making every
reachable executor execute three times:

| Operator | All-route mask | Correctness |
|---|---:|---:|
| IndexAdd | 3 | 30/30 |
| SquareSumV1 | 7 | 21/21 |
| Transpose | 15 | 28/28 |

Concat validation at the same source state:

- 65 one-element INT8 inputs: pass.
- 256 one-element INT8 inputs: pass via `OUTPUT_ROW`.
- 256 inputs of 16 FP16 elements: pass via `ALIGNED_INPUT_SEGMENT`.
- Full local matrix: 20/20.
- 257 inputs: rejected by the CANN 8.5 TensorList runtime before custom tiling,
  proving that 256 is the relevant runtime ceiling rather than another guessed
  repository constant.

## Package matrix

The local handoff directory is
`/Users/neo/Downloads/ascend-s9-four-ops-oj-round-d1ad50f`.

| Archive | Mask | Meaning |
|---|---:|---|
| `concat-case5-input256-d1ad50f.zip` | n/a | Production Concat correctness candidate. |
| `index_add-production-mask0-d1ad50f.zip` | 0 | Same-commit control. |
| `index_add-key1-mask2-d1ad50f.zip` | 2 | Repeat key1; slowdown means key1, no response means key0. |
| `square_sum_v1-production-mask0-d1ad50f.zip` | 0 | Same-commit control. |
| `square_sum_v1-probe-a-mask5-d1ad50f.zip` | 5 | Repeat keys 0 and 2. |
| `square_sum_v1-probe-b-mask6-d1ad50f.zip` | 6 | Repeat keys 1 and 2. |
| `transpose-production-mask0-d1ad50f.zip` | 0 | Same-commit control. |
| `transpose-probe-a-mask5-d1ad50f.zip` | 5 | Repeat keys 0 and 2. |
| `transpose-probe-b-mask6-d1ad50f.zip` | 6 | Repeat keys 1 and 2. |

SquareSumV1 decoding is A-only = key0, B-only = key1, A+B = key2. Neither
probe responding is invalid evidence because its current route space is only
0--2.

Transpose decoding is A-only = key0, B-only = key1, A+B = key2, and neither =
key3.

The compile option retained inside each probe `.run` was independently
inspected after extraction: IndexAdd `CONFIG_ROUTE_PROBE_MASK=2`, SquareSumV1
5/6, and Transpose 5/6. The A/B archives also have distinct SHA-256 hashes.

## Interpretation boundary and next decision

This census identifies only the final physical executor family. It does not
recover dtype, rank, axes, tile size, index length, reduction length, or the
fraction of work in an executor's fast leaf. Those facts must not be inferred
from slowdown magnitude.

Once a dominant hidden case is assigned a key, permit at most one key-local
geometry/leaf census if its answer selects between genuinely different
executor designs. Then build a matched long-running B1/B4 proxy and replace
the dominant execution graph directly. Small changes that cannot plausibly
remove at least 10% of the dominant hidden case remain out of scope.

## First OJ response

The first submission wave used the Concat production candidate, IndexAdd key1
probe, SquareSumV1 Probe A, and Transpose Probe A. Raw values and baseline
ratios are mirrored in
`docs/data/four-ops-route-census-oj-20260902.csv`.

### Concat correctness closure

| Case1 | Case2 | Case3 | Case4 | Case5 | Sum |
|---:|---:|---:|---:|---:|---:|
| 14.06 | 120.21 | 200.11 | 106.97 | **450.70** | **892.05** |

Case5 passes for the first time. Cases1--4 remain consistent with the previous
13.11/120.15/200.76/106.48 baseline, so expanding the input descriptor did not
introduce an observable performance regression. Concat now has a complete
production baseline; the 64-input repository cap was a real correctness
blocker, not a performance hypothesis.

### IndexAdd: every hidden case is key1

The key1-only package produced the following ratios against the first coherent
baseline:

| Case | Baseline | Probe | Ratio |
|---|---:|---:|---:|
| 1 | 9.84 | 19.33 | 1.964x |
| 2 | 40691.47 | 123233.17 | 3.029x |
| 3 | 1384.34 | 4223.86 | 3.051x |
| 4 | 599.75 | 1600.74 | 2.669x |
| 5 | 50126.35 | 150751.85 | 3.007x |

All five cases respond far beyond OJ drift. Cases2, 3, and 5 are effectively
the expected 3x executor cost. Therefore all five hidden cases select physical
key1. Key0 work is frozen. The only worthwhile IndexAdd design target is the
key1 tiled executor, especially the destination-tile multiplication of the
full index scan that can amplify work in Cases2 and 5.

### SquareSumV1: dominant Case4 is key1

Probe A repeats keys 0 and 2. Its ratios are:

| Case | Baseline | Probe A | Ratio | Current conclusion |
|---|---:|---:|---:|---|
| 1 | 3.14 | 5.952 | 1.896x | key0 or key2; short fixed costs dilute the ratio |
| 2 | 585.74 | 1494.388 | 2.551x | key0 or key2 |
| 3 | 83.34 | 169.20 | 2.030x | key0 or key2; short fixed costs dilute the ratio |
| 4 | 148118.02 | 147016.064 | 0.993x | **key1** |
| 5 | 13841.69 | 42469.224 | 3.068x | **key0 or key2** |

Case4 is a high-confidence A miss: its 1.102 ms reduction is noise relative to
148 ms and has the wrong sign. Since the complete route space is 0--2, the
91%-of-total hotspot selects key1. Probe B remains useful: it should repeat
Case4 and will distinguish Case5 key0 from key2.

### Transpose: the two dominant cases are in different route groups

Probe A repeats keys 0 and 2:

| Case | Baseline | Probe A | Ratio | Current conclusion |
|---|---:|---:|---:|---|
| 1 | 9.00 | 11.496 | 1.277x | too short to classify safely |
| 2 | 145.52 | 414.108 | 2.846x | key0 or key2 |
| 3 | 17118.54 | 17153.076 | 1.002x | key1 or key3 |
| 4 | 2864.276 | 2881.244 | 1.006x | key1 or key3 |
| 5 | 28816.148 | 86314.944 | 2.995x | key0 or key2 |

Case5 is a clean A hit while Case3 is a clean A miss. Thus a single executor
cannot explain both dominant Transpose costs. Probe B is now decisive: a B hit
maps Case5 to key2 and a B miss maps it to key0; a B hit maps Case3/4 to key1
and a miss maps them to key3.

## Probe B response and final decoding

Probe B repeats keys 1 and 2. The second OJ wave completed the two-bit census:

| Operator | Case | Baseline | Probe A ratio | Probe B | Probe B ratio | Final key |
|---|---:|---:|---:|---:|---:|---|
| SquareSumV1 | 1 | 3.14 | 1.896x | 5.820 | 1.854x | key2 likely; fixed cost is large |
| SquareSumV1 | 2 | 585.74 | 2.551x | 602.748 | 1.029x | **key0** |
| SquareSumV1 | 3 | 83.34 | 2.030x | 171.516 | 2.058x | **key2** |
| SquareSumV1 | 4 | 148118.02 | 0.993x | 441019.372 | 2.978x | **key1** |
| SquareSumV1 | 5 | 13841.69 | 3.068x | 13843.100 | 1.000x | **key0** |
| Transpose | 1 | 9.00 | 1.277x | 11.332 | 1.259x | key2 likely; fixed cost is large |
| Transpose | 2 | 145.52 | 2.846x | 415.264 | 2.854x | **key2** |
| Transpose | 3 | 17118.54 | 1.002x | 51092.912 | 2.985x | **key1** |
| Transpose | 4 | 2864.276 | 1.006x | 2868.900 | 1.002x | **key3** |
| Transpose | 5 | 28816.148 | 2.995x | 86413.428 | 2.999x | **key2** |

The long cases provide clean approximately 3x/1x signals, so no additional
route submission is justified. SquareSumV1 Case4, the 91%-of-total hotspot,
is key1; Case5 is key0. Transpose's expensive work is split across three
executors: Case3 key1, Case4 key3, and Case5 key2. A single generic Transpose
change therefore cannot be used as a plausible explanation for all hotspots.

Case1 in both operators is too short for a 3x response because launch and
framework costs dominate, but responding to both masks is consistent with
key2. This low-value short-case classification is marked probable rather than
used as an optimization premise.

The next SquareSumV1 production submission should target key1 Case4. The
`fa4d7e5` scalar-inner contiguous reduction is a strong candidate, but the
route census alone does not prove its additional `innerElements == 1`
predicate. Transpose should proceed with independent key2/1/3 proxy and
geometry work in score order rather than another all-path experiment.
