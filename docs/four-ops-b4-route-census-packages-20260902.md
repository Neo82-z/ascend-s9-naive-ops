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
