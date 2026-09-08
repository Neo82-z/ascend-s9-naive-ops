# Four-operator first OJ baseline

Date: 2026-09-02. These are the first complete hidden-case measurements for
IndexAdd, Transpose, and SquareSumV1, plus the first four passing hidden cases
for Concat. The user-reported leaderboard position for this initial stage is
within the top 50. Raw values are mirrored in
`docs/data/four-ops-first-oj-baseline-20260902.csv`.

Package identity matters for this baseline:

- IndexAdd used the source-consistent `53ebbb3` package. Its accepted kernel is
  identical to the IndexAdd kernel in `e8b99bd`.
- Concat, Transpose, and SquareSumV1 used the coherent `e8b99bd` recovery
  packages. Their public kernel source was checked byte-for-byte against the
  source embedded in each B4-built `.run`.
- The earlier three mismatched `53ebbb3` archives are invalid and are not part
  of this baseline. Commit `a5b14fa` adds permanent clean-build and package
  source-identity gates.

## OJ result

| Operator | Case1 | Case2 | Case3 | Case4 | Case5 | `prof_sum` |
|---|---:|---:|---:|---:|---:|---:|
| Concat | 13.11 | 120.15 | 200.76 | 106.48 | **Run failed** | unavailable |
| IndexAdd | 9.84 | 40691.47 | 1384.34 | 599.75 | 50126.35 | 92811.75 |
| Transpose | 9.00 | 145.52 | 17118.54 | 2864.276 | 28816.148 | 48953.484 |
| SquareSumV1 | 3.14 | 585.74 | 83.34 | 148118.02 | 13841.69 | 162631.93 |

All times are microseconds as reported by OJ.

## What the baseline establishes

The result is not a collection of five similarly important cases. Runtime is
extremely concentrated:

- IndexAdd Case2 and Case5 contribute **97.852%** of its total
  (43.843% + 54.009%).
- Transpose Case3 and Case5 contribute **93.833%** of its total
  (34.969% + 58.864%). Case4 is another 5.851%.
- SquareSumV1 Case4 alone contributes **91.076%**; Case4 and Case5 together
  contribute **99.587%**.
- Concat is not yet a performance-optimization problem: Case5 is a correctness
  or launch-legality blocker and prevents a complete score.

The small public cases prove that the submission pipeline works, but they are
not representative optimization proxies for the dominant hidden work. A 10%
improvement to every non-dominant case would barely change the leaderboard;
one structural improvement to a dominant case can change it by tens of
milliseconds.

## Current physical route spaces

The next observation target is already bounded by the current Host lowering:

| Operator | Current route space | First hidden question |
|---|---|---|
| Concat | one tiling key, `OUTPUT_ROW` or `ALIGNED_INPUT_SEGMENT` task kind | which task kind and descriptor boundary causes Case5 to fail? |
| IndexAdd | key0 fallback or key1 tiled fast path | do Case2/5 use key1, and what are their dtype, axis/inner regime, index length, and task amplification? |
| SquareSumV1 | key0 contiguous axes, key1 general axes, key2 last-axis rows | which key owns Case4 and Case5, then which reduce/inner/output regime dominates? |
| Transpose | key0 identity, key1 scalar-generic, key2 grouped matrix swap, key3 generic inner runs | which keys own Case3/4/5, and is their cost transport, address generation, or fallback scalar work? |

Static local shapes and public Case1 cannot answer these questions. OJ route
probes should repeat the already-selected final executor without changing
tiling, partition, DMA geometry, or output. Once a key is known, one leaf or
threshold census is allowed to recover the broad dynamic regime; it must not
be mistaken for an exact hidden shape.

## Overall optimization order

### P0: close Concat Case5 correctness

First distinguish Host rejection, kernel launch failure, timeout, and output
mismatch. Then probe `taskKind`, dtype, and broad row/segment geometry. Audit
the finite descriptor fields (`uint16_t blockCount`, 32-bit strides), dynamic
input count, zero-size inputs, ownership of sub-32-byte output blocks, and the
single-row large-stride fallback. No Concat performance change is accepted
until all five cases pass.

### P1: SquareSumV1 Case4, then Case5

Case4 is the largest single hotspot in the four-operator set. A three-key route
census has unusually high value. If key1 owns it, focus on the prefix odometer
and repeated general-axis reduction. If key2 owns it, focus on last-axis row
batching and partial-reduction topology. If key0 owns it, compare the current
tile reduction with a transport/reduction roofline before tuning tile sizes.

### P1: IndexAdd Case5 and Case2

The current key1 executor partitions destination axis rows, while every owned
tile scans the full index list and conditionally loads matching source rows.
For large axis tiling or long index lists, work can scale with
`destination_tiles * indexElements` even though the mathematical update count
does not. Route and geometry census must determine whether this amplification
explains Case2/5. If confirmed, the structural target is index bucketing,
larger destination ownership, or a collision-safe source-owned schedule—not
another small INT8 narrowing improvement.

### P1: Transpose Case5 and Case3

First separate grouped matrix swap (key2) from generic layouts (key1/key3).
For key2, measure cut count, tile geometry, physical MTE block size, and address
list work per tile. For key1/key3, quantify Scalar address decoding versus
transport. Case4 is investigated with the winning family after Case3/5,
because it contributes only 5.851% of the current total.

## Experiment discipline

1. Preserve one production baseline and one exact package identity per OJ
   result.
2. Use route/leaf probes only when their answer changes the executor design.
3. Build B1 proxies only after the hidden regime is known; match total work,
   route, blockDim, tile, and dominant loop count rather than only dtype/rank.
4. Require zero correctness regressions. For performance candidates, require
   at least 10% on the matched B1/B4 proxy or a clearly material OJ reduction.
5. Record rejected changes and remove them from the final tree. Package only
   after the embedded `.run` source identity gate passes.

This baseline therefore marks the transition from “obtain a valid score” to
“identify and replace four dominant hidden execution graphs.”
