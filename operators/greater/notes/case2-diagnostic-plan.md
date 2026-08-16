# Official Case2 diagnostic plan

The `v2-official` submission passes all five hidden cases, but Case2 contributes
`151168.4105 us`, or `90.8303%`, of the official total. The hidden input is not
observable, so the next experiment separates two known expensive mechanisms
without hard-coding a hidden shape:

1. INT32 uses an exact per-element Scalar comparison on Ascend 910B.
2. General broadcast calculates two ND source addresses per output element on
   Scalar and performs Scalar GM/UB accesses.

## Controlled matrix

The main `case2-diagnostic` matrix holds the output at 6,072,000 elements and
varies only the broadcast pattern. Neighboring `N=3008` cases add 0.27% more
elements and isolate the 32-byte FlatRepeat alignment rule. The suite runs the
same patterns for FP16 and INT32.

| Case family | Example | Expected shape path |
| --- | --- | --- |
| same shape | `[2024,3000]` vs `[2024,3000]` | contiguous copy |
| unaligned row repeat | `[2024,3000]` vs `[3000]` | FP16 General; INT32 FlatRepeat |
| aligned row repeat | `[2024,3008]` vs `[3008]` | FlatRepeat |
| scalar | `[2024,3000]` vs `[]` | Scalar broadcast |
| column broadcast | `[2024,3000]` vs `[2024,1]` | General |
| middle-axis broadcast | `[2024,30,100]` vs `[2024,1,100]` | General |
| two-sided broadcast | `[2024,1]` vs `[1,3000]` | General |

Both operand orders are included where the implementation has separate self and
other paths.

The dtype-dependent row classification is intentional. A 3,000-element repeat
period occupies 6,000 bytes in FP16, which is not 32-byte aligned, so the current
host classifier rejects FlatRepeat and falls back to per-element General
broadcast. The same period occupies 12,000 bytes in INT32 and is aligned. A
3,008-element period is aligned for both. A large FP16 `N=3000` versus `N=3008`
gap would identify this fallback rule as a likely hidden-case bottleneck.

Run on the 910B host from the repository root:

```bash
case_dir="$PWD/third_party/official-s9/算子挑战赛S9赛题/case_910b/Greater"

./scripts/benchmark-greater-large.sh \
  --case-dir "$case_dir" \
  --case case2-diagnostic \
  --dtype case2-diagnostic \
  --warmup 5 \
  --iterations 10
```

This wall-time matrix is a screening test, not an official score. Profile only
the representative slow cases in a second step.

## Interpretation

- FP16 General cases much slower than FP16 same/FlatRepeat indicates that
  broadcast address generation is the dominant candidate.
- INT32 same-shape much slower than FP16 same-shape indicates that exact Scalar
  comparison is independently expensive.
- INT32 General combines both costs; do not optimize that result first because
  it cannot distinguish the two mechanisms.
- Similar General times for column, middle-axis, and two-sided cases mean the
  current per-element fallback dominates shape details. Large differences point
  to GM locality or rank-dependent address cost.

For the second step, collect `PipeUtilization` on one slow FP16 General case and
the INT32 same-shape case. General broadcast should be Scalar/ScalarLDST-heavy
with little bulk MTE2 activity; INT32 same-shape should retain contiguous MTE2
copies but spend its compute window on Scalar rather than Vector.

The repository provides a fixed three-profile probe for this step:

```bash
export ASCEND_S9_EXPECTED_PHYSICAL_SOC=Ascend910B4
./scripts/profile-greater-case2.sh --case-dir "$case_dir"
```

It launches a separate `msprof op` process for FP16 unaligned row broadcast,
FP16 aligned FlatRepeat, and INT32 same-shape. Raw profiler output stays under
the ignored `profiles/` directory. A compact CSV containing `Task Duration`,
`Block Dim`, and aggregate PipeUtilization fields is written under
`results/greater/` for comparison and review.

## First broadcast optimization

The diagnostic evidence is frozen under `results/greater/v2-case2-diagnostic/`.
The next implementation adds separate tiling keys for a complete contiguous
repeat whose period is not 32-byte aligned. Unlike the old GENERAL fallback,
the device path performs bulk `DataCopyPad` operations. Unlike the existing
aligned FlatRepeat path, every segment starts at `LocalTensor[0]` and ends at a
repeat-period boundary, so no LocalTensor subview has an unaligned start.

This remains a shape-generic classification: it applies to any legal complete
contiguous repeat and retains GENERAL for column, middle-axis, alternating, and
two-sided broadcasts. INT32 comparison is deliberately unchanged so its
separate Scalar bottleneck can be measured and optimized in a later commit.
