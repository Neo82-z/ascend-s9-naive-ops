# Rejected 16-row aligned compact group

## Question

The accepted key21 candidate uses the minimum eight-row group required to
align packed INT32 input and packed bool output starts for `runElements=300`.
This experiment doubled the group to 16 rows, reducing the period from four
exact Vector chains (`8 + 8 + 8 + 6`) to two (`16 + 14`). Packed MTE2/MTE3,
queue depth, blockDim, routing, and correctness semantics were unchanged.

Experiment commit: `abd7aa0`.

## B1 result

Both candidates use Ascend 910B1, CANN/ops 8.5.0, 48 AIVs, five profiler
warmups, and five independent single-launch `msprof op` repetitions.

| aligned group | Task | Scalar | MTE2 | Vector | MTE3 |
|---|---:|---:|---:|---:|---:|
| 8 rows | 66.34 us | 30.218 us | 35.920 us | 37.913 us | 13.233 us |
| 16 rows | 70.16 us | 22.398 us | 34.059 us | 43.572 us | 12.690 us |

The 16-row group reduces Scalar by 25.9% and MTE2 by 5.2%, proving that it
does amortize launch/control work. However, its larger UB working set makes
Vector 14.9% slower and Task 5.8% slower. Fewer chains are therefore not the
critical objective once the minimum legal eight-row alignment is reached.

The five 16-row Task samples are `69.88, 70.88, 70.16, 71.18, 69.02 us`;
every launch passed its accuracy oracle and used all 48 requested AIVs.

## Decision

- Reject the 16-row group and retain the guarded eight-row implementation at
  `a48f33d`.
- Treat eight rows as the measured hardware sweet spot for the run-300 proxy,
  not merely a conservative legality bound.
- Stop aligned-group-size tuning. The next Case2 experiment must change a
  different physical dimension rather than trying 24 or 32 rows.

