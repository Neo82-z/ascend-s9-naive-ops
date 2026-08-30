# Rejected compact zero-buffer phase shift

The guarded eight-row key21 proxy has a stable ResourceConflictRatio signal:
three baseline repetitions report total conflicts of 13.32%--13.67%, with
11.18%--11.47% attributed to bank-group conflicts. A static UB phase audit
suggested that the aliased INT32 result and zero-half input could share a bank
group during Select.

Commit `0025653` inserted one 128-byte TBuf between those allocations. It did
not change GM addresses, transfer geometry, queue depth, Vector instructions,
routing, or output layout. The Host UB estimator included the spacer.

## B1 result

| build | Task | Scalar | MTE2 | Vector | MTE3 |
|---|---:|---:|---:|---:|---:|
| guarded group8 baseline | 66.68 us | 30.561 us | 35.814 us | 37.913 us | 13.257 us |
| 128-byte phase | 66.80 us | 31.311 us | 35.171 us | 38.493 us | 13.189 us |

The phase build's five ResourceConflictRatio repetitions report total
conflicts of 15.31%--15.65%, bank-group conflicts of 11.39%--11.64%, and bank
conflicts of 3.93%--4.01%. Baseline bank conflicts were 2.14%--2.20%.

The intended counter did not improve and Task was neutral/slightly worse.
This demonstrates that start-phase arithmetic alone is not a sufficient model
for the instruction-level conflict counter.

## Decision

Reject and revert in `7871f95`. Stop blind UB padding for key21; a future
phase change requires instruction-specific counter evidence or an isolated
Vector microprobe. Raw Task summaries are retained beside this file.
