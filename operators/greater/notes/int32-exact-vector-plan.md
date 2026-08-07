# Greater INT32 exact-vector experiment

## Why the old path is slow

The v3 profile for same-shape INT32 `[2024, 3000]` is `2766.879883 us`.
Per-core Scalar time averages `2743.682 us`, because every output element runs
two `GetValue` calls, a C++ comparison, and one `SetValue` call.

Directly casting both inputs to FP32 is not a valid optimization. FP32 cannot
represent every adjacent integer above `2^24`, while the contest requires
integer comparison without error.

## Exact vector identity

Let `sa = a >> 31`, `sb = b >> 31`, and `d = a - b` in INT32 vector lanes.

```text
if sa != sb:
    a > b  <=>  sa == 0
else:
    a > b  <=>  (d >> 31) == 0 && d != 0
```

When the signs match, `a-b` is inside the signed INT32 range, so the difference
does not overflow. When the signs differ, the difference may wrap, but the final
Select takes the sign branch and does not observe the difference branch.

The kernel therefore uses only operations supported by the Ascend 910B INT32
vector path:

```text
ShiftRight(a, 31), ShiftRight(b, 31)
        -> Compare(EQ) masks for same-sign and a-nonnegative
Sub(a, b), ShiftRight(diff, 31)
        -> Compare(EQ) masks for diff-zero and diff-nonnegative
Select masks into half 0/1
        -> Cast half to uint8/bool
```

This identity was checked against native signed comparison for all pairs from
an explicit boundary set and 1,000,000 pseudo-random INT32 pairs before device
compilation.

## UB budget

At the INT32 tile length of 4096 elements:

| Allocation | Bytes |
| --- | ---: |
| input/output queues | 36 KiB |
| common mask, ones, temporary | 16.5 KiB |
| three INT32 scratch tensors | 48 KiB |
| three additional packed masks | 1.5 KiB |
| zero, same-sign result, final half tensors | 24 KiB |
| **Total** | **about 126 KiB** |

The scratch tensors are deliberately reused between sign extraction and
difference evaluation.

## Device acceptance criteria

1. CANN 8.5.0 compiles all five dtype kernels for `ascend910b`.
2. The full correctness matrix passes, especially INT32 scalar and row
   broadcast cases containing `INT_MIN`, `INT_MAX`, and adjacent values around
   `+/-2^24`.
3. INT32 same-shape `[2024, 3000]` falls substantially below the v3
   `2766.879883 us` baseline.
4. `PipeUtilization` moves the INT32 path away from approximately 99% Scalar
   occupancy and reports real Vector work.
5. FP16 row-repeat controls remain within normal run-to-run variation.

