# B1 BF16 input-queue widening stop

## Question

The dense BF16 executor normally allocates a 16 KiB input queue and a separate
32 KiB FP32 conversion buffer for each operand at the 8192-element tile.  The
candidate widens each input queue slot to four bytes per logical element, loads
packed BF16 into the upper half, and converts forward into an FP32 view in the
lower half.  This removes both dedicated FP32 buffers and raises the host tile
cap from 8192 to 13824 while staying below the 184 KiB explicit UB budget.

The source and destination ranges overlap, but the forward conversion keeps
the destination behind the unread source.  The CANN 8.5 build succeeded and
all five profiled `same-2024x3000` BF16 launches passed correctness, so the
lifetime alias is legal for this kernel.

## Strict B1 A/B

Both variants were built from adjacent commits with the same CANN 8.5
toolchain, production options, 48 AIVs, five warmups, five profiled launches,
and `PipeUtilization,ResourceConflictRatio` metrics.

| metric (us) | baseline | widened queue | delta |
|---|---:|---:|---:|
| Task median | 28.601 | 28.101 | -0.500 (-1.75%) |
| Scalar mean | 6.711 | 4.831 | -1.880 |
| MTE2 mean | 16.882 | 15.564 | -1.318 |
| Vector mean | 6.854 | 7.711 | +0.857 |
| MTE3 mean | 3.677 | 2.525 | -1.152 |

Candidate Task samples were 29.401, 27.821, 26.941, 28.101 and 28.661 us.
Baseline samples were 27.841, 29.261, 28.681, 28.601 and 28.481 us.

Candidate profile:
`/data/ma-user/bf16-inqueue-widen/profiles/greater/review-input/bf16-inqueue-widen-b1-20260830T190140Z-p184405/narrow-dtype-atlas-20260830T190303Z/`

Baseline profile:
`/data/ma-user/bf16-inqueue-baseline/profiles/greater/review-input/bf16-inqueue-baseline-b1-20260830T190523Z-p188091/narrow-dtype-atlas-20260830T190627Z/`

## Decision

Reject and revert.  Queue lifetime aliasing is a valid UB-capacity technique,
but the larger tile and lower MTE/Scalar activity only reduce the complete
kernel by 1.75%.  The conversion becomes slightly more expensive and the
remaining stages overlap enough that this is below the 8% structural admission
threshold.  Retain the technique as a reusable layout option, not as the BF16
production schedule.
