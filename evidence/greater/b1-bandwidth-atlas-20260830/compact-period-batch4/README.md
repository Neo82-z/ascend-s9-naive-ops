# Four-period compact transport experiment

## Question

Key 21 already moves one complete 30 x 100 INT32 changing period as a packed
12000-byte MTE2 and writes one packed 3000-byte bool result.  This experiment
kept the same 48-core forward period partition, exact Gather/Max/EQ lowering,
queue depths and per-period compute scratch, but placed up to four physically
adjacent periods in each queue slot:

- changing MTE2: 12000 B -> 48000 B;
- reused SELF MTE2: 400 B -> 1600 B;
- output MTE3: 3000 B -> 12000 B;
- Gather/Max/EQ remains one period at a time.

The Host reduced the period batch when its explicit queue-plus-scratch model
would exceed usable 192 KiB UB.  Runtime adjacency checks retained batch one
for any non-contiguous period boundary.

## B1 result

Both builds use CANN/ops 8.5.0 on the same Ascend 910B1.  Each number is the
median of three independent single-launch msprof runs after five warmups.

| build | Task | Scalar mean | MTE2 mean | Vector mean | MTE3 mean |
|---|---:|---:|---:|---:|---:|
| one period/slot | 42.46 us | 18.437 us | 21.506 us | 21.521 us | 11.491 us |
| four periods/slot | 47.16 us | 18.625 us | 20.932 us | 20.199 us | 11.544 us |

Task regressed by 4.70 us (11.07%) even though MTE2 and Vector active means
fell slightly.  All three launches passed accuracy and dispatched all 48
AIVs.  The larger queue transaction therefore coarsened the double-buffered
pipeline and reduced overlap; increasing physical transfer length beyond the
existing 12 KB/3 KB period is not an admissible optimization for this path.

No batch-2 or batch-3 search follows this result: it would be parameter tuning
after the structural hypothesis failed the 10% admission gate.  Future work
must change transaction ownership or cross-core address geometry, not merely
combine more already-packed periods.
