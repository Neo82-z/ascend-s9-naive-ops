# B1 key22 exact-compute UB phase audit

This experiment starts from production source `29c502a` (remote equivalent
`2e8f4a1`) and changes only the UB start phase of the key22 exact-compute
arena.  It does not change the GM geometry, queue depths, logical tile,
Vector instruction chain, or output.

## Static layout hypothesis

For the `32x64x30x100` resident reused-SELF proxy, key22 uses a 128-element
physical row, 60 changing rows per queue slot, an eight-row compact compute
group, and 896 compute elements.  With the production allocation order, the
changing queue and packed EQ mask start in the same UB bank group.  Commit
`43cea29` inserts 256 bytes after the output queue, shifting the complete
compute/materializer/index arena by eight banks.

## B1 result

- SoC: Ascend910B1, 40 AIVs
- CANN / 910B ops: 8.5.0 / 8.5.0
- protocol: five single-launch `msprof op` repeats, five profiler warmups
- metric set: `PipeUtilization,ResourceConflictRatio`
- correctness: all five launches passed

| build | Task median (us) | total conflict | bank-group conflict | bank conflict |
|---|---:|---:|---:|---:|
| production `29c502a` | 25.361 | 0.144068 | 0.120599 | 0.023530 |
| compute phase +256B `43cea29` | 26.621 | 0.136213 | 0.114492 | 0.021714 |

The spacer reduces total and bank-group conflict by about 5.5% relative, but
regresses Task by 4.97%.  Scalar, MTE2, Vector, and MTE3 means all fail to
shorten (`19.002`, `11.314`, `13.978`, and `6.874 us`).  The counter is real,
but this conflict is not the production critical path.

## Decision

Reject and revert `43cea29`.  Do not combine it with more generic padding.
Future key22 work must remove an instruction or a buffer lifetime, not merely
rotate the complete arena.

Raw candidate profiles remain on the B1 host under
`/data/ma-user/key22-compute-phase256/`.
