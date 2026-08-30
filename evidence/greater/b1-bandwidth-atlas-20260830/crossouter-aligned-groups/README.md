# Cross-outer aligned compact groups

## Change

The single-period cross-outer executor now uses the same smallest 32-byte
aligned compact group already validated by key21.  For the 100-element INT32
proxy this selects eight rows per group.  The route, queue depth, bytes moved,
period partition and exact comparison semantics remain unchanged.

## B1 result

All candidate values are five-repeat medians from CANN 8.5.0 on Ascend910B1.
The baseline is the accepted packed-gather key27 result in
`../single-period-cross-outer/README.md`.

| build | key | Task | MTE2 mean | Vector mean | MTE3 mean |
|---|---:|---:|---:|---:|---:|
| whole-period flat exact | 27 | 49.12 us | 14.55 us | 25.87 us | 13.06 us |
| aligned compact groups | 27 | 41.22 us | 14.35 us | 17.12 us | 11.28 us |

Task improves by 7.90 us (16.08%).  The reduction is concentrated in Vector
and MTE3, while MTE2 is stable.  The complete large correctness matrix passed
441/441.

The reverse proxy exposed a separate Host admission omission: it remained on
generic key9 and took 463.70 us.  This evidence does not attribute that value
to the group change; reused-other cross-outer admission is intentionally left
for a separate experiment and commit.
