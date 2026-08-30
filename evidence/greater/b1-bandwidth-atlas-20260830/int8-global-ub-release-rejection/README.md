# Global INT8 UB release rejection

After fusing non-scalar INT8 compare, mask/ones/select are logically unused.
This experiment also fuses scalar INT8 and removes those three allocations for
every INT8 key. It tests whether logical liveness is enough to release UB.

## Provenance

- candidate commit: `99b6c47`
- baseline commit: `39281e1`
- SoC / toolchain: Ascend910B1, CANN and 910B ops 8.5.0
- protocol: three candidate repeats versus the stable five-repeat baseline
- scalar smoke correctness: 22/22 passed

## Result

| path | baseline Task | candidate Task | change |
|---|---:|---:|---:|
| dense | 18.94 us | 19.66 us | +3.80% |
| row-repeat | 19.52 us | 19.78 us | +1.33% |
| reused-other | 77.92 us | 80.08 us | +2.77% |
| reused-self | 76.56 us | 79.26 us | +3.53% |

Removing the allocations moves every later UB operand to a different physical
phase. All four paths regressed even though their semantic Vector chain did
not grow, which is consistent with the buffers acting as physical spacers.

## Decision

Reject global release and revert it. Keep INNER_RUN at its proven physical
layout; any reuse of this UB must be scoped to an executor and revalidate bank
phase together with the new physical tile.
