# INT8 dense 24 KiB tile rejection

This experiment scopes the release of the now-dead INT8 mask/ones/select
buffers to `DENSE_TILES`, preserving the established INNER_RUN UB bank phase.
The released space then raises dense INT8 input tiles from 16 KiB to 24 KiB.

## Provenance

- fused baseline: `39281e1`
- scoped UB release: `fce3935`
- 24 KiB dense tile: `932545c`
- SoC / toolchain: Ascend910B1, CANN and 910B ops 8.5.0
- candidate protocol: three repeats after five warmups
- baseline protocol: stable five-repeat median after five warmups
- quick INT8 correctness: 22/22 passed

## Result

| path | fused baseline Task | 24 KiB candidate Task | change |
|---|---:|---:|---:|
| dense | 18.94 us | 18.58 us | -1.90% |
| row-repeat | 19.52 us | 18.62 us | -4.61% |
| reused-other control | 77.92 us | 77.44 us | -0.62% |
| reused-self control | 76.56 us | 77.54 us | +1.28% |

The scoped allocation successfully isolates INNER_RUN from the global UB phase
regression, but the larger physical tile does not meet the 8--10% admission
threshold. The transport remains below 80% active bandwidth and the added tile
size is not a structural solution for these proxies.

## Decision

Reject and revert both production changes. Keep the non-scalar INT8
`SubReluCast` fusion from `39281e1`, which independently passed the full 441-case
matrix and improved all four INT8 proxies.
