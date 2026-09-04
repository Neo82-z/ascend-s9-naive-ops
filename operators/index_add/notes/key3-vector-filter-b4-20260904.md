# IndexAdd key3 streamed-index vector filter (B4, 2026-09-04)

## Outcome

Commit `ebe25d4` replaces the per-destination-tile Scalar range test over every
streamed index with a Vector-produced packed mask. Scalar code visits only the
set bits, in original item order, so duplicate-index accumulation semantics are
preserved.

The candidate is a production-worthy B4 result for the INT8 key3 regime:

| Proxy | Control `c252aa1` | Candidate `ebe25d4` | Change |
| --- | ---: | ---: | ---: |
| INT8, outer=1, axis=2048, inner=128, Q=32768 | 471.280 us | 279.200 us | -40.76% |
| INT8, outer=1, axis=8192, inner=64, Q=32768 | 530.520 us | 329.420 us | -37.91% |
| BF16, outer=1, axis=2048, inner=128, Q=32768 | 5956.460 us | 5817.420 us | -2.33% |

All Task values are single selected-kernel `msprof op` runs on the same
Ascend 910B4, at 1650 MHz, with five profiler warmups and `blockDim=40`.

## Attribution

For the second INT8 proxy, mean per-core PipeUtilization changed as follows:

| Counter | Control | Candidate | Change |
| --- | ---: | ---: | ---: |
| AIV total window | 499.348 us | 309.044 us | -38.11% |
| Scalar active window | 481.903 us | 215.641 us | -55.25% |
| Vector active window | 38.750 us | 40.626 us | +4.84% |
| MTE2 active window | 165.588 us | 165.370 us | -0.13% |
| MTE2 active bandwidth | 1.406 GB/s | 1.408 GB/s | +0.14% |

The first INT8 proxy has the same signature: Scalar falls from 437.592 to
172.985 us while MTE2 remains approximately 166 us. The improvement therefore
comes from eliminating repeated Scalar classification, not from changing GM
traffic or a favorable cache state. The small BF16 improvement also establishes
the boundary: when accumulation work dominates, index classification is not the
main cost.

## Correctness and legality

- Repository matrix: 30/30 passed on CANN 8.5.0 with GCC 10.3.
- Large device checks passed for INT8, INT32 and FP16, including repeated
  destination indices.
- The optimization is restricted to the existing streamed-index executor
  (`key3`). Other physical keys retain their previous implementation.
- The packed mask retains source order by scanning set bits from low to high;
  it does not regroup duplicate destinations.

## Decision

Keep and submit `ebe25d4`. Do not generalize the result into a universal Vector
filter policy: the B4 evidence supports the INT8/key3 cost regime strongly, but
only a 2.33% benefit was measured for the BF16 proxy.

Profile roots on the B4 development machine:

- `four-ops-b4-profiles/index-vfilter-ebe25d4-int8`
- `four-ops-b4-profiles/index-control-c252-int8`
- `four-ops-b4-profiles/index-vfilter-ebe25d4-int8-p2`
- `four-ops-b4-profiles/index-control-c252-int8-p2`
- `four-ops-b4-profiles/index-vfilter-ebe25d4-bf16`
- `four-ops-b4-profiles/index-control-c252-bf16`
