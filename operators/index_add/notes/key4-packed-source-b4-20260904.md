# IndexAdd key4 packed source transport (B4, 2026-09-04)

## Outcome

Commit `3a8b648` changes the legal complete-domain key4 source transport from
one short GM-to-UB copy per index item to a bounded contiguous source batch.
Aligned rows are consumed directly; unaligned rows are gathered once into the
existing padded compute layout in UB. The original source order is retained.

This is a production-worthy structural result on Ascend 910B4:

| Proxy | Control `c252aa1` | Candidate `3a8b648` | Change |
| --- | ---: | ---: | ---: |
| INT32, outer=40, axis=2048, inner=32, Q=8192 | 2036.700 us | 1416.460 us | -30.45% |
| FP16, outer=40, axis=2048, inner=32, Q=8192 | 2048.600 us | 1406.760 us | -31.33% |
| INT32, outer=40, axis=2048, inner=30, Q=8192 | 2837.400 us | 1820.140 us | -35.85% |

All values are selected-kernel `msprof op` Task durations on one Ascend 910B4
at 1650 MHz, with five profiler warmups and `blockDim=40`.

## Attribution

For the aligned INT32 proxy, mean per-core PipeUtilization changed as follows:

| Counter | Control | Candidate | Change |
| --- | ---: | ---: | ---: |
| AIV total window | 2033.114 us | 1388.369 us | -31.71% |
| MTE2 active window | 1772.303 us | 915.152 us | -48.36% |
| MTE2 active bandwidth | 1.257 GB/s | 2.435 GB/s | +93.72% |
| MTE3 active window | 1024.175 us | 1023.215 us | -0.09% |
| Vector active window | 164.579 us | 165.819 us | +0.75% |

FP16 has the same signature: MTE2 falls from 1769.987 to 913.506 us while
MTE3 and Vector remain effectively unchanged. This directly demonstrates that
the win is the larger physical source burst, not fewer arithmetic operations
or an output-side change.

The unaligned `inner=30` proxy also improves by 35.85%, so the UB Gather cost
does not consume the transport saving for this regime.

## Correctness and scope

- CANN 8.5.0 / GCC 10.3 build passed.
- Repository device matrix: 30/30 passed.
- Large repeated-index device checks passed for aligned and unaligned INT32
  and FP16 proxies.
- The packed path is legal only when one task owns the complete axis and inner
  domain. Sharded tasks retain the previous one-row source transport.
- The batch remains bounded by UB capacity and the validated Gather counter
  range.

## 512-byte phase follow-up

Commit `9fd5ee8` rounds the packed batch to a repeated 512-byte GM phase. On an
INT32 `inner=100` proxy it changed Task from 2357.680 to 2297.160 us, only
`-2.57%` relative to `3a8b648`. It is therefore retained as an experiment but
excluded from the production package: the extra restriction did not meet the
8% structural gate and can increase batch count for other row sizes.

## Decision

Keep and submit `3a8b648`; do not include `9fd5ee8` in the first OJ package.

Profile roots on the B4 development machine:

- `four-ops-b4-profiles/index-packed-3a8b648-int32`
- `four-ops-b4-profiles/index-control-c252-int32-p3`
- `four-ops-b4-profiles/index-packed-3a8b648-fp16`
- `four-ops-b4-profiles/index-control-c252-fp16-p3`
- `four-ops-b4-profiles/index-packed-3a8b648-int32-unaligned`
- `four-ops-b4-profiles/index-control-c252-int32-unaligned`
- `four-ops-b4-profiles/index-phase512-9fd5ee8-int32`
- `four-ops-b4-profiles/index-packed-3a8b648-int32-inner100`
