# B1 window-start staggering stop

## Question

Can a per-core startup phase reduce simultaneous 512-byte GM-window
contention without changing the established quotient-40 ownership or each
core's monotonic forward traversal?

## Controlled experiment

- SoC: Ascend 910B1
- CANN / ops: 8.5.0
- baseline: `window_quotient40`
- fixed: 40 cores, bytes, queue depths, allocation count, SELF loads and
  per-core address order
- only changed variable: an initial `GetSystemCycle()` delay derived from
  `block_idx`
- seven independent processes per variant, each with 20 warmups and 200
  timed launches

## Fine-grained result

| variant | median wall (us) | vs quotient-40 |
| --- | ---: | ---: |
| quotient-40 | 9.37256 | baseline |
| 8 phases x 4 cycles | 9.66037 | +3.071% |
| 8 phases x 8 cycles | 9.96363 | +6.306% |
| 40 phases x 1 cycle | 9.54292 | +1.818% |
| 40 phases x 2 cycles | 10.30310 | +9.928% |

All 35 fine-grained launches reported zero mismatches. The coarser calibration
was monotonically worse: 8x32 `+34.625%`, 8x64 `+78.258%`, 40x16
`+114.545%`, and 40x32 `+240.446%`.

Raw B1 samples are retained at:

- `/data/ma-user/window-start-stagger/wall-fine-20260831.txt`
- `/data/ma-user/window-start-stagger/wall-20260831.txt`

## Decision

Reject and revert. Even the smallest expressible delay fails to beat the
strict forward quotient baseline, and the regression grows monotonically with
phase width. Static window collisions are real, but neither order rotation nor
startup-time staggering converts that fact into a shorter transport critical
path on this workload. Close cross-core phase scheduling unless a future ISA
primitive can stagger requests without a scalar startup cost.
