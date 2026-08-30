# Narrow resident row batching

## Contract

This candidate keeps the repeated BF16/INT8 row resident exactly as in
`4333fcb`, but grows only the streamed-input and bool-output queue slots to
hold up to eight logical rows. Compute scratch remains one row.

Each batch therefore uses one multi-row MTE2 allocation/enqueue/dequeue
lifecycle and one multi-row MTE3 allocation/enqueue/dequeue lifecycle. The
existing exact Cast/Compare/Select/Cast chain still executes row by row, so this
experiment isolates transport and queue fixed-cost amortization from a new
vector lowering.

Admission is limited to BF16/INT8, one segment, contiguous modes, exactly one
zero-stride row operand, and a changing row step at least as large as the
logical run. Host chooses at most eight rows and decreases the batch until the
explicit queue-plus-scratch estimate fits usable TPipe UB.

No tiling key or payload field was added. The tested proxy remains key 24.

## B1 results

Both builds use CANN/ops 8.5.0 on the same Ascend 910B1. Each median is from
three independent single-launch msprof runs after five profiler warmups.

| proxy | batch-1 Task | batched Task | change |
|---|---:|---:|---:|
| BF16 row-repeat | 35.66 us | 26.86 us | -24.68% |
| INT8 row-repeat | 32.40 us | 22.56 us | -30.37% |

The stage means show the expected fixed-cost reduction:

| proxy | batch-1 Scalar | batched Scalar | batch-1 MTE2 | batched MTE2 | batch-1 Vector | batched Vector | batch-1 MTE3 | batched MTE3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 11.667 us | 6.797 us | 20.610 us | 12.703 us | 9.270 us | 8.355 us | 11.379 us | 3.433 us |
| INT8 | 11.747 us | 6.714 us | 18.684 us | 10.257 us | 6.509 us | 6.233 us | 11.497 us | 3.417 us |

The candidate improves Task by substantially more than the 10% admission
threshold. MTE2 and MTE3 both shrink, while Vector changes only slightly,
which is consistent with queue/transport amortization rather than an unrelated
compute effect.

## Verification

- standard correctness matrix: 335/335 passed;
- large correctness matrix: 441/441 passed;
- both profiles report all 48 requested AIVs;
- all six profiled launches report accuracy pass;
- installed OPP stayed byte-identical across profiling.

Code candidate: `24ce2b0`.
