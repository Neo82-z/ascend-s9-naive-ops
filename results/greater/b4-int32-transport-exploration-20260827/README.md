# B4 INT32 cross-period transport exploration

## Scope

This evidence uses the Ascend 910B4 / CANN 8.5.0 machine with hardware
fingerprint `5ae7badb6889426d1492119087fc8c73b8a04a70f7172d6e6f646c253186aa2e`.
The proxy shapes are `2024x30x100` with either SELF or OTHER reused. The safe
reference is commit `e4217fa`, whose five-repeat medians were 112.262 us
(reused OTHER) and 112.982 us (reused SELF).

None of the exploratory transport commits in this note replaced the submitted
`e4217fa` package.

## Results

| Experiment | Reused OTHER | Reused SELF | Interpretation |
|---|---:|---:|---|
| Safe reference, 40 AIV | 112.262 us | 112.982 us | Comparison point |
| Double-buffer VECOUT | 111.882 us | 111.662 us | Only -0.34% / -1.17%; not worth the extra UB without OJ evidence |
| Group three periods, retain row-pitched DMA | 113.342 us | 113.862 us | Slower despite reducing MTE2/MTE3 instruction count by about 3x |
| Safe reference, 30 AIV | 129.623 us | 128.943 us | 40 AIV remains better |
| Safe reference, 20 AIV | 164.463 us | 166.863 us | Lower per-core contention cannot recover lost parallelism |

The grouped-period experiment reduced the observed instruction counts to 36
MTE2 and 18 MTE3 instructions per core, but MTE2 time stayed near 105 us. A
2D DMA whose rows are still 400-byte bursts does not become an efficient large
transfer merely because fewer queue/API calls launch it.

The compact-period prototype then attempted one contiguous GM-to-UB transfer.
It exposed two hard CANN/ISA constraints:

1. Compact period offsets can create unaligned Vector tensor bases.
2. `Broadcast<int32_t, 2, 0>` requires the source inner span to be 32-byte
   aligned. The proxy row is 100 INT32 values = 400 bytes, so it violates that
   contract and produced a first mismatch at column 96 when forced.

The first version therefore raised a B4 Vector exception (`UB address ... is
not aligned`); the aligned-base revision ran but failed correctness. These are
negative experiments, not production candidates.

## Memory and cache observations

The one-repeat Memory/L2 profile for the double-buffer experiment reported:

- aggregate GM-to-UB bandwidth about 275.7 GB/s;
- aggregate UB-to-GM bandwidth about 116.6 GB/s;
- L2 read hit about 73.39%, write hit about 88.84%, total hit about 77.98%;
- MTE2 utilization only about 3.5%.

This is not HBM bandwidth saturation. The dominant symptom is poor effective
transport latency/bandwidth from many short row bursts.

A separate no-replay cache-state test kept the same Greater binary and ran one
broadcast Mul before Greater:

| Cache state | Repeat 1 | Repeat 2 |
|---|---:|---:|
| Greater only | 111.742 us | 111.502 us |
| Mul precondition | 112.862 us | 113.662 us |

The observed penalty is only 1.1--2.2 us (roughly 1--2%). B4's 96 MiB L2 can
move the result, but it does not explain a hundreds-of-microseconds Case2 gap.

## Next experiments

Do not spend another OJ round on queue depth, fewer DMA API calls, or reduced
blockDim alone. The next material opportunity requires changing the layout
seen by Vector while preserving a large GM burst:

1. Build a standalone AIV microbenchmark for compact GM-to-UB plus periodic
   `vgather` materialization of the reused row. Measure the index-generation
   cost before integrating it into Greater.
2. Compare that with a compact-load plus explicit aligned UB repack, including
   the 100-element non-aligned row and bool-output alignment.
3. Explore an 8-row super-tile. Eight 100-byte bool rows and eight 400-byte
   INT32 rows both return to a 32-byte boundary, which may permit a compact
   transport/compute boundary even though individual rows do not.
4. Keep exact Max/EQ unchanged initially: Vector time is only about 12--15 us,
   while MTE2 is about 104--106 us on this proxy.

Promote a layout only if its isolated transport-plus-repack time beats the
current 2D row-padded path; then gate it with a new tiling key and run the full
432-case correctness matrix before packaging.

## Files

- `profiles/`: profile medians for VECOUT depth, grouped periods, and 20/30 AIV.
- `raw-memory/`: one raw Memory/L2/Pipe profile from the 40-AIV proxy.
- `cache-state/`: profiler `OpBasicInfo.csv` for Greater-only and Mul-conditioned runs.
