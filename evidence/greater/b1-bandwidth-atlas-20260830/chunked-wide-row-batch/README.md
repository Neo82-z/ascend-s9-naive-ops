# Chunked wide-row batch rejection

This experiment tests whether transport and compute tiles can be decoupled for
the non-9A INT32 reused-SELF family. Commit `dd632cb` keeps the complete
9,024-element row as one GM transport segment, but bounds exact Max/EQ scratch
to 1,984 columns. The released UB admits two changing rows and two
int32-sized output/extrema rows in one queue slot without splitting GM rows.

## Provenance

- SoC: Ascend910B1, 48 profiled AIVs
- CANN / 910B ops: 8.5.0 / 8.5.0
- candidate commit: `dd632cb5655b3e16166e7a999e20a229ac6d9aba`
- baseline commit: `bb100096b0f5f3088ae9a5c37b074bcbe3e55109`
- proxy: reused SELF, shapes `(80,1,9001) > (80,8,9001)`, INT32
- protocol: three `msprof op` repeats, five profiler warmups,
  one selected Greater launch, PipeUtilization
- candidate dispatch: key29; baseline dispatch: key9
- accuracy: pass on all candidate launches

## Result

| metric | key9 baseline | key29 candidate | change |
|---|---:|---:|---:|
| Task | 30.74 us | 32.50 us | +5.73% |
| Scalar mean | 5.883 us | 8.357 us | +42.06% |
| MTE2 mean | 18.685 us | 18.148 us | -2.87% |
| Vector mean | 5.412 us | 7.570 us | +39.87% |
| MTE3 mean | 4.140 us | 3.139 us | -24.19% |

The compiler accepted the UB plan, and batching reduced MTE3, but the bounded
compute loop duplicated exact-chain and scalar control work across five column
chunks per row. Those costs exceed the small MTE2/MTE3 reduction. This is the
same reason the earlier 1,984-element transport-tile experiment failed, now
isolated without increasing segment count.

## Decision

Reject and revert key29. Do not tune the chunk length or batch count: the
candidate misses the 5% admission gate in the wrong direction. Future
wide-row work must either keep one flat exact chain or remove work from that
chain; merely decoupling full-row transport from scratch size is insufficient.
