# B1 reciprocal compact-gather evidence (2026-08-29)

## Result

The compact INT32 gather index is now generated with an exact reciprocal
quotient and chunked through the already allocated materialized-data scratch.
It does not add a TilingData field, a UB allocation, or a tiling key.

On Ascend910B1 with B4-equivalent `blockDim=40`, CANN 8.5.0, five warmups and
five single-launch profiler repeats, the median Task changes were:

| proxy | baseline | reciprocal/chunked | delta |
| --- | ---: | ---: | ---: |
| period4, run100 | 13.000 us | 10.040 us | -22.8% |
| period30, run100 | 13.440 us | 10.380 us | -22.8% |
| period30, run300 | 107.000 us | 98.980 us | -7.5% |

For `period30, run100`, mean Scalar fell from 4.550 us to 2.842 us and mean
Vector from 2.915 us to 0.960 us. For `period30, run300`, mean Scalar fell from
26.607 us to 22.046 us and mean Vector from 78.045 us to 72.505 us.

The production build (no core cap) passed the full public matrix: 441/441.

## Why this matters

The previous phase-by-phase index generator repeatedly issued
`CreateVecIndex` and wrap operations. The replacement emits one linear index,
computes the exact quotient using a Host-validated multiplier/shift pair, and
forms the remainder with vector arithmetic. Chunking the quotient work through
the materialized-data buffer preserves the original UB footprint even for
small row batches.

This disproves the stronger hypothesis that any legal on-device index creation
must consume the packed-transport gain. The earlier implementation, not the
hardware requirement itself, was the limiting factor.

## Reproducibility

- candidate commit: `f5256948c6c0a37933fa5a225a18c80cf01f16cc`
- physical SoC: Ascend910B1 V1
- driver: 25.5.1
- CANN / 910B ops: 8.5.0 / 8.5.0
- hardware fingerprint: `b4f65d6e78acbb9bb9526a3cf620dd8e7c8037c003ba6a831ab0f8a7139f426b`
- profiled core count: 40
- profile protocol: single launch, five warmups, median of five
- candidate profile root:
  `/data/ascend-s9-cross-outer-evidence/profiles/greater/review-input/key21-reciprocal-chunked-core40-b1-20260829T112858Z-p338805`
- production correctness root:
  `/data/ascend-s9-cross-outer-evidence/profiles/greater/review-input/key21-reciprocal-chunked-production-b1-20260829T114021Z-p347745/correctness-20260829T114152Z`

The run100/run300 baseline used source-equivalent commit `1fc98ed`; the period4
baseline used the earlier clean key21 build at `db35308`. All compared rows use
the same 40-core B1 geometry and CANN 8.5.0 toolchain.
