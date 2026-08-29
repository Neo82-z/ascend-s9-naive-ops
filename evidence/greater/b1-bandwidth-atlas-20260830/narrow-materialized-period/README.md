# Narrow-dtype materialized periods

## Contract

This stage extends the existing materialized-period executor to BF16 and INT8
without adding a new tiling key or changing the FP16/FP32 admission contract.
The host estimator accounts for both conversion tiles owned by the narrow
compare lowering:

- BF16 owns two FP32 conversion tiles;
- INT8 owns two FP16 conversion tiles;
- BF16/INT8 may use the target's usable TPipe UB budget;
- FP16/FP32 retain the historical 64 KiB materialization limit.

The executor continues to use keys 16 and 17 for reused-self and reused-other.

## B1 results

All rows below use CANN 8.5.0, five profiler warmups, the same
`middle-axis-2024x30x100` / reverse proxy, and a 40-AIV candidate build. The
baseline is the accepted packed-cross-outer build before narrow period
admission. Candidate values are medians of three independent profiler launches.

| dtype / side | baseline key9 | candidate key | candidate Task | change |
|---|---:|---:|---:|---:|
| BF16 reused-other | 446.19 us | 17 | 85.58 us | -80.82% |
| BF16 reused-self | 448.70 us | 16 | 84.94 us | -81.07% |
| INT8 reused-other | 428.08 us | 17 | 91.96 us | -78.52% |
| INT8 reused-self | 428.14 us | 16 | 92.36 us | -78.43% |

The candidate dense controls remain fast: BF16 is 27.44 us on key0 and INT8
is 19.24 us on key0. Existing FP16 controls remain correctly routed:

| FP16 control | key | Task median |
|---|---:|---:|
| aligned reused-other | 15 | 34.56 us |
| aligned reused-self | 14 | 34.58 us |
| padded reused-other | 17 | 79.39 us |
| padded reused-self | 16 | 81.46 us |
| two-sided key9 control | 9 | 19.22 us |

## Verification

- standard correctness matrix: 335/335 passed;
- large correctness matrix: 441/441 passed;
- every candidate profile reports all 40 requested AIVs;
- packaged submission builds already require
  `ASCEND_S9_GREATER_MATERIALIZED_PERIOD=ON`.

Code candidate: `7c5193c`. The accompanying CSV files retain the complete
hardware/toolchain fingerprint and MTE2/Vector/MTE3 measurements.
