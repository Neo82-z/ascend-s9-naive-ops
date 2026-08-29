# Narrow resident row-repeat

## Contract

For BF16 and INT8 flat row-repeat layouts such as
`(2024, 3000) > (3000,)`, the old unaligned-repeat key 8 loaded the complete
repeated row once for every output row. The new physical schedule re-expresses
the same broadcast as `INNER_RUN` metadata and uses the existing resident
single-buffer executor:

1. load the repeated row once per AIV row range;
2. retain it in its VECIN queue slot;
3. stream only the dense rows;
4. execute the existing exact Cast/Compare/Select/Cast lowering row by row;
5. write the existing bool output geometry.

The route requires a genuine flat repeat, exactly one zero-stride row operand,
at least four logical rows, one segment and contiguous modes on both sides.
INT32, FP16, FP32, scalar and general broadcast classifications are unchanged.
No new tiling key or payload field is introduced; the candidate uses key 23
or key 24 according to the repeated side.

## B1 results

All candidate profiles use CANN 8.5.0, five profiler warmups, three independent
launches and 48 AIVs. The baseline comes from the accepted physical-atlas build.

| proxy | baseline key | candidate key | baseline Task | candidate Task | change |
|---|---:|---:|---:|---:|---:|
| BF16 row-repeat | 8 | 24 | 158.28 us | 35.66 us | -77.47% |
| INT8 row-repeat | 8 | 24 | 239.72 us | 32.40 us | -86.48% |

The stage breakdown confirms a transport removal rather than timing noise:

| proxy | baseline MTE2 | candidate MTE2 | candidate Vector | candidate MTE3 |
|---|---:|---:|---:|---:|
| BF16 row-repeat | 141.24 us | 20.61 us | 9.27 us | 11.38 us |
| INT8 row-repeat | 224.31 us | 18.68 us | 6.51 us | 11.50 us |

## Verification

- standard correctness matrix: 335/335 passed;
- large correctness matrix: 441/441 passed;
- both profiles report all 48 requested AIVs;
- both candidate launches report `accuracy=pass`;
- compiler and runtime use CANN/ops 8.5.0 on Ascend 910B1.

Code candidate: `4333fcb`.
