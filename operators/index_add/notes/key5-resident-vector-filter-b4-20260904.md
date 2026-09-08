# IndexAdd key5 resident vector filter (B4, 2026-09-04)

## Why this leaf matters

An earlier OJ route probe that repeated physical key1 approximately tripled
both large IndexAdd cases. Later vector-mask work optimized only streamed
physical key3. Commit `3d5924b` closes that gap by introducing key5 for the
resident-index counterpart.  The final package is based on `a57d7ee`, which
adds the non-64-multiple Compare-tail safety fixes to that implementation.

Key5 is selected only when:

- the index has at least 1024 elements and remains resident in UB;
- one ownership range covers at most one quarter of the logical axis;
- filter scratch preserves the inner tile and at least half of the axis tile.

The packed mask is scanned from low to high, preserving source order and the
rounding order of duplicate updates.

## B4 result

Proxy: `outer=1, axis=2048, inner=128, Q=4096`, `blockDim=40`.

| dtype | Control key1 (`c252aa1`) | Candidate key5 (`3d5924b`) | Change |
| --- | ---: | ---: | ---: |
| INT8 | 100.880 us | 78.880 us | -21.81% |
| FP16 | 54.600 us | 32.740 us | -40.04% |

All values are selected-kernel `msprof op` Task durations on the same Ascend
910B4 at 1650 MHz, with five profiler warmups.

Mean per-core attribution:

| dtype | Path | Scalar | Vector | MTE2 |
| --- | --- | ---: | ---: | ---: |
| INT8 | key1 | 91.468 us | 5.706 us | 24.758 us |
| INT8 | key5 | 60.343 us | 5.940 us | 24.161 us |
| FP16 | key1 | 48.820 us | 2.224 us | 24.943 us |
| FP16 | key5 | 17.133 us | 2.527 us | 24.756 us |

MTE2 is unchanged and Vector rises by less than 0.4 us; the Task reduction is
the eliminated Scalar index classification, as intended.

## Correctness and package

- CANN 8.5.0 / GCC 10.3 build passed.
- Repository device matrix: 30/30 passed.
- Large repeated-index INT8 and FP16 checks passed against CPU `index_add`.
- Non-repeat-aligned resident-index checks passed for INT8 `Q=1025` and FP16
  `Q=4095` on 910B4.
- `5463643` reserves the complete 64-element Compare tail in UB.  `a57d7ee`
  separately limits `DataCopyPad` to the final 32-byte DMA block; asking MTE2
  to append the full 63-INT32 tail for `Q=1025` was reproduced as an illegal
  MTE configuration and is not present in the final package.
- Package: `index-add-key5-resident-vector-filter-a57d7ee-b4.zip`.
- SHA-256:
  `0c3e51b88ef17e09d3d9189d6d1bac8d2dddb82a27aa4f8e3f97a00341ed25be`.

The package also contains the already B4-validated key3 vector filter and key4
packed-source fast path inherited from its parent. Use
`index-add-key3-key4-physical-fastpaths-bdafbcd-b4.zip` as the exact OJ control
when attribution budget permits.

Profile roots:

- `four-ops-b4-profiles/index-resident-vfilter-3d5924b-int8-q4096`
- `four-ops-b4-profiles/index-control-c252-key1-int8-q4096`
- `four-ops-b4-profiles/index-resident-vfilter-3d5924b-fp16-q4096`
- `four-ops-b4-profiles/index-control-c252-key1-fp16-q4096`
