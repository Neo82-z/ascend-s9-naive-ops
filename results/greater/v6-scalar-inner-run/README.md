# Greater v6 scalar INNER_RUN official result

This record corresponds to the `a1efd1c` candidate.  It caps key 9's aligned
compute length to the real inner run and uses `CompareScalar` for FP16/FP32
scalar-contiguous inner-run paths.

All five hidden official cases passed correctness.

| Case | v5 (us) | v6 (us) | Delta (us) | Change |
| --- | ---: | ---: | ---: | ---: |
| Case1 | 5.472 | 4.050 | -1.422 | -25.99% |
| Case2 | 1346.500 | 1427.760 | +81.260 | +6.04% |
| Case3 | 77.748 | 80.240 | +2.492 | +3.20% |
| Case4 | 79.568 | 74.220 | -5.348 | -6.72% |
| Case5 | 204.112 | 195.730 | -8.382 | -4.11% |
| **sum** | **1713.400** | **1782.000** | **+68.600** | **+4.00%** |

The result does not prove that hidden Case2 uses, or does not use, key 9.  It
only proves that the complete v6 candidate regressed the hidden aggregate,
with Case2 accounting for more than the net regression.  The next step is the
synthetic but attributable pipeline suite documented in
`operators/greater/notes/pipeline-ab-plan.md`; double buffering remains gated
on those profiles.
