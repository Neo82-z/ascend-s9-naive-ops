# Greater v6 scalar INNER_RUN invalid package record

> **Invalid for performance attribution.**  The archive submitted for this
> run was later audited and found to contain the older `ec591f2` Host/Device
> sources, despite being named as a v6 package.  It did **not** contain
> `CompareScalar` or the INNER_RUN tile cap from `a1efd1c`.  Keep the numbers
> below only as packaging-incident history; do not use them to evaluate
> `a1efd1c`.

This run was originally attributed to `a1efd1c`, but that attribution was
wrong.  The downloaded archive matched the older `ec591f2` implementation.
The first verified package containing the `a1efd1c` implementation is now
recorded as `v7-2d-inner-run-compare-scalar`.

All five hidden official cases passed correctness.

| Case | v5 (us) | v6 (us) | Delta (us) | Change |
| --- | ---: | ---: | ---: | ---: |
| Case1 | 5.472 | 4.050 | -1.422 | -25.99% |
| Case2 | 1346.500 | 1427.760 | +81.260 | +6.04% |
| Case3 | 77.748 | 80.240 | +2.492 | +3.20% |
| Case4 | 79.568 | 74.220 | -5.348 | -6.72% |
| Case5 | 204.112 | 195.730 | -8.382 | -4.11% |
| **sum** | **1713.400** | **1782.000** | **+68.600** | **+4.00%** |

These figures prove only that the organizer accepted that particular archive.
Because its content was not the intended implementation, the apparent
regression is not an optimization result.  The incident established the rule
that staged source, embedded run source, and Git commit must be compared before
submission.
