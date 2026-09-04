# IndexAdd B4 physical fast paths (2026-09-04)

## Release candidate

Branch `codex/index-add-physical-fastpaths-20260904` combines two orthogonal
executor changes on the `c252aa1` control:

- physical key3: streamed-index Vector mask classification (`ebe25d4`);
- physical key4: bounded contiguous source batches with optional UB repack
  (`5a175cf` + `3a8b648`).

The combined source at `bdafbcd` builds with CANN 8.5.0 and GCC 10.3, passes
the 30/30 repository device matrix, and passes large repeated-index checks for
both optimized executor families. The combined key3 proxy reproduces the
standalone result (`330.000 us` versus standalone `329.420 us`).

The two changes should still be submitted separately first when OJ budget
allows, because separate packages identify which hidden large Case reaches
key3 or key4. The combined package is the production follow-up after that
attribution.

## B4 structural signals

| Executor | Representative B4 Task change | Physical cause |
| --- | ---: | --- |
| key3 INT8 vector filter | `530.520 -> 329.420 us` (-37.91%) | Scalar classification window reduced by 55.25% |
| key3 INT8 small-axis control (`axis=64`) | `468.900 -> 282.780 us` (-39.69%) | destination ownership remains sparse across 40 AIVs |
| key4 INT32 aligned source | `2036.700 -> 1416.460 us` (-30.45%) | MTE2 window reduced by 48.36%; active bandwidth nearly doubled |
| key4 FP16 aligned source | `2048.600 -> 1406.760 us` (-31.33%) | same MTE2 signature |
| key4 INT32 unaligned source | `2837.400 -> 1820.140 us` (-35.85%) | MTE2 saving exceeds the added UB Gather cost |

The unaligned case is important for the ISA cost model. Mean Vector time rises
from `164.579` to `202.302 us` because UB repack consumes PIPE_V, but MTE2 falls
from `2421.294` to `1162.144 us`. UB rearrangement is profitable here because
it buys a much larger reduction in the transport critical path; it is not
treated as a free copy.

## Packages

All packages were created by `scripts/zip_op.sh`, which extracts the `.run`
and compares its embedded kernel source with the public source.

| Package | SHA-256 |
| --- | --- |
| `index-add-key3-vector-filter-ebe25d4-b4.zip` | `7858354b04ffd52d8453faa344492cec5bb9f18701b625bbaebd9cfa65123fa9` |
| `index-add-key4-packed-source-3a8b648-b4.zip` | `7db9bf51a3c5235013b282cdea9ea59302eaee961b99329d49264ad103014d97` |
| `index-add-key3-key4-physical-fastpaths-bdafbcd-b4.zip` | `c2837b6efa3a81a1e54179b14d04e6dac46849df3f8395a331c84a915eb28e2e` |

The 512-byte phase-rounding follow-up `9fd5ee8` improved one proxy by only
2.57% over the packed-source candidate and is intentionally excluded.

A 32 KiB streamed-index chunk (`888edcb`) changed the second key3 INT8 proxy
from `329.420` to `327.040 us` (`-0.72%`). Halving the chunk count does not
materially shorten the remaining critical path, so the production planner
keeps the established 16 KiB chunk rather than spending additional UB on a
sub-threshold result.
