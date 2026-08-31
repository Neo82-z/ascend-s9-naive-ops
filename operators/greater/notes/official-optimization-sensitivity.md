# Official optimization sensitivity

This record treats Git history as a weakly supervised performance database. It
does not infer hidden shapes from latency. It asks the narrower question:
which official workload responds to each structural transformation?

The reusable data is in
[`data/official-optimization-sensitivity.csv`](data/official-optimization-sensitivity.csv).
The invalid v6 package is intentionally excluded because its embedded Host and
Device sources did not match the intended implementation.

> 2026-08-31 update: the CSV now also contains the late production submissions
> through the three identical-`ca3691b` samples.  Their fast/slow runtime-state
> separation and the full end-to-end interpretation are summarized in
> [`../RETROSPECTIVE.md`](../RETROSPECTIVE.md).  The sections below retain their
> original purpose: controlled hidden dtype/key identity, especially Case5.

## Stable Case5 fingerprint

From the first complete v2 submission to the audited UB-Broadcast checkpoint:

- Case2 changes from `151168.4105 us` to `429.299 us` (`-99.716%`);
- Case5 changes from `196.154 us` to `195.664 us` (`-0.250%`).

The intermediate results tell the same story. Key8, the exact-INT32/2D
INNER_RUN era, period tiling, key14--19, dynamic INT32 batching, six-stage
Max/EQ and UB Broadcast all move Case2 or Case3 by large factors while Case5
stays in the approximate `193--204 us` band. Small changes inside that band
must be treated as OJ-order and environment drift unless a controlled probe
produces a much larger response.

The v5 to v7 change must not be labelled as isolated INT32 vectorization: tile
cap, real compute length and CompareScalar coexist. Cleaner identity evidence
comes from the later controlled probes:

| Probe | Case2 response | Case5 response | Conclusion |
| --- | ---: | ---: | --- |
| INT32 key9 cap 40 -> 4 | about `9.45x` | about `1.01x` | Case2 is INT32 key9; Case5 is not a substantial matching workload |
| repeat actual reused-self leaf | about `1.84x` | about `1.01x` | only Case2 contains the measured reused-self cost |
| INT32 key9 compute x4 | about `2.53x` | about `1.01x` | Case5 is insensitive to the INT32 key9 compute chain |

The supported conclusion is therefore stronger than “Case5 benefits less”:
Case5 has shown no material response to the INT32 + INNER_RUN optimization
family. An INT32 key9 workload with at most four cores or negligible compute
cannot be mathematically excluded, but it is no longer a useful leading
hypothesis.

## Dtype fingerprint

The first identity probe repeats the complete selected Device mainloop while
holding key, blockDim, partition, metadata and first execution unchanged:

| dtype | mainloop executions |
| --- | ---: |
| FP16 | 2 |
| FP32 | 3 |
| BF16 | 4 |
| INT8 | 5 |
| INT32 | 6 |

The design requires every pass to drain the same queues before the next pass;
each pass deterministically overwrites the same output. The complete device
correctness matrix is therefore a hard gate, not an assumed property.
Repeating the whole mainloop, rather than only Compare, makes the fingerprint
respond to compute-, MTE- and queue-dominated cases. Init and kernel launch
remain single, so the observed ratio is not expected to equal the repeat count
exactly; only a large, ordered response is used for identity.

The probe was diagnostic-only. The production tree no longer contains its
configuration or repeated execution. Every diagnostic package passed the
complete correctness matrix before OJ submission.

The EulerOS-built package at commit `900841d` produced the following OJ
response against the audited UB-Broadcast golden result:

| Case | Golden us | Diagnostic us | Ratio |
| --- | ---: | ---: | ---: |
| 1 | 4.150 | 4.3205 | 1.041x |
| 2 | 429.299 | 2410.348 | 5.615x |
| 3 | 54.721 | 148.803 | 2.719x |
| 4 | 74.151 | 149.483 | 2.016x |
| 5 | 195.664 | 260.535 | 1.332x |

Case2 is the INT32 positive control and validates the mechanism, but one mixed
submission cannot identify the other dtypes from nominal repeat ratios. Cache,
transport and fixed launch cost are not amplified equally.

The follow-up submissions therefore enabled one dtype at a time and repeated
the complete selected executor four times. They produced the decisive result:

| Enabled dtype | Case1 us | Case2 us | Case3 us | Case4 us | Case5 us | Identity result |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| FP16 | 6.756 | 445.860 | 58.612 | 80.068 | 202.120 | no material Case5 response |
| BF16 | 3.940 | 426.509 | 148.903 | 73.402 | 197.674 | Case3 is BF16 |
| FP32 | 5.420 | 446.140 | 58.696 | 79.548 | 296.968 | Case5 is FP32 |

Relative to the `195.664 us` golden Case5, the FP32 package adds
`101.304 us` (`+51.8%`), while the BF16 and FP16 packages remain in its normal
noise band. Case5 is therefore confirmed as FP32. This identifies dtype only;
it does not identify a tiling key or executor family.

## GENERAL reachability

The current operator receives dense contiguous tensors and Host tiling derives
strides from shapes. Under that contract every legal, non-empty broadcast has
at least one scalar-or-contiguous suffix: the innermost output axis whose
extent exceeds one. `BuildInnerRunMetadata` therefore classifies any layout
not already handled by dense, scalar or repeat paths as INNER_RUN.

The Host model now enforces this property by exhaustive enumeration through
rank four and randomized cursor checks through rank eight. No legal non-empty
dense broadcast selects key 4. Empty broadcasts may retain key 4 metadata, but
the Device returns before doing work because `totalElements == 0`.

This explains the apparent conflict with early results: `[2024,3000]` versus
`[3000]` did use key 4 before repeat and INNER_RUN classification existed. It
does not do so in the current tree. Key 4 remains a correctness fallback for a
future strided/layout extension, and its Device addressing now uses one initial
mixed-radix decode followed by an incremental cursor. That change must not be
credited to Case5 unless a later contract makes non-empty GENERAL reachable.

The next Case5 identity probe should therefore group existing FP32 fast-path
families (`dense/scalar/repeat`, `inner-run`, `materialized/cross-period`) rather
than testing key 4 or enumerating all key values.

The first family probe repeated only FP32 key9--11 executors four times. Case5
was `206.988 us`, versus `195.664 us` in the golden package and `296.968 us`
when every FP32 executor was repeated. Case1--4 also moved upward in the same
run, so the small Case5 increase is consistent with run-wide drift rather than
family amplification. FP32 INNER_RUN is excluded. The next probe replaces it
with one combined FP32 period family covering materialized keys 14--17 and
cross-scalar keys 18--19.

The period-family package then measured Case5 at `192.744 us`, slightly below
the golden value while the total changed from `757.985 us` to `759.265 us`.
There is no amplification: keys 14--19 are excluded. Together with the Host
reachability proof for key 4, only FP32 dense keys 0/1 and scalar/repeat keys
2/3/5--8 remain. The next binary probe targets exactly keys 0/1; it compares
the `BroadcastKey` template value rather than `MainloopKind::DENSE_TILES`, so
the retired GENERAL family cannot be included accidentally.

The dense-family probe is decisive. Case5 increased from the golden
`195.664 us` to `288.366 us`, an increase of `92.702 us` (`+47.38%`), while
Case1--4 stayed near their normal ranges. The package compared the compile-time
key directly and amplified only `CONTIGUOUS`/`ALIGNED_ONE_TILE`, so Case5 is
confirmed as FP32 key0/1. The scalar/repeat probe is cancelled: it would no
longer add identity information. The complete hidden-workload chain is now:

```text
Case5 = FP32
      = key0/1 dense
      != key9--11 INNER_RUN
      != key14--19 period
      != key4 GENERAL
      != key2/3/5--8 scalar or repeat
```

The final key0-only package measured Case5 at `308.226 us`, an increase of
`112.562 us` (`+57.53%`) over the golden result. Case1--4 remained in their
normal ranges. Case5 is therefore FP32 key0 (`CONTIGUOUS`), and key1
(`ALIGNED_ONE_TILE`) is excluded. The extra `19.860 us` over the combined
key0/1 probe is not an additive cost measurement: both packages execute the
same four key0 mainloops, while independent OJ runs and the removed key1 probe
change code layout and cache behavior.

The dtype/key identity phase is complete. Production removes the probe rather
than retaining an OFF configuration switch. Further Case5 work targets the
ordinary FP32 contiguous multi-tile executor; it must not reopen the eliminated
broadcast families or attribute this workload to GENERAL.

## FP32 key0 optimization baseline

The production key0 path uses a 4096-element FP32 tile. Every steady-state
tile issues two MTE2 copies, one native Compare/Select/Cast chain and one MTE3
copy. Its explicit UB allocation is approximately `52.5 KiB` per core:

```text
self + other queues       2 * 4096 * 4 B = 32 KiB
output queue                  4096 * 1 B =  4 KiB
mask buffer                ceil(4096/8) =  0.5 KiB
ones + select buffers      2 * 4096 * 2 B = 16 KiB
```

The first production experiment should therefore measure whether fixed issue
cost remains material before adding a new schedule. The `fp32-dense` profile
suite includes key1 and one-core tail controls plus 80/160-tile key0 shapes
whose blockDim remains 40 if a later candidate doubles the tile to 8192. It
also includes aligned and tail versions near 6.07 million elements.

An 8192-element single-buffer FP32 tile requires about `105 KiB`; 12288 needs
about `157.5 KiB`. Both are plausible on a 192 KiB platform, but the compiler
UB report remains authoritative. No tile increase is retained until the
profile shows a source-level issue bottleneck and an A/B keeps blockDim and
controls stable. Double buffering is considered only after that result,
because increasing queue depth alone does not create overlap.

The CANN 8.5 / Ascend 910B4 golden profile measured:

| Probe | Task us | Scalar us | MTE2 us | Vector us | MTE3 us | Core spread |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| key0, 80 tiles | 9.940 | 2.517 | 5.782 | 0.408 | 0.467 | 0.306 |
| key0, 160 tiles | 13.240 | 3.011 | 8.642 | 0.762 | 1.026 | 0.231 |
| key0, large aligned | 71.961 | 12.886 | 59.982 | 6.774 | 13.315 | 0.059 |
| key0, large + one element | 71.921 | 12.890 | 60.023 | 6.774 | 12.914 | 0.058 |

The large path is MTE2 dominated, while the aligned and one-element-tail
shapes are indistinguishable and already have balanced core work. The first
candidate therefore changes only full FP32 key0 tiles from `DataCopyPad` to
aligned `DataCopy` for both MTE2 inputs and the MTE3 output. The tail retains
the original padded copies, fixed compute length, partition and queue plan.
This experiment isolates copy-command overhead before considering a different
tile size or pipeline.

The candidate passed the installed-OPP identity gates and produced the
following five-repeat medians on the same CANN 8.5 / Ascend 910B4 setup:

| Probe | Golden us | Aligned-DMA us | Change |
| --- | ---: | ---: | ---: |
| key1 control | 4.260 | 4.260 | 0.00% |
| key0 one-core tail | 4.720 | 5.000 | +5.93% |
| key0, 80 tiles | 9.940 | 9.480 | -4.63% |
| key0, 160 tiles | 13.240 | 13.280 | +0.30% |
| key0, large aligned | 71.961 | 71.981 | +0.03% |
| key0, large + one element | 71.921 | 71.961 | +0.06% |

The apparent 80-tile improvement neither crosses the 8% retention gate nor
repeats at 160 tiles or the large shapes. Large-shape MTE2 also increased from
`59.982/60.023 us` to `60.506/60.375 us`, while Vector stayed exactly
`6.774 us`. Full-tile aligned `DataCopy` is therefore rejected and production
restores `DataCopyPad`. Copy-command selection is not a material source of the
FP32 key0 latency; future work must not repeat this candidate without new
code-generation evidence.

## FP32 8192-element single-buffer gate

The next and final high-level Case5 experiment changes only the Host-selected
FP32 `CONTIGUOUS` tile cap from 4096 to 8192 elements. Queue depth remains one;
partitioning, `DataCopyPad`, compute lowering, tail handling and tiling keys do
not change. Key1 eligibility deliberately retains its original 16 KiB input
limit, so an exact 8192-element candidate still measures the key0 executor
instead of silently switching families. The explicit 8192-element resource estimate is `105 KiB`, below a
192 KiB UB, but the CANN compiler report and device correctness remain hard
gates.

`report-greater-fp32-dense-tiles.py` mirrors Host flat partitioning and records
`totalTiles`, `activeCores`, min/max tiles per core and `tailFraction` for both
tile caps. `tailFraction` is the fraction of issued vector elements that lie
beyond logical per-core lengths; it measures fixed full-tile compute waste,
not the fraction of cores with a tail. For the 6,072,000-element proxy, 8192
halves aggregate tiles from 1519 to 760, keeps all 40 cores active, changes the
per-core range from 37--38 tiles to exactly 19, and leaves tail waste nearly
unchanged at about 2.47%.

The wall sweep distinguishes `steady-process` from
`fresh-process-first-launch`; it does not claim to flush hardware L2. The
profiling suite may additionally collect the official CANN 8.5 metric set
`PipeUtilization,Memory,L2Cache`. Raw Memory/L2 files are retained because
their exact columns are product-dependent. A local Task improvement of at
least 8% with stable controls is required before an OJ package. OJ Case5 must
also improve by at least 8%; otherwise production restores 4096 and freezes
the large-tile branch. A single local 4096 double-buffer comparison remains
authorized because it tests overlap rather than command granularity.

The completed same-session A/B rejected 8192: the two large probes improved
only 2.54% and 3.47%, while the unchanged key1 control moved 2.83%. Halving
the tile count therefore reduces issue overhead but does not materially move
the MTE2-dominated critical path. Production remains at 4096 elements and no
8192 OJ package is authorized.

## FP32 4096-element double-buffer gate

Double buffering is orthogonal to the rejected 8192 tile: it retains the
4096-element transfer granularity and gives both input queues plus the output
queue two slots. The Host partition, key0 identity, GM bytes and compute
lowering remain unchanged. The modeled UB footprint is 90,624 bytes (88.5
KiB), versus 53,760 bytes (52.5 KiB) for single buffering.

The candidate preloads one tile, then issues the next MTE2 before computing
and writing the current tile. A core enters this schedule only when it owns at
least three complete tiles; shorter key0 ranges execute the established serial
mainloop with the same compiled depth-2 resources. Queue dependencies remain
owned by `TQue`; this experiment adds no manual flag or barrier. Correctness,
compiler UB allocation and an instruction timeline are hard gates.

The same-session 4096-element A/B rejected this schedule. The 160-tile proxy
improved 6.41%, but the two large probes improved only 1.58% and 0.76%; the
80-tile proxy improved 2.16% and the one-tile tail regressed 1.73%. The key1
control moved -3.24%, so the large-shape result is not hidden by a control
regression. Depth-2 queues therefore do not create enough additional overlap
in this mainloop to justify their 88.5 KiB UB footprint.

No OJ package or 8192-element double-buffer follow-up is authorized. The
production kernel restores the 4096-element single-buffer mainloop. The
source-level UB estimator remains as reusable planning evidence, while the
rejected device policy and build option are removed to avoid dead production
configuration. High-level FP32 dense Case5 work is frozen at this point.
