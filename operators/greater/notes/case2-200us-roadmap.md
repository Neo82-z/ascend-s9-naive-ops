# Greater hidden Case2: 200 us structural roadmap

## Target and stopping rule

The current OJ result is 347.17 us. Reaching 200 us requires another 147.17 us
or 42.4%. The other four cases currently total 324.04 us, so Case2 at 200 us
would produce about 524.04 us overall. Matching the current 508.55 us leader
with the other cases unchanged requires Case2 near 184.51 us.

The direct INT32 compute chain accounts for only about 31 us of the hidden
work. Failed high-level API variants therefore close only those exact variants;
they do not close Case2. Case2 may be frozen only after requested-byte,
transaction-count and measured-bandwidth lower bounds rule out the target.

## Established identity

```text
INT32
  -> physical key10
  -> reused SELF / changing OTHER
  -> multi-batch
  -> direct-strided full compute chain
  -> substantial strict interior
```

The cache-role candidate reduced Case2 by 67.69 us without changing MTE2,
MTE3 or Vector work. Remaining large gains must either improve changing-input
transaction efficiency or remove repeated changing-input transfers.

## Experiment 1: input-only contiguous transport after cache-role split

The historical `623255a` experiment changed both sides of the transport:

- changing input used `AllocCompactRows()`;
- output changed from `CopyStridedRows()` to contiguous `Copy()`.

It was measured before the changing-input cache-role split and regressed by
4.55% on B4. That result does not isolate input transaction shape and does not
answer whether a contiguous changing-input request is profitable under
`CACHE_MODE_DISABLE`.

The new A/B must preserve output and UB layout:

- A: current 2-D `DataCopyPad`, changing input cache disabled;
- B: only when source and destination gaps are both zero, express the same
  changing-input bytes as one contiguous MTE2 request;
- retain current `CopyStridedRows()` MTE3, queue depths, output/scratch alias,
  compute chain, batch rows, tile, blockDim and Host route.

Eligibility is strict:

```text
segmentOffset == 0
validLength == tileElements
runElements == tileElements
changingRowStep == tileElements
```

First test on B1. Accept only if MTE2 command geometry changes as intended,
requested bytes and Vector work remain equal, and long direct key10 improves
by at least 10% in both A/B orders. A smaller result is useful attribution but
cannot materially advance the 200 us target.

### B1 result: rejected

The same-commit A/B was built on physical Ascend 910B1 with CANN/OPS 8.5.0.
Host libraries and four non-INT32 kernel objects were byte-identical; only the
INT32 kernel object differed. The candidate passed the base INT32 correctness
matrix, 67/67. Strict msprof runs used the official `Mul -> Greater` wrapper,
selected only the Greater kernel, and reported the fixed 1850 MHz AIV clock.

| Order sample | A: 2-D zero-gap MTE2 (us) | B: contiguous MTE2 (us) |
| --- | ---: | ---: |
| first medians | 119.740 | 118.740 |
| reverse-order medians | 118.420 | 119.520 |

The first pairing was only -0.84%; the reverse pairing made B +0.93% slower.
Vector active time was identical at 46.108 us in the first pairing. MTE2 active
time moved from 89.293 to 87.301 us there, but the change did not survive the
reversed order (A 88.670 us, B 88.537 us). A zero-gap 2-D `DataCopyPad`
therefore already lowers close to the useful transaction shape on B1; changing
only the API expression does not remove enough physical work.

This exact candidate is closed and must not be promoted to B4 or OJ. Its
implementation remains behind an OFF-by-default experiment flag so the
negative result is reproducible. The next experiment must reduce transfer
count or reuse distance across batches/outers, not merely re-encode an equal
byte range.

## Experiment 2: generalized cross-outer multi-batch residency

Physical key10 proves the current router did not select the narrow key27
executor. It does not prove that axes above the key10 period contain no
opposite-side reuse. A layout of the form

```text
VB | BV | VV
```

can remain key10 when the existing key27 admission rejects more than two
batches per period. The current order reuses SELF across the inner `BV` period
but may reload an OTHER panel across the higher `VB` axis.

The structural candidate keeps one changing batch resident and interchanges
the loops:

```text
for changing_batch:
    load changing batch once
    for outer in outer_group:
        load reused SELF row
        direct-strided compare
        store output rectangle
```

For outer count `O`, period rows `P`, `K = ceil(P / batchRows)` and enough
outer groups `G` to retain core occupancy, compare the MTE2 row-block models:

```text
current: O * (P + 1)
candidate: G * P + O * K
```

Implement and validate it on a B1 proxy that remains on the current key10
fallback with `K >= 3`, direct compute and 300--450 us baseline Task. Promote
to B4 only if it deletes at least 40% of modeled/dynamic MTE2 row blocks and
improves B1 Task by at least 25% in repeated order-balanced A/B.

### B1 result: accepted as a B4 finalist

The first unrestricted key27 loop interchange is still rejected: it reduced
logical input bytes but fragmented both MTE2 and MTE3 and made Task slower.
The accepted implementation is a different schedule. It groups two adjacent
outer coordinates, retains their complete output panel in final
`(outer,row,column)` order, reuses each changing batch across both rows, then
issues one contiguous MTE3 for the group. Host admission requires one segment,
one unique period, direct INT32 legality, full AIV occupancy, an exact UB
budget, no increase in compute-batch count, and at least 25% modeled command
reduction. Production `group=1` remains unchanged.

Order-balanced physical B1 results for the 39,321,600-output direct proxy:

| Direction | A first (us) | B (us) | A after B (us) | B vs nearest A |
| --- | ---: | ---: | ---: | ---: |
| reused SELF, key10 -> key27 | 240.72 | 76.70 | 237.28 | about -68% |
| reused OTHER, key11 -> key28 | 236.80 | 78.46 | 239.72 | about -67% |

The 48-AIV Memory account explains the improvement:

| Metric | A | B (`G=2`) | Change |
| --- | ---: | ---: | ---: |
| GM -> UB data | 158,866 KiB | 81,938 KiB | -48.4% |
| UB -> GM data | 38,400 KiB | 38,400 KiB | unchanged |
| MTE2 instructions | 5,248 | 2,656 | -49.4% |
| MTE3 instructions | 3,888 | 688 | -82.3% |
| SELF Vector active mean | 46.108 us | 44.344 us | effectively preserved |

The result passed the complete Greater matrix, 459/459, including the two
operand directions and tail/multiperiod controls. It is not a CacheHint-only
variant: the schedule changes the nominal changing panel from a one-consumer
stream into a two-consumer resident object, so key27/key28 correctly retain
normal cache policy. The output byte count is identical; the large gain comes
from deleting repeated reads and almost all per-batch output commands while
preserving bounded output locality.

`G=4` with a complete output panel does not fit the exact 184 KiB UB budget at
this width. Commit `351c112` therefore retains only a `4 x batch` output panel
and emits one bounded 2-D MTE3 per batch. This separate schedule passed the
complete 459/459 matrix and improved the same B1 proxy again:

| Direction | `G=2` Task | `G=4` Task | Delta |
| --- | ---: | ---: | ---: |
| reused SELF | 76.70 us | 70.94 us | -7.5% |
| reused OTHER | 78.46 us | 73.10 us | -6.8% |

Across 48 AIVs, `G=4` reduced GM -> UB from 81,938 to 43,538 KiB and
MTE2 instructions from 2,656 to 1,376. MTE3 instructions increased from 688
to 1,008 because output is written once per batch rather than once per period,
but UB -> GM bytes remained exactly 38,400 KiB and MTE3 active time remained
about 7.2 us. The full critical path therefore improved despite one local
metric increasing. `G=2` and `G=4` should both be packaged: their exact UB
admission domains differ, and the hidden Case2 geometry is not known.

## B1-first, B4-gate workflow

Use B1 for implementation, correctness, compiler artifacts, dynamic instruction
accounts and parameter search. Absolute B1/B4 time is not compared directly:
B1 has 48 AIV and 192 MiB L2; B4 has 40 AIV and 96 MiB L2. Normalize by
requested bytes, MTE instructions, vector blocks and per-core work.

B4 is reserved for finalists. Its minimum gate is:

1. direct-long key10;
2. materialized-long key10;
3. key11 operand mirror;
4. short and full-period controls;
5. order-balanced `A -> B -> B -> A`;
6. unchanged correctness and expected dynamic signature;
7. clean isolated 457/457 package build.

This workflow closes individual hypotheses quickly while preserving the only
remaining route to a 100+ us improvement: delete physical transfers rather
than further shortening the already-small compute chain.
