# Bidirectional hierarchical broadcast reuse on B1

Date: 2026-09-02.  Branch: `codex/greater-article-fr-l2`.

## Question

Greater is semantically and route-symmetric when `self` and `other` are
exchanged, but that does not prove that either schedule fully exploits a shape
such as:

```text
axis state:  VB | BV | VV
self:        [A,  1, C, R]
other:       [1,  B, C, R]
output:      [A,  B, C, R]
```

The inner `BV` period naturally selects reused-SELF key10.  Across the higher
`VB` axis, however, the changing OTHER panel is invariant.  A hierarchical
schedule can interchange the outer and batch loops and reuse that panel.  The
mirror shape should perform the same transformation through reused-OTHER
key28.

This is a legitimate structural hypothesis because it changes physical MTE2
work by tens of percent, unlike a small control or `TPipe` cleanup.

## Code audit

The mechanism is not absent.  `ShouldUseCrossOuterReuse` detects exactly one
opposite-reuse axis above `periodAxis`, checks the batch count and a physical
block-reduction threshold, and selects key27 or key28.  The Device builds the
same plan for either `OperandSide` and partitions Cartesian `(period, outer)`
cells across AIVs.

The audit did find a real routing hole: resident/pipelined base keys 25/26 could
hide an otherwise legal cross-outer candidate.  Commit `ac8e8cd` admits those
base keys to the same key27/28 legality check.  This made complete-panel proxy
shapes reach the intended executor in both directions.

Thus the current problem is no longer "the compiler cannot see bidirectional
reuse".  It can see and execute it.  The problem is that the present loop
interchange has an incomplete cost model and loses an important baseline
schedule.

## Symmetric B1 result

All values below are a 30-launch task aggregate from the fixed test harness;
all accuracy checks passed.

| Shape / direction | Baseline | Hierarchical candidate | Result |
|---|---:|---:|---:|
| single-period reused SELF, key10 -> key27 | 741--743 us | 788--795 us | about 6--7% slower |
| complete panel reused SELF, key25 -> key27 | 1464--1476 us | 1505--1511 us | about 2.3% slower |
| complete panel reused OTHER, key26 -> key28 | 1455--1459 us | 1524--1527 us | about 4.6% slower |

The OTHER mirror is especially important: it rules out a SELF-only alias,
address, or comparison-order defect.  Both directions are symmetrically losing
to the existing resident pipeline.

## Dynamic instruction account

Deep profiling compared the complete-panel key25 baseline with key27, without
the unsafe retained-row combination:

| Per-AIV metric | key25 | key27 | Interpretation |
|---|---:|---:|---|
| Task | 54.56 us | 62.02 us | candidate is 13.7% slower under profiling |
| GM -> UB bytes | 1924.375 KiB | 432.375 KiB | logical read traffic falls 77.5% |
| MTE2 instructions | 47 | 56 | fewer bytes become more commands |
| MTE3 instructions | 45 | 49 | output is also more fragmented |
| MTE2 active time | 22.81 us | 12.47 us | read-side saving is real |
| MTE3 active time | 8.33 us | 11.55 us | write side becomes slower |
| Vector time | 26.93 us | 26.46 us | compute is unchanged |
| Scalar time | 21.58 us | 23.14 us | address/control work grows |
| Scalar Vector-stall | 22.07 us | 27.80 us | event graph worsens |
| Vector wait ratio | 0.291 | 0.325 | more time is dependency-bound |
| mean L2 read hit | 87.54% | 45.61% | baseline re-reads are already warm on B1 |

The L2 mean includes core-to-core variation and should not be treated as a
precise global hit ratio.  It is sufficient, together with the MTE2 active
time, to show that the baseline's repeated changing-panel reads are much
cheaper than their logical GM byte count suggests.

## Structural finding

The current key27/28 transformation optimizes the wrong scalar objective:

```text
old logical reads:  O * (P + 1)
new logical reads:  P + O * K
```

That calculation ignores where output is written.  Cartesian cell partitioning
keeps one changing batch resident, then visits several outer coordinates.  Two
successive output rectangles are separated by
`rowsPerOuter * runElements`; in the complete-panel proxy that is roughly
11.8 MiB.  The candidate therefore trades L2-hot input re-reads for sparse
MTE3, extra MTE commands, and a longer event dependency chain.  On B1 this is a
net loss even after removing 77.5% of the nominal GM-to-UB bytes.

This is the central result of the investigation:

> Operand symmetry is implemented.  Hierarchical reuse is visible.  The
> schedule is symmetrically suboptimal because its admission model ignores
> output locality and the cache-warmed cost of the schedule it replaces.

It also explains why merely raising the old `batchesPerPeriod <= 2` cap cannot
solve hidden Case2.  Caps 2/4/8/16 were exercised on B1; reaching key27 did not
make the hierarchical proxies faster.

## Failed combined experiment and safety lesson

Commit `1cb3923` tried to combine three properties: a resident changing batch,
retained per-core reused rows, and prefetch of the next changing batch.  It
failed immediately on B1 with a VEC UB-address-out-of-bounds exception.  Both
`batchRows=8` and `batchRows=4` failed in the same key27 PC region.  No
performance conclusion may be drawn from this build.  Commit `0b48f0a` reverts
it.

The failure proves that the Host byte estimate does not yet model the complete
queue/local-tensor lifetime graph.  Any future resident plus pipelined schedule
must first use a single exact ResourcePlan for Host admission and Device buffer
construction.

## Relation to hidden Case2 and the 200 us target

OJ probes establish hidden Case2 as INT32 physical key10, multi-batch,
direct-strided, with a substantial interior.  H1's eight additional complete
compute chains add about 249 us to Case2, so one original direct compute chain
accounts for only about 31 us in aggregate.  A 200 us reduction cannot come
from replacing Max/EQ/Select/Cast alone.

The tested hierarchical schedule also cannot be promoted as the missing 200 us:

- key10-to-key27 routing did not move OJ Case2;
- B1 hierarchical proxies are slower in both operand directions;
- the route's large logical read saving is not on the measured critical path.

Reaching the target requires a schedule that removes transactions and waits
without destroying output locality.  This is a stronger requirement than
"recognize one more broadcast axis".

## Next admissible design

Do not add another unrestricted key27 cap.  Model a bounded outer group `G` and
admit a candidate only when all of these improve together:

1. expected baseline L2 reuse is charged at a warm-read cost rather than HBM
   byte cost;
2. MTE2 command count, not only byte count, decreases;
3. output address span and MTE3 command count remain close to the baseline;
4. work units still occupy all AIVs;
5. the exact ResourcePlan proves every resident/dequeued tensor lifetime.

A useful search family is small outer-group tiling (`G=2` or `G=4`): reload a
changing batch for each group, but keep output scatter bounded.  It should be
benchmarked against key25 and key26 in both directions.  The acceptance gate is
not nominal GM-byte reduction; it is at least 10% Task improvement with fewer
MTE commands and no worse MTE3 active window.  Otherwise the current resident
pipeline remains the correct B1 schedule.

## Follow-up: bounded output-local grouping succeeds

Commit `7077ff1` implemented the `G=2` form above, and `747663e` admitted the
strict reused-OTHER mirror. Unlike the rejected Cartesian executor, it owns a
small adjacent outer group and stores a complete group output panel in final
GM order. It therefore combines two properties the old key27/key28 schedule
never achieved together:

```text
changing batch: load once, consume twice
output panel:   contiguous in UB and GM, write once
```

On the direct 39.3M-output B1 proxy, key10 -> key27 improved from
237--241 us to 76.70 us, while key11 -> key28 improved from 237--240 us to
78.46 us. Both directions passed order reversal. The final build passed the
complete 459/459 correctness matrix.

The dynamic account is also the inverse of the old failure signature:

- GM -> UB fell 158,866 -> 81,938 KiB;
- MTE2 instructions fell 5,248 -> 2,656;
- MTE3 instructions fell 3,888 -> 688 while output bytes stayed 38,400 KiB;
- MTE2 active time fell about 180 -> 21 us and MTE3 about 27--31 -> 6.7 us;
- Scalar active time fell about 36--38 -> 24--25 us;
- Vector work remained on the critical path at roughly 44--45 us.

This supersedes only the earlier conclusion that the *tested unrestricted*
loop interchange was unsuitable. Hierarchical reuse itself was not the error;
optimizing input locality without simultaneously preserving output locality
was. The cost model must price bytes, command count, cache role, output span,
event dependencies and occupancy together.

Commit `351c112` extends the same principle to `G=4` without retaining a full
four-row output period. It holds only `G x batch` output and uses one bounded
2-D MTE3 per batch. SELF/OTHER medians reached 70.94/73.10 us, another
7.5%/6.8% improvement over `G=2`, with 459/459 correctness. The trade is
explicit: MTE2 falls 2,656 -> 1,376 instructions while MTE3 rises
688 -> 1,008; unchanged 38,400 KiB output and a roughly 7.2 us MTE3 window
make the exchange profitable. This is the desired cost-model behavior: no
individual byte or command counter is treated as the objective in isolation.
