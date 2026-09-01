# Key10 cross-outer promotion (B1)

Date: 2026-09-01. Base: `c582991371e1`. Candidate tip:
`02bba99` (`a125e2e` followed by the reused-SELF-only restriction).

## Why this experiment exists

OJ Probe D established the hidden Case2 physical family as INT32 key10:
reused SELF, contiguous changing OTHER, and nonzero `otherRowStep`. Key10 is
not one executor: its full-period leaf pipelines changing rectangles across
periods, while its multi-batch leaf ping-pongs batches inside one period.

The Host previously treated a legal key10/11 pipeline as a terminal choice.
`LowerLayout()` only considered cross-outer promotion for generic, compact,
and resident base keys. Consequently a layout could satisfy both key10 and
the existing `ShouldUseCrossOuterReuse()` legality/cost test but never reach
key27. This is a candidate-generation omission, not a relaxed legality gate.

## Change

Add `INNER_RUN_REUSED_SELF_PIPELINE` to `hasCrossOuterBaseKey`. The existing
key27 checks are unchanged: INT32 exact path, one segment, at most two batches
per period, one legal cross axis, adequate per-batch bytes/parallelism, direct
Vector count alignment, and at least 25% net physical-block reduction.

The first candidate also admitted key11. A symmetric B1 A/B did not support
that extension, so the final tip keeps reused OTHER on its established key11
schedule.

## B1 mechanism A/B

Builds used CANN/ops 8.5.0, Python 3.9, 40 AIV-capable Ascend910B1, automatic
INT32 tile selection, row batching, Max/EQ, and UB-flat exact compare. Values
below are medians of 50 post-warmup NPU task-event samples. They include a
large fixed event/framework component and therefore prove only same-machine
direction, not OJ microseconds.

| Shape / purpose | Base | Candidate | Delta | Correct |
|---|---:|---:|---:|---:|
| `(2024,1,1,256)` vs `(1,1,30,256)`, key10 plus legal cross-outer | 5905.41 us | 4111.81 us | **-30.37%** | yes |
| `(80,1,256)` vs `(80,30,256)`, key10 without cross-outer axis | 2726.16 us | 2598.13 us | -4.70%* | yes |
| `(1,1,30,256)` vs `(2024,1,1,256)`, experimental key11 promotion | 3341.44 us | 3419.86 us | **+2.35%** | yes |

`*` The non-cross control was not interleaved and B1 changed state during the
run; it is evidence of no observed regression, not an attributable gain.

The key11 result caused the follow-up restriction commit. The final
reused-SELF-only build passed the complete device matrix, 335/335, before the
two new run256 controls were added to the source matrix.

## Interpretation and OJ boundary

This experiment proves that key10 can hide a substantially better physical
schedule when the changing period is invariant across an outer axis. It does
not prove that hidden Case2 owns such an axis. The production candidate is
safe by construction because promotion still requires the existing key27
legality and cost test; shapes without that geometry retain key10.

An OJ improvement would mean the hidden layout has the omitted cross-outer
structure. A flat OJ result would close this scheduler hypothesis and return
the next optimization to the two key10 leaves (full-period versus multi-batch),
especially reused-row prefetch and the single-buffered output/scratch lifetime.

## B4 confirmation after Probe E

Date: 2026-09-02. Production/probe base: `a4a0827`. Candidate source tip:
`dbceed7` (the production Host change is `72d23d7`; later commits add only
correctness/evidence cases).

Probe E returned Case2 `413.45 us` and total `732.39 us`. Compared with the
key10-family probe, its full-period-only repetition produced no positive delay
signal, so the hidden call is dominated by key10's multi-batch leaf.

Before retesting cross-outer promotion, four key10-local alternatives were
closed on the same Ascend910B4/CANN 8.5.0 machine and the same run1024 proxy:

| Candidate | B4 Task median | Baseline | Decision |
|---|---:|---:|---|
| production key10 multi | `21.980 us` | — | reference |
| switch to larger single-buffer epochs (`7174887`) | `21.760 us` | `21.980 us` | reject: only about 1% |
| alias zero tensor to dead changing input (`a57272f`) | `22.460 us` | `21.980 us` | reject: `+2.18%` |
| one-block contiguous batch transport (`623255a`) | `22.980 us` | `21.980 us` | reject: `+4.55%` |
| 256-byte changing-queue phase shift (`69558f7`) | `22.420 us` | `21.980 us` | reject: `+2.00%` |

An earlier one-repeat zero-source attempt (`4e74e56`) is invalid: count-mode
VSEL still advanced beyond the shortened source and raised a Vector UB
out-of-bounds exception. It must never be packaged.

The cross-outer candidate was then measured with the legal key10+cross-axis
shape `(2024,1,1,256)` vs `(1,1,30,256)`. Each entry is the median of 50
post-warmup Greater task-event samples; order was baseline/candidate twice.

| Pair | Baseline | Candidate | Delta | Correct |
|---|---:|---:|---:|---|
| 1 | `13199.27 us` | `11672.34 us` | **-11.57%** | yes |
| 2 | `13266.98 us` | `11694.32 us` | **-11.85%** | yes |

This is the first B4 result in this round that clears the structural 8% gate.
It confirms that key10 legality must not terminate candidate generation when
the unchanged key27 legality/cost checks also pass.

The platform SSH endpoint reset while the final single-launch route profile
was running and subsequently timed out. Therefore the 455-case package gate
and submission archive were not completed in this session. The next B4 run
must still confirm the profiled suffix is `_27`, pass the complete matrix, and
package with route mask 0 and the key10 full-period probe disabled.
