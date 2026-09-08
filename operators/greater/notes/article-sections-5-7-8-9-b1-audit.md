# Scale article sections 5, 7, 8, and 9: Greater B1 audit

Date: 2026-09-02.  Source: Huawei's Scale optimization article,
[`02200223658291993472`](https://www.hiascend.com/developer/blog/details/02200223658291993472).
This audit applies the article's mechanisms to Greater; it does not assume that
a source-level resemblance implies the same cache or DMA behavior.

## Executive result

| Article section | Greater status | B1 decision |
|---|---|---|
| 5: cross-launch L2 F/R traversal | Mechanism reproduced; benefit requires an uninterrupted, fixed-address Greater sequence | Freeze for the official runner |
| 7: exact 192 KiB UB budget | Resource accounting exists, but Host legality and the actual `TPipe` lifetime graph are not yet one source of truth | Required engineering work |
| 8: `DataCopy`/`DataCopyPad` tail split | Already used where geometry permits; forcing contiguous transport regressed key10 | Keep conditional, do not globalize |
| 9: transferable principles | Geometry-based Host routing is strong; cache and resource cost models are incomplete | Extend the scheduler model |

The article's section 9 is a recap.  It does **not** prescribe moving `TPipe`
out of the kernel object.  `TPipe` externalization remains a separate compiler
A/B idea, not an unfinished article requirement.

## Section 5: cross-launch L2 traversal

The article alternates forward and reverse traversal using a workspace counter.
The mathematical result does not depend on the counter; only the access order
does.  That is a good correctness property, but it does not establish a legal
cross-launch state lifetime or a useful cache state in this runner.

On B1, a fixed-address Greater-only sequence did show the intended boundary
effect: the 30-launch task aggregate fell from about 10.142 ms to 8.328 ms,
roughly 18%.  Adding 216 MiB of cache pressure between launches removed the
benefit.  This is decisive because B1 has 192 MiB L2 and the official sequence
places an approximately 192 MiB Mul before Greater.  B4 has only 96 MiB L2, so
the same interference argument is stronger there.

There is a second, independent blocker: framework workspace is temporary space
for one operator invocation.  Reusing the same allocator address does not make
its contents a cross-launch persistence contract.  Greater therefore cannot
base production phase selection on `workspace[0]` without a runner-level or
framework-level persistent state source.

Decision: retain the experiment and evidence, but do not submit it as a
production optimization.  Reopen only if the runner explicitly guarantees
adjacent Greater launches at stable input addresses and provides legal phase
state, or if profiling proves that the intervening operator no longer evicts
the useful boundary.

## Section 7: exact UB budgeting

The article uses the full 192 KiB A2 UB and assigns depth two only to the input
and output that can overlap.  Greater follows the same broad rule, but its CANN
9 build has a stricter effective `TPipe` ceiling: the code reserves the upper
8 KiB for Level-2 helpers and admits queue/TBuf allocations only below 184 KiB.

Greater has both Host estimators and a Device `BuildResourcePlan`, but the
combined cross-outer retention plus prefetch experiment exposed the remaining
gap.  Commit `1cb3923` passed the Host-side estimate and compiled, yet failed on
B1 with a VEC UB-address-out-of-bounds exception.  Reducing `batchRows` from 8
to 4 produced the same key27 PC region and failure, so this was not simply
"total bytes too large".  It was a queue/local-tensor lifetime or slot contract
that the byte sum did not express.  Commit `0b48f0a` reverts the experiment.

The required fix is not another constant margin.  One `ResourcePlan` must drive
all four views:

1. Host admission and the static UB total;
2. Device `InitBuffer` offsets, depths, and sizes;
3. lifetime/alias groups, including which tensor remains dequeued while another
   slot is allocated;
4. a build-time or test-time reporter that asserts the exact same plan.

This is primarily a safety and architecture asset.  It is not expected to
produce the requested 200 us by itself.

## Section 8: `DataCopy` versus `DataCopyPad`

The article's asymmetric rule is applicable: input reads may be rounded up when
the allocation makes the over-read safe, while output writes must remain exact.
Aligned tails should use the simpler copy path; unaligned or strided rectangles
still require the extended form.

Greater already selects compact/contiguous paths for eligible executors and
keeps exact `DataCopyPad` geometry for row-pitched key10.  The direct key10
experiment in commit `623255a` changed both changing-input and output rectangles
to contiguous transport.  On the B4 proxy it moved 21.980 us to 22.980 us,
regressing 4.55%, and was reverted.  This closes a blanket conversion.

The lesson is narrower than "never use `DataCopy`": choose it only when the
entire schedule preserves spatial locality and reduces command/event cost.
The current key27/28 schedule removes many logical input bytes but increases
MTE command fragmentation and makes output writes sparse; its B1 result is
therefore negative despite using more compact transfers in eligible regions.

## Section 9: transferable principles

Greater already implements the article's two most reusable compiler ideas:

- Host-side shape lowering converts arbitrary broadcast shapes into a compact
  stride/run representation;
- specialized routes are admitted by dtype, stride, alignment, UB, DMA, and
  parallelism relationships rather than a hidden-shape table.

The missing part is a complete cost model.  Counting removed GM blocks is not
enough on B1.  Admission must also include expected L2 reuse of the baseline,
MTE2/MTE3 instruction count, output address span/order, queue events, and the
Scalar/Vector wait graph.  The bidirectional hierarchical experiment documents
the concrete counterexample in
[`bidirectional-hierarchical-reuse-b1.md`](bidirectional-hierarchical-reuse-b1.md).

## Production implications

- Keep cross-launch L2 F/R disabled under the current official runner.
- Do not depend on workspace contents across launches.
- Do not globally replace row-pitched `DataCopyPad` with contiguous copies.
- Treat exact UB planning as a prerequisite before combining resident tensors
  with deeper queue pipelines.
- Treat `TPipe` externalization as an independent, likely small compiler A/B;
  it is not the article's missing structural optimization.

