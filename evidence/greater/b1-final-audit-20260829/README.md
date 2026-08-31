# Greater B1 final audit and OJ candidate map (2026-08-29)

## 2026-08-31 attribution update

The timing values below remain valid historical observations, but the claim
that the single `7c782bc -> f525694` OJ comparison proves hidden Case2 selects
compact gather is no longer supported at high confidence.  Three submissions
of the exact same later commit, `ca3691b`, produced totals of `734.570`,
`770.268`, and `737.620 us`; its Case2 varied from `413.270/414.750 us` in the
fast state to `427.932 us` in the slow state.  This same-commit variation is
larger than the original `11.9805 us` Case2 delta attributed to `f525694`.

Consequently, the `f525694` result is retained as a positive OJ observation
and production checkpoint, but not as a physical-key identity proof.  The old
logical-key9/9B route evidence predates the later key20--30 routing tree.  A
current physical-key route census or same-state B4 A/B is required before
crediting hidden Case2 to key20, key21, key22, key23, key25, or key27.

This file closes the B1 optimization session and separates production-ready
commits from profiler-only or reverted experiments.

## Final repository state

- Work branch: `codex/cross-outer-balanced-b1`
- Pre-report source checkpoint: `3a8ed62`
- Last production implementation checkpoint: `f525694`
- Last retained profiler-tooling checkpoint: `2f1d2aa`
- The operator, host, CMake, build and submission-package files at `3a8ed62`
  are byte-identical to `f525694`. Everything after `f525694` is evidence,
  profiler support, or an experiment followed by its exact revert.
- The working tree contained no uncommitted tracked source. `.local-opp-key21/`
  and `artifacts/` are untracked build products and are deliberately excluded.

## OJ candidates

### Priority 1: `f525694`

`f525694` (`greater: chunk reciprocal index generation through existing UB`)
is the preferred single OJ submission.

- Exact CANN/ops 8.5.0 production build passed 441/441 public correctness.
- Adds no tiling key, TilingData field or UB allocation.
- Contains the earlier wide-tile chain (`3b16c0f + 2670811`) and the retained
  reuse-other UB phase optimization (`b319a4d`).
- B1, 40-core median Task:
  - period4/run100: 13.000 -> 10.040 us (-22.8%)
  - period30/run100: 13.440 -> 10.380 us (-22.8%)
  - period30/run300: 107.000 -> 98.980 us (-7.5%)

This is the largest newly validated gain in the current session. It optimizes
compact-gather index construction.  The exact `f525694` package was subsequently
built on Ascend 910B4 with EulerOS and CANN/910B ops 8.5.0, passed 441/441
public correctness, and produced the following official OJ result:

| Case | Task (us) |
|---|---:|
| Case1 | 4.0700 |
| Case2 | 417.3185 |
| Case3 | 56.9810 |
| Case4 | 74.3110 |
| Case5 | 198.6740 |
| Sum | 751.3545 |

Relative to the audited `7c782bc` OJ golden, Case2 improved from 429.2990 to
417.3185 us (-11.9805 us, -2.79%) while Case3--5 did not move uniformly in the
faster direction.  This is positive evidence that hidden Case2 selects the
compact-gather executor rather than a device-wide frequency shift.  `f525694`
is therefore the new OJ golden.  The result does not isolate the older
`b319a4d` contribution, but hidden Case2 is known to be reused-self whereas
that commit specializes reuse-other.

### Priority 2 / attribution: `b319a4d`

`b319a4d` (`greater: specialize resident reuse-other UB phase`) is safe to
submit independently when OJ attribution is more important than using the
largest combined candidate.

- Source-equivalent CANN/ops 8.5.0 build passed 441/441 public correctness.
- Changes only the reuse-other UB phase; no GM geometry, queue depth, tiling key
  or numerical lowering changes.
- B1 median Task improved 2.3%--5.5% over run640..1280.
- The strict run1024 counter case improved Task by 6.30%; total, bank-group and
  bank conflict fell 28.8%, 28.2% and 30.4% respectively.

This is the most causally proven new optimization, but known hidden Case2 was
classified as reused-self, so its Case2 hit probability is lower than its
clean B1 result suggests.

### Existing foundation / fallback: `2670811`

`2670811` (`greater: spend released int32 half row on wider tiles`) remains a
valid older submission checkpoint and is an ancestor of both candidates above.

- Its `3b16c0f + 2670811` chain passed 432/432 in the recorded B1 screening.
- Boundary proxies crossing the old 10752 cap improved 10.96%--24.91%.
- It has already served as the wide-tile production foundation. Submitting it
  again is useful only as a clean fallback or attribution baseline, not as a
  new optimization result.

### Correct but not recommended for OJ

- `d61d1c6`: 432/432, but only about 0.26%--0.96% B1 improvement; keep as a
  separate compiler experiment.
- `9a73ca9`: 432/432 compile-time reused-self specialization, but no completed
  performance A/B; do not consume an OJ attempt without B4 profiling.
- `2f1d2aa` and `3a8ed62`: artifact-equivalent to `f525694` for submission, but
  contain later audit history/tooling. Use the cleaner tested hash `f525694`.

## Required package parameter

At these exact commits, the package script still describes 10752 as its normal
maximum and rejects an explicit value of 12160. Pass `0`, not `12160`, to expose
the Host auto planner and preserve the validated 12160 candidate:

```bash
./scripts/package-greater-submission.sh \
  --case-dir /data/official-s9/case_910b/Greater \
  --commit f525694 \
  --expected-soc Ascend910B4 \
  --int32-tile-elements 0 \
  --destination /data/submissions/greater-f525694-b4
```

For strict attribution replace `f525694` with `b319a4d`. Build the final OJ
archive on the B4/CANN 8.5 environment; the present B1 can only provide a B1
acceptance package.

Recommended OJ order if two attempts are available:

1. `b319a4d` to measure the isolated UB-phase contribution.
2. `f525694` to measure the incremental compact-gather contribution.

If only one attempt is available, submit `f525694`.

## Physical audit results and reverts

### Contiguous row collapse

`936d0b4` improved small full-tile proxies by 6.8%--8.9%, but larger
resident-reuse workloads changed only -0.27%, +0.42% and -0.13%. It was
correctly reverted by `69977b2`. One 2-D API call is not one large physical
transaction, but flattening does not shorten the production critical path.

### UB conflict census

With 40 B1 AIVs, baseline resource counters were:

| shape | Task (us) | total conflict | bank-group | bank |
|---|---:|---:|---:|---:|
| run100 | 35.320 | 0.072046 | 0.010019 | 0.062028 |
| run512 | 55.500 | 0.173167 | 0.136546 | 0.036621 |
| run1024 | 128.240 | 0.155747 | 0.121359 | 0.034388 |

Medium aligned resident-reused-self shapes therefore have a real bank-group
issue. This does not justify blanket padding: the historical +256-byte phase
reduced Task only 0.78%, and the generic first-input pad regressed key9 3.5%.

### Output/scratch alias

`e84e1a5` changed Task by +3.74%, -1.23% and +0.41% on run100, run512 and
run1024. Conflict counters moved, but not consistently with Task. It was
correctly reverted by `3a8ed62`.

### Other rejected routes

- Moving `TPipe` outside the object: small Scalar change, but key21/dense
  regressions around 1.7%--1.8%.
- Direct aligned INT32 equality: neutral.
- L2 bypass: input-only about +8.6%; combined streaming bypass about +24%.
- General 128/256/384-byte padding, tail rebalancing and queue reversal: either
  unstable by width or regressive.

## Architecture conclusion and next entry point

`ProcessResidentReusedInnerRunPeriods()` already holds a reused segment across
adjacent periods while its base is unchanged. Reimplementing cross-period
residency is not the next step.

The next physical-planner experiment should identify the exact conflicting UB
operand pair:

1. Report UB phase and lifetime for self, changing input, extrema/output, mask,
   zero-half and final result.
2. Map simultaneous operands to each exact Vector instruction.
3. Change only one buffer ordering/alias at a time and require both a lower
   conflict counter and at least 5% lower median Task.
4. After the UB pair is isolated, add the GM 512-byte window census. Do not
   start with another global tile, padding or L2 policy sweep.

Raw profiles remain under `/data/ascend-s9-cross-outer-evidence`. The condensed
numbers required for continuation are in `summary.csv`.
