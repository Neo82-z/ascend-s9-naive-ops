# Greater INT32 B1 overnight screening — 2026-08-28

## Scope and trust boundary

This evidence was collected on Ascend 910B1 with CANN 9.0.0. It is a screening
environment, not proof for the Ascend 910B4 / CANN 8.5 judge. Every candidate
listed as build-valid below was configured explicitly with the production
feature set and `ASCEND_S9_GREATER_INT32_MAX_TILE_ELEMENTS=12160`; the relevant
CMake cache entries were checked before the package was installed.

The source worktrees and commits are local. Nothing was cherry-picked into the
user's dirty primary worktree. The B1 server used isolated `/data/codex`
worktrees and OPP install roots.

## Main result

The strongest B1 result is the two-commit chain:

1. `3b16c0f` aliases the dead INT32 extrema storage as the half Select result,
   removing one full half row from the exact Max/EQ scratch set.
2. `2670811` spends that released UB on a 12160-element maximum tile (previously
   10752).

All 432 correctness cases passed. Boundary probes that cross the old 10752 cap
showed large, repeatable task-event reductions:

| Probe | Baseline µs | Candidate µs | Delta |
|---|---:|---:|---:|
| 11521, period 8, reused-other | 951.85 | 715.89 | -24.79% |
| 11521, period 8, reused-self | 951.17 | 714.26 | -24.91% |
| 11521, period 30, reused-other | 1208.41 | 1006.71 | -16.69% |
| 11521, period 30, reused-self | 1131.27 | 1007.23 | -10.96% |
| 23000, period 8, reused-other | 1340.58 | 1113.29 | -16.96% |
| 23000, period 8, reused-self | 1326.30 | 1121.09 | -15.47% |

The widest batch-one plan is about 183920 bytes under the repository's 184 KiB
TPipe budget, leaving roughly 4496 bytes. Do not raise the cap casually: 12288
would leave about 2.5 KiB and 12416 only about 624 bytes before compiler- or
version-specific overhead.

The required B4 action is therefore: validate the clean `3b16c0f + 2670811`
chain with CANN 8.5, package explicitly with `--int32-tile-elements 12160`, and
submit it independently before combining any lower-confidence change.

## Compile-time reused-SELF single-buffer specialization

`9a73ca9` adds tiling key 20 on top of the recommended wide-tile chain. Host
selects it only for the INT32 Max/EQ, UB-broadcast-flat, contiguous,
reused-SELF single-buffer contract after the existing key10/11 pipeline
selection has declined the shape. Device compilation then removes the generic
key9 side/mode dispatch and gives only this specialization a persistent
32-byte scalar-one block plus explicit VSEL lowering. Existing key9, key10 and
key11 retain their original UB layout and instruction sequence.

The explicit production build succeeded with all required feature switches ON
and the 12160 tile cap. The full device matrix passed 432/432 on Ascend910B1.
The B/C/C/B performance run was interrupted by the rental instance shutting
down after only the first two baseline controls, so there is deliberately no
B1 performance claim for this commit. Validate it as a separate B4 package;
do not combine it into the first 12160 submission until that result is known.
The remote logs, if the persistent volume becomes available again, are:

- `/data/codex/greater-b1-key20/results-b1-key20-prod-build.log`
- `/data/codex/greater-b1-key20/results-b1-key20-prod-full-correctness.log`
- `/data/codex/greater-b1-key20/results-b1-key20-prod-vs-wide-bccb.log`

## Persistent scalar-one experiment

`b72fce4` replaces the Level-2 scalar Select helper with an explicit CMPMASK
reload from a persistent 32-byte UB block. A correctly configured 432-case run
passed. B/C/C/B screening suggested that reused-self could improve while
reused-other could regress, so the follow-up commits narrowed both execution
and allocation:

- `d61d1c6`: use the low-level VSEL only in
  `CompareReusedRows<OperandSide::SELF>`.
- `cafc8b8`: attempted to allocate and initialize the 32-byte block only when
  the actual tiling is a multi-row reused-self inner-run, with matching Host UB
  accounting. This runtime-conditional `InitBuffer` is rejected.

The direction-scoped `d61d1c6` build passed 432/432. Four-cycle interleaved B1 screening
before the on-demand allocation change measured approximately -0.26% at
`80x8x9001` reused-self and -0.96% at `40x30x4097` reused-self. This is directly
aligned with the OJ-confirmed Case2 identity, but it is a small B1 signal and
must remain a separate B4 submission.

`cafc8b8` also passed 432/432, but its first interleaved reused-self leg regressed
from 653.12 to 740.52 microseconds (+13.38%) while the adjacent reused-other
control stayed flat (+0.05%). Dynamic `TPipe::InitBuffer` selection is therefore
not a viable way to recover the 32-byte initialization cost: UB construction
must remain structurally static. Use `d61d1c6`, not `cafc8b8`, for any B4 test.

`1dd77ea` tested a structurally static alternative: it enlarged the packed-mask
buffer by 32 bytes and placed the persistent scalar-one block immediately after
the active mask. It also passed 432/432. B/C/C/B screening confirmed that the
target reused-self direction can improve (-0.50% at `80x8x9001`, -1.18% at
`40x30x4097`), but the same UB-layout change regressed unrelated exact paths:
same-shape +3.36%, scalar +4.59%, reused-other +2.40%/+7.53%. This is evidence
that a tiny UB address-layout change can alter the generated dependency/bank
behavior. Do not merge it globally. If the scalar reload is tested on B4, it
must be isolated behind a compile-time reused-self specialization.

## Valid but not recommended

- `ccfe336` (Level-0 INT32 EQ repeats): 432/432, but no stable benefit. One
  B/C/C/B leg had a large transient, so do not interpret its aggregate as a
  deterministic regression or gain.
- `0bcc01b` (packed mask aliases VECOUT): 432/432. It saved mask UB, but
  alternating legs were unstable; 4097 improved around 1–2% while a 9001 leg
  slowed sharply. The VECOUT-to-VECCALC dependency is not a safe production
  trade without B4 evidence.
- `27bddef` (structural transport batching): correct but B1-neutral; no reason
  to add architectural complexity to the B4 candidate.

## Rejected

- `3e46ed7` (Level-0 VSEL): 432/432 but about 2.2x slower on B1.
- `d6c5e53` (in-place multi-segment pipeline): 432/432 but catastrophic on B1.
  It removed storage without preserving a favorable dependency/overlap graph.
- `cafc8b8` (runtime-conditional 32-byte TBuf): 432/432 but +13.38% on the
  immediately adjacent reused-self leg; static UB construction is required.
- `1dd77ea` (persistent scalar folded into packed-mask storage): 432/432 and
  directionally promising for reused-self, but +2.4% to +7.5% on non-target
  paths. The global UB-layout mutation is rejected.

## Invalid measurements discovered during audit

Several early EQ, output-mask and persistent-one runs used `scripts/build.sh`
with exported experiment variables. That script does not forward those values
as CMake cache definitions, so the production features were OFF and the timing
results do not measure the candidate policy. Those early logs are invalid and
must not be mixed with the explicitly configured `*-prod-*` logs. Correctness
and performance statements in this file refer only to rebuilt production
configurations whose cache entries were verified.

## Remote raw-log mapping

Raw B1 logs were generated under these isolated roots:

- `/data/codex/greater-b1-scratch-select`
- `/data/codex/greater-b1-eq-level0`
- `/data/codex/greater-b1-mask-output`
- `/data/codex/greater-b1-select-one`
- `/data/codex/greater-b1-select-one-fused`
- `/data/codex/greater-b1-inplace`

Copies retained locally are under `raw/`. Server paths are included because the
ephemeral B1 instance may disappear after the scheduled rental window.
