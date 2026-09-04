# INT8 padded materialization versus compact-gather on Ascend 910B1

Date: 2026-09-04. CANN/OPS 8.5.0, physical Ascend 910B1 V1.

## Result

For legal INT8 middle-axis broadcast plans whose row length is not 32-byte
aligned, the existing compact-gather executor is substantially faster than the
padded materialized-period executor that previously had priority. The retained
candidate changes only Host selection priority:

- aligned materialized-period keys 14/15 keep their priority;
- padded materialized-period keys 16/17 yield only when the existing INT8
  compact-gather admission succeeds in full;
- the resulting bidirectional routes are key29 when OTHER is reused and key21
  when SELF is reused;
- all other shapes retain the original materialized or general fallback.

The option `ASCEND_S9_GREATER_INT8_COMPACT_PRIORITY` is OFF by default. This
branch is an A/B vehicle, not an unconditional production-policy change.

## Why this is structural

This is not primarily a padding-volume optimization. The padded executor
materializes a complete row-pitched period in UB, then performs row-pitched
MTE2 and MTE3 traffic. The compact executor keeps the changing panel and bool
output packed, uses an exact gather pattern for the repeated operand, and
executes flat Vector groups. It therefore changes transaction geometry and
removes whole-period materialization while preserving the same comparison
semantics.

The strongest counterexample to a padding-only explanation is `run=250`.
Rounding a 250-byte row to 256 bytes adds only 2.4%, yet compact execution is
still roughly twice as fast.

## Strict route A/B

The main proxy uses `(2024,30,R)` against `(2024,1,R)` and its operand-swapped
mirror. It has 6,072,000 outputs at `R=100` and runs on all 48 B1 Vector cores.

| Row length / direction | A key | A Task (us) | B key | B Task (us) | Delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100 / reuse OTHER | 17 | 77.10 | 29 | 28.82 | -62.6% |
| 100 / reuse SELF | 16 | 78.22 | 21 | 29.82 | -61.9% |
| 250 / reuse OTHER | 17 | 88.94 | 29 | 39.60 | -55.5% |
| 250 / reuse SELF | 16 | 86.70 | 21 | 39.92 | -54.0% |

At `R=100`, A spent about 45.9--47.4 us in MTE2, 22.1--23.1 us in Vector,
and 37.5--37.6 us in MTE3. B spent about 17.8--18.5 us in MTE2, 10.8 us in
Vector, and 11.3--11.4 us in MTE3. The improvement is therefore distributed
across the physical execution graph; it is not a small Scalar shortcut.

## Aligned negative controls

The priority predicate deliberately excludes already-aligned rows. This was
measured rather than assumed:

| Row length | Existing selected route | A Task (us) | Refined B Task (us) | Decision |
| ---: | --- | ---: | ---: | --- |
| 64 | keys 14/15; compact ineligible | 29.22 / 29.36 | 28.32 / 29.30 | unchanged |
| 96 | keys 14/15; both families legal | 32.56 / 31.00 | 33.42 / 32.80 | keep materialized |

An earlier unconditional compact priority made the aligned `R=96` control
roughly 70 us, so it was rejected. The final policy is specifically
"padded materialization may yield," not "compact is always better."

The broader padded envelope also included row lengths 68, 100, 124, 126, 250
and 252. Padded A remained around 75--89 us for 68/100/124/250, while legal
compact cases were around 27--40 us after the group-alignment correction.

## Official-like cache-state control

Application replay placed Mul before every selected Greater launch, preserving
the official runner's launch order instead of relying on Greater-only cache
warmth.

| Direction | Materialized A median (us) | Compact B median (us) | Final corrected B (us) |
| --- | ---: | ---: | ---: |
| reuse OTHER | 78.14 | 34.28 | 37.50 |
| reuse SELF | 78.38 | 31.30 | 35.66 |

The final column is a one-repeat provenance check after the correctness fix;
the earlier columns are three-repeat medians. The large improvement survives
the Mul precondition, so it is not cross-launch L2 residency.

## Correctness defect found during the envelope sweep

The sweep exposed a pre-existing Host/Device contract split for INT8 compact
gather. Host capped `computeGroupRows` at the generic 12-row batch size, while
Device independently reconstructed a 32-byte-aligned group from the row
length. For `run=126` and `run=250`, the required group is 16 rows; 12 rows end
at 1,512 and 3,000 bytes respectively, neither a 32-byte boundary. Host sized
the lookup/materialization resources for one group while Device consumed
another, causing wrong output or an unaligned UB access.

The fix makes the contract explicit:

1. Host selects `min(periodRows, 32 / gcd(runElements, 32))` for INT8 compact
   groups; it no longer caps the group at 12 rows.
2. Host serializes that exact group through `tiling.repeatElements` and sizes
   the lookup/materialization resources from it.
3. Device's existing `32 / gcd(runElements, 32)` derivation therefore consumes
   the same group without any Device-source change.
4. A contract test scopes the assertion to `ConfigureInt8CompactGather`, and
   large run-126 correctness cases cover both operand directions.

The final candidate passed the default Greater matrix 335/335 and a separate
large run-126 two-direction check 2/2. Final B profiles for run100, run126 and
run250 all reported accuracy pass.

## Experiment identity

- server branch: `codex/greater-case4-memory-role-b1`
- final server commit: `5b000efc02e2b25554c67962c6e16186c50fc20b`
- corresponding local code commit before this note: `4b4b287`
- clean production-port branch: `codex/greater-case4-int8-compact-priority`,
  based directly on production commit `24f50d6`
- clean B1 build commit: `6f2ef04b850e2b1ea1942525c869e7476d22d63e`
- clean B1 build:
  `case4-int8-clean-production-b-20260904T153238Z-p143721`
- final B build:
  `case4-int8-aligned-group-final-b-20260904T150959Z-p135732`
- final installed-tree fingerprint:
  `d3d7e4ed5c6c32f37b63053bea30a7ff91e2b3abc027e9aa8cf06d413e328dd1`
- strict A and final B INT8 Device object SHA-256:
  `da7174c5520539f70ec0dbca75b6f49df099421142dd7a10aed4239721e77742`

The identical Device object is important: for the target rows, the measured
change is Host route selection between already-built kernel keys, not a hidden
Device-code modification. The late Host group correction is inactive in the A
control because A selects materialized keys 16/17 for these rows.

## Compliance and scope

The candidate contains no hidden-case dimensions, timing detection, official
runner detection, skipped work, or correctness-path suppression. Selection is
based only on dtype, the established broadcast layout, 32-byte alignment, the
existing reciprocal proof, exact UB budget and current block planner. Both
operand directions are supported by semantic reuse side. Aligned and ineligible
shapes retain their previous routes.

This B1 result is a strong Case4 candidate, not yet an OJ attribution claim.
The clean production port was rebuilt on B1 with the full production option
set and passed 335/335. Its INT8 Device object is byte-identical to the
experiment build, and its five-case performance fingerprint reproduced key29
and key21 at 28.54--39.74 us for run100/run126/run250. The next expensive step
is a B4 build/correctness run followed by one package with the option enabled.
If hidden Case4 consumes the padded INT8
materialized-period family, the expected improvement is structural; if OJ does
not move, the result remains a valid general schedule improvement outside the
hidden Case4 geometry.

## B4 production package validation

The candidate was rebuilt from a clean worktree on an Ascend 910B4 with
CANN/OPS 8.5.0. The final package commit is
`8f9b60d5da4f71e4c15248b1489824312aeb3af5`; this commit also makes
`int8_compact_priority=ON` part of the audited package identity rather than an
implicit build setting.

The B4 route fingerprint preserves the intended boundary:

| Row length / direction | Selected key | Task (us) |
| --- | ---: | ---: |
| 96 / reuse OTHER | 15 | 35.98 |
| 96 / reuse SELF | 14 | 35.50 |
| 100 / reuse OTHER | 29 | 35.62 |
| 100 / reuse SELF | 21 | 34.92 |
| 250 / reuse OTHER | 29 | 46.88 |
| 250 / reuse SELF | 21 | 47.72 |

Thus aligned `R=96` remains on the established materialized route, while the
non-aligned `R=100/250` shapes select compact gather in both operand
directions. Every fingerprint run passed accuracy.

The isolated submission pipeline then passed the expanded Greater correctness
matrix 461/461 and official public Case1 at 3.78 us. Package identity:

- configuration:
  `core0-mte3r8-db1-mp1-cp1-i32rb1-i32maxeq1-i32ubflat1-i32tile10752-i32pipel2bypass-f32l2b3-i8compact1`
- archive: `greater-20260904T160053Z-8f9b60d5da4f.zip`
- archive SHA-256:
  `5fa1d58881951dbab647e1dd6a6d1bf295c8d66d2e60a3a29a9f686ae3b17e92`
- RUN SHA-256:
  `284c63477300358538a6ba2cca6b73d35f79eb360ac8ebe0dd6f72d9b88ce5f7`

The package keeps the established memory-role policies: INT32 changing-stream
L2 bypass is enabled, the FP32 dense bypass mask is 3, and INT8 receives no new
cache bypass. The INT8 experiment changes legal route priority only.
