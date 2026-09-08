# Greater hidden Case2: binary physical-key census

## The final route question

The historical 9B OJ probe established this logical identity:

- INT32;
- old logical key 9;
- reused SELF;
- changing OTHER is contiguous and has a nonzero row step;
- outside the 9A short-run intersection.

The production Host subsequently split that semantic region into physical
executors.  Local route census proves that constructed shapes can reach some
of them, but it does not identify hidden Case2 under the current lowering.
This census changes no Host route, tile, blockDim, partition, UB allocation,
DMA, or computation.  It only repeats the already-selected deterministic
executor two extra times in an exact INT32 specialization.

Physical-key census confirms the final executor family.  It does **not**
confirm the fraction of work that reaches a fast leaf inside that key; tail,
segment-boundary, or resident-fallback work may still dominate after the key
is known.

## Three primary packages

Seven candidates receive distinct, nonzero three-bit codes:

| physical key | Probe A | Probe B | Probe C | decoded bits |
|---:|:---:|:---:|:---:|:---:|
| 9  | hit | - | - | 100 |
| 20 | - | hit | - | 010 |
| 21 | hit | hit | - | 110 |
| 22 | - | - | hit | 001 |
| 23 | hit | - | hit | 101 |
| 25 | - | hit | hit | 011 |
| 27 | hit | hit | hit | 111 |

The compile-time sets and decimal masks are:

```text
A = {9, 21, 23, 27}   = 144704000
B = {20, 21, 25, 27}  = 170917888
C = {22, 23, 25, 27}  = 180355072
```

Each matching executor runs three times in total.  Repetition is not used as a
linear cost model: later runs can see different L2 state.  Its only purpose is
to make a yes/no route signal much larger than the observed 30--35 us OJ
fast/slow-state movement.

If one official Case is one Greater invocation, exactly one three-bit code is
expected.  If a Case aggregates several invocations, several physical keys can
produce a union of responses and binary decoding is no longer unique; inspect
the official runner before treating such a pattern as one key.

## Current key10 caveat and adaptive Probe D

The current Host source can still return
`INNER_RUN_REUSED_SELF_PIPELINE` (key 10) for a single-segment INT32 layout when
period and per-core row counts satisfy the double-buffer pipeline gates.  The
old non-9A identity alone does not prove this route impossible.

To preserve the three-submission primary census while keeping `000`
scientifically interpretable, the package builder also prepares:

```text
D = {10} = 1024
```

Do not submit D unless A/B/C produce `000`.  Then:

- D hits: current hidden Case2 is key10;
- D misses: the candidate set is incomplete, routing changed, the Case
  aggregates calls in a way that defeated decoding, or executor repetition
  was not effective.  Audit dispatch/observability before any performance
  inference.

## Observed result: hidden Case2 is physical key10

The primary A/B/C census returned `000`. Probe D then produced:

| Case | D result (us) |
|---:|---:|
| 1 | 3.73 |
| 2 | 1185.65 |
| 3 | 45.81 |
| 4 | 75.31 |
| 5 | 196.12 |

Nearby non-key10 probes placed Case2 around 412--433 us.  D therefore added
about 753 us only to Case2, while the other Cases remained within the known OJ
fast/slow-state range.  This is a high-confidence route result:

```text
hidden Case2
  -> INT32
  -> reused SELF
  -> changing OTHER, contiguous, nonzero row step
  -> INNER_RUN_REUSED_SELF_PIPELINE (physical key10)
```

The 2.74x result is not a linear performance model.  The second and third
executions can observe different cache state and share launch-level fixed
costs.  It proves executor identity only.

## Probe E: distinguish the two key10 leaves

Physical key10 contains two execution graphs:

```text
segmentCount == 1 && batchRows == periodRows
    -> ProcessPipelinedInt32FullPeriods (full-period leaf)
otherwise
    -> per-period, per-segment multi-batch leaf
```

Probe E keeps the physical route mask at zero and repeats only the reused-SELF
full-period leaf two extra times.  It does not repeat key11 or key10's
multi-batch leaf.  Two correctness controls pin the boundary:

| control | SELF / OTHER | segment | period rows | batch rows | leaf |
|---|---|---:|---:|---:|---|
| full | `(80,1,256)` / `(80,30,256)` | 1 | 30 | 30 | full-period |
| multi | `(80,1,1024)` / `(80,30,1024)` | 1 | 30 | 8 | multi-batch |

Interpret one OJ submission conservatively:

- Case2 near Probe D (about 1185 us): full-period dominates;
- Case2 near baseline (about 412--433 us): multi-batch dominates;
- an intermediate result: the official Case may aggregate calls or work from
  both leaves.  Only then estimate a rough full-period share with
  `(E - baseline) / (D - baseline)`.

Build Probe E from one clean commit with:

```bash
./scripts/package-greater-submission.sh \
  --case-dir /path/to/official/case_910b \
  --commit HEAD \
  --expected-soc Ascend910B4 \
  --destination /data/greater-key10-full-period-probe \
  --int32-tile-elements 0 \
  --route-probe-mask 0 \
  --key10-full-period-probe
```

The package identity records
`int32_key10_full_period_probe=ON`. This ZIP is diagnostic only and must never
replace the mask-zero, Probe-E-off production package.

## Re-entrancy and correctness gate

`Kernel::Run()` uses per-call work iterators/cursors.  Its queue allocations
are created once in `Init`, while each executor path must return every queued
LocalTensor before `Run` returns.  Earlier FP32 route fingerprints successfully
reused one initialized Kernel several times, but that evidence predates the
new resident/pipeline/cross-outer INT32 executors.

Therefore every nonzero mask must pass the full `--large` correctness matrix
on the target build.  The clean submission packager enforces this before it
emits a ZIP.  In particular the matrix covers INT32 long/multisegment,
compact-gather, resident, pipeline-width, and cross-outer shapes.  A mismatch,
queue hang, or timeout rejects the complete repeat-probe method; it must not be
worked around with a narrower OJ-only package.

## Build and identity

Run on the official-compatible B4 environment from one committed revision:

```bash
./scripts/package-greater-route-probes.sh \
  --case-dir /path/to/official/case_910b \
  --commit HEAD \
  --expected-soc Ascend910B4 \
  --destination /data/greater-route-probes \
  --include-baseline
```

The default output contains baseline, A, B, C, and the held D package.
`ROUTE_PROBE_MATRIX.tsv`, every `PACKAGE_INFO.txt`, `CMakeCache.txt`, and
`build-identity.txt` bind the exact commit and decimal mask.  The matrix builder
explicitly passes `--int32-tile-elements 0`: this selects the current automatic
Host policy and exposes the validated 12160 candidate.  It avoids silently
falling back to the older single-package default cap of 10752.

Expected upload filenames are:

```text
greater-route-baseline-<commit>.zip
greater-route-probe-a-<commit>.zip
greater-route-probe-b-<commit>.zip
greater-route-probe-c-<commit>.zip
greater-route-fallback-key10-<commit>.zip
```

## Submission and stop rule

Submit a nearby baseline, then A/B/C without inserting an optimization commit.
Because executor repetition should add a large fraction of Case2 rather than
about 20 us, classify only conspicuous, repeatable slowdowns; do not attempt to
estimate original executor cost from the magnitude.

After decoding:

- key9 or key20: one targeted Greater engineering cycle is justified;
- key21/22/23/25/27: allow at most one fast-leaf coverage probe, then freeze
  generic Greater route exploration;
- key10 after `000` + D: treat as the older pipeline family and inspect its
  admission/coverage once;
- `000` + D miss or inconsistent bits: repair observability, not performance.

All nonzero masks are diagnostic only.  Production submissions must use mask
zero, where the repeat branch is removed at compile time.
