# Greater B1 physical-layout evidence (2026-08-29)

Scope: Ascend910B1, CANN/ops 8.5.0, 48 AIV, single-launch msprof, 8 profiler warmups.

## Retained production change

- Commit `b319a4d` preserves the established 256-byte per-slot phase shift for cross-outer reuse-other key28.
- Resident reuse-other key26 keeps the natural double-buffer SELF slot stride and inserts one standalone 256-byte `TBuf` before the resident OTHER queue.
- No tiling key, GM address, DMA geometry, queue depth, output layout or numerical lowering changes.

## B1 median task results

| run elements | old per-slot padding (us) | standalone spacer (us) | change |
|---:|---:|---:|---:|
| 640 | 73.34 | 71.68 | -2.3% |
| 768 | 85.88 | 83.74 | -2.5% |
| 896 | 103.08 | 97.46 | -5.5% |
| 1024 | 115.08 | 109.68 | -4.7% |
| 1280 | 145.90 | 140.12 | -4.0% |

Baseline is commit `18dcb08`; candidate is `b319a4d`. The exact medians are in `summary.csv`.

## Hardware causality

- ResourceConflictRatio case: INT32 resident reuse-other, shape `(1,64,30,1024)` versus `(32,1,1,1024)`.
- Old per-slot layout: Task 117.08 us; AIV mean 113.027680 us; total/group/bank conflict means 0.200929/0.151488/0.049442.
- Standalone-spacer layout: Task 109.70 us; AIV mean 105.874798 us; total/group/bank conflict means 0.143162/0.108733/0.034429.
- Delta: Task -6.30%, AIV mean -6.33%, total conflict -28.8%, bank-group conflict -28.2%, bank conflict -30.4%.
- MTE2 and MTE3 wait ratios were essentially unchanged (0.902038/0.911347 versus 0.904667/0.917543).

This isolates the gain to UB phase/conflict behavior rather than L2 state, dispatch coverage or fewer DMA instructions.

## Correctness

- Full public matrix: 441/441 passed.
- Evidence root: `/data/ascend-s9-cross-outer-evidence/profiles/greater/review-input/resident-reuse-other-hybrid-phase-correctness-b1/correctness-20260829T080651Z`.
- The tested binary was built from `0a6f27f`; kernel and host sources are byte-identical to the current retained source after `b319a4d` (later commits only add/revert probes or rename test labels).

## Rejected physical experiments

- 128-byte standalone phase: run640 was about 77.22 us; clearly worse than 256 bytes.
- 384-byte standalone phase: run640 improved to 68.55 us but run768 regressed to about 91.34 us and run1024 to 110.61 us; not production-safe.
- Balanced tail batches (same batch count): run640 regressed from about 71.68 to 82.82 us.
- Extra 256-byte spacer after both input queues: run640 was neutral and run768 regressed to about 85.74 us.
- Reversing key20 input queue order: run320 regressed to 12.68 us; run16000 improved only about 0.8% median.
- Flattening zero-gap 2D copies changed Task by less than about 0.5%; hardware already coalesces this geometry effectively.
- Hoisting `TPipe` out of the executor did not move Task enough to retain.
- Disabling L2 for streamed reuse-other traffic was catastrophic and was reverted.

## Decision

Keep `b319a4d` as the only new production optimization from this pass. It has correctness and counter-level causal evidence, while all later experiments remain committed as probe/revert pairs for auditability.
B4 validation and OJ attribution are still required; B1 percentages must not be treated as B4 guarantees.
Raw profiler trees remain under `/data/ascend-s9-cross-outer-evidence` and are intentionally not duplicated into git.
