# B1 narrow compact cross-outer evidence

## Result

The compact-period executor previously processed a shared BF16 or INT8
changing period once for every outer coordinate.  This candidate interchanges
those loops: each core keeps one changing period/cell fragment resident and
streams the broadcast outer rows through it.  The exact comparison lowering
and output semantics are unchanged.

Local commits:

- `9dbeb98`: extend compact cross-outer reuse to BF16 and INT8;
- `0f68522`: make the narrow route a compile-time compact-only path;
- `3c88e75`: add mirrored large-shape correctness coverage.

The equivalent remote CANN 8.5 production build commit is `42d5e55`; its
test-only tip is `4607590`.  The hashes differ because the B1 worktree has an
equivalent but different parent history.

## Strict B1 protocol

- SoC: Ascend910B1 V1, 48 profiled AIVs
- driver: 25.5.1
- CANN / 910B ops: 8.5.0 / 8.5.0
- protocol: one selected Greater launch, five profiler warmups, median of five
- output elements per case: 6,072,000
- hardware fingerprint:
  `ec698040ea4976eaddc012dedce82655f10e26b8cc58bc7e69fa5e5401f9caff`
- toolchain fingerprint:
  `fab57603e418d5244efb8832b3af53f7588bc9dbbe3b658822e75b45c80fc793`

The two operands are `(2024, 1, 1, 100)` and `(1, 1, 30, 100)`.  Both
reused-SELF and reused-OTHER orientations were measured.

| dtype | orientation | baseline key | candidate key | baseline Task | candidate Task | delta | speedup |
|---|---|---:|---:|---:|---:|---:|---:|
| BF16 | reused SELF | 21 | 27 | 155.320 us | 47.280 us | -69.55% | 3.285x |
| BF16 | reused OTHER | 29 | 28 | 154.800 us | 46.440 us | -70.00% | 3.333x |
| INT8 | reused SELF | 21 | 27 | 233.560 us | 33.740 us | -85.55% | 6.923x |
| INT8 | reused OTHER | 29 | 28 | 232.860 us | 34.280 us | -85.28% | 6.793x |

The stage medians are retained in `profile-summary-reduced.csv`.  Vector time
is essentially unchanged (BF16 about 21.56 us, INT8 about 10.80 us).  The
large Task reduction instead tracks the collapse of repeated physical
transport:

- BF16 MTE2: about 141--144 us to about 12 us;
- INT8 MTE2: about 220--221 us to about 10 us;
- BF16 MTE3: about 40 us to about 11 us;
- INT8 MTE3: about 61--62 us to about 11 us.

This is therefore a structural transport/schedule gain, not a faster compare
instruction or a small tile-policy effect.

## Correctness

The exact candidate build passed:

- targeted mirrored BF16/INT8 routes: 4/4;
- default matrix: 335/335;
- large matrix including the new cases: 449/449;
- strict profiler accuracy checks: 20/20 launches.

The production build was compiled before the test-only commit.  Tests do not
change any Host, tiling, kernel, build, or packaging input.

## Scope and decision

The first production gate deliberately requires a single shared changing
period, contiguous changing rows, and a complete compact period.  Other
shapes retain their existing executors.

Keep `0f68522` as an OJ candidate.  `3c88e75` has identical production inputs
and is the preferred auditable branch tip.  This B1 evidence does not claim a
specific hidden-case reduction: OJ attribution remains separate.  The next
experiment should relax only the shared-period count while preserving the
same proven loop interchange; unrelated queue, tile, and arithmetic changes
must remain fixed.
