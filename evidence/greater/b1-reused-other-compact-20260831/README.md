# B1 reused-other compact executor evidence

## Result

The accepted INT32 compact-gather and adjacent-period resident executors were
previously available only when `SELF` was the reused operand.  The new device
policies preserve the operand order of `Greater` while making the reused side
a compile-time choice:

- key 29: compact gather with reused `OTHER`;
- key 30: adjacent-period resident compact gather with reused `OTHER`.

This is not a new index algorithm or tile search.  It exposes the already
validated compact physical layout to the missing broadcast orientation.  The
original key 21/22 implementations and all non-INT32 routing remain unchanged.

Local source commits:

- `624ce26`: implementation;
- `41b2aee`: mirrored correctness and resident controls;
- `23697a0`: run-300 mirrored benchmark support.

The equivalent remote CANN 8.5 build commit is `3f3af14`.  The remote test-only
commits have different hashes because the B1 worktree had an equivalent but
not byte-identical parent history.

## Strict B1 measurements

- SoC: Ascend910B1 V1, 40 profiled AIVs
- driver: 25.5.1
- CANN / 910B ops: 8.5.0 / 8.5.0
- protocol: one selected Greater launch, five profiler warmups, median of five
- hardware fingerprint:
  `d6f41d9f18c4db049b9e32ed877e724e2fd989b2a0ed6147561d5e90602dc789`

### Period 30, run 100

| orientation | key | Task (us) | Scalar | MTE2 | Vector | MTE3 |
|---|---:|---:|---:|---:|---:|---:|
| reused SELF | 21 | 46.921 | 29.656 | 23.231 | 22.799 | 13.610 |
| reused OTHER | 29 | 48.041 | 29.504 | 24.208 | 23.113 | 13.669 |

The two orientations are symmetric to 2.4%.  More importantly, the historical
B1 reused-OTHER key-11 median for the identical
`middle-axis-2024x30x100` proxy was 86.460 us.  Key 29 reduces that path by
38.419 us, or 44.4%.  The historical row is retained in
`evidence/greater/b1-bandwidth-atlas-20260830/single-period-cross-outer/regression-census-medians.csv`.

### Period 30, run 300

| orientation | key | Task (us) | Scalar | MTE2 | Vector | MTE3 |
|---|---:|---:|---:|---:|---:|---:|
| reused SELF | 21 | 73.481 | 35.460 | 35.763 | 44.749 | 14.906 |
| reused OTHER | 29 | 69.901 | 36.481 | 36.971 | 41.001 | 15.100 |

Key 29 remains valid outside the run-100 proxy and is 4.87% faster than its
reused-SELF mirror.  The attempted run-500 extension was deliberately stopped:
that shape routes to key 20, not the compact executor, and therefore cannot be
used as key-29 evidence.  Its single partial row remains in the raw summary so
the interrupted measurement is explicit rather than silently discarded.

### Adjacent-period resident control

| orientation | key | Task (us) |
|---|---:|---:|
| reused SELF | 22 | 25.981 |
| reused OTHER | 30 | 26.701 |

The resident orientations differ by 2.77%, so key 30 closes the same policy
gap without creating a new performance asymmetry.

## Correctness

The exact CANN 8.5 build passed:

- targeted mirrored compact shapes: 6/6;
- the full large INT32 matrix: 107/107;
- adjacent-period key-22/key-30 controls: 2/2.

The matrix includes INT32 extrema and multisegment reused-self/reused-other
cases.  The three logs are retained under `correctness/`.

## Rejected follow-on

The remaining strict single-buffer fallback asymmetry was measured before
adding another key:

| orientation | existing key | Task (us) |
|---|---:|---:|
| reused OTHER | 9 | 26.701 |
| reused SELF | 20 | 28.781 |

Generic key 9 is already 7.2% faster on the mirrored control.  There is no
evidence for a reused-OTHER key-20 clone, so key 31 was not implemented.

## Decision

Keep keys 29 and 30 as a production candidate.  They deliver a large,
structural gain to a previously unoptimized operand orientation and pass the
full INT32 matrix.  B4/OJ validation is still required: prior route probes
identified hidden Case2 primarily as reused-SELF, so the B1 gain must not be
presented as a guaranteed Case2 reduction.  It can affect hidden reused-OTHER
members or other INT32 cases without regressing the established reused-SELF
executor.
