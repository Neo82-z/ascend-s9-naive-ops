# B1 bandwidth atlas: compact-gather setup decomposition

This checkpoint tests whether production key21 at `f525694` is still limited
by its reciprocal gather-index preparation. It changes no production Greater
Host or Kernel source.

## Provenance

- profile source commit: `228ed3c477660e4df5eb648ef3a425b54df586ff`
- production Greater source: byte-identical to `f525694`
- compile-only experiment setting: `ASCEND_S9_GREATER_INNER_RUN_CORE_CAP=40`
- SoC: `Ascend910B1`, 40 profiled AIVs, blocks `0..39`
- CANN / 910B ops: `8.5.0 / 8.5.0`
- hardware fingerprint: `f9dec931c93fa3b614cc386f679191df37eebd6748d72b9707983806d52cca9f`
- correctness: every launch passed
- protocol: five `msprof op` repeats, five profiler warmups, one selected
  Greater launch, `PipeUtilization`

## Setup/steady-state slope

The shape family fixes run length 100, period rows 30, reused SELF, key21,
queue depth, executor, and blockDim 40. Only complete periods per AIV change:
`1, 2, 4, 8, 16`.

OLS over the five medians gives:

```text
Task(us) = 8.8850 + 0.8521 * periods_per_AIV, R^2 = 0.9972
```

The intercept is 89.2% of the one-period Task. Stage fits are:

| stage | intercept (us) | slope/period (us) | R^2 |
|---|---:|---:|---:|
| Scalar | 2.4065 | 0.3932 | 0.9965 |
| MTE2 | 3.7287 | 0.4667 | 0.9935 |
| Vector | 0.4605 | 0.4995 | 1.0000 |
| MTE3 | 0.0035 | 0.2784 | 0.9998 |

This proves a large fixed cost, but the intercept also includes kernel,
queue, first-pipeline, and transport startup. It must not be attributed to
index preparation alone.

## Reciprocal preparation attribution

Standalone full-semantic one-block probes compare the exact production
reciprocal preparation chain against a GM-precomputed LUT. Both execute the
same packed MTE2, two Gather instructions, exact INT32 compare, and packed
MTE3. Five independent 5000-launch means give:

- reciprocal median: `2.29954 us`
- LUT median: `2.21083 us`
- removable difference: `0.08871 us` (`3.86%` of reciprocal Task)
- correctness: zero mismatches in every run

The former Scalar `SetValue` implementation is not representative of
`f525694`; production reciprocal arithmetic has already removed that cost.
The remaining LUT upper bound is below the 5% complete-kernel admission gate.

## Decision

- Stop persistent/external LUT work; do not enlarge TilingData or the public
  kernel contract for a sub-threshold bound.
- Do not label the 8.885 us intercept as index generation.
- Continue with the planned per-core 512-byte GM request-window census; the
  MTE2 intercept and low active bandwidth remain the largest unexplained
  fixed components.

Raw source hashes are recorded in `source-hashes.txt`; extracted medians and
the five reciprocal/LUT repetitions are stored beside this file.
