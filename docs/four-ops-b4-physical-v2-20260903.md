# B4 physical-layout round v2 (2026-09-03)

## Scope and environment

This round targeted only structural work that could plausibly remove a large
hidden-case bottleneck:

- Transpose: expose the unaligned suffix-run layout to the existing batched
  key-3 executor.
- SquareSumV1: size key-0 UB tiles from the work actually owned by one AIV.
- IndexAdd: reduce the scalar cost of classifying large index streams.
- Greater: test, then reject, moving `TPipe` out of the executor object as an
  independent compiler experiment.

All reported profiles in this note were collected on the same Ascend 910B4,
CANN 8.5.0, 40-AIV environment. Production packages were built with GCC 10.3,
CMake 3.28.3, and the strict EulerOS/CANN 8.5 packaging path. Candidate and
control used the same official extension and custom-OP configuration.

## Production candidates

### Transpose: unaligned suffix-run batching

Commit: `611ef54` (`transpose: batch unaligned suffix runs`)

The old key-3 fast path was restricted to suffix runs aligned to the DMA row
geometry. The candidate gives each UB row an aligned pitch and writes it with
a matching two-dimensional MTE3 transfer, so unaligned run lengths can use one
batched rectangle instead of falling back to scalar-like per-slice handling.

Correctness:

- official matrix: 28/28
- additional unaligned cases: 10/10

B4 end-to-end candidate versus its exact parent:

| Probe | Parent (us) | Candidate (us) | Change |
|---|---:|---:|---:|
| FP16, run=3 | 28319.681 | 15125.835 | -46.6% |
| FP16, run=17 | 19655.446 | 11366.820 | -42.2% |
| FP32, run=5 | 19608.488 | 11728.660 | -40.2% |
| INT8, run=31 | 19615.403 | 11426.457 | -41.7% |
| INT8, aligned run=128 control | approximately unchanged | approximately unchanged | -0.5% |

This path is an OJ production candidate, not a route probe.

Package:

- `transpose-key3-unaligned-611ef54-b4.zip`
- SHA-256: `18dbb156cbdf1eb2e02f9ec2449771b2e6356fcba58144db37327af0bade2a93`

### SquareSumV1: ownership-aware key-0 tiling

Commit: `bb2c2d6` (`square_sum_v1: size tiles from core ownership`)

The previous planner called `ConfigureTile` before it knew `blockDim` and the
per-core output interval. Consequently, a core owning only a few hundred or a
few thousand inner outputs could still reserve UB from the logical global
inner cap. That shortened the reduction tile and generated avoidable MTE2 and
loop overhead. The candidate computes block ownership first, then sizes the
inner tile from that ownership and uses the remaining UB in the reduction
dimension.

Correctness: 33/33.

B4 `msprof` medians:

| Probe | Metric | Parent | Candidate | Change |
|---|---|---:|---:|---:|
| FP16 `[1,1024,131072]`, axis=1 | Task | 510.550 us | 363.607 us | -28.8% |
| same | MTE2 mean | 325.623 us | 197.156 us | -39.5% |
| FP16 `[1,16384,8192]`, axis=1 | Task | 598.392 us | 469.149 us | -21.6% |
| same | Scalar mean | 103.580 us | 22.715 us | -78.1% |

Rejected precursors:

- A fixed 16 KiB inner tile improved the shallow proxy by 12.9%, but made the
  long-reduction proxy about 6.6 times slower. It was replaced, not retained.
- `SetL2CacheHint(CACHE_MODE_DISABLE)` on the streaming input changed the long
  proxy from 588.93 us to 970.80 us (+65%). Existing L2 hits were useful; a
  blanket bypass is invalid for this executor.

Package:

- `square-sum-owned-inner-bb2c2d6-b4.zip`
- SHA-256: `96815ad46aa9e74718dcd443a14e28ee4ffdbc0b3d678e11d32a16cc858cfbb5`

### IndexAdd: classify two indices per scalar load

Commit: `daf1c16` (`index_add: classify two indices per UB load`)

The hot path was scalar-bound while scanning an `int32` index tensor. The
candidate reinterprets the already-loaded UB index buffer as `uint64_t` and
classifies two adjacent indices per `GetValue`. It does not reorder source
updates, so duplicate-index accumulation order is preserved.

Correctness: 30/30.

B4 `msprof` medians:

| Probe | Metric | Parent | Candidate | Change |
|---|---|---:|---:|---:|
| key3 INT8 `(outer=1, axis=2048, inner=128, Q=32768)` | Task | 741.015 us | 472.409 us | -36.3% |
| same | Scalar mean | 706.046 us | 439.317 us | -37.8% |
| key1 resident control, Q=4096 | Task | 128.143 us | 104.142 us | -18.7% |
| same | Scalar mean | 119.134 us | 95.016 us | -20.2% |

Package:

- `index-add-packed-index-scan-daf1c16-b4.zip`
- SHA-256: `12edaeabcb4d04f203d586fcd367e7ef92ca2ae36946beb29eb94ecaff4fa8a3`

The separate package below is diagnostic only. It repeats physical key 3 and
must not be treated as a production candidate:

- `index-add-current-key3-route-probe-4f1b5c7-b4.zip`
- SHA-256: `fcc6087ec1455cdc356bb92fe27d1ff2ce5dcacc4a5088fd21a2e3ed2810832b`

## Greater compiler experiment: rejected

Commit `fc1129a` moved `TPipe` from the `Kernel` object to the kernel entry and
passed it into `Init`. It passed 453/453 correctness, but the B4 profile did
not meet the 5% production gate:

| Probe | Parent Task | Candidate Task | Change |
|---|---:|---:|---:|
| key10 direct long | 277.926 us | 278.906 us | +0.35% |
| multi-segment control (physical key20) | 229.585 us | 232.225 us | +1.15% |
| small full-period control | 12.600 us | 11.760 us | -6.67% |

The small control has roughly 30% cross-core spread and sub-microsecond absolute
movement, so it is not evidence for Case2. The experiment was reverted by
`28950a8` and must not be combined with the Greater production package.

## Greater L2 breakthrough reported by OJ

The independently developed L2-reuse version reported:

| Case | Time (us) |
|---|---:|
| 1 | 3.99 |
| 2 | 347.17 |
| 3 | 46.38 |
| 4 | 75.46 |
| 5 | 198.21 |
| **sum** | **671.21** |

This result ranked ninth at submission time. Relative to recent Case2 results
around 414--427 us, the 67--80 us reduction is too large and too localized to
be explained by global machine drift or a scalar compiler cleanup. It is the
first production evidence that explicitly extending the useful data lifetime
through L2 removes a Case2 structural bottleneck.

Important distinction:

- SquareSum's rejected experiment disabled L2 for a repeatedly consumed input.
- Greater's successful experiment preserves/reuses data through L2.

These are opposite cache policies and are not contradictory. Future Greater
experiments must use the L2-reuse commit as the golden and must not alter its
workspace, launch-order, or cache-lifetime contract without a fresh B4 A/B.

The exact Greater L2 commit and package hash were not present in this branch at
the time of writing; attach them before using this note as a release manifest.

## Submission order and stop conditions

Recommended OJ order:

1. Transpose production package: a large hidden Case4 drop would confirm the
   unaligned key-3 leaf.
2. SquareSumV1 production package: both wide-inner and long-reduction proxies
   passed the structural gate.
3. IndexAdd production package: expected to help either key1 or key3; use the
   route probe only if production OJ cannot identify whether the hidden large
   cases reach key3.

Do not retain a candidate merely because one sub-pipe metric improves. The
gate remains: correctness must be complete, B4 Task must improve materially,
and unaffected control paths must not regress by more than normal noise.
