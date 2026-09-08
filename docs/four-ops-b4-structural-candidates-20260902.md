# SquareSumV1 and IndexAdd B4 structural candidates

Date: 2026-09-02. Device: Ascend910B4. Toolchain: CANN/ops 8.5.0,
EulerOS aarch64, GCC 10.3. The production comparison base is `d1ad50f`.
Raw summary values are mirrored in
`docs/data/four-ops-b4-structural-candidates-20260902.csv`.

These changes implement the two highest-priority structural items selected
after the current OJ route census. They are production candidates rather than
route probes. Each operator was clean-built and installed into a separate OPP
root before correctness and profiling.

## SquareSumV1 key1 scalar-inner reduction

Commits:

- `f55e75f`: flatten the physical input when GENERAL_AXES has
  `innerElements == 1`;
- `fa4d7e5`: choose the largest exact-UB-fitting reduction tile for that
  regime instead of retaining the generic target of eight reduction rows.

The previous executor represented a contiguous scalar-inner reduction run as
many one-element RA rows. Every row was padded to 32 bytes in UB, while the
Host cap of eight reduction rows forced thousands of queue, Scalar and Vector
iterations. The candidate uses one contiguous GM-to-UB transfer and an AR
reduction. Other GENERAL_AXES layouts remain on the row-pitched RA path.

B4 FP16 proxy: input `[32, 512, 1024]`, axes `(0, 2)`, no keep-dims, 32 AIV.

| Build | Task | AIV | Scalar | MTE2 | Vector | MTE3 |
|---|---:|---:|---:|---:|---:|---:|
| `d1ad50f` | 17364.947 | 16646.681 | 9865.808 | 7588.875 | 7268.820 | 2.016 |
| flat input only | 14290.825 | - | - | - | - | - |
| `fa4d7e5` | 260.105 | 256.677 | 90.296 | 137.542 | 100.510 | 2.166 |

The final proxy improvement is 98.50%. The full device matrix passed 21/21;
an additional long-reduction matrix passed 12/12 across FP16, FP32 and BF16.
The long matrix covered reductions over `(0,2)` and `(0,1,3)`, with and
without a nontrivial surviving output dimension.

The OJ route census proves hidden Case4 uses physical key1, but does not yet
prove `innerElements == 1`. Consequently the candidate is expected to be a
large Case4 improvement only if that final geometry predicate is true. If it
is false, this specialization is intentionally a no-op for Case4.

A rejected generalization is also important: treating arbitrary key1 RA
layouts as flat failed correctness because RA consumes a physical row pitch.
That experiment was discarded; only the proven scalar-inner predicate remains.

## IndexAdd key1 task-range coalescing

Commit `87b9194` coalesces each block's consecutive Host ownership tasks into
one row interval. It splits the interval only at a real outer boundary or at
the physical UB axis tile.

The Host intentionally emits about four fine ownership tasks per hardware
AIV for load balance. The old Device loop restarted `ProcessAxisRows` at every
artificial task boundary, causing the complete resident index list to be
scanned repeatedly. Coalescing does not change row ownership, index order,
duplicate-index behavior, UB capacity, DMA layout or the public contract.

B4 INT8 proxy: `outer=1`, `axis=2048`, `inner=128`, `index=8192`, 40 AIV.

| Build | Task | AIV | Scalar | MTE2 | Vector | MTE3 |
|---|---:|---:|---:|---:|---:|---:|
| `d1ad50f` | 656.853 | 627.408 | 622.785 | 31.562 | 10.355 | 0.658 |
| `87b9194` | 217.664 | 209.472 | 205.001 | 31.583 | 10.333 | 0.168 |

Task improves by 66.86%; the near-identical MTE2 and Vector totals identify
the removed work as artificial Scalar/control amplification. The full device
matrix passed 30/30. A further 10/10 stress matrix passed for two long-index
geometries across FP16, FP32, BF16, INT32 and INT8.

The OJ route census says all five hidden IndexAdd cases use key1, but it does
not expose their exact task-range geometry. Therefore a material improvement
is plausible for dominant Case2/Case5, while the B4 percentage must not be
copied directly into an OJ prediction.

## Package and submission order

The two B4-built packages passed the embedded-source identity gate and
`unzip -t`:

| Package | SHA-256 |
|---|---|
| `square_sum_v1-key1-inner1-maxreduce-fa4d7e5.zip` | `525857fb83822071e74400d88553ad610671c27521f6b65db9e17d877ec29b78` |
| `index_add-key1-coalesced-87b9194.zip` | `5211d3aa4313763b6d07c02cb9ee81cdca7cd6cce37e2e7c8208601145fcde74` |

Submit SquareSumV1 first because Case4 contributes about 91% of its current
score and the candidate either produces a clear structural collapse or a
clean no-op. Submit IndexAdd second; its dominant hidden cases are key1 and
the candidate removes a route-independent amplification within that executor.

Do not combine either result with current route-probe timing. An OJ result is
attributed to the corresponding exact archive and commit only.
