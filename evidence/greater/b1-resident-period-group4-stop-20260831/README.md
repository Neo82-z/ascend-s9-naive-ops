# B1 resident four-period grouping stop

## Candidate

The accepted resident compact executor groups two contiguous 30 x 100 INT32
periods per changing-input queue slot.  This experiment generalized the
iterator and Host UB planner to group as many as four periods when:

- the reused SELF base is identical;
- changing GM and output GM remain exactly contiguous;
- the established double-buffer UB estimate fits;
- core or reuse-domain boundaries do not intervene.

For the scored-shape proxy the changing MTE2 block grows from 24 KiB to
48 KiB.  Tiling key, 40-core ownership, compact compute group size, exact
comparison chain and queue depth are unchanged.

## Correctness

The targeted `int32-cross-period-resident-reuse-self` extreme-value matrix
case passed on Ascend910B1 with CANN / 910B ops 8.5.0.

## Same-machine result

Five independent single-launch profiles, each with five profiler warmups:

| implementation | Task | Scalar | MTE2 | Vector | MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| accepted two-period + Level-0 alignment (`29c502a`) | 25.361 | 18.688 | 10.753 | 13.968 | 6.793 |
| four-period candidate (`1372c47`) | **24.580** | **16.922** | **9.198** | **13.444** | **3.616** |
| delta | **-3.08%** | -9.45% | -14.46% | -3.75% | -46.77% |

Candidate Task samples were 24.580, 24.260, 24.800, 24.220 and 24.880 us.
The substantially shorter MTE2/MTE3 windows prove that the larger physical
transfer is effective, but most of that gain is hidden by the remaining
Vector critical path.

Artifacts:

- candidate median: `/data/ma-user/resident-period-group4/profiles/greater/review-input/resident-period-group4-candidate-20260830T200455Z-p199010/int32-row-batch-20260830T200906Z/profile-summary-medians.csv`
- targeted correctness: `/data/ma-user/resident-period-group4/profiles/greater/review-input/resident-period-group4-candidate-20260830T200455Z-p199010/correctness-20260830T200821Z`

## Decision

Reject and revert under the 8% structural gate.  Do not search a three-period
intermediate: four periods already demonstrates the transport upper bound,
and the complete-kernel gain is only 0.781 us on this proxy.  Future Case2
work must shorten or fuse the exact Vector/output chain rather than merely
increase DMA aggregation.
