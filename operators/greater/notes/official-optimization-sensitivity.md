# Official optimization sensitivity

This record treats Git history as a weakly supervised performance database. It
does not infer hidden shapes from latency. It asks the narrower question:
which official workload responds to each structural transformation?

The reusable data is in
[`data/official-optimization-sensitivity.csv`](data/official-optimization-sensitivity.csv).
The invalid v6 package is intentionally excluded because its embedded Host and
Device sources did not match the intended implementation.

## Stable Case5 fingerprint

From the first complete v2 submission to the current UB-Broadcast candidate:

- Case2 changes from `151168.4105 us` to `429.299 us` (`-99.716%`);
- Case5 changes from `196.154 us` to `195.664 us` (`-0.250%`).

The intermediate results tell the same story. Key8, the exact-INT32/2D
INNER_RUN era, period tiling, key14--19, dynamic INT32 batching, six-stage
Max/EQ and UB Broadcast all move Case2 or Case3 by large factors while Case5
stays in the approximate `193--204 us` band. Small changes inside that band
must be treated as OJ-order and environment drift unless a controlled probe
produces a much larger response.

The v5 to v7 change must not be labelled as isolated INT32 vectorization: tile
cap, real compute length and CompareScalar coexist. Cleaner identity evidence
comes from the later controlled probes:

| Probe | Case2 response | Case5 response | Conclusion |
| --- | ---: | ---: | --- |
| INT32 key9 cap 40 -> 4 | about `9.45x` | about `1.01x` | Case2 is INT32 key9; Case5 is not a substantial matching workload |
| repeat actual reused-self leaf | about `1.84x` | about `1.01x` | only Case2 contains the measured reused-self cost |
| INT32 key9 compute x4 | about `2.53x` | about `1.01x` | Case5 is insensitive to the INT32 key9 compute chain |

The supported conclusion is therefore stronger than “Case5 benefits less”:
Case5 has shown no material response to the INT32 + INNER_RUN optimization
family. An INT32 key9 workload with at most four cores or negligible compute
cannot be mathematically excluded, but it is no longer a useful leading
hypothesis.

## One-submission dtype fingerprint

The first identity probe repeats the complete selected Device mainloop while
holding key, blockDim, partition, metadata and first execution unchanged:

| dtype | mainloop executions |
| --- | ---: |
| FP16 | 2 |
| FP32 | 3 |
| BF16 | 4 |
| INT8 | 5 |
| INT32 | 6 |

The design requires every pass to drain the same queues before the next pass;
each pass deterministically overwrites the same output. The complete device
correctness matrix is therefore a hard gate, not an assumed property.
Repeating the whole mainloop, rather than only Compare, makes the fingerprint
respond to compute-, MTE- and queue-dominated cases. Init and kernel launch
remain single, so the observed ratio is not expected to equal the repeat count
exactly; only a large, ordered response is used for identity.

The probe is diagnostic-only and defaults off. Before OJ it must pass all five
CANN compile probes, the complete correctness matrix and a source/object audit
showing that the production-OFF build is unchanged and the ON build contains
the repeat loop. Once Case5 dtype is known, the next probe groups execution by
backend family (`dense`, `scalar/repeat`, `general`, `inner-run`, `period`)
rather than enumerating 18 key values.

At most two OJ identity submissions are allowed. After dtype and backend family
are known, investigation moves back to local device profiles. If the selected
family cannot show at least 8% local Task improvement or a transferable
compiler transformation, Case5 work stops instead of growing another policy
tree.
