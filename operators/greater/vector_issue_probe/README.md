# Greater reused-row Vector issue probe

This directory is an independent compiler micro-probe. It is not linked into
Greater, does not add a tiling key, and is not copied by the official
submission packager.

The original probe fixes the workload at FP16, 8 rows, and 128 elements per
row. Three kernels compute the same elementwise Greater result between one
reused row and eight changing rows, including packed-mask materialization:

- `row_loop`: eight `Compare -> Select -> Cast` chains;
- `repeat_stride`: one high-dimensional chain with `repeatTimes=8`, zero
  repeat strides for reused sources, and one-row strides for changing inputs
  and outputs;
- `flat_count`: materialize the reused row eight times, then issue one
  count-based chain over 1024 elements.

Three additional INT32 kernels reproduce the hot shape of the reused-row Case2
proxy: 30 rows by 128 elements. All three use the exact six-stage
`Max -> EQ -> EQ -> Select -> Select -> Cast` lowering:

- `int32_row_loop`: execute one count-based chain per logical row;
- `int32_flat_materialized`: copy the reused row into all 30 UB rows, then
  execute one count-based chain over the contiguous 3840-element region;
- `int32_ub_broadcast_flat`: load the reused row once, expand it into a
  disjoint 30-row TBuf with `Broadcast<int32_t, 2, 0>`, then execute the same
  flat chain.

The two flat variants answer whether eliminating per-row Vector issue can
repay materialization, and whether replacing 30 small GM reads with one GM
read plus UB Broadcast removes the MTE2 bottleneck without relying on
high-dimensional packed-mask ABI.

Two isolated compact-batch kernels use the Case2 proxy's logical period of
`30 x 100` INT32 values. They read the same compact GM inputs and write the
same 3000 output bytes:

- `int32_row_padded_batch` reproduces production geometry by padding every UB
  row to 128 elements and executing the six-stage chain over 3840 elements;
- `int32_compact_batch` keeps the period contiguous, broadcasts a `30 x 100`
  rectangle and aligns only the complete period to 3008 Vector elements.
- `int32_gather_compact_batch` keeps the same compact transfer but uses
  `vgather` byte offsets to materialize the repeated 100-element row. The
  offset phases repeat every 25 Vector repeats, so 1600 UB offsets cover all
  3008 compute elements without relying on the unaligned Broadcast contract.
- `int32_gather_reciprocal_compact_batch` builds those offsets with the same
  reciprocal `CreateVecIndex -> Muls -> ShiftRight -> Muls -> Add -> Muls`
  chain used by production key21 at `f525694`. Its quotient scratch aliases
  the materialized-row buffer, matching the production UB lifetime.
- `int32_gather_lut_compact_batch` moves the same 1600 offsets from a
  precomputed GM lookup table. It isolates two Gather instructions from the
  Scalar cost of constructing the table inside every kernel launch.

The second variant intentionally probes an unresolved CANN contract: its
Broadcast inner extent is 400 bytes, not 32-byte aligned. A successful build
is not enough; all 3000 logical outputs must match before comparing Task time.
The candidate is retained only if its physical-NPU Task median improves by at
least 8% over `int32_row_padded_batch` under the same run.

The first gate is CANN 8.5 fused compilation. Each target enables `-g` and asks
Bisheng to write its auto-sync insertion log; CANN 8.5 rejects that logging
option when debug information is disabled:

```bash
ASCENDC_NPU_SOC=Ascend910B4 \
  ./scripts/build-greater-vector-issue-probe.sh
```

Use the concrete stepping of the available server (`Ascend910B2C`,
`Ascend910B4`, and so on). This value affects only the standalone probe; the
official Greater package continues to target generic `ascend910b`.

The fused `bisheng -x asc` driver in CANN 8.5 does not accept the operator-build
option `--save-temp-files`; that option belongs to the OPC/package pipeline and
must not be forwarded directly by this standalone CMake target. The first gate
therefore preserves every object, the verbose build log, and auto-sync logs.

Do not compare total Task duration yet: `flat_count` deliberately performs
eight MTE2 copies to materialize the reused row. The decisive compile-time
questions are whether the explicit zero-repeat-stride sources compile and
whether Compare's packed mask can be consumed across repeats by Select.
The build also produces an ACL runner. Run all variants on the physical NPU
and compare every output byte with the same host oracle:

```bash
ASCENDC_NPU_SOC=Ascend910B4 \
ASCEND_S9_GREATER_ARTIFACT_ROOT=/cache/ma-user/ascend-s9-naive-ops \
  ./scripts/run-greater-vector-issue-probe.sh \
    --suite compact-batch --warmup 20 --iterations 1000
```

After correctness passes, collect one simulator launch per variant:

```bash
ASCENDC_NPU_SOC=Ascend910B4 \
ASCEND_S9_GREATER_ARTIFACT_ROOT=/cache/ma-user/ascend-s9-naive-ops \
  ./scripts/run-greater-vector-issue-probe.sh \
    --suite compact-batch --trace
```

The trace script compares dynamic `VMAX`, `VCMP`, `VSEL`, and `VCONV` event
counts, Vector active time, synchronization events, and total kernel span.
Auto-sync logs list source insertion sites rather than loop-expanded dynamic
barriers; object size and source-level API count are likewise not performance
evidence.
