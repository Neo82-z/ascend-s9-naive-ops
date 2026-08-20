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
  ./scripts/run-greater-vector-issue-probe.sh
```

After correctness passes, collect one simulator launch per variant:

```bash
ASCENDC_NPU_SOC=Ascend910B4 \
ASCEND_S9_GREATER_ARTIFACT_ROOT=/cache/ma-user/ascend-s9-naive-ops \
  ./scripts/run-greater-vector-issue-probe.sh --trace
```

The trace script compares dynamic `VMAX`, `VCMP`, `VSEL`, and `VCONV` event
counts, Vector active time, synchronization events, and total kernel span.
Auto-sync logs list source insertion sites rather than loop-expanded dynamic
barriers; object size and source-level API count are likewise not performance
evidence.
