# Greater reused-row Vector issue probe

This directory is an independent compiler micro-probe. It is not linked into
Greater, does not add a tiling key, and is not copied by the official
submission packager.

The probe fixes the workload at FP16, 8 rows, and 128 elements per row. Three
kernels compute the same elementwise Greater result between one reused row and
eight changing rows, including packed-mask materialization:

- `row_loop`: eight `Compare -> Select -> Cast` chains;
- `repeat_stride`: one high-dimensional chain with `repeatTimes=8`, zero
  repeat strides for reused sources, and one-row strides for changing inputs
  and outputs;
- `flat_count`: materialize the reused row eight times, then issue one
  count-based chain over 1024 elements.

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
therefore preserves the three objects, verbose build log, and auto-sync logs.

Do not compare total Task duration yet: `flat_count` deliberately performs
eight MTE2 copies to materialize the reused row. The decisive compile-time
questions are whether the explicit zero-repeat-stride sources compile and
whether Compare's packed mask can be consumed across repeats by Select.
Dynamic Vector instruction counts and mask-layout correctness require the
later runnable simulator wrapper.

Only after the three variants compile should a runnable simulator wrapper be
added. The second-stage trace must verify correctness and compare dynamic
Vector instruction counts; object size and source-level API count are not
performance evidence.
