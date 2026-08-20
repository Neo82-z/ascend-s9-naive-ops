# Greater reused-row Vector issue probe

This directory is an independent compiler micro-probe. It is not linked into
Greater, does not add a tiling key, and is not copied by the official
submission packager.

The probe fixes the workload at FP16, 8 rows, and 128 elements per row. Three
kernels compute the same elementwise maximum between one reused row and eight
changing rows:

- `row_loop`: eight `Max(..., 128)` API calls;
- `repeat_stride`: one high-dimensional `Max` call with `repeatTimes=8`, a
  zero repeat stride for the reused source, and one-row strides for the
  changing source and destination;
- `flat_count`: materialize the reused row eight times, then issue one
  `Max(..., 1024)` count call.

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
eight MTE2 copies to materialize the reused row. The decisive first question is
whether the explicit zero-repeat-stride source compiles. Dynamic Vector
instruction counts require the later runnable simulator wrapper.

Only after the three variants compile should a runnable simulator wrapper be
added. The second-stage trace must verify correctness and compare dynamic
Vector instruction counts; object size and source-level API count are not
performance evidence.
