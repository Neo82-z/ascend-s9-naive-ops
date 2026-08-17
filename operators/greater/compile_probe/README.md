# Greater kernel compile probe

This target compiles and instantiates all single-buffer `KernelGreater`
handlers used by keys 0-9 for FP16, FP32, BF16, INT32, and INT8. This prevents
side-specific or INNER_RUN template errors from hiding behind a successful
contiguous-path probe. It does not compile
`op_host/greater.cpp`, but it intentionally includes the shared
`op_host/greater_tiling.h` contract and initializes the kernel through the same
`GreaterTilingData` type as production. It is a compiler diagnostic target,
not a runnable operator or submission artifact.

Pipeline specializations for keys 10/11 are still validated by the production
package build, whose generated tiling-key compilation remains authoritative.

On the verified 910B2C machine:

```bash
source /usr/local/Ascend/cann-8.5.0/set_env.sh
./scripts/build-kernel-probe.sh
```

Each source compilation contains exactly one kernel entry. The five output
objects are written below:

```text
build/greater-probe-Ascend910B2C/out/fatbin/greater_compile_probe_fp16/
build/greater-probe-Ascend910B2C/out/fatbin/greater_compile_probe_fp32/
build/greater-probe-Ascend910B2C/out/fatbin/greater_compile_probe_bf16/
build/greater-probe-Ascend910B2C/out/fatbin/greater_compile_probe_int32/
build/greater-probe-Ascend910B2C/out/fatbin/greater_compile_probe_int8/
```

To test another concrete 910B stepping with fused compilation, override the
probe-only SoC value:

```bash
ASCENDC_NPU_SOC=Ascend910B2 ./scripts/build-kernel-probe.sh
```

The package build intentionally continues to use the organizer-facing generic
compute unit `ascend910b`. `ASCENDC_NPU_SOC` applies only to this standalone
compile probe.

The smallest manual upload preserving include paths contains:

```text
scripts/build-kernel-probe.sh
operators/greater/compile_probe/
operators/greater/op_kernel/greater.cpp
operators/greater/op_host/greater_tiling.h
```
