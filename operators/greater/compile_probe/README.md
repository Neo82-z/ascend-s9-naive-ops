# Greater kernel compile probe

This target compiles and instantiates the author's current `KernelGreater`
generic path for FP16, FP32, BF16, INT32, and INT8 without requiring `op_host/greater.cpp` or
`op_host/greater_tiling.h`. It is a compiler diagnostic target, not a runnable
operator and not a submission artifact.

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
```
