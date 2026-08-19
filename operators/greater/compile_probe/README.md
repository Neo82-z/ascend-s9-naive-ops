# Greater kernel compile probe

This target compiles and instantiates the contiguous `KernelGreater` path for
FP16, FP32, BF16, INT32, and INT8. It does not compile
`op_host/greater.cpp`, but it intentionally includes the shared
`op_host/greater_tiling.h` contract and initializes the kernel through the same
`GreaterTilingData` type as production. It is a compiler diagnostic target,
not a runnable operator or submission artifact.

The normal probe entry remains key 0.  Its INT32 source also contains one
compile-only synthetic key-9 call so Bisheng instantiates the single-buffer
reused-row batch executor added for INT32.  Other tiling-key-specific handlers,
including the double-buffer pipeline specializations, are still validated by
the production package build because CANN compiles each `TILING_KEY_VAR` as a
separate kernel specialization.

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
