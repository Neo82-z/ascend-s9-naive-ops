# CANN 8.5 compile findings

These findings come from the headers installed on the verified CANN 8.5.0
910B2C development machine. They are compiler-facing observations only; this
file does not prescribe the final Greater algorithm.

## Toolchain result

A standalone no-op Ascend C kernel compiled and linked successfully through
the `ASC` CMake language plugin with:

```text
--aicore-only --npu-soc=Ascend910B2C --cce-auto-sync -x asc
```

The same fused path rejected the legacy option:

```text
--cce-aicore-arch=dav-c220-vec
```

Use `scripts/build-kernel-probe.sh` to compile and instantiate the current
`Greater<float>` draft without waiting for host/tiling code.

## Expected first compiler blockers

1. The `VecInfo<int32_t>` specialization is missing the closing `>` before its
   class body.
2. The public level-2 fill API is `Duplicate(dst, scalar, count)`, not
   `VecDup(dst, scalar, count)`.
3. `DataCopyPad` does not accept a byte count as its third argument. GM-to-UB
   requires `DataCopyParams` plus `DataCopyPadParams`; UB-to-GM requires
   `DataCopyParams`.
4. The level-2 tensor compare form is:

   ```cpp
   Compare(dstMask, src0, src1, CMPMODE::GT, count);
   ```

5. The level-2 two-tensor select form is:

   ```cpp
   Select(dst, selMask, src0, src1, SELMODE, count);
   ```

6. The level-2 cast form takes `RoundMode`, not `CAST_TYPE`:

   ```cpp
   Cast(dst, src, roundMode, count);
   ```

7. Copying GM data directly into a C++ scalar address with
   `DataCopy(&scalar, globalTensor, bytes)` is not a valid GM-to-Scalar path.

The relevant installed interface headers are:

```text
x86_64-linux/asc/include/basic_api/kernel_operator_data_copy_intf.h
x86_64-linux/asc/include/basic_api/kernel_operator_vec_cmpsel_intf.h
x86_64-linux/asc/include/basic_api/kernel_operator_vec_duplicate_intf.h
x86_64-linux/asc/include/basic_api/kernel_operator_vec_vconv_intf.h
```

After the compiler reaches these APIs, fix diagnostics in source order and
re-run the probe after each narrow change. A successful object build still
does not validate output semantics, tail safety, UB budget, or pipeline
synchronization.

