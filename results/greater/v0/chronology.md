# Greater v0 chronology

这份时间线记录从首个手写 kernel 到 v0 profile 的主要问题。它保留失败的原因，
避免后续把环境、API 约束或生成系统问题误判为算法问题。

## Repository and build scaffold

- 建立每算子独立的 `op_host`、`op_kernel` 和 CMake 目标。
- 固定 CANN 8.5.0 和 `ascend910b`，先做同形状 FP16/FP32 correctness path。
- 增加 metadata build、device doctor、kernel compile probe、official runner benchmark
  与 submission staging 脚本。
- CMake autogen 目录曾残留重复 kernel source mapping，导致同一 `Greater` 被错误地
  识别为只支持 `ascend910`。清理并重新 configure 后确认一个 source mapping；
  `npu_op_kernel_sources` 不重复写 `COMPUTE_UNIT`。

## Compile blockers and lessons

1. `VecInfo<int32_t` 模板特化缺少 `>`，BiSheng 首先暴露普通 C++ 语法错误。
2. `CAST_TYPE` 不是当前 CANN 8.5 `Select` 调用所需的枚举；API 形状必须以安装
   版本头文件和实际编译器诊断为准。
3. `DataCopyPad` 的 GM→UB 与 UB→GM overload 不对称；输出方向最终使用对应的
   `DataCopyExtParams` overload，不能仅凭函数名判断参数合法。
4. host op metadata 的 dtype 列表必须完整，否则 opbuild 会报
   `The dtype size of input[0] ... is 0`，kernel 尚未开始编译。
5. `validLength * sizeof(T)` 的类型是 `size_t`，放入 `uint32_t` initializer 会触发
   narrowing；修复为 `validLength * static_cast<uint32_t>(sizeof(T))`。
6. dav-c220 上 FP32→uint8 的直接 `Cast` path 不可用。v0 保持 FP16/FP32 原类型
   Compare，随后用 FP16 0/1 承接 Select，再执行 F16→U8 Cast。这里的 `half 0/1`
   是 FP16 编码的数值零和一，不是把 FP32 输入降精度后再比较。
7. kernel source mapping 与 host 声明的目标必须一致；旧 autogen 内容不能当作
   source of truth。

## First complete device build

设备构建最终同时生成两个 kernel hash（FP16/FP32），并完成：

```text
Built target Greater_ascend910b
Built target greater_kernels_ascendc_bin_ascend910b_gen_ops_config
Built target binary
```

本地安装的 customize OPP 提供 `libcust_opapi.so`。官方 PyTorch runner 只编译
薄扩展，调用链为：

```text
Python / torch_npu
  -> custom_ops_lib.so
  -> aclnnGreater
  -> customize opapi / host tiling
  -> Greater AI Vector Core kernel
```

## Accuracy, benchmark and profiling

- 公开 case 1 accuracy 通过。
- official runner 评分窗口中位数为 3.49 us。
- PipeUtilization 显示 Scalar 58.56%，Vector 3.72%；第一个优化目标不应是
  Compare 算术本身。
- `msprof op simulator --soc-version=Ascend910B` 失败，因为泛型目录没有
  `libruntime_camodel.so`。安装中存在 `Ascend910B1` runtime；将
  `LD_LIBRARY_PATH` 与 `--soc-version` 同时切到 B1 后成功。
- official runner 会继续执行剩余 benchmark 调用；`--launch-count=1` 只限制采集，
  不让 Python 立即退出。第一份 trace 生成后终止长时间模拟，并保留完整单 kernel
  产物。
- simulator build 未加 `-g`，因此能看到指令和 pipeline flow，但不能映射到
  `greater.cpp` 源码行。

## Frozen boundary

v0 截止点为 commit `716d5f2`。之后本地出现的 aligned one-tile tiling key 和
`DataCopy` fast path 尚未完成设备 accuracy、runner benchmark 或新 trace，不属于
v0，也不能据静态代码宣称加速。
