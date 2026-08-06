# Greater v1 multicore chronology

## 从广播泛化到多核

- Host 完成尾维右对齐广播解析，并把 shape 分类为 same-shape、两种 scalar、
  两种 flat-repeat 和 general broadcast。
- 增加 FP16、FP32、BF16、INT32、INT8 dtype dispatch；INT32 保留精确 Scalar
  比较，避免先转 FP32 后丢失大整数相邻值。
- Host 从平台信息获取 AIV 数量，按 Vector 长度对齐每核区间；kernel 使用
  `GetBlockIdx()` 取得全局起点和本核长度。

## 干净构建暴露的 dtype 问题

增量构建曾只保留 FP16/FP32 kernel，导致 BF16 执行时表现为
`Greater do tiling failed`。清理 build 后，五 dtype 编译真正展开，并暴露
`Duplicate<signed char>` 的编译期 static assertion。

CANN 8.5 的 910B Duplicate 不支持 int8_t 输出。修复只影响 INT8 scalar
broadcast：使用 `SetValue` 精确填充输入 UB，再 Cast 到 half 执行原有 Vector
Compare。重新构建后五个 kernel hash 均生成成功。

## 第一份大 shape 多核 profile

FP16 `[2024, 3000]` same-shape accuracy 通过。Host 发射 40 个 block，与本地
分块模型一致；每核约 151K 元素和 19 个 tile。

真机 PipeUtilization：

```text
Task Duration(us): 38.480770
Block Dim: 40
per-core AIV mean: 36.005546 us
per-core AIV min/max: 34.150303 / 37.823029 us
```

MTE2 是最长的 lane 活动窗口，Vector 每核恒定约 4.20 us；但 lane 可重叠，不能
把各项直接相加。队列深度仍为 1，因此该记录成为后续 FP16 double-buffer 实验的
对照组。

## 完整正确性矩阵

同一安装包随后完成五种 dtype 的完整设备矩阵。FP16、FP32、BF16、INT32、INT8
各 55 个用例，共 `275 / 275` 通过。覆盖空 tensor、非对齐尾部、tile 边界、
右对齐广播、两侧广播、rank-8 广播与公开规格中的大 shape 类。至此该版本具备
提交官方隐藏 case 的本地正确性前提。
