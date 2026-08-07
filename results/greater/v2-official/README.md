# Greater v2 official hidden-case baseline

这份记录冻结 `Greater` 第一个通过全部五个官方隐藏 case 的版本。它确认了当前的
五 dtype dispatch、尾维右对齐广播分类、非对齐尾部处理和 40 AIV 多核划分能够在
官方评测环境中完整运行。该结果也是后续优化 `Greater` 的官方基线。

## 提交身份

| 项目 | 值 |
| --- | --- |
| source commit | `67b07f4376345e035e94ed50b6a87b7d2272f617` |
| source kernel SHA256 | `d9c429295ee4287b9553da867f4dcd95cf1e1a29aa88a21f1da2edb3883abd23` |
| submission archive | `greater-multicore-v2.zip` |
| archive SHA256 | `3e1f7f4388a4d301e3202ab104a170cb9f5185d425bc18b1072816deb599436b` |
| run package SHA256 | `d0af90c6ad551a24a763f52ddbfcc4b16a87e6b7bb74d293ff92c9efedc7ab05` |
| target | CANN 8.5.0, `ascend910b` |
| official submission time | 2026-08-06 21:47:57 CST |
| leaderboard snapshot | **65 / Sirius** |

提交前对 ZIP 与 `.run` 做了只读审计：外层 ZIP 完整；`.run` 包含 FP16、FP32、
BF16、INT32、INT8 五组 Ascend 910B JSON/object；ZIP 外层 kernel、`.run` 内嵌
kernel 和本地源码的 SHA256 完全一致。按仓库约定，ZIP 与 `.run` 本身不提交 Git。

## 官方结果

五个隐藏 case 均通过正确性与性能门槛，耗时总和为 `166429.536 us`。

| Case | Accuracy | Time (us) | 占总耗时 |
| --- | --- | ---: | ---: |
| Case1 | Pass | 4.1000 | 0.0025% |
| Case2 | Pass | 151168.4105 | **90.8303%** |
| Case3 | Pass | 14986.3495 | **9.0046%** |
| Case4 | Pass | 74.5220 | 0.0448% |
| Case5 | Pass | 196.1540 | 0.1179% |
| **Sum** | **5 / 5 Pass** | **166429.5360** | **100%** |

这组数据把优化范围收敛得很明确：Case2 与 Case3 合计占 `99.8349%`，其中
Case2 单独占 `90.8303%`。Case1、Case4、Case5 合计只有 `274.776 us`，当前不应
为了它们增加 fast path 或复杂度。

官方没有公开隐藏 case 的 shape、dtype 和广播模式，因此不能仅凭耗时断言 Case2
具体对应哪种输入。后续应通过公开规格驱动的本地矩阵逐步识别慢路径，保持通用
fallback，不硬编码隐藏 case。

## 与榜单相邻结果的距离

提交时第 64 名的总耗时为 `138665.012 us`。若其他 case 完全不变，本版本需要：

- 总耗时减少 `27764.524 us`，即 `16.6824%`；
- 或将 Case2 降至约 `123403.8865 us`，相对 Case2 减少 `18.3666%`。

这些数值只用于建立优化量级，不代表下一次榜单位置，因为榜单会继续变化。

## 下一阶段优化主线

下一轮重点优化 Case2 所代表的慢路径，同时用 Case3 检查泛化收益：

1. 建立覆盖大同形状、scalar、尾维 repeat、两侧广播、general broadcast 的
   真机 benchmark 矩阵，分别测试五种 dtype，并记录 kernel duration。
2. 优先检查 general broadcast 的逐元素 Scalar 地址计算；尝试合并连续尾维，
   把 element-wise 坐标展开改成连续 run 或周期性区间。
3. 对重复广播输入评估“搬入一次、UB 内复用”，减少 GM 搬运与 Scalar 调度。
4. 在确认 UB 预算后，只针对稳定的多 tile 路径评估 double buffer；一次只改变
   一个变量，并与本记录及 `v1-multicore` 真机 profile 对照。
5. 每次改动继续运行 275-case 五 dtype 矩阵，并重新确认 `.run` 内外源码哈希一致。

目前没有证据支持优先优化小 tensor 启动路径。官方总分的首要目标是减少大规模或
复杂广播路径上的 Scalar 地址生成、重复搬运和串行 tile 开销。
