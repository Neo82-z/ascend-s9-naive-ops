# Greater v5 2D INNER_RUN profile

这份记录验证提交 `ec591f2` 将 key 9 从“一行 inner run”扩展为
“多行×一个 inner segment”的二维周期 tile。Device 只在每个 tile
左上角计算两侧 ND 基址，后续行通过 stride 加法递增；行方向
`stride=0` 的广播输入在 UB 中保留并跨多个输出行复用。

## 环境与正确性

| 项目 | 值 |
| --- | --- |
| implementation commit | `ec591f2` |
| target | CANN 8.5.0, `ascend910b` |
| device | device 0, Ascend 910B environment |
| frequency | 1650 MHz |
| profile timestamp UTC | `20260813T095604Z` |
| metric | `PipeUtilization` |
| kernel | `Greater_0be8981c4e1d312ebe09a9b4a1e6ad7e_9` |
| correctness | 官方 Case1 通过；完整本地 correctness matrix 通过 |

## 目标 shape 和调度

```text
self   = [2024, 1]
other  = [1, 3000]
output = [2024, 3000]  # 6,072,000 elements, FP16
```

`innerRunLength=3000`，只需一个 inner segment。Host 将 2024 行分为
40 个 row tile，每个 tile 约 51 行，最终启动 40 AIV。对该 pattern，
`other` 的行 stride 为 0，因此每核只把一份 3000 元素行向量
搬入 UB，然后在该核的多个输出行中复用。

| 调度量 | 一维 key 9 模型 | 二维 key 9 | 变化 |
| --- | ---: | ---: | ---: |
| work units | 2024 | 40 | **-98.0237%** |
| 两侧 ND 基址初始化 | 4048 | 80 | **-98.0237%** |
| 基址初始化减少倍数 | 1x | **50.6x fewer** | - |

上表是由 tiling 参数确定的调度模型统计，不是把不同口径的
官方隐藏 case 与本地 shape 强行相除得到的加速比。

## 910B 实测

| Metric | Result |
| --- | ---: |
| Task Duration | **33.520672 us** |
| Block Dim | **40** |
| profiled cores | **40** |
| AIV time mean | 29.791500 us |
| Scalar time mean | 16.308939 us |
| Scalar ratio mean | 54.5483% |
| MTE2 time mean | 1.369000 us |
| Vector time mean | 13.552364 us |
| Vector ratio mean | 45.5663% |
| MTE3 time mean | 13.345803 us |

Profile 只报告 MTE2/MTE3 active bandwidth 低于 80%，不再报告
`aivector compute usage lower than 20%`。MTE2 平均时间降到 `1.369 us`，
与广播行向量在 UB 内跨行复用的设计一致。

`batched_wall_mean_us=30067.972` 含 Python、框架和同步开销，且只测
一次，不作为 kernel 性能结论；本报告以 msprof 的 AI Core
`Task Duration` 为准。

## 耗时降低比例的口径

当前仓库没有保存改造前一维 key 9 在同一 shape、同一 CANN
和同一 msprof 参数下的 Task Duration，因此不伪造“实测耗时下降
X%”。本次可严格复现的降低比例是 ND 基址初始化和 work unit
数量的 **98.0237%**。

历史 v5 官方隐藏 Case2 为 `1346.5 us`，但它可能由多个未公开
shape 组成，不能与当前单一 shape 的 `33.520672 us` 直接作为
同口径对比。等当前版本提交官方后，再增补隐藏 Case2 和
`prof_sum` 的真实前后变化。

## 结论

二维周期 tiling、基址递增和 UB 跨行复用已被真机正确性与
PipeUtilization 联合验证。后续优化点已从“每行 ND 除法/取模和
重复 MTE2”转移到每行队列生命周期、Scalar 循环控制、Vector 计算和
MTE3 输出。
