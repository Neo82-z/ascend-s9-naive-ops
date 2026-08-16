# Greater direct-scalar r4 / r8c4 最终实验

日期：2026-08-15。结论：`pipe-r8c4` 不满足保留门槛；它确实增加了 lane
overlap，但同时增加 Scalar、MTE2 和多数 MTE3 active time，四个 probe 中只有
key 13 long 得到 `-0.79%` 的 order-balanced Task 改善。该单点小收益不能覆盖
另外三点的回退，也不能在正反序中稳定复现。当前正式配置继续保持
scalar-row-batch OFF / key 9。

![Greater direct-scalar mono-r4 versus pipe-r8c4](assets/scalar-pipeline-r4-vs-r8c4.svg)

机器可读数据：

- [四个 probe 的正反序中位数与 balanced stage delta](data/scalar-pipeline-r4-vs-r8c4-summary.csv)；
- [四个 probe 的 80 个原始 Task Duration](data/scalar-pipeline-r4-vs-r8c4-repeats.csv)。

## 实验身份与证据边界

- CANN 8.5.0、物理 Ascend 910B4 V1、通用 package compile target
  `ascend910b`、simulator target `Ascend910B1`、40 AIV、FP16；每个
  state/probe 独立 profile 5 次。旧记录曾把 simulator target 误写成物理型号，
  现已按同期 `npu-smi`、[`env.md`](../../../env.md) 和 v0 环境记录拆开；
- forward：`mono-r4 -> pipe-r8c4`；reverse：`pipe-r8c4 -> mono-r4`；
- controller commit：`a97d0ff024fe3640f74474233a1f6ceb18e3b7aa`，tracked
  worktree 为 clean；归档工具 commit：`f163117d31f3459b4782cc2c89c7099edcbb2575`；
- `mono-r4`：`core0-mte3r8-db1-rb1-r4`，logical/physical batch 都为 4，
  pipeline OFF；
- `pipe-r8c4`：`core0-mte3r8-db1-rb1-r8-pipe2x4`，logical batch 为 8，
  两个 4 行 slot，pipeline ON；
- 两个 build 都通过五 dtype CANN compile probe 和完整 `380/380` correctness；
  FP16/FP32 均覆盖完整 r8、5/6/7 行尾部和 core/period 边界；
- 中断归档
  `scalar-pipeline-final-20260815T094301Z-interrupted-trace-analysis.tar.gz`
  的 SHA256 为
  `354debcfb9ce4f2ee397612796f84ab60dd578e45adf4dc82e07947e7f74adae`。
  归档含四份 median summary、140 份 `PipeUtilization.csv`、140 份
  `OpBasicInfo.csv`、两套 build identity 和空 dirty patch；内部 526 个 SHA256
  均通过复核。

本次提交保存可复盘的最小数据，而不把重复 profiler dump、RUN、安装树或
595KiB 分析归档放进 Git。图中的曲线来自 80 个原始 `OpBasicInfo.csv` Task
值；表中的 balanced 值是 forward/reverse 中位数的几何平均。

> 数据门禁补记（2026-08-16）：本轮历史 profiler application 在同一进程中先
> 发 correctness launch，且当时使用 `warmup=0 / launch-count=1`，没有 MSTX
> 范围证明被选中的是 warmup 后的 measurement launch。因此这些结果仍可复盘
> 已拒绝候选的正反序相对行为，但标记为 `legacy-unverified`，不直接进入新的
> cost-model 标定集。当前脚本已改为 correctness -> 5 次 warmup -> MSTX 内
> 1 次 measurement，并强制唯一 `OpBasicInfo.csv`/`PipeUtilization.csv`。

## Task 结果

| Path | Run | mono-r4 balanced | pipe-r8c4 balanced | pipe 相对 r4 | 决定 |
| --- | ---: | ---: | ---: | ---: | --- |
| key 12 / self scalar | 100 | 602.042us | 604.157us | +0.35% | 不保留 |
| key 13 / other scalar | 100 | 629.921us | 656.319us | +4.19% | 不保留 |
| key 12 / self scalar | 3000 | 49.510us | 50.085us | +1.16% | 不保留 |
| key 13 / other scalar | 3000 | 49.270us | 48.880us | -0.79% | 小于噪声且顺序异号 |

正反序分别观察时，四条路径依次为：

| Path | Forward | Reverse |
| --- | ---: | ---: |
| key 12 / run 100 | +0.74% | -0.03% |
| key 13 / run 100 | -0.62% | +9.24% |
| key 12 / run 3000 | +3.46% | -1.08% |
| key 13 / run 3000 | -1.74% | +0.16% |

没有一条路径同时满足两个顺序 Task 下降。三个 control 的 balanced 变化为
`-0.06%`、`-0.12%`、`-0.06%`，稳定 key 11 control 的单序最大变化为
`0.06%`，远小于 key 13 short 的 `+9.24%` 反序回退；因此不能用全局设备漂移
解释候选失败。

## 流水解释

下表是 `pipe-r8c4 / mono-r4 - 1` 的 forward/reverse 几何均值：

| Path | Task | AIV | Scalar | MTE2 | MTE3 | overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| key 12 / run 100 | +0.35% | +0.17% | +7.62% | +23.01% | +3.48% | +13.88% |
| key 13 / run 100 | +4.19% | +4.95% | +4.19% | +24.66% | +7.89% | +11.89% |
| key 12 / run 3000 | +1.16% | -0.00% | +4.83% | +12.91% | +12.51% | +12.10% |
| key 13 / run 3000 | -0.79% | -2.05% | +8.22% | +11.65% | -2.18% | +8.09% |

这组数据回答了上一轮的物理问题：把 logical r8 拆成 `2 slots x 4 rows` 能恢复
overlap，但 overlap 不是免费的。额外 slot、组边界和同步使每个 logical group
的 Scalar/MTE2 管理工作上升，且多数路径的 MTE3 active time 也上升；增加的
并发不足以抵消增加的总工作。`PipeUtilization` 只能证明 active-time 结构，不能
定位到具体 wait 指令，因此这里不进一步宣称是某一条 barrier 或 queue API。

## Trace 中断

首份 simulator trace 错用了 6,072,000 元素性能 probe，运行约 36 分钟后写
`visualize_data.bin` 失败，随后 controller 因工作盘 `ENOSPC` 中断。补采的
10,880 元素小 probe 只留下 simulator core-duration 文本，没有生成可比较的
`trace.json`/manifest。故本轮没有有效 instruction trace；这限制机制定位，
但不影响 correctness、硬件 Task 数据、control 门禁或拒绝 `pipe-r8c4` 的决定。

后续不再为已拒绝候选补 trace；现有证据足以删除 key 12/13，并保持正式
scalar-strip 模式走 key 9。
