# Greater scalar-row batching 正反序 A/B

日期：2026-08-15。结论：当前 `db1 + scalar-row-batch r8` 组合不满足保留
门槛，正式配置继续使用 `core0-mte3r8-db1-rb0`。两轮真机数据同时证明批行
能显著减少 Scalar 工作，也证明当前八行整批依赖会稳定损失跨 lane overlap；
key 12 的短行正序收益不能在反序复现，key 13 两轮均无保留价值。

![Greater scalar-row batching forward/reverse pipeline](assets/scalar-row-batch-forward-reverse.svg)

## 实验与证据完整性

- 平台：CANN Community Edition 8.5.0、Ascend 910B、AICore 1650MHz；
- 固定 `core cap=0`（实际 40 AIV）、`MTE3 batch rows=8`、路径局部 double
  buffer ON；唯一变量为 scalar-row-batch OFF/ON；
- 正序为 `OFF -> ON`，反序为 `ON -> OFF`；每个状态独立 build/install，
  通过五 dtype `--large` correctness 后对 7 个 FP16 probe 各 profile 5 次；
- 合并包 SHA256 为
  `6c9fdfedaf004bb3e1696c60af492501de0552695a48882033a60dfcff24ff3e`；
  包含 140 份 `PipeUtilization.csv`、140 份 `OpBasicInfo.csv`、两个 controller
  和四套轻量 build evidence；575 个 manifest 文件全部通过 SHA256 复核；
- 四套 `dirty.patch` 均为空。正反序 Git commit 不同，但 Host/Kernel 源码
  SHA256 分别固定为 `d60c589e...557d80` 与 `aa8dde2d...2bab1`，因此编译输入
  的算子源码一致。

| Order | State | Experiment | Commit | RUN SHA256 |
| --- | --- | --- | --- | --- |
| Forward | OFF | `core0-mte3r8-db1-rb0-20260814T163845Z-p6786` | `3b52ccb` | `7fc73d47...6547c5` |
| Forward | ON | `core0-mte3r8-db1-rb1-20260814T165407Z-p58938` | `3b52ccb` | `ec701f79...6c399d` |
| Reverse | ON | `core0-mte3r8-db1-rb1-20260815T032339Z-p24273` | `48c84d5` | `04758c12...b0c083` |
| Reverse | OFF | `core0-mte3r8-db1-rb0-20260815T033953Z-p74847` | `48c84d5` | `d6d3f55e...343e6e` |

四个状态的 correctness matrix 均为 `360/360`。OFF 的四个候选均命中 key 9；
ON 的 self-scalar 命中 key 12，other-scalar 命中 key 13；三个 control 在两轮
均保持预期 key 9、key 9、key 11。

## Task 的正反序结论

`Balanced` 是两轮 `ON/OFF` Task 比值的几何平均，只用于抵消固定执行顺序的
一阶影响，不作为置信区间或显著性检验。

| Probe | Forward | Reverse | Balanced | Pooled median | 决定 |
| --- | ---: | ---: | ---: | ---: | --- |
| key 12，short run 100 | -11.91% | +1.72% | -5.34% | -3.94% | 符号不一致，不保留 |
| key 13，short run 100 | +13.09% | +3.36% | +8.12% | +0.80% | 两轮回退 |
| key 12，long run 3000 | -0.76% | -1.38% | -1.07% | -0.79% | 接近测量噪声 |
| key 13，long run 3000 | 0.00% | +10.55% | +5.14% | +6.95% | 无收益且反序回退 |

key 12 short 的五次 Task CV 在正序 OFF/ON 为 `4.02%/5.55%`，反序为
`4.59%/5.30%`；反序 `+1.72%` 小于单组波动。它仍可能含有约几个百分点的
净收益，但已经不满足“两个顺序均下降”的赛前接受条件，不能进入正式包。
key 13 short 则在两个顺序都回退；其 order-balanced `+8.12%` 足以否定当前
实现。

## Short-run 流水字段中位数

`Overlap = median(MTE2 + VEC + MTE3) / median(AIV mean)`，字段按五次 profile
独立取中位数，因此表中三个 lane 中位数直接相加可能与记录的 stage-sum
中位数有轻微差异。

| Path/order | State/key | Task | AIV mean | Scalar | MTE2 | VEC | MTE3 | Overlap | Spread |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| self / forward | OFF/key9 | 627.493 | 608.557 | 307.729 | 489.628 | 79.170 | 239.866 | 1.331 | 5.54% |
| self / forward | ON/key12 | 552.771 | 536.370 | 122.116 | 385.583 | 79.175 | 215.741 | 1.267 | 6.10% |
| self / reverse | ON/key12 | 618.940 | 588.858 | 122.309 | 426.033 | 79.175 | 223.555 | 1.252 | 9.49% |
| self / reverse | OFF/key9 | 608.500 | 592.834 | 307.322 | 476.694 | 79.170 | 237.808 | 1.338 | 5.17% |
| other / forward | OFF/key9 | 573.291 | 557.683 | 307.178 | 438.002 | 79.170 | 241.368 | 1.360 | 5.49% |
| other / forward | ON/key13 | 648.353 | 629.879 | 124.853 | 500.448 | 79.173 | 200.772 | 1.233 | 7.53% |
| other / reverse | ON/key13 | 669.660 | 650.343 | 124.906 | 504.134 | 79.173 | 216.627 | 1.226 | 7.96% |
| other / reverse | OFF/key9 | 647.920 | 628.072 | 307.726 | 509.691 | 79.170 | 244.337 | 1.327 | 5.78% |

最稳定的机制信号不是单个 Task 数字，而是四条候选在两个顺序中都发生同一
变化：Scalar mean 下降约 `44%..60%`，同时 overlap 全部下降约
`0.064..0.139`。当前实现把逐行队列生命周期合并为粗粒度的“整批 MTE2 ->
整批 Vector -> 整批 MTE3”；总 lane 工作减少，但 batch 之间缺少足够的
MTE2/Vector/MTE3 重叠。

key 12 short 正序的 MTE2 下降 `21.25%`，足以覆盖 overlap 损失并得到
`11.91%` Task 收益；反序 MTE2 只下降 `10.63%`，虽然 Scalar 和 MTE3 仍然
下降，Task 却回退 `1.72%`。因此原先“主要修 key 13 的 operand copy 顺序”
不足以解释全部数据；批大小和 batch 级流水依赖是更上游的问题。

## Controls

| Control | Forward ON/OFF | Reverse ON/OFF | Balanced |
| --- | ---: | ---: | ---: |
| two-sided 3000 / key9 | +5.88% | -0.59% | +2.59% |
| reverse two-sided 3000 / key9 | +1.21% | -0.47% | +0.37% |
| db reuse-other / key11 | -0.05% | -0.03% | -0.04% |

两个约 17us control 的 CV 为 `2.3%..6.0%`，不适合用单轮 1us 差值解释机制；
约 342us 的 key 11 control 在四个状态间稳定到 `0.05%` 内，说明反序没有
出现足以解释候选变化的全局设备漂移。

## 决定与下一轮最小实验

两轮自动规则均输出：

```text
all_candidate_tasks_down=false
all_candidate_scalars_down=true
retain_scalar_row_batch=false
```

决定：保持 key 12/13 代码和 reporter 作为默认关闭的实验路径，正式构建显式
使用 scalar-row-batch OFF；不以当前 key 12 的 order-balanced 估计替代预设
门禁。

下一轮按以下顺序推进：

1. 对 short-run 采集 key `9 <-> 12` 与 key `9 <-> 13` 的同核 instruction
   trace，检查 queue wait、同步、flow distance 和 lane overlap；
2. 在不改算法的前提下先比较 scalar batch rows `4` 与 `8`，验证更细粒度能否
   换回 overlap；只有 r4 有正向证据才新增独立的 scalar-batch 参数；
3. 若 r4 有效，再评估路径局部的“两 slot x 四行”batch-level double buffer。
   它比直接双缓冲八行更可能覆盖 long-run 的 128KiB UB 门槛；
4. key 12 与 key 13 分开决策。任何一个方向失败都继续回退 key 9，不再把两者
   作为必须同时开放的实现单元。

## 证据边界

- 本记录足以拒绝当前 r8 组合，但不能宣称 rb0 是未测试设计空间中的全局最优；
- PipeUtilization 的 lane active time 是累计值，不是可直接首尾拼接的真实
  timeline；流水图用 AIV/Scalar 标记和 overlap 辅助解释，最终依赖关系仍以
  instruction trace 为准；
- 原始 profiler dump、RUN、安装树和合并分析包继续保存在 Git 忽略目录；Git
  只提交本摘要、哈希、实验身份与可复盘流水图。
