# Case2 optimization roadmap

记录日期：2026-08-26。

这份路线图把 Case2 后续工作从“继续尝试 key9 优化”收敛为一条带门禁的流程：先冻结
可比较的测量身份，再确认隐藏热点的物理形态，最后只为已证实的事务缺口开发策略。
在归因完成前不新增 Device executor。

## 当前状态

- 官方评测大头仍是 Case2；历史定位为 INT32、logical key9、reused-row 路径，但隐藏
  Case2 的 shape、调用权重和 physical strategy 构成仍未知。
- accepted golden package reference 为
  `1b433082be17548b7ba94a798ae80e99b9f17d73`。
- production Host planner 已能从 UB 容量反解合法 `batchRows`，并用 issue-cost gate 在
  4096 与 2048 tile 间选择；它解决的是合法性和部分已校准布局，不等于已经证明覆盖
  隐藏 Case2。
- 公开短-run proxy `(2024,30,100)` 已达到 `batchRows=30`、接近 100% fast-path
  coverage；不能再把 Case2 简化为“把 batch 从 1 扩到 2/4”。
- 4097/9001 等多 segment 布局可能停在较小 batch，真正待确认的是 period、segment、
  core partition 与 UB 共同造成的覆盖和事务几何缺口。
- B1 只用于机制和同机相对 A/B。正式性能结论必须来自 CANN 8.5 / Ascend910B4；B4
  有 40 AIV、96 MiB 标称 L2，不能把 B1 的绝对时间外推过去。

## 排期与门禁

| 阶段 | 预计时间 | 目标 | 完成门禁 |
| --- | ---: | --- | --- |
| P0 测量协议 | 0.5 天 | 固定 source/config、SoC、CANN、频率、warmup/repeat、cache state 和 kernel-task 口径 | 任一身份变化都会产生新的比较组；stream event 只作 launch/dispatch 诊断，kernel task 以 msprof 为准 |
| P1 planner 与路由审计 | 0.5–1 天 | 证明 key、blockDim、tile、batch、segment、UB 和 fast/fallback coverage 可复现 | 模型 key 与 B4 实测 key 一致；UB 不越界；同配置重复路由不漂移 |
| P2 Case2 累计归因 | 1–2 天 | 按 shape/physical strategy 计算 `task_us × call_count` | 能区分 9A 短 run/多行、9B 长 run/少行及 control；拿不到真实调用权重时明确标记为 proxy，不伪装成隐藏构成 |
| P3 9A 覆盖诊断 | 1 天 | 找出已有 batch fast path 未覆盖或利用率低的原因 | 9A 对 Case2 累计时间占比足够高，且至少一个 DMA/queue/segment 指标存在可解释缺口 |
| P4 事务几何 A/B | 2–4 天 | 联合选择 tile、batch、segment 与 2D MTE2/MTE3 | MTE2 calls 不增加，MTE3 calls 与 compute chains 严格减少，control 不回退，B4 task median 达到预设收益门槛 |
| P5 流水与 cache 鲁棒性 | 1–3 天 | 只在剩余串行空洞明确时实验 double buffer，并验证 B4 cache 状态 | 每核至少有 3 个稳定工作单元；trace 证明 overlap；cold/warm 和 Mul precondition 不翻转结论 |

## P0：冻结比较身份

每份 evidence 必须保存：

```text
source commit / build config / package identity
physical SoC / AIC / AIV / L2 / per-core UB
CANN / ops / driver / frequency state
shape / dtype / broadcast relation
warmup / repeats / median / MAD
cache state: greater-only | mul-precondition
profile metric: PipeUtilization | L2Cache | Memory
```

NPU event 在 Host custom-op 调用两侧记录，因此可能包含 tiling/dispatch 期间的 stream
idle gap，不能当作 Greater kernel task time。`mul-precondition` 仅用于 launch/cache 机制
诊断；正式 kernel 性能采用 msprof 选中的 Greater Task Duration。不同 profiler metric
独立运行，不能把 event median 与 kernel task time 混算。

## P1：冻结 logical key，记录 physical strategy

logical key9 的广播语义保持稳定，但允许在证据充分后拆分内部 physical strategy：

- 9A：短 `innerRunBytes`、大量 `logicalRows`，目标是减少事务和发射次数；
- 9B：长 inner run、行数较少，保留逐 tile 主路径，避免为批行增加 UB 和尾部成本。

这里“冻结路由”表示冻结 baseline 的完整 `PlanFingerprint`，不是禁止以后增加 9A/9B
物理分流。每个 workload 至少记录：

```text
dtype / logicalKey / physicalStrategy / blockDim
innerRunElements / logicalRows / periodRows
tileElements / segmentCount / batchRows / ubLimitedRows
minRowsPerCore / maxRowsPerCore / periodFragments
estimatedMte2Calls / estimatedMte3Calls / computeChains
fastRows / fallbackRows / fullBatchRows
estimatedUbBytes / availableUbBytes / safetyMargin
```

## P2：按累计贡献决定是否继续 key9

正式排序使用：

```text
cumulative_task_us = msprof_greater_task_us * call_count
```

只有真实 runner 清单才能提供 `call_count`。缺少隐藏清单时，本地 suite 只回答机制和
覆盖问题，不能声称复现 Case2。归因表应同时给出 `greater-only` 与可选
`mul-precondition`，但是否进入 9A 开发主要由 B4 `greater-only` 决定。

## P3–P4：优化已有 fast path 的缺口

不按“先写 batch，再写 2D DMA”的顺序机械开发，而是联合评估一个物理候选：

```text
(tileElements, batchRows, segmentCount,
 estimatedMte2Calls, estimatedMte3Calls,
 computeChains, estimatedUbBytes)
```

候选必须同时满足：

1. `batchRows` 由 UB、period、core chunk 和 DMA stride 共同约束，不使用无硬件依据的
   `period <= 30` 规则；
2. MTE2 调用不增加，MTE3 调用与 six-stage compute chains 严格减少；
3. full/tail segment 和 period/core 边界不降低 fast-path coverage；
4. UB 保留安全余量，完整 correctness 覆盖非对齐、尾块、双 operand 顺序和多 segment；
5. 同机 B4 control 最大回退不超过 3%，目标 workload task median 至少改善 8%；
6. 未达到门槛则撤销 Device 分支，只保留可复用的 planner/reporting 基础设施。

## P5：double buffer 与 L2 的进入条件

batch 首先减少事务数量；double buffer 只隐藏剩余延迟。因此仅在 profile/trace 同时表明
MTE2、Vector、MTE3 存在可重叠的串行空洞，且每核至少有 3 个完整工作单元时，才比较：

```text
single buffer: batchRows = 1 / 2 / 4 / planner max
double buffer: batchRows = 1 / 2
```

L2 是鲁棒性维度，不是 fast path 正确性前提。最终候选需在 B4 上比较 cold/warm、
`greater-only`/`mul-precondition` 和不同 footprint；不得因为 B1/B4 的 L2 容量差异引入
按隐藏 shape 硬编码的策略。

## 停止条件

满足任一条件即冻结 Case2 当前方向：

- 9A 不是 Case2 的主要累计热点；
- 现有 batch/2D fast path coverage 已接近 100%，且低 batch 来自不可消除的 period/core
  上限；
- 静态事务模型不能给出至少 8% 的目标收益；
- B4 真机收益低于 8%，或 OJ 总分收益低于 15 us 且没有形成可迁移的 compiler 能力；
- 新策略需要依赖特定隐藏 shape、未经证明的 L2 residency，或无法保持通用 fallback。

## 下一步唯一动作

在 B4 上完成 baseline 与 strict-planner 的 Case2 attribution 表。表格未回答“9A 占比、
实际 batch、fallback 原因和累计贡献”之前，不新增 key、executor、manual flag 或 double
buffer。
