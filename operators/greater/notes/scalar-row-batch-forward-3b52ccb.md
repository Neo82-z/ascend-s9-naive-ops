# Greater scalar-row batching 正序 A/B（`3b52ccb`）

日期：2026-08-15。结论：当前同时启用 key 12/13 的候选不满足保留门槛，
正式配置继续使用 `core0-mte3r8-db1-rb0`。实验已经证明多行批处理能显著减少
Scalar 和 MTE3 活跃时间，但短行 key 13 的 MTE2 与流水重叠发生反向变化；
需要反序复验和 instruction trace 后再修改实现。

![Greater scalar-row batching forward A/B](assets/scalar-row-batch-forward-3b52ccb.svg)

## 实验契约与证据身份

- 平台：CANN Community Edition 8.5.0、Ascend 910B、AICore 1650MHz；
- 固定 `core cap=0`（实际 40 AIV）、`MTE3 batch rows=8`、路径局部
  double buffer ON；唯一变量为 scalar-row-batch OFF/ON；
- 顺序为 `OFF -> ON`，每组独立 build、install、五 dtype `--large`
  correctness，并对 7 个 FP16 probe 各 profile 5 次；
- 两组构建均来自 `3b52ccb2c198d5e380e69c42946daf5b84a02d3a`，tracked
  `dirty.patch` 均为空；profile 的 dirty 标记只来自两个未跟踪历史文件；
- Host 源码 SHA256 均为 `d60c589e...557d80`，Kernel 源码 SHA256 均为
  `aa8dde2d...2bab1`；两组实际加载各自隔离安装的 `libcust_opapi.so`。

| 组 | Experiment | 配置 | RUN SHA256 |
| --- | --- | --- | --- |
| A/rb0 | `core0-mte3r8-db1-rb0-20260814T163845Z-p6786` | key 9 fallback | `7fc73d47...6547c5` |
| B/rb1 | `core0-mte3r8-db1-rb1-20260814T165407Z-p58938` | key 12/13 enabled | `ec701f79...c399d` |

两组完整 correctness matrix 均为 `360/360`。短行和长行候选在 A 组命中
key 9；B 组 self-scalar 命中 key 12，other-scalar 命中 key 13。三个
control 在两组分别保持 key 9、key 9 和 key 11。

原始正序日志保存在服务器 Git 忽略路径，下载副本 SHA256 为
`3e79730cdb893e95b4dcdf752c9519c7f9342b34a183e5eb208b277f98e73adc`。
精简分析包 SHA256 为
`64cbaf15ac2e7b73559a8fb5e192d71be3f26031992c3899c05164016460ce02`，
包含 70 份 `PipeUtilization.csv`/`OpBasicInfo.csv` 及两组轻量 build evidence。

## 五次原始 Task Duration

单位为 `us`；CV 使用五次样本标准差除以均值。

| Probe | 组/key | R1 | R2 | R3 | R4 | R5 | Median | CV |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| self-scalar short | A/key9 | 632.313 | 627.493 | 635.713 | 611.472 | 575.432 | 627.493 | 4.02% |
| self-scalar short | B/key12 | 551.711 | 601.572 | 552.771 | 551.811 | 617.272 | 552.771 | 5.55% |
| other-scalar short | A/key9 | 642.213 | 559.751 | 573.291 | 636.453 | 570.811 | 573.291 | 6.62% |
| other-scalar short | B/key13 | 681.734 | 644.013 | 648.353 | 625.112 | 649.513 | 648.353 | 3.14% |
| self-scalar long | A/key9 | 50.281 | 50.441 | 49.681 | 48.721 | 51.541 | 50.281 | 2.07% |
| self-scalar long | B/key12 | 49.901 | 50.641 | 52.081 | 48.901 | 49.461 | 49.901 | 2.45% |
| other-scalar long | A/key9 | 46.241 | 50.741 | 51.801 | 45.441 | 49.641 | 49.641 | 5.74% |
| other-scalar long | B/key13 | 49.641 | 48.721 | 50.121 | 49.601 | 50.201 | 49.641 | 1.19% |

## 中位数变化

| Probe | A Task | B Task | Task 变化 | Scalar 变化 | MTE2 变化 | MTE3 变化 | B spread |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| self-scalar short，key 9 -> 12 | 627.493 | 552.771 | **-11.91%** | -60.32% | -21.25% | -10.06% | 6.10% |
| other-scalar short，key 9 -> 13 | 573.291 | 648.353 | **+13.09%** | -59.35% | +14.26% | -16.82% | 7.53% |
| self-scalar long，key 9 -> 12 | 50.281 | 49.901 | -0.76% | -47.29% | -0.27% | -28.98% | 10.23% |
| other-scalar long，key 9 -> 13 | 49.641 | 49.641 | 0.00% | -45.15% | -1.19% | -27.25% | 11.30% |

四个候选的 Scalar mean 全部下降，证明把每核 row queue lifecycle 从短行
约 `1518` 次压到 `203` 次、长行约 `52` 次压到 `8` 次确实生效。长行中
Scalar 与 MTE3 的下降没有转化为端到端 Task 收益，说明 MTE2/固定开销已经
成为主约束；短行则出现明显方向不对称。

短行 key 12 的 data-stage sum 从 `809.945` 降到 `681.202 us`，AIV mean
从 `608.557` 降到 `536.370 us`。短行 key 13 的 data-stage sum 反而从
`758.540` 增至 `776.821 us`，AIV mean 从 `557.683` 增至 `629.879 us`；
`stage sum / AIV mean` 又从 `1.360` 降至 `1.233`。因此 key 13 回退同时包含
MTE2 工作增加和跨 lane 重叠变差，不是核负载问题。

## Controls 与自动决定

| Control | A/key | B/key | A Task | B Task | 变化 |
| --- | --- | --- | ---: | ---: | ---: |
| two-sided 3000 | 9 | 9 | 17.020 | 18.020 | +5.88% |
| reverse two-sided 3000 | 9 | 9 | 16.560 | 16.760 | +1.21% |
| db reuse-other | 11 | 11 | 341.667 | 341.507 | -0.05% |

第一个 control 的相对回退超过预设 3% 门槛，但绝对差为 `1.000 us`，两组
CV 都约 4%，应在反序中复核。它不是拒绝候选的唯一原因：key 13 short 本身
回退 `75.062 us`，而 key 13 long 没有下降。

```text
all_candidate_tasks_down=false
all_candidate_scalars_down=true
max_candidate_core_spread=0.113048
max_control_regression=0.058754
retain_scalar_row_batch=false
selected_scalar_row_batch_experiment=core0-mte3r8-db1-rb0-20260814T163845Z-p6786
```

决定：当前正式构建继续显式使用 scalar-row-batch OFF。正序数据只否定“把
key 12/13 作为一个整体立即启用”，没有否定按 stride pattern 多行批处理的
机制。key 12 short 是待反序确认的候选，不能按本轮单向数据直接进入提交包。

## 明日实验边界

1. 用相同源码和 probe 顺序执行 `ON -> OFF` 反序；打包必须同时包含两个
   order，缺少任一个应视为不完整证据。
2. 若反序仍表现为 key 12 short 改善、key 13 short 回退，采集 short-run
   key `9 <-> 12` 与 key `9 <-> 13` 的同核 instruction trace。
3. 首个代码假设只改 key 13 的提交顺序：当前 key 12 是 scalar-strip MTE2
   在先，key 13 是二维连续输入 MTE2 在先，EnQue/DeQue 顺序也随之相反。
   先验证顺序再改变 batch size 或扩大门禁。
4. 若顺序调整不能修复 key 13，允许按 operand-orientation layout class
   只开放 key 12，key 13 继续使用通用 key 9 fallback；这不是 shape 硬编码。

## 证据限制

- 本记录只有 `OFF -> ON` 正序；分析包内只有一个 controller，不得表述为
  已完成正反序复验。
- 五次 short-run 分布仍有重叠，key 12 的 `-11.91%` 只能称为有希望，不能
  在反序前称为稳定收益。
- 图中的 MTE2/VEC/MTE3 是累计 lane-active time，不是真实串行时间线；只有
  instruction trace 能定位等待、同步与具体提交顺序。
- 原始 profiler dump、RUN、安装树和压缩包继续放在 Git 忽略目录，不提交到
  仓库；本文只提交可审查摘要、哈希和服务器相对证据身份。
