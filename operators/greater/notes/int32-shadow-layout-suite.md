# INT32 P2 shadow planner / layout suite

## 边界

这是只读 Host 模型，不修改生产 C++ tiler、tiling data、tiling key、blockDim 或
Device kernel，也不预测微秒。第一阶段只覆盖当前 key9 的 INT32、两侧 run 内
连续、恰好一侧跨行复用的 layout class；其他 key 明确标记为 scope rejection。

候选对象为：

```text
executor × tileLength × batchRows × blockDim
```

executor 只包含已经存在或验证过的三类语义：

- `INT32_REUSED_ROW`；
- `INT32_REUSED_ROW_BATCH`；
- `INT32_UB_BROADCAST_FLAT`。

tile 只取 64-element Vector 对齐的 2 次幂边界、当前 Host tile 和语义 run
上限；batch 只取 2、2 次幂、最大合法值、period 的最大合法因子和所有实际
period chunk 的最大公因子。候选数量有限，不枚举每个整数。

每个 tile 的 `blockDim` 仍由当前 Host core-count 公式重新计算；本阶段不枚举
period-aligned block partition，避免把尚未授权的 P1 调度变化混入 P2
tile/batch/executor 归因。

## Legality 与 Cost

合法性独立检查 dtype/layout、Vector 对齐、输入 tile 上限、period/core/DMA
blockCount、UB、source/output gap 和覆盖完整性。成本向量保留原始维度：

```text
MTE2/MTE3 bytes and calls
six-stage chain calls and elements
UB Broadcast calls and materialization bytes
row-wise rows
Scalar work units
core work spread
fallback / singleton / segment / slot utilization
```

不把这些维度压成加权总分。Pareto 判定只淘汰在全部成本维度不优、且至少一个
维度严格更差的候选；UB 峰值属于资源信息，不伪装成性能收益。

## 默认 layout suite

默认 suite 枚举两个 operand 方向以及：

```text
outer = 1,2,8,40,80,2024
period = 2,3,4,8,16,30,64,100
run = 17,64,100,128,256,512,1024,2048,3000,4096,4097,9001
```

运行方式：

```bash
stamp=$(date -u +%Y%m%dT%H%M%SZ)
python3 scripts/report-greater-shadow-layout-suite.py \
  --output-dir "/cache/ma-user/ascend-s9-naive-ops/shadow-layout-${stamp}" \
  --cores 40 \
  --ub-kib 192
```

报告器只在 Host CPU 上运行，不访问 NPU。period/core 覆盖采用每核 chunk 尺寸
直方图和闭式 batch 计数，不按真实行数逐 batch 模拟；默认每完成 100 个 layout
向标准错误输出一条 `shadow_progress`，因此长 suite 也能看到存活状态。

输出：

- `shadow-layouts.csv`：每个 layout 的当前 policy 与风险维度；
- `shadow-candidates.csv`：所有有限候选及 legality/cost vector；
- `shadow-layout-suite.json`：当前 policy 与 Pareto 候选，不重复保存完整候选树。

## 首轮静态结果

1152 个 layout 中，960 个属于本轮 key9 scope，共生成 25414 个合法 shadow
候选；82 个 layout 的当前 policy 在已建模成本维度上被至少一个候选严格支配。
self/other 方向各 41 个，保持完全对称。风险标签为：

```text
core-imbalance       130
high-fallback         28
high-singleton       272
low-batch-utilization 34
multi-segment         80
```

公开代理 `(2024,30,100) x (2024,1,100)` 的当前
`tile128/batch30/40-core UB-flat` 仍在 Pareto frontier，没有制造“为了更小
tile 而错误推荐”的假阳性。

最值得设备校准的结构类是长 run 的 tile/batch 联合取舍。例如
`(80,8,9001) x (80,1,9001)`：

| Policy | Segments | MTE2 calls | MTE3 calls | six-stage chains | Peak UB |
|---|---:|---:|---:|---:|---:|
| 当前 UB-flat `tile4096/batch2` | 3 | 1200 | 960 | 960 | 190464 B |
| shadow UB-flat `tile2048/batch4` | 5 | 1200 | 800 | 800 | 182272 B |

候选虽然增加 segment 数，却保持 MTE2 calls 不变，并把 MTE3 与六阶段链减少
16.67%，同时 UB 更低、core spread 仍为 0，因此在当前静态成本向量上严格支配
生产选择。这只是选择第一个设备 A/B 的理由，不是性能提升声明；更小 tile
可能改变尾部、流水重叠和实际指令成本，必须以同机 profile 校准。

另一类是 period 2/3 加长 run：少量 core-boundary singleton 的行比例不高，
但每行对应的输出元素多，因此 fallback output elements 较大。该类适合后续
比较 period-aligned partition，但优先级低于已经出现严格支配关系的
`tile4096/batch2 → tile2048/batch4`。

## 决定

P2 shadow 基础设施保留，但不立刻修改 Host。下一步只选择一个结构最干净的
候选做设备校准：固定 INT32 key9、one-side-reused、UB-flat 和 40 核，只比较
`tile4096/batch2` 与 `tile2048/batch4`，先过五 dtype compile probe、完整
correctness 与两个 operand 方向，再采集同机 Task/Scalar/MTE2/Vector/MTE3。
若 Task 改善不足 8%--10%，不把该联合 policy 写进生产 tiler。

隔离设备 A/B 已实现，实验契约与运行方式见
[`int32-tile-batch-calibration.md`](int32-tile-batch-calibration.md)。

设备校准最终没有通过保留门禁。`tile2048/batch4` 的两个方向 Task 分别改善
`7.25%` 与 `5.24%`，低于预先固定的 8%；control 最大回退仅 `0.14%`，目标
core spread 低于 10%，所以这是稳定的小收益，而不是实验污染。静态模型预测的
six-stage chain `-16.67%` 与设备 Vector active `-17.20%` 一致，但 MTE2 active
增加约 2%，MTE3 active 只下降 `0.10%--3.26%`。根因是 segment 从 3 增至 5
而总 GM 字节不变，调用数下降没有等比例缩短关键路径。

因此 82 个“静态严格支配”layout 只能视为设备校准候选，不能视为自动 Policy
机会。当前不再为该空间增加生产 Policy，也不继续 `1024×8`。后续报告阅读时
必须把 `segment_count` 与 `mte2_bytes/mte3_bytes` 联合解释：segment inflation
且 transfer bytes 不变是明确的校准风险，不纳入 Pareto 加权，也不产生新的
key 或 executor。P2 的长期价值转为布局覆盖、合法性与模型误差分析。
