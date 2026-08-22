# Greater 动态 Planner 与编译器基础设施过渡

日期：2026-08-22

## 结论先行

当前不应立刻用新的 tiling 选择替换黄金版本。第一阶段建立只读的 shadow
planner：对每个 layout 生成有限候选、验证合法性、估算代价并报告“当前选择
vs 建议选择”，但 Host 仍写出原有 tiling。只有模型在公开 shape 上可校准、
候选经过设备 correctness，且同机 Task 预计改善至少 8%--10%，才允许单独
A/B 改变选择。

Case2 的下一优先级也应调整。UB-limited batch-2 染色未命中后，先解释真实
fast-path 覆盖和 period/core 边界损失；不能先假定缩小 tile 会扩大 batch。

## 已有基础

当前仓库已经具备编译器前半段的大部分雏形：

```text
shape/dtype
  -> 右对齐广播与 effective stride
  -> 相邻等价轴合并
  -> BroadcastRun/layout signature
  -> tiling key/Policy
  -> Iterator/Mainloop/Epilogue
  -> AscendC/Bisheng
```

`pattern_model.py` 与 INT32 batch reporter 已能镜像 Host 的 tile、blockDim、
period、UB batch 上限和 core/period chunk 覆盖。缺口不是再添加一种 shape
分支，而是把“候选生成、合法性、成本、选择”变成显式且可验证的层。

## Planner 的对象模型

Planner 输入不保留具体比赛 case 身份，只保留规范化问题：

```cpp
struct LayoutProblem {
    DataType dtype;
    uint64_t totalElements;
    BroadcastRun runs[];
    uint64_t runLength;
    uint64_t rowCount;
    uint64_t periodRowCount;
    OperandAccess self;
    OperandAccess other;
};

struct HardwareTraits {
    uint64_t ubBytes;
    uint32_t vectorCores;
    uint32_t alignmentBytes;
    uint32_t dmaBlockCountLimit;
    uint32_t dmaStrideLimit;
    uint32_t vectorRepeatLimit;
};

struct ExecutionPolicy {
    ExecutorKind executor;
    uint32_t tileLength;
    uint32_t batchRows;
    uint32_t queueDepth;
    uint32_t blockDim;
    TraversalOrder traversal;
};
```

输出不是直接的 key，而是一项带解释的候选：

```cpp
struct CandidateEvaluation {
    ExecutionPolicy policy;
    bool legal;
    RejectionReason rejection;
    ResourceUsage resources;
    WorkEstimate work;
    CostEstimate cost;
};
```

## 候选空间必须有限

不枚举所有整数 tile/batch。tile 只来自语义和硬件边界：

- `runLength` 及其 Vector 对齐值；
- 当前最大输入 tile；
- 能改变 UB batch 档位的临界 tile；
- period/repeat 的合法整除点；
- 尾部浪费发生明显变化的相邻对齐点。

每个 tile 下的 batch 候选只考虑：

- 最大合法 batch；
- 不跨 period/core 的最大整除 batch；
- 最大值附近能显著减少尾批的一个候选；
- `1`，作为通用 fallback。

executor 候选先限制为当前已有且验证过的：row、single-buffer row batch、
UB-broadcast flat 和现有 materialized-period。第一阶段不新增 cross-period、
double buffer 或手写 ISA 候选。

## Legality 与 Cost 必须分离

合法性只回答“能否正确执行”：

- UB 峰值与安全余量；
- DMA blockCount/stride 编码范围；
- tile、period、core 边界不被跨越；
- GM 尾部严格安全；
- dtype 对应的计算 lowering 可实例化；
- executor 所要求的 contiguous/scalar/reuse 状态成立。

成本模型回答“是否值得执行”，第一版至少显式统计：

```text
MTE2/MTE3 必须字节数
MTE2/MTE3 transaction 数
Vector chain 发射数和处理元素数
Scalar period/chunk/tile 循环次数
UB Broadcast/物化字节数
fast/fallback 行数
满 batch 行比例与 slot 利用率
每核最大/最小 work units
```

不要一开始把它们压成假装精确的微秒。先用可解释的 cost vector 做支配关系：
若候选在字节、transaction、Vector issue、fallback 和 core spread 上均不优，
直接淘汰；只有互有取舍的少量候选才进入设备校准。

## fast-path coverage 与 period/core 的优先级

### P0：实际 coverage 可解释性

这是 Case2 和 planner 共同的最高优先级。对每个已知 layout 报告：

- 全局 `selectedBatchRows` 及每个 limiter；
- 每核 row range；
- 每核产生的 period chunk 尺寸直方图；
- `currentRows=1/部分批/满批` 的行数与调用数；
- fast leaf 与 fallback leaf 的覆盖；
- 每个 segment 上述统计是否相同；
- MTE2、Broadcast、six-stage chain、MTE3 的静态调用数。

P0 已实现为 opt-in 的 Host-only coverage map。`report-greater-pattern.py` 在
`--int32-coverage-details` 下输出：

- 每核连续 row range、period chunk 与 batch size 直方图；
- 每个 chunk 的 period 坐标、self/other/output 起始 offset、fast/fallback
  leaf、实际 batch 列表；
- 每个 run segment 的 offset、有效长度、跨行 output stride、静态 MTE2、
  UB Broadcast、six-stage chain 与 MTE3 调用数；
- 全局 full-period chunk、core-boundary fragment chunk/row、fast/fallback、
  满/部分 batch 和 segment 汇总。

模型同时逐层断言 core range、period chunk 和 run segment 都连续分区，并验证
per-core/per-segment 的输出元素数与调用数回加后严格等于全局总数。因此
`coverage_exact=true` 的含义是每个输出坐标由上述笛卡尔分区恰好覆盖一次，
而不只是“各项总和碰巧相同”。默认关闭详细树，批量 shape sweep 仍只保存紧凑
聚合列。

例如：

```bash
python3 scripts/report-greater-pattern.py \
  --self-shape 41,3,100 \
  --other-shape 41,1,100 \
  --dtype int32 \
  --int32-row-batch \
  --int32-ub-broadcast-flat \
  --int32-coverage-details \
  --format json
```

这一阶段不改 tiling、key 或 kernel，也不需要设备/OJ 验证。

公开代理 layout 的首轮分解与决策图见
[`int32-p0-core-period-coverage.md`](int32-p0-core-period-coverage.md)。

### P1：period/core 边界损失

只有 P0 证明 singleton/partial chunk 占比较高后，才研究调度。候选顺序为：

1. Host 选择让 core range 尽量落在 period 边界；
2. 以完整 period 为 work unit，再均衡剩余 period；
3. 在不减少有效并行度时，允许少量核少工作而减少大量碎片；
4. 最后才考虑跨 period batch。

评价必须同时看 transaction、fallback 行比例和 core spread。仅减少 chunk 数但
让少数核承担长尾，不算改善。

### P2：`tileLength x batchRows x executor` shadow 联合选择

UB-limited batch-2 探针未命中，使它对当前 Case2 的优先级低于 P0/P1；但它仍是
通用编译器的核心。先在 reporter 中同时列出当前策略与 Pareto 候选，不改变
Host。公开 shape 与随机 layout suite 用于检查：

- 是否错误偏好极小 tile；
- tile 数增加是否抵消 batch 增大；
- flat materialization 是否重复读取 GM；
- 对齐 control 和短 tensor 是否产生退化建议。

P2 第一阶段已经实现为独立的 `shadow_planner.py` 和
`report-greater-shadow-layout-suite.py`。它只覆盖 INT32 key9 one-side-reused
类，显式分离 legality、resource 与未加权 cost vector，并输出完整候选 CSV、
紧凑 current/Pareto JSON 和 fallback/singleton/multi-segment/slot-utilization
四组排序。默认 1152-layout suite 的结果与第一个建议校准点见
[`int32-shadow-layout-suite.md`](int32-shadow-layout-suite.md)。生产 Host/Kernel
仍未改变。

### P3：设备校准

从 shadow planner 只选择 2--3 个结构差异最大的候选做同机 A/B。校准固定
transaction、每元素 Vector、UB Broadcast 和边界控制的相对权重。模型只按
`hardware + dtype + layout-class + size bucket` 保存参数，不缓存具体 shape。

## Case2 的当前判断

已知：INT32、key9、reused-self、changing side contiguous 且跨行变化；row batch、
Max/EQ 和 UB Broadcast flat 均获得过 OJ 收益。已经排除的只是“全局 batch 由
UB 卡在 2 且语义允许更大”这一子类。

因此 Case2 的剩余调查顺序为：

1. 用静态模型完善 fast/fallback 的 core/period/segment 分解；
2. 判断 period/core 边界是否足以解释本地 `126 us` 与 OJ `429 us` 的差距；
3. 若碎片占比高，先做 period-aligned partition 的 Host-only A/B；
4. 若覆盖已高，再用 shadow planner研究 tile/batch/executor，而不是继续染色；
5. 只有 profile 指向 MTE wait 才重启 double buffer/L2；PTO/ISA 仍后置。

## 阶段门禁

1. Shadow 阶段不得改变任何 tiling 字段或 key。
2. 每个候选必须有独立 legality reason 和 cost breakdown。
3. 随机合法广播必须证明输出覆盖一次，GENERAL fallback 永远保留。
4. 设备候选先过五 dtype compile probe 和完整 correctness。
5. 本地 Task 改善不足 8%--10%，且不能迁移到其他算子时立即停止。
6. OJ 总分改善不足 15 us 时，不为其增加长期 Policy/Executor 分支。

完成 P0--P2 后，Greater 的 Host 就不再是“按经验选择 key 的 tiling 函数”，而
是第一个能解释选择理由的张量执行 planner；Transpose、Concat、IndexAdd 只需
增加各自的 iterator/executor legality 与成本项，而不必重建 shape 分类体系。
