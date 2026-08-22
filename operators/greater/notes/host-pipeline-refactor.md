# Greater Host 编译流水线第一阶段

## 边界

本阶段只整理 `op_host/greater.cpp`，保持官方提交要求的单文件结构，不修改
`GreaterTilingData`、tiling key 数值、Device executor、queue、UB 分配或计算链。
目标不是减少信息，而是限制信息在哪一层可见。

显式流水线为：

```text
gert::TilingContext
        │
        ▼
BuildBroadcastAnalysis   shape/dtype → 广播语义与 access facts
        │
        ▼
BuildScheduleFacts       tile/segment/alignment 的只读派生事实
        │
        ▼
GetTargetInfo            AIV 与实际 UB 能力
        │
        ▼
SelectPlan               materialized/cross/inner/general 唯一决策点
        │
        ▼
EmitSelectedPlan         原 ABI、key、blockDim、workspace 的机械序列化
```

## Host-only 数据

- `BroadcastAnalysis`：dtype、元素字节数、广播 pattern 和语义 metadata；
- `TargetInfo`：目标 AIV 数与 UB 字节数，调度函数不再读取 CANN context；
- `ScheduleFacts`：Vector 对齐、tile、segment、empty 与 aligned-one-tile 事实；
- `SelectedPlan`：唯一选中的 ABI payload、tiling key 与 blockDim。

`SelectedPlan` 暂时仍携带完整 `GreaterTilingData`。这是刻意的过渡边界：第一阶段
先证明 Host 重排等价，第二阶段才讨论 executor-specific payload 与 ABI 压缩。

## 不变量

1. Frontend 之外不读取 `gert::Shape`；
2. analysis/scheduler 不依赖 `gert::TilingContext`；
3. backend 不做 heuristic，只序列化 `SelectedPlan`；
4. 空 tensor 保持不查询目标资源；
5. materialized → cross-scalar → INNER_RUN → ordinary 的优先级不变；
6. 默认构建产生的 tiling key、blockDim 和所有 ABI 字段必须与黄金版一致。

源码结构测试固定了阶段顺序与依赖边界。真正的 ABI/codegen 等价仍必须在 CANN
8.5 服务器通过五 dtype compile probe、完整 correctness matrix 与代表性 policy
report；本地 Python 模型不能替代该门禁。
