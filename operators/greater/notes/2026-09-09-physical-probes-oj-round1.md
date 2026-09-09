# 首轮 OJ 探针判读：Greater / Transpose

记录来源：用户本轮按包名返回的 OJ 分数。首批 20 个 Case 及后续 b6 的 5 个 Case 全部 Pass，五个 prof_sum 均与逐 Case 加和一致。本地对应 ZIP 的 SHA256 已复核；这里没有 OJ 侧上传哈希或运行时 trace，不将本地包身份核验写成 OJ 现场核验。

## 原始分数（μs）

| 包 | Case1 | Case2 | Case3 | Case4 | Case5 | prof_sum |
|---|---:|---:|---:|---:|---:|---:|
| greater/k5 | 3.85 | 863.46 | 44.67 | 76.69 | 136.86 | 1125.53 |
| greater/n16 | 3.72 | 346.99 | 45.34 | 73.19 | 138.29 | 607.53 |
| greater/b6（后续） | 4.11 | 347.99 | 44.92 | 75.91 | 136.11 | 609.04 |
| transpose/group-off | 9.26 | 38.94 | 592.612 | 418.52 | 2666.692 | 3726.024 |
| transpose/slab | 8.27 | 41.54 | 1730.12 | 418.15 | 1009.44 | 3207.52 |

## Greater

### Case2：K5 明确命中

n16 只改变 FP32 对象，它的 INT32 对象与黄金包相同；因此本轮 n16 的 Case2=346.99 μs 是适合参照的非目标对象控制。K5 的 Case2=863.46 μs，增加 516.47 μs，为 2.4884 倍。其余 Case 没有同量级放大。

结合已验证的单一门禁，可以高置信确认 Case2 含有显著的 INT32 physical key10 工作，满足：

```
ceil(periodRows / batchRows) >= 5
# 正整数时等价于 periodRows > 4 * batchRows
```

这是完整 period、每个 segment 的名义批数，不是核边界截断后的实际生命周期数。它不等于恰好五批，不给出 periodRows=30，也不证明 batchRows=6、R=1920 或 UB 容量是唯一约束。

B4 正样例放大 2.4937 倍，与 OJ 2.4884 倍很接近，增强了信号可信度；这一比例不唯一，不能据此恢复 shape。此前主要采用的 R1024 / period30 / batch12（三批）代理，至少在这个被直接测量的条件上与隐藏目标不等价。

### Case2 后续：b6 未见明显响应

b6 Case2=347.99 μs，相比本轮 n16 的非目标 INT32 控制 346.99 μs 仅增加 1.00 μs（约 0.29%）。B4 同一 b6 包正样例放大 2.8604 倍，负样例约 1.0096 倍；OJ 没有相应放大，优先判为阴性。

结合 K5 的强阳性，对显著的同一 key10 工作，当前支持：

```
batchRows >= 7
periodRows > 4 * batchRows
# 正整数时，因此 periodRows >= 29
```

这撤回了“隐藏 Case2 的 batchRows 约6，因此需要把五批提升到三批”的具体画像；还不能据此否定 UB 优化，也不能确认 UB 是当前约束。

| 假定的 batchRows | 满足 K5 的最小 periodRows |
|---:|---:|
| 7 | 29 |
| 8 | 33 |
| 12 | 49 |

如果另有独立证据证明 periodRows=30，则这两个探针合起来限定 batchRows=7；目前没有这样的 period 证据，所以该结论仅为条件推导。R1024 / period30 / batch12 仍不符合 K5；R1920 / period30 / batch6 虽匹配 K5，却不符合 b6 阴性，不能继续作为完整行为等价代理。较大 batch 搭配较长 period 仍然可能，不能从这次返回推出行宽。

这些是按选择性计时信号得到的主要 workload 约束。若官方一个 Case 聚合多个输入，不能把复合约束机械推广到每个子输入，也不能由阴性排除占比很小的命中工作。先等待 n8 返回，不新增 Case2 探针。

### Case5：N16 未见明显响应

K5 的 FP32 对象与黄金包相同，其 Case5=136.86 μs；n16 为 138.29 μs，仅增加 1.43 μs（1.045%），没有已在 B4 验证的重复执行放大信号。

因此：当前没有显著的 `FP32 && key0 && N>=16,777,216` 响应。结合此前 FP32/key0 的独立证据，Case5 主要 workload 的 N<16,777,216 是优先假设。单个复合门禁的阴性本身不能独立证明 dtype/key；若一个 Case 聚合多输入，也不能排除占比很小的命中子项。

下一包选 n8，不交 n32：

- n8 明确命中：结合 n16 阴性，支持主要受测输入 `8,388,608 <= N <16,777,216`。
- n8 仍阴性：结合原有 dtype/key 证据，优先考虑更小的 N；也要重新核对路由与聚合假设。

阈值是元素数。不能把阈值直接当作 L2 工作集大小，更不能仅按耗时反算 HBM 带宽。

## Transpose

### Case3：key4 slab 明确命中

group-off 的 Case3=592.612 μs，与历史黄金 601.564 μs 接近；slab 包增至 1730.12 μs，相对本轮非目标路径参照约 2.9195 倍。这支持 Case3 含有显著的 `key4 && rectangleSlabRows>0` 工作。

由当前 Host 条件还能收紧到 planner 视角的 rank>=3、genericInnerRunElements=1、非 groupedSwap，并且最后输出维的行字节数 `matrixRows * sizeof(T)` 不是 32B 的整数倍。不能由此断言 dtype、精确 shape、middleElements>1，或“全部 600 μs 都来自尾部搬运”。

代码已给出具体开发入口：`CopyOutput` 的批量尾行条件仍是 `CONFIG_KEY2_BATCHED_TAIL_STORE && !Rectangle`。slab 属于 Rectangle，在尾部源行间隔非整块时仍会进入逐行 `DataCopyPad`。下一候选应优先验证将正确的 `ceil(blockLen/32)` 源块跨度处理扩展到 key4 尾行批写；保持 slab 所有权不变，并核验 UB pitch、GM 目标间隔和四种 dtype 的尾部正确性。探针只证明该路径被用到，尚不证明 MTE3 是主瓶颈，也不保证该候选有收益。

### Case5：输出分组消融明确命中

关闭 group coalescing 后 Case5=2666.692 μs，回到之前约 2674 μs 的水平；黄金为 1030.592 μs，本轮 slab 非命中参照为 1009.44 μs。相对历史黄金多出 1636.100 μs，按关闭分组时间计约 61.35% 的改善来自这条配置差异。控制不是同次 OJ ABBA，这个百分比是量级，不是精确部件占比。

该开关只在 `serializeMatrixBatches` 路径改变计划，给出比“key2”更具体的结构约束：

```
groupedSwap == true
matrixBatches > 1
(matrixRows * matrixColumns * sizeof(T)) % 32 != 0
matrixRowCuts == 0
matrixFlatGroupRows = coalesced aligned output ownership groups
```

矩阵批次边界切入 32B 块，输出所有权需要跨 batch 按物理块安全分组；更大的组改变任务粒度、UB tile 和 DMA 几何。消融证明的是整套分组配置的贡献，不能再拆成纯带宽、纯 launch 或纯 L2 收益。slab 包 Case5 未放大与此定位一致。

下一轮 Case5 保留 coalescing 和已有尾行批写，围绕同一不对齐批矩阵路径优化组大小、实际 UB 利用、输入 burst 和任务均衡。暂时无需再做泛化 key 身份 census。

## 下一步

1. Greater b6 已返回阴性，用户继续提交现有 n8；等待 Case5 规模信号。不需要重新打包，n32 暂停使用。
2. Transpose 的 Case3 / Case5 已有足够路径线索，可以开始分别针对 key4 slab 和 key2 不对齐批矩阵分组设计候选。
3. 原生产包继续保留。当前返回的是诊断分数，不能把它们的 prof_sum 当作优化成绩。

所有命中判断都以清晰的选择性响应为依据。重复执行改变缓存状态，不能由倍率反推原路径占比或完整 shape；若 OJ Case 聚合多个输入，上述正信号至少说明其中显著部分满足条件。

原始返回与预期包哈希：[reported-results.json](/Users/neo/Downloads/greater-transpose-physical-probes-20260909/oj-round1/reported-results.json)。
