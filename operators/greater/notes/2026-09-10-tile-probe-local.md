# Greater t1k：只区分物理 tile 宽度

已完成B4验证并打包：正样例2.5436倍、负样例1.0093倍，详见 [B4结果与提交包](2026-09-10-tile-probe-b4-results.md)。实测源码/RUN提交为47a61cb；后续仅补文档。

这是诊断探针，不是加速版本。默认 OFF。仅当最终物理 key 为10、dtype 为 INT32、输出非空且 `0 < tileElements <= 1024` 时，在原始一次 `op.Run()` 后再执行两次相同 executor。Host、blockDim、UB 分配、数据、缓存角色和输出格式都不改变。

`tileElements` 是 Host 下发的物理 UB tile 容量，包含可能的对齐填充；它不是原始张量的逻辑行宽，也不恢复完整 shape。没有组合 segment、batch 或 period 的附加门禁，避免一次阴性有多个解释。

## 为什么只加这一项

已有 OJ K5 阳性、b6 阴性支持显著 INT32 key10 工作的 `batchRows >= 7`、`periodRows > 4*batchRows`，但两个仍符合条件的代理对应不同物理宽度：

| 代理 | tile | period | batch | t1k |
|---|---:|---:|---:|---|
| SELF[800,1,1024] / OTHER[800,49,1024] | 1024 | 49 | 12 | 阳性 |
| SELF[800,1,1792] / OTHER[800,30,1792] | 1792 | 30 | 7 | 阴性 |

2026-09-10 的 compact-zero/rebatch 实测中，两种代理都没有可靠 Task 收益。接着对 R1792/P30 做 20 AIV 与40 AIV的同设备对象 ABBA：40 AIV 为306.43/302.49 us，20 AIV为300.64/305.64 us，也没有足够大的稳定收益。无需在未知物理宽度上继续扫描 batch 或并发数。

该探针只增加一次可选 OJ 诊断：Case2 明显放大则支持其显著 key10 工作使用 tile<=1024；若信号阴性且控制稳定，则支持 tile>1024。不能由它推导恰好R1024、P49、B12，或保证下一轮优化有效；若结果没有远大于控制波动的信号，保持未判定。

## 隔离和验证

- 单独 `codex/greater-key10-tile-probe-b4-20260910` 分支，父提交65b8bf0。
- 保持原 e143 黄金配置，compact-zero、扩批、减核、phase均OFF。
- `ASCEND_S9_GREATER_PHYSICAL_PROBE=4` 只用于t1k诊断包；旧模式1/2/3的语义不变。
- CPU 从真实Host及真实predicate编译执行，验证空输入、tile0/64/1024/1025/1088、其他dtype/key，以及上述两个实际物理计划。
- B4同提交构建OFF与t1k。OFF五个设备object必须与原e143包一致；t1k只允许INT32 object改变，Host/API/proto库必须与OFF逐字节相同。
- B4正负样例及FP32、key11负控必须精确通过；正负两种几何分别按OFF→t1k→t1k→OFF测量。原官方30组Mul→Greater调用保持不变，丢前10次Greater，取后20次Task中位数。
- 只有强阳性、阴性无同量级放大、运行时对象与key正确时才从实测RUN打诊断ZIP。运行包与源码保持同提交，不把混合Host实验产物用于提交。

配方：`operators/greater/tests/tile-probe-round.json`。B4实际构建、精度和信号结果另行记录；本文件是实现说明，不能替代设备证据。
