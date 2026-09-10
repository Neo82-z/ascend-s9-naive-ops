# Greater t1k：B4验证及诊断包

## 交付结论

已生成一个可用于OJ诊断的t1k包。它不是加速版本，不替换原e143黄金成绩。2026-09-10用户返回的结果支持Case2明显阳性：868.64 μs，相对历史原控制347.85 μs约2.4972倍；其他Case没有同量级放大。按紧接交付的会话上下文将该返回归属于t1k，未独立取得OJ上传文件身份。完整边界及联合推断见[OJ结果记录](2026-09-10-tile-probe-oj-result.md)。

判定条件：非空输出、INT32、最终物理key10、`0 < tileElements <= 1024`。条件成立时，同一kernel launch内执行原executor三次；不改输入输出、Host计划、UB、核数或缓存角色。其他路径保持一次。

提交包：[greater.zip](/Users/neo/Downloads/greater-key10-tile-probe-b4-20260910/release/t1k/greater.zip)。

源码/RUN提交：`47a61cb581d74cdb14a126f96dfc816af93918d0`，分支 `codex/greater-key10-tile-probe-b4-20260910`。本结果文档所在后续提交不改变实测包内容。

## B4结果

环境沿用本轮真实910B4、CANN8.5.0、gcc10.3.0、torch2.5.1/torch_npu2.5.1.post1；所有以下应用实测BlockDim均为40。

每种几何各用OFF→t1k→t1k→OFF，8个独立应用，原始官方包装每次30组Mul→Greater。CSV确认任务数和顺序后丢前10次Greater，取后20次Task中位数；均值是两次进程中位数的均值。

| 代理 | 物理tile/P/B | OFF两次us | t1k两次us | OFF均值us | t1k均值us | 比值 |
|---|---|---|---|---:|---:|---:|
| SELF[800,1,1024] / OTHER[800,49,1024] | 1024/49/12 | 275.93 / 276.24 | 705.23 / 699.28 | 276.085 | 702.255 | 2.5436 |
| SELF[800,1,1792] / OTHER[800,30,1792] | 1792/30/7 | 304.31 / 305.40 | 307.91 / 307.46 | 304.855 | 307.685 | 1.0093 |

正样例具有明显放大；负样例约0.93%的代价，不能称为零开销，但远小于阳性信号。两种几何同时符合已有K5阳性、b6阴性的条件，因此该探针可以区分当前两个候选物理宽度族。

## 正确性与隔离

- OFF与t1k各4个组合：上述两个INT32代理、FP32 dense、INT32 key11负控，共8个组合精确通过。
- DEBUG日志每组合30次Greater核验实际key，实际加载object集合符合预期。包装返回值与CPU参考精确比较；不声称逐一检查包装内部30个中间输出。
- OFF五种dtype设备对象全部与原e143 RUN一致；t1k只改变INT32对象，其他四种dtype对象逐字节一致。
- OFF和t1k的Host/API/proto库全部逐字节相同。加载后API绑定指向各自私有安装目录，安装树测试前后不变。
- 直接与原黄金ZIP内源码比较：Host tiling结构头文件完全相同；key10原始规划逻辑未改。新增扩批段在本配方中被预处理移除，新增FP32半核选项关闭。原黄金与新OFF的Host库文件哈希不相同，未宣称整包一致。
- 默认关闭探针；旧K5/b6/FP32-size模式语义保留。CPU边界/实际Host测试4项、配方与计时审查测试6项、doctor、metadata和diff检查通过。
- 全部B4检查后，才通过仓库适配官方的zip_op.sh从实测RUN与同提交源树生成ZIP。本地再次验证ZIP9个文件以及证据清单744个文件。

## 如何读OJ

这次只增加一个可选诊断提交，重点比较Case2：

- 明显放大：支持其显著INT32 key10工作使用物理tile<=1024。
- 原控制稳定且没有明显响应：支持该显著工作使用tile>1024。
- 只有小幅波动或控制一起漂移：保持未判定，不强行归类。

`tileElements`是UB物理容量，可能包含对齐填充，并不等于逻辑原始行宽。该探针不能恢复完整shape，也不能推出恰好T1024、P49、B12或唯一dtype/任务组成。若其他Case也变化，应按实际路径另行分析；不要将总分变差当作优化回退，探针本来就故意增加命中路径的工作。

## 归档

- ZIP SHA256：`d48adcc814dca1ab2df14bef7ffbdc76e4ac85fcce3d80b7dd84b6c85155e764`。
- 实测RUN SHA256：`6e0fc1713eb435d31b2ebabf3dc4d2fdc2ba0312d6d5a1c3cf4721fc1adaebf9`。
- [完整证据包](/Users/neo/Downloads/greater-key10-tile-probe-b4-20260910/greater-key10-tile-probe-b4-evidence-20260910.tar.gz)，SHA256 `66e866b3868908287fbdd9da304095881691d683f2d0ec7eaf3c5a0c9ef33b86`，包括源码bundle、原黄金及两个实测RUN、配方、对象/Host身份、运行时精度日志、原始profiling数据、CSV和发布包。
- [发布清单](/Users/neo/Downloads/greater-key10-tile-probe-b4-20260910/release/t1k/manifest.json)、[原始结果](/Users/neo/Downloads/greater-key10-tile-probe-b4-20260910/measurements/result.json)。
- [此前扩批、流水计数器和20/40AIV对照结论](/Users/neo/code/ascend-s9-greater-key10-compact-zero-20260909/operators/greater/notes/2026-09-10-compact-zero-b4-conclusion.md)。这两条优化均没有稳定大收益，未发布优化包。

所有交付和证据已从B4拉回本地；未自动提交OJ，未关闭服务器。
