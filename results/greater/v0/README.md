# Greater v0 baseline

这份记录冻结第一个可构建、可运行、通过公开 case accuracy，并完成真机与
指令级 profiling 的 `Greater` correctness baseline。它是后续优化的比较原点，
不包含本地尚未验证的 aligned one-tile fast path。

## 代码边界

| 项目 | 值 |
| --- | --- |
| baseline commit | `716d5f2` (`use half boolean materialization`) |
| target | CANN 8.5.0, `ascend910b` |
| supported dtype | FP16, FP32 |
| supported shape | `self` 与 `other` 同形状 |
| block dim | 1 |
| queue depth | 1 |
| boolean path | Compare mask → FP16 Select 0/1 → uint8 Cast |

设备构建同时生成了 FP16 和 FP32 kernel。公开 case 1 的 accuracy 通过，终端输出
包括 `case1 verify result pass!` 和
`Operator performance and accuracy have passed`。

当前工作树中的 aligned `DataCopy` 分支是 v1 候选实验，不属于本记录。它必须
单独构建、安装、验证和计时后才能与 v0 比较。

## Official runner benchmark

Runner 的公开行为记录在 [`docs/benchmark-protocol.md`](../../../docs/benchmark-protocol.md)。
本次 case 1 为 FP16 `[32, 64]`，共采集 30 次 `Greater`；前 10 次舍弃，后 20 次
取中位数。

| 指标 | v0 |
| --- | ---: |
| scored samples | 20 |
| minimum | 3.080 us |
| median | **3.490 us** |
| mean | 3.48105 us |
| maximum | 3.921 us |
| runner `time_use` | `3490000` |
| accuracy | pass |

`time_use` 是 runner 为整数比较而缩放后的值；这里的 `3490000` 对应
`3.49 us`，不是 3.49 秒。全部 30 个原始时长保存在
[`benchmark-samples.csv`](benchmark-samples.csv)。样本呈明显的奇偶交替：评分段
奇数位置均值约 3.234 us，偶数位置均值约 3.728 us；具体调度原因尚未确认，
不能把它解释成 kernel 算法差异。

## On-device PipeUtilization

采集对象为 FP16 case 1 的单次 `Greater`，instrumented duration 不与 runner
中位数直接比较。

| 指标 | 值 |
| --- | ---: |
| task duration | 3.860077 us |
| block dim | 1 |
| AIV time | 3.343636 us |
| AIV total cycles | 5517 |
| Scalar | 1.958182 us / 58.5644% |
| MTE2 | 0.584848 us / 17.4914% |
| Vector | 0.124242 us / 3.7158% |
| MTE3 | 0.140000 us / 4.1871% |
| MTE2 active bandwidth | 13.248908 GB/s |
| MTE3 active bandwidth | 13.623919 GB/s |
| I-cache miss rate | 16.0784% |

msprof 的自动提示为 MTE2、MTE3 active bandwidth 均低于 80%，Vector usage
低于 20%。更重要的信号是 Scalar 占比最高：这个小算子的主要成本不在比较
指令本身。

## Instruction simulation

真机为 Ascend 910B4，但 CANN 安装中可执行的 910B simulator runtime 只有
`Ascend910B1`。因此该 trace 用于分析流水结构和依赖，不用于预测 B4 绝对周期。

模拟对象：

```text
Greater_0be8981c4e1d312ebe09a9b4a1e6ad7e_0
core0.veccore0
FP16 [32, 64]
```

![Greater v0 Ascend 910B1 instruction timeline](assets/greater-v0-instruction-timeline.png)

上图由原始 `trace.json` 的指令时间戳生成，是精炼的流水结构视图；原始 trace
仍以 SHA-256 标识的本地归档为准。

解析结果：

| 阶段 | 时间窗 |
| --- | ---: |
| 核内指令跨度 | 1.746999 us |
| 主输入搬运前准备 | 0.971001 us |
| 两个输入 GM→UB 的联合时间窗 | 0.245002 us |
| VCMPV→VSEL→VCONV | 0.088001 us |
| 输出 UB→GM | 0.133000 us |
| 主输入开始到输出完成 | 0.576005 us |
| 输出完成后的 drain | 0.199994 us |

关键 Vector 指令为：

| 指令 | 相对核起点 | duration |
| --- | ---: | ---: |
| `VCMPV` FP16 | 1.224003 us | 0.029 us |
| `VSEL` FP16 | 1.272999 us | 0.017 us |
| `VCONV` F16→U8 | 1.291004 us | 0.021 us |

trace 中两个输入和一个输出最终都生成 `MOV_SRC_TO_DST_ALIGN`。也就是说，
公开对齐 case 上的 v0 `DataCopyPad` 已经落成 aligned MTE 指令；把 API 换成
`DataCopy` 的 v1 假设主要可能减少 Scalar 参数构造与控制开销，而非改变数据
搬运的核心指令。

队列同步在 trace 中可见：MTE2→Vector、Vector→MTE3、MTE3→Vector，以及
Vector→MTE2 的 release/drain 依赖。单 tile 下 Vector 必须等待两个输入，输出又
必须等待 Vector，因此没有可供 double buffer 隐藏的下一 tile。多 tile 隐藏 case
仍需保留通用流水和独立评估。

本次 kernel 未以 `-g` 编译，`code_exe.csv` 只有表头，source-mapped event 数为
0。后续可单独构建 simulator-debug 版本做源码映射，但真机性能比较继续使用
release build。

## Evidence and reproducibility

仓库规则禁止提交 profiler dump。原始归档保存在本地 ignored 路径：

```text
profiles/greater/v0/raw/greater-v0-b1-first-kernel-trace.tgz
```

其 SHA-256 记录在 [`raw-artifacts.sha256`](raw-artifacts.sha256)。归档包含原始
`trace.json`、instruction CSV、空的 code mapping CSV、`visualize_data.bin` 和
simulator dump。不要把归档、OPPROF 目录或 CANN 生成二进制提交到 Git。

复现摘要：

```bash
raw=profiles/greater/v0/raw/greater-v0-b1-first-kernel-trace.tgz
work=$(mktemp -d)
tar -xzf "$raw" -C "$work"
trace=$(find "$work" -type f -path '*/core0.veccore0/trace.json' -print -quit)
./scripts/analyze-msprof-trace.py "$trace"
```

机器可读的精炼指标保存在 [`metrics.json`](metrics.json)，不会替代原始证据。

## Next experiment

v1 只验证一个变量：对“总长度等于 tile 长度且输入输出字节均满足 32B 对齐”的
shape class 使用 aligned `DataCopy`，其余输入继续走 v0 fallback。验收顺序：

1. 设备构建和公开 accuracy。
2. 使用同一 runner 重复 30 次采样。
3. 比较中位数与奇偶两组分布，避免只比较单个最小值。
4. 再拉一份 PipeUtilization 和单 launch simulator trace。
5. 比较 Scalar/LDST 事件、同步距离和 MTE 指令，而不仅是总时长。

没有这些证据前，v1 只能称为待验证假设，不能称为优化。
