# Greater v1 multicore baseline

这份记录冻结 `Greater` 第一个在真机上确认启动 40 个 AIV 的大 shape 多核版本。
它用于回答两个问题：Host tiling 是否真的发射多核，以及各核在单 buffer 流水下的
时间主要消耗在哪里。它不是官方隐藏 case 分数，也还不是 double-buffer 版本。

## 代码与环境边界

| 项目 | 值 |
| --- | --- |
| profile commit | `4a366694b9309e6e6e0fb912bb59a0d8518a24c4` |
| target | CANN 8.5.0, `ascend910b` |
| device | Ascend 910B4 |
| current frequency | 1650 MHz |
| dtype / shape | FP16, `[2024, 3000]` 与 `[2024, 3000]` |
| output elements | 6,072,000 |
| queue depth | 1 |
| full correctness matrix | **275 / 275 pass** |

性能探针报告 `worktree=dirty`。本次已知脏文件来自测试与结果记录，但原始探针没有
保存 `git diff`，因此后续正式对比应先确认算子源码与上述 commit 一致。

## 多核 tiling

Host 通过 `PlatformAscendC::GetCoreNumAiv()` 查询平台 AIV 数量，而不是硬编码核数。
FP16 的 tile 长度为 8192 个元素，每个普通核的输出区间按 256B Vector 长度对齐。

| 指标 | 值 |
| --- | ---: |
| Block Dim | **40** |
| total length | 6,072,000 elements |
| normal block length | 151,808 elements |
| final block length | 151,488 elements |
| normal block tiles | 18 full + 4,352-element tail |
| final block tiles | 18 full + 4,032-element tail |

每个 AIV 使用 `GetBlockIdx()` 得到互不重叠的全局区间。最后一个核只处理剩余元素；
广播路径仍使用全局 output offset 计算输入地址。

## 当前核内流水

```mermaid
flowchart LR
    X["self GM"] --> MTE2["MTE2: GM → UB"]
    O["other GM"] --> MTE2
    MTE2 --> V["Vector: Compare → Select → Cast"]
    V --> MTE3["MTE3: UB → GM"]
    MTE3 --> Y["bool output GM"]
```

`BUFFER_NUM=1`，所以同一核内的 19 个 tile 仍按
`MTE2 → Vector → MTE3` 顺序推进。TQue 负责阶段依赖，但还没有相邻 tile 的
双缓冲 overlap。

## msprof 结果

采集命令使用 `PipeUtilization`、`--kernel-name=Greater` 和
`--launch-count=1`。msprof 自身执行 5 次 warmup；instrumented duration 不能与
普通 Python wall time直接相加或比较。

| 指标 | 值 |
| --- | ---: |
| task duration | **38.480770 us** |
| block dim | **40** |
| minimum per-core AIV time | 34.150303 us |
| median per-core AIV time | 35.870001 us |
| mean per-core AIV time | 36.005546 us |
| maximum per-core AIV time | 37.823029 us |
| per-core time range / mean | 10.20% |

按两个 FP16 输入和一个 uint8/bool 输出计算，算法最低数据流量为 30.36 MB；由
task duration 推导的最低流量吞吐为约 788.97 GB/s，元素吞吐约
157.79 G elements/s。该值可能受 L2 命中影响，不能直接当作 HBM 带宽。

msprof 自动提示：MTE2、MTE3 active bandwidth 均低于 80%，Vector usage 低于
20%。各 lane 的时间窗可以重叠，因此不能把 Scalar、MTE2、Vector 和 MTE3 时间
简单求和作为 kernel duration。

40 核统计保存在 [`pipe-aggregate.csv`](pipe-aggregate.csv)，最慢五个核保存在
[`slowest-cores.csv`](slowest-cores.csv)。

## 正确性与构建证据

干净 kernel build 最终生成五个 kernel 实例并完成 `binary` target。构建期间发现
910B 的 `Duplicate<int8_t>` 不受支持；INT8 标量广播改为精确 `SetValue` 填充 UB，
随后仍 Cast 到 half 做 Vector Compare。

当前已观察到的设备正确性证据：

- FP16、FP32、BF16、INT32、INT8 各 55 个用例，共 **275 / 275** 通过。
- 覆盖 rank-0 scalar、空 tensor、非对齐长度、tile 边界、尾维右对齐广播、
  alternating/rank-8 广播，以及五组大 shape。
- INT32 用例包含超过 `2^24` 的相邻整数，验证没有错误地经 FP32 比较。
- 浮点用例包含 Inf、-Inf 和 NaN。

## 原始证据与复现

原始 profiler 目录不提交 Git，服务器采集路径为：

```text
profiles/greater/multicore-fp16-20260806T125748Z/
  OPPROF_20260806205748_UNNGPZECGBZXIWKE/
```

复现关键命令：

```bash
repo_root=/home/ma-user/work/ascend-s9-naive-ops
case_dir="$repo_root/third_party/official-s9/算子挑战赛S9赛题/case_910b/Greater"

cd "$case_dir"
msprof op \
  --application="python3 $repo_root/operators/greater/tests/benchmark_large_shapes.py --case same-2024x3000 --dtype float16 --warmup 0 --iterations 1" \
  --kernel-name=Greater \
  --launch-count=1 \
  --aic-metrics=PipeUtilization \
  --output="$repo_root/profiles/greater/multicore-fp16-$(date -u +%Y%m%dT%H%M%SZ)"
```

## 下一实验

当前版本可以提交官方隐藏 case。取得有效榜单结果后，再只改变一个变量：为 FP16
same-shape 多 tile 路径评估双缓冲。BF16 和 INT8 有额外 Cast buffer，不能在没有
UB 预算和真机编译的情况下统一把 `BUFFER_NUM` 改为 2。
