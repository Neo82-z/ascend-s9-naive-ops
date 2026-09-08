# Greater

目标语义：

```text
y = x1 > x2
```

> 2026-08-31 状态：当前生产路由已经扩展到 key 0--30；本文件后面的
> v0/早期实验说明保留为设计背景。最新生产能力、OJ 波动结论、已关闭方向和
> 唯一未闭环的隐藏 Case2 物理 key 归因见
> [`notes/current-state-20260831.md`](notes/current-state-20260831.md)。
> 从最初 naive 实现到当前生产版本的完整跑分、优化归因、失败实验和继续/暂停
> 决策见 [`RETROSPECTIVE.md`](RETROSPECTIVE.md)。隐藏 Case2 当前 physical key
> 的三位二进制 OJ census 与批量打包流程见
> [`notes/current-physical-key-oj-probes.md`](notes/current-physical-key-oj-probes.md)。
> 文章第 5/7/8/9 节在 B1 上的逐项审计见
> [`notes/article-sections-5-7-8-9-b1-audit.md`](notes/article-sections-5-7-8-9-b1-audit.md)；
> 多层交错双向广播的 key25/26 与 key27/28 镜像实验、动态指令账本和
> 当前成本模型缺口见
> [`notes/bidirectional-hierarchical-reuse-b1.md`](notes/bidirectional-hierarchical-reuse-b1.md)。

首个 v0 的验收顺序：

1. 根据官方 S9 case 确认输入 dtype、shape/broadcast 与特殊值语义。
2. 写 host 侧 shape 推导和可解释的 tiling。
3. 写 `TPipe`/`TQue` 的 GM → UB → Vector → GM naive kernel。
4. 覆盖 `NaN`、`+Inf`、`-Inf`、相等值、尾块和非对齐长度。
5. 在 910B 上构建、安装、跑官方 accuracy。
6. 记录第一份 benchmark，之后再改 buffer、tile 或同步。

当前 correctness baseline：

- FP16 / FP32 / BF16 / INT32 / INT8，输出均为 bool。
- PyTorch 风格的右对齐广播，最多 8 维。
- 按实际工作量启用多 AI Core；INNER_RUN 以完整 logical row 分核。
- 普通路径队列深度为 1；FP16/FP32 的单 segment scalar-contiguous
  INNER_RUN 默认以 8 行二维 MTE3 批量搬出。
- 可通过 `ASCEND_S9_GREATER_INNER_RUN_DOUBLE_BUFFER=ON` 为单 segment、
  一侧跨行复用且有稳定行循环的 FP16/FP32 materialized INNER_RUN 启用
  路径局部双缓冲；复用输入仍为单 slot，变化输入和输出各为双 slot。
  默认 OFF，未满足行数、dtype、segment 或 128KiB 静态 UB 门槛时回退 key 9。
- 可独立设置 `ASCEND_S9_GREATER_MATERIALIZED_PERIOD=ON` 实验 key 14–17。
  Host 只接受一侧整 period 连续、另一侧为连续 repeat 外层广播，且完整输入
  长度、FP16/FP32、已知 UB 不超过 64KiB 和 issue 模型均通过的布局。compact
  repeat 已满足 CANN `Broadcast<T,2,0>` 的 32B 约束时使用 packed key14/15；
  否则仅在 UB 中建立对齐 row pitch 并使用 padded key16/17。默认 OFF，任何
  门禁失败即回退 key9--11。
  `materialized-period` profile suite 使用 repeat=96 测量 packed
  key11/10 → key15/14，并使用 repeat=100 测量 padded
  key11/10 → key17/16。padded policy 只在 UB 中扩展逐行 pitch；GM 的
  MTE2/MTE3 始终只搬有效元素。两类实验默认均关闭。
- 可独立设置 `ASCEND_S9_GREATER_CROSS_SCALAR_PERIOD=ON` 实验 key 18/19。
  它只接受 FP16/FP32、单 segment、packed scalar strip 与一个跨全部 outer
  period 复用的 dense `[periodRows, innerRun]` 输入。每核只搬一次 dense
  period；每个 outer period 只搬一次连续 scalar strip，并用一次二维 MTE3
  写回。Host 同时检查输入精确长度、row step、二维 DMA 参数、128KiB UB
  上界和相对 key9 的每核 issue/并行度；任一条件失败即回退 key9。默认 OFF。
- `TPipe` / `TQue` 管理 MTE2 → Vector → MTE3 依赖。
- 逻辑尾块只访问有效 GM 字节，Vector 计算长度在 UB 内对齐到 256B。
- 空 Tensor 在 kernel 分配 UB 或访问 GM 之前直接返回。

当前 `BroadcastKey` 枚举覆盖 key 0--30：0--11 是基础布局，12/13 为退役
历史值，14--19 是 materialized/cross-period 家族，20--30 是 INT32 与 narrow
dtype 的 single-buffer、compact-gather、resident、pipeline 和 cross-outer
特化。所有特化仍保留 key9/general correctness fallback；最终是否编译启用还
取决于 CMake/提交脚本的 feature 配置。INNER_RUN 的逐函数契约和真机门禁见
[`notes/review-ledger.md`](notes/review-ledger.md)。

主要广播层次为：

1. 同形状继续走已有的连续搬运快路径。
2. 任一输入只有一个元素时，FP16/FP32 使用 `CompareScalar`；其他类型在
   UB 中精确展开，另一输入连续搬运。
3. `[M,N]` 与 `[N]` 一类连续后缀广播按周期分段 DMA 到 UB。
4. 最大连续/标量尾部使用 INNER_RUN：按 logical row 均分 AIV，每个核完成
   自己行的所有 segment，并在 period 边界重新计算 ND 基址。
5. 其余广播用 host 生成的 output shape 与零步长 stride，在 kernel 中逐元素
   映射输入偏移，作为通用 correctness fallback。

最后一层有整数除法、取模和 scalar GM 访问，目标是覆盖未知 OJ case，并不是
最终性能实现。不兼容的 shape、超过 8 维的输入以及未支持的 dtype 会由 host
tiling 明确拒绝。历史 key 12/13 scalar-row batching 完成正反序 A/B 后因
Task 门槛失败被删除；数据与流水解释仍归档在
[`notes/scalar-row-batch-forward-reverse.md`](notes/scalar-row-batch-forward-reverse.md)
和 [`notes/scalar-pipeline-r4-vs-r8c4.md`](notes/scalar-pipeline-r4-vs-r8c4.md)。

在上机前可先报告一个 shape pair 的规范化 stride 模式和拒绝原因：

```bash
python3 scripts/report-greater-pattern.py \
  --self-shape 2024,30,100 \
  --other-shape 2024,1,100 \
  --dtype float16 \
  --double-buffer \
  --format summary
```

报告将原始 rank 压缩为带 `VV/VB/BV` 状态的连续 BroadcastRun，并分别
列出当前 key 与候选 period-materialization policy 的源码级 MTE2/Vector/
MTE3 调用数、搬运字节、UB 预算和 work-unit；这些是 Host 决策模型，不是
硬件指令计数。一次生成主要 shape class 的 JSON/CSV：

```bash
stamp=$(date -u +%Y%m%dT%H%M%SZ)
python3 scripts/report-greater-policy-suite.py \
  --output-dir "profiles/greater/layout-policy-${stamp}" \
  --double-buffer
```

源码约定：

```text
op_host/greater.cpp
op_host/greater_tiling.h
op_kernel/greater.cpp
```

当前 CMake 会对这些文件缺失给出明确错误。

在 910B 上安装本次构建的自定义算子，并让官方 Greater case 的
`custom_ops_lib` 可导入后，先运行正确性矩阵：

```bash
./scripts/test-greater-matrix.sh \
  --case-dir /path/to/case_910b/Greater \
  --quick

./scripts/test-greater-matrix.sh \
  --case-dir /path/to/case_910b/Greater

./scripts/test-greater-matrix.sh \
  --case-dir /path/to/case_910b/Greater --large
```

矩阵覆盖五种 dtype、空 Tensor、标量/行/列/跨 rank 广播、32B/256B
边界、单 tile、多 tile、逻辑尾块以及 NaN/±Inf。它只验证正确性；性能仍以
官方 runner 为准。
