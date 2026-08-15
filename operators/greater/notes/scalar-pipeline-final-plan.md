# Greater scalar-row 最后一轮流水实验

> 2026-08-15 结果：`pipe-r8c4` 已被正反序硬件 A/B 拒绝；完整数据与性能图见
> [`scalar-pipeline-r4-vs-r8c4.md`](scalar-pipeline-r4-vs-r8c4.md)。本文件保留
> 为实验前设计记录，不再是当前执行方案。新的唯一门禁是
> [`scalar-row-r4-vs-key9-plan.md`](scalar-row-r4-vs-key9-plan.md)。

这轮只回答一个问题：能否把 scalar-row 的逻辑摊薄粒度保持为 8 行，同时把
MTE2 -> Vector -> MTE3 的物理依赖粒度缩短到 4 行。它不是继续扩张参数空间的
入口；`2x2` 和动态 chunk 明确排除。

## 两个固定实现

所有实现固定 `core cap=0`、普通 `MTE3 rows=8`、已有 INNER_RUN 局部 double
buffer ON、scalar-row batching ON。普通 MTE3 行数与 scalar 逻辑 batch 已拆开，
避免过去一个参数同时改变两条路径。

| 名称 | 逻辑 batch | queue slot 行数 | 变化输入/输出 slot | 目的 |
| --- | ---: | ---: | ---: | --- |
| `mono-r4` | 4 | 4 | 1 | correctness-proven 机制基线 |
| `pipe-r8c4` | 8 | 4 | 2 | 直接读 scalar，恢复跨 lane overlap |

两个实现的 scalar 都沿用 key 9 已验证的逐行 GM GetValue。`pipe-r8c4` 只双缓冲
跨行变化的连续输入与 bool 输出，mask、ones 和 select 保持单份；因此相对
`mono-r4`，唯一有意改变的是逻辑组从 4 行扩为 8 行，并用 `2 slots x 4 rows`
重叠两个物理 lane。Host 在 UB 不允许 r8 时仍自动回退到 monolithic r4。

旧 `mono-r8` 与首版 `pipe-r8c4` 共同使用的 8 元素 packed scalar UB strip 已被
真机 period=16 case 证伪，不再作为性能基线。移除该 strip 后，direct-scalar
`pipe-r8c4` 在 910B 通过完整 `380/380` matrix，证明 logical-r8 和 2x4 拆分
本身受支持；旧失败不是硬件限制。

## 固定执行顺序

每个实现只 build/install 一次、完整 `--large` correctness 一次。硬件 profile
使用同一安装做镜像顺序：

```text
forward: mono-r4 -> pipe-r8c4
reverse: pipe-r8c4 -> mono-r4
```

每个状态对原有四个 key 12/13 probe 和三个 key 9/11 control 各采五次。
评估器分别输出 key 12 和 key 13 的决定，不再要求两个方向绑定保留。这里只做
相对 `mono-r4` 的机制筛选；任何候选若要进入 submission，仍必须再满足已有
key 9 正反序门禁。

control 不只用于确认 tiling key。三个 control 的正反序几何均值相对
`mono-r4` 的绝对漂移，以及稳定 key 11 control 的逐序绝对漂移，门槛都固定
为 3%；任一超限时对应配置不得被推荐。manifest 同时绑定 commit、clean
tracked worktree、固定顺序、重复次数、build/profile experiment 和 summary；
build identity 必须匹配 commit 与六个实际编译开关；summary 必须逐项匹配
experiment、case、dtype、kernel/key、元素数、blockDim、实际 profile 核数及
五份原始 `PipeUtilization.csv` 路径。

`--large` correctness 另含 FP16/FP32 的 key 12/13 专用形状。period 13/14/15
覆盖 `r4 + r1/r2/r3` 尾部，period 16 覆盖连续两个完整 logical r8；outer=41
的形状强制 core range 从 period 中间开始或跨过 period 边界。Host 模型先断言
这些形状在 40 核上保持 `batch_rows=8, pipeline_rows=4`，避免再次静默回退
r4。控制器在两次完整构建前还会执行一次 CANN 8.5 compile probe。

instruction trace 固定为四份：`mono-r4` 与 `pipe-r8c4` 分别 trace key 12、
key 13。trace 使用 correctness 已覆盖的 `(40,16,1) <-> (1,16,17)`；40 个
AIV 各处理 16 行，足以观察两个完整 logical r8，同时只生成 10,880 个输出。
不能使用 6,072,000 元素的性能 probe 生成 simulator trace；它不增加依赖结构
信息，却会产生约 500 倍输出并耗尽 4.9GiB 工作盘。比较内容是下一 chunk MTE2
是否提前、当前 MTE3 是否与下一 chunk Vector 重叠、八行 wait 是否消失，以及
logical group 边界是否形成空洞。

## 服务器命令

运行前至少保留 1.5GiB 空间，然后只执行：

```bash
cd /home/ma-user/work/ascend-s9-naive-ops
git pull --ff-only origin main

case_dir="$PWD/third_party/official-s9/算子挑战赛S9赛题/case_910b/Greater"
ASCEND_S9_PROFILE_REPEATS=5 \
  bash ./scripts/run-greater-scalar-pipeline-final.sh \
    --case-dir "$case_dir" \
    2>&1 | tee "profiles/greater/scalar-pipeline-final-$(date -u +%Y%m%dT%H%M%SZ).log"
```

控制器结束时会打印证据目录。随后用该目录一次性打包 controller、四份 profile、
两套 build identity 和四份原始 trace：

```bash
bash ./scripts/package-greater-feature-analysis.sh \
  --feature scalar-row-batch \
  --controller /完整/scalar-pipeline-final-...目录
```

如果 build、correctness、profile 和 evaluation 已完成，而 trace 因外部原因
中断，只补 trace，不得重跑或混合性能数据：

```bash
bash ./scripts/run-greater-scalar-pipeline-traces.sh \
  --case-dir "$case_dir" \
  --controller /完整/scalar-pipeline-final-...目录
```

恢复脚本复用 controller 记录的两套 `experiment.env`，并分别记录原始 build
commit 与更新后的 trace tooling commit，避免把工具修复误写成 kernel 身份变化。

## 实验后的代码收敛

- 两个 key 都没有候选：移除 key 12/13 的实验实现和新增配置，保留 key 9；
- 只有一个 key 有候选：Host 只为该 stride orientation 开启对应模板，另一侧
  回退 key 9；
- 两个 key 选择同一结构：把该结构改成唯一 scalar-row fast path，删除
  monolithic 对照模式、实验开关和最后一轮控制器；
- 两个 key 选择不同结构：先确认收益足以覆盖维护成本，再保留两个对称但明确
  命名的策略；不继续增加第三种 chunk。

无论结果如何，实验脚本、模式 selector 和被拒绝的 Device 分支都不进入长期
主路径；长期代码只保留最终策略、通用 key 9 fallback 和简短证据记录。
