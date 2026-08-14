# Greater 路径局部 Double Buffer A/B（`f36b4b6`）

日期：2026-08-14。结论：保留 db1 作为进入官方 suite 的候选；在官方五
case 验证前，不切换正式默认值，也不用于 clean submission。

![Greater double-buffer pipeline](assets/double-buffer-pipeline-f36b4b6.svg)

## 实验契约

- 平台：CANN Community Edition 8.5.0、Ascend 910B、AICore 1650MHz；
- 两组都使用提交 `f36b4b6d1347aac1b10b5d7cea1b1aa97f9a7194`；
- 固定 `core cap=0`（实际 40 AIV）和 `MTE3 batch rows=8`；
- A/db0 只关闭路径局部 double buffer，B/db1 只打开该开关；
- 每组独立 build、install、五 dtype `--large` correctness 和 profile；
- 每个性能 probe 独立 profile 5 次，以字段中位数判断；
- 候选 shape 是通用 middle-axis 广播类，不对应或硬编码官方隐藏 case。

实验身份：

| 组 | Experiment | 候选 key | RUN 内部 SHA256 |
| --- | --- | --- | --- |
| A/db0 | `core0-mte3r8-db0-20260814T105558Z-p18435` | `9/9` | `f06aea23bccabed2f6ee814587ff6be9cac5091e596d2d40306b985959cae4bf` |
| B/db1 | `core0-mte3r8-db1-20260814T110716Z-p56966` | `11/10` | `534bd9f1d25b5b2548ff5ea60e9620eea78bd3a4ea0bf26e2ae8354a4f359e83` |

两组 profile 都加载各自 build 目录下隔离安装的 `libcust_opapi.so`，没有使用
共享 `.local-opp`。控制器证据目录为
`profiles/greater/double-buffer-ab-controller-20260814T105558Z-p18427/`。

## 正确性与实际分派

- A/db0：完整 correctness `350/350`；两个候选均为 key 9；
- B/db1：完整 correctness `350/350`；reuse-other 为 key 11，reuse-self 为
  key 10；
- 三个 scalar/MTE3 control 在两组都保持 key 9；
- B 组新增的两个小 shape 对 FP16、FP32、BF16、INT32、INT8 全部通过；只有
  满足 Host 门禁的 FP16/FP32 才进入 key 10/11，其他情况继续走 fallback。

## 五次原始 Task Duration

单位均为 `us`；CV 使用五次样本标准差除以均值。

| Probe | 组/key | R1 | R2 | R3 | R4 | R5 | Median | CV |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| reuse-other | A/key9 | 424.488495 | 425.028503 | 424.628479 | 425.088501 | 425.488495 | 425.028503 | 0.094% |
| reuse-other | B/key11 | 342.246857 | 341.466827 | 342.246857 | 342.066833 | 342.146851 | 342.146851 | 0.095% |
| reuse-self | A/key9 | 424.368500 | 422.068451 | 424.848511 | 424.048492 | 422.728455 | 424.048492 | 0.276% |
| reuse-self | B/key10 | 340.606812 | 342.206848 | 341.446838 | 341.326813 | 340.566803 | 341.326813 | 0.199% |
| two-sided-3000 control | A/key9 | 17.520350 | 18.060362 | 18.540371 | 17.580351 | 17.400349 | 17.580351 | 2.662% |
| two-sided-3000 control | B/key9 | 16.900337 | 18.040361 | 18.660374 | 16.960339 | 16.340326 | 16.960339 | 5.430% |
| reverse-3000 control | A/key9 | 18.000360 | 17.000340 | 17.020340 | 17.040340 | 16.960339 | 17.020340 | 2.592% |
| reverse-3000 control | B/key9 | 16.940338 | 16.900337 | 18.140364 | 16.520330 | 17.420349 | 16.940338 | 3.623% |
| 3072 control | A/key9 | 14.880298 | 14.780295 | 15.440309 | 14.860297 | 17.220345 | 14.880298 | 6.681% |
| 3072 control | B/key9 | 13.900278 | 15.780315 | 16.500330 | 14.480289 | 14.800296 | 14.800296 | 6.899% |

## 中位数变化与顺序漂移

| Probe | A Task | B Task | B/A 变化 |
| --- | ---: | ---: | ---: |
| reuse-other | 425.028503 | 342.146851 | -19.500% |
| reuse-self | 424.048492 | 341.326813 | -19.508% |
| two-sided-3000 control | 17.580351 | 16.960339 | -3.527% |
| reverse-3000 control | 17.020340 | 16.940338 | -0.470% |
| 3072 control | 14.880298 | 14.800296 | -0.538% |

本轮固定先跑 A、后跑 B，三个未改路径 control 的 B/A 比值为
`0.964733/0.995300/0.994624`，说明存在顺序或环境漂移。以 control 中位比值
归一化后，两个候选仍分别改善 `19.065%/19.073%`；即使用对 B 最有利的
`-3.527%` control 漂移做最保守归一化，仍改善 `16.557%/16.565%`。

因此本轮足以通过预先设定的保留门槛；仍需复用现有安装做一次 `db1 -> db0`
反序复验，以提高因果置信度。

## 流水字段中位数

`Stage sum = MTE2 + VEC + MTE3`。这些字段是各 lane 的累计活跃时间，不能
解释为真实串行时间线；`Stage sum / AIV mean` 增大表示更多跨 lane 重叠。

| 方向 | 组/key | Task | AIV mean | Scalar | MTE2 | VEC | MTE3 | Stage sum | Sum/AIV | Core spread |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| other 复用 | A/key9 | 425.029 | 411.680 | 325.992 | 290.841 | 79.170 | 230.696 | 600.707 | 1.459 | 4.965% |
| other 复用 | B/key11 | 342.147 | 339.293 | 336.812 | 279.222 | 79.628 | 229.252 | 588.102 | 1.734 | 1.258% |
| self 复用 | A/key9 | 424.048 | 411.278 | 326.375 | 290.478 | 79.170 | 230.524 | 600.302 | 1.460 | 4.813% |
| self 复用 | B/key10 | 341.327 | 338.594 | 335.604 | 279.080 | 79.628 | 228.950 | 587.735 | 1.737 | 1.387% |

两个方向的 Stage sum 都只下降约 `2.1%`，但 AIV mean 分别下降
`17.58%/17.67%`，重叠系数增加约 `0.275/0.278`。MTE2 mean 下降约 4%，
MTE3 mean 下降不足 1%，Vector 基本不变；主要收益来自 pipeline overlap，
而不是删除计算或显著提高单 lane 带宽。

逐核五次中位分析显示 40 个核心全部变快：两个方向单核 AIV 降幅分别落在
约 `16.48%..18.56%`，不存在由单个异常核心制造整体改善的情况。db1 的
Scalar mean 已接近 AIV mean，后续必须通过 instruction trace 区分真实
Scalar 指令、queue wait 和 profiler 归因，不能仅按 Scalar ratio 猜测优化。

## 决定与后续门禁

自动规则输出：

```text
both_candidate_tasks_down=true
max_control_regression=-0.004700
retain_double_buffer=true
selected_double_buffer_experiment=core0-mte3r8-db1-20260814T110716Z-p56966
```

共同决定：保留路径局部 double buffer，进入官方 suite；不扩大到全局
`BUFFER_NUM=2`。下一轮先黑盒 profile 高耗时官方 Case2 的实际 tiling key，
再决定冲榜 trace 的主路径；同时用现有 db1/db0 安装做反序复验。若 Case2
命中 key 10/11，再比较同方向 key9 与 key10/11 的 instruction trace；若命中
其他 key，则优先分析该通用路径。

## 证据限制

- profile summary 的 `worktree` 字段为 `dirty`；本次下载的精简分析包没有
  包含 build evidence 中的 `dirty.patch`、CMakeCache 和 compiler temp；
- 这不影响同次控制器内 A/B 的保留判断，但不能替代最终 clean submission
  的源码、RUN、安装二进制三方一致性证明；
- 原始 `PipeUtilization.csv`、构建/正确性/profile 日志继续保存在 Git 忽略的
  `profiles/greater/review-input/<experiment>/`，不提交 profiler dump；
- 正式选定 db1 后，clean packaging 必须显式构建并断言
  `ASCEND_S9_GREATER_INNER_RUN_DOUBLE_BUFFER=ON`，再跑完整 correctness 与官方
  五 case。
