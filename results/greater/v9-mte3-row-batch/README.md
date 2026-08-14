# Greater v9 MTE3 row-batch A/B

本记录对应 2026-08-14 在 Ascend 910B、CANN 8.5.0 上完成的
`mte3r1/r4/r8` 独立 A/B。三个候选均基于提交
`d18f2ff2d51641f889dd344b491affd87acd1076`，命中 tiling key 9，使用
`Block Dim = 40`，每个 probe 独立 profile 5 次并取 Task Duration 中位数。

实验只改变 `ASCEND_S9_GREATER_MTE3_BATCH_ROWS`。每个候选使用独立的
build/install 目录，profile 日志反查到对应的 `libcust_opapi.so`。三个候选
的 Vector mean 均为 `5.062303 us`，这是计算主体没有随实验变量改变的额外
证据。

原始控制台附件的 SHA256 为：

```text
4bf90d4b6747d4a6ac4fac5de476907b80db0133ddc41c5b82fc15f2ffa3bb24
```

## Task Duration

| Probe | r1 (us) | r4 (us) | r8 (us) | r8 vs r1 | r8 vs r4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| two-sided 2024x3000 | 27.425 | 19.404 | **17.443** | **-36.40%** | -10.10% |
| reverse two-sided 2024x3000 | 26.665 | 19.204 | **16.463** | **-38.26%** | -14.27% |
| two-sided 2024x3072 control | 20.264 | 16.323 | **14.963** | **-26.16%** | -8.33% |

两个 3000 方向的 Task Duration 之和从 `54.090819 us` 降至：

- r4：`38.607721 us`，相对 r1 为 `-28.62%`；
- r8：`33.906782 us`，相对 r1 为 `-37.32%`，相对 r4 为 `-12.18%`。

## PipeUtilization 归因

| Probe | r1 MTE3 (us) | r4 MTE3 (us) | r8 MTE3 (us) | r8 vs r1 |
| --- | ---: | ---: | ---: | ---: |
| two-sided 2024x3000 | 13.595 | 5.902 | **3.970** | **-70.80%** |
| reverse two-sided 2024x3000 | 13.655 | 6.083 | **3.667** | **-73.15%** |
| two-sided 2024x3072 control | 7.825 | 2.669 | **1.636** | **-79.10%** |

`r8` 不仅改善 3000 非对齐输出，也让 3072 对齐控制组下降 `26.16%`。
因此收益不能只解释为 padding 修复；它主要来自多行共用一次 VECOUT 队列
生命周期和二维 MTE3 搬出。Scalar mean 同时从约 `8.5 us` 降至约
`6.4 us`，与逐行调度/同步减少一致。

反向 3000 的 MTE2 mean 从 `2.480727 us` 增至 `3.497061 us`，但 Task
仍下降 `38.26%`。各 pipe active time 存在重叠，不能直接相加为 kernel
关键路径；这项变化留给后续 instruction trace 与 overlap 实验解释。

## 选择与边界

自动评估器要求两个 3000 方向的 Task 和 MTE3 都下降，同时 3072 control
回退不超过 5%。r4、r8 均通过，按两个 3000 Task 之和选择 r8：

```text
experiment,both_3000_task_down,both_3000_mte3_down,control_regression,retain
core0-mte3r4-20260814T065815Z-p29597,true,true,-0.194472,true
core0-mte3r8-20260814T070544Z-p52897,true,true,-0.261599,true
selected_mte3_experiment=core0-mte3r8-20260814T070544Z-p52897
```

被选中的 r8 候选已通过 `340/340` correctness matrix。服务器生成的三张
summary 将 worktree 标记为 `dirty`；本目录只固化可复核的中位数和结论，
不能替代 clean commit 到 RUN/installed OPP 的哈希闭环。下一轮必须从包含
本记录的 clean commit 重新构建并保存 build identity、RUN SHA256、加载库
路径及真机结果。

这轮只决定 `MTE3 batch rows = 8`，不决定最优核数。后续固定 r8，独立比较
14/24/27/40 核；核数确定后再研究更激进的 Vector/MTE3 overlap。
