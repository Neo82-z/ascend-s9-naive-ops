# Greater v3 unaligned-repeat profile

这份记录验证提交 `f9824bb` 增加的非 32B 对齐连续 repeat 路径。FP16
`[2024,3000]` 与 `[3000]` 从逐元素 GENERAL（key 4）切换到分段 bulk-copy
路径（key 8）。INT32 compare 没有在该提交中修改，用作独立对照。

## 环境与证据边界

| 项目 | 值 |
| --- | --- |
| implementation commit | `f9824bbcc62e607101e73ce3c4422f6ccc8c5074` |
| target | CANN 8.5.0, `ascend910b` |
| device | device 0, Ascend 910B environment |
| frequency | 1650 MHz |
| timestamp UTC | `20260807T064608Z` |
| metric | `PipeUtilization` |
| launch count | 1 |
| block dim | 40 |

控制台摘录没有打印 probe CSV 中的 commit/worktree 列；但 kernel 名明确显示
新实现独有的 tiling key 8。服务器原始 profile 保存在：

```text
profiles/greater/case2-diagnostic-20260807T064608Z/
```

本次控制台证据的 SHA-256 记录在
[`raw-artifacts.sha256`](raw-artifacts.sha256)。

## 前后对比

| 路径 | Key | Task Duration (us) | Scalar mean (us) | MTE2 mean (us) | Vector mean (us) |
| --- | ---: | ---: | ---: | ---: | ---: |
| v2 FP16 `[2024,3000]` GENERAL | 4 | 11130.800781 | 11097.206 | 2.611 | 4.198 |
| **v3 FP16 `[2024,3000]` unaligned repeat** | **8** | **177.059998** | **17.165** | **165.306** | **5.927** |
| v3 FP16 `[2024,3008]` aligned FlatRepeat | 6 | 146.059998 | 7.673 | 136.181 | 4.198 |
| v3 INT32 `[2024,3000]` same shape | 0 | 2766.879883 | 2743.682 | 21.640 | 0.024 |

结果：

- 非对齐 row repeat 加速 `62.8646x`，Task Duration 下降 `98.4093%`；
- 新路径只比同次运行的 3008 aligned FlatRepeat 慢 `21.2242%`；
- Scalar mean 从 `11097.206 us` 降至 `17.165 us`，热点转移到
  `165.306 us` 的 MTE2 bulk copy；
- INT32 对照只变化 `+0.0383%`，处于测量波动范围，证明该提交没有混入
  INT32 优化。

## 决策

先以该实现生成官方提交包并观察隐藏 Case2 的变化。key 8 与 key 6 的剩余差距
来自非对齐周期边界带来的更多分段/队列轮次，可在官方分数确认后再优化。本阶段
不同时修改 INT32；下一独立实验处理 key 0 的精确 Scalar Compare。
