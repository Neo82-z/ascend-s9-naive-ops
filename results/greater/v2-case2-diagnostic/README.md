# Greater v2 Case2 diagnostic profile

这份记录冻结 `v2-official` 之后用于定位官方 Case2 慢路径的三组 910B 真机
`PipeUtilization`。三组输入保持约 607 万个输出元素，并分别隔离：非对齐广播地址
生成、对齐 FlatRepeat 搬运、INT32 精确 Scalar Compare。

## 环境与证据边界

| 项目 | 值 |
| --- | --- |
| profile commit | `767ead50d61e3180b8edd1955a70c5a26b1f03b7` |
| worktree reported by probe | `dirty` |
| target | CANN 8.5.0, `ascend910b` |
| device | Ascend 910B4 |
| frequency | 1650 MHz |
| timestamp UTC | `20260807T061434Z` |
| metric | `PipeUtilization` |
| launch count | 1 |

原始 msprof 目录保存在服务器被忽略的路径：

```text
profiles/greater/case2-diagnostic-20260807T061434Z/
```

原始 CSV 不提交 Git；它们的哈希记录在
[`raw-artifacts.sha256`](raw-artifacts.sha256)。本目录只保存可复盘的聚合结果。

## Task Duration

| 路径 | Kernel key | Task Duration (us) | Block Dim |
| --- | ---: | ---: | ---: |
| FP16 `[2024,3000]` vs `[3000]`, non-aligned GENERAL | 4 | **11130.800781** | 40 |
| FP16 `[2024,3008]` vs `[3008]`, FlatRepeat | 6 | **130.220001** | 40 |
| INT32 `[2024,3000]` vs same shape | 0 | **2765.820068** | 40 |

同等量级输出下：

- 非对齐 GENERAL 比 FlatRepeat 慢 `85.4769x`；
- INT32 Scalar Compare 比 FP16 FlatRepeat 慢 `21.2396x`；
- 非对齐 GENERAL 比 INT32 same-shape 慢 `4.0244x`；
- 若非对齐 repeat 能接近现有 FlatRepeat，单次可减少约 `98.8301%`。

## PipeUtilization

| 指标（40 核均值） | FP16 GENERAL | FP16 FlatRepeat | INT32 same |
| --- | ---: | ---: | ---: |
| AIV time (us) | 11100.908643 | 127.305847 | 2761.460712 |
| Scalar time (us) | **11097.206372** | 7.507833 | **2743.558508** |
| Scalar ratio | **99.9667%** | 5.8926% | **99.3517%** |
| MTE2 time (us) | 2.610667 | **120.931697** | 21.085955 |
| MTE2 ratio | 0.0235% | **94.9993%** | 0.7636% |
| MTE2 active BW (GB/s) | 0.111944 | 4.691347 | 53.812697 |
| Vector time (us) | 4.197576 | 4.197576 | 0.024242 |
| MTE3 time (us) | 2.996803 | 61.418697 | 5.515197 |

GENERAL 与 INT32 的每核 AIV 时间变异系数分别只有约 `0.446%` 和 `0.402%`，
说明 40 核分工均衡；延迟不是由尾核或负载不均造成。GENERAL 几乎完全耗在
逐元素 ND 地址计算与 Scalar GM/UB 访问，INT32 则几乎完全耗在精确 Scalar 比较。

## 优化决策

下一提交只优化 broadcast，不同时修改 INT32：

1. 为连续周期 repeat 增加不依赖周期整体 32B 对齐的通用路径；
2. 保留现有 GENERAL 作为无法归类形态的正确性 fallback；
3. 先让 FP16 `[2024,3000]` vs `[3000]` 离开 key 4，并以 key 6 的
   `130.220001 us` 作为第一阶段量级目标；
4. 完成真机正确性与官方跑分后，再单独优化 INT32。

不能直接删除 Host 的 32B 判断并沿用当前分段 Copy：周期边界可能形成未对齐 UB
目的地址。新路径必须让 UB tensor 起点保持对齐，并显式处理 GM 行尾和 Vector
padding。
