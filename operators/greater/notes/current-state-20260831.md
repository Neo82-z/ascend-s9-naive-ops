# Greater current state (2026-08-31)

本文件是继续优化前的当前事实入口，替代早期仅含 key0--19 的路线描述。历史
实验数据仍保留在 `review-ledger.md`、`evidence/greater/` 和各独立证据提交中。

## 生产与回退点

- 当前生产源码检查点：`ca3691b`；其后的 `b01b992`、`0b00224` 只增加测试与
  B1 evidence。
- 当前 main 已包含 `f525694` 的 INT32 compact-gather 基础，以及后续
  Level-0、aligned group、cross-outer、BF16/INT8 compact 路径。
- 干净的历史回退点：`f525694`。
- 当前提交脚本默认启用 INT32 reused-row batch、Max/EQ exact lowering 与 UB
  broadcast-flat；普通 CMake 配置仍默认关闭这些 feature，避免无意改变实验
  基线。

## 当前 tiling key 家族

| keys | role |
| --- | --- |
| 0--8 | contiguous、scalar、general、flat/unaligned repeat |
| 9--11 | generic INNER_RUN 与 reused-side pipeline |
| 12--13 | retired，保留编号用于历史 trace |
| 14--19 | materialized/padded/cross-scalar period |
| 20 | INT32 reused-SELF compile-time single-buffer |
| 21/22 | reused-SELF compact/resident compact gather |
| 23--26 | resident single-buffer/pipeline，两侧对称 |
| 27/28 | cross-outer，两侧对称 |
| 29/30 | reused-OTHER compact/resident compact gather |

## 已确认生产资产

- `b80cc6d + 29c502a`：resident key22 的 Level-0 VSEL 与 128-element exact
  group，对 B1 key22 代理合计改善 `19.08%`，441/441 正确。
- `b471851` 及后续 multisegment routing：一个 reused segment 在 GM base
  不变时跨相邻 period 常驻。
- key27 reused-SELF single-period cross-outer：B1 `135.26 -> 71.22 us`，packed
  epilogue 后约 `49 us`。
- key28 reused-OTHER cross-outer：B1 `463.70 -> 67.46 us`。
- BF16/INT8 compact 与 narrow cross-outer：B1 代理存在 48%--85% 结构收益；
  OJ 中 Case3 从约 57 us 降至约 46--50 us 是当前最可信的隐藏 Case 收益。

## OJ 解释边界

相同 `ca3691b` 包三次得到 `734.570`、`770.268`、`737.620 us`。OJ 至少存在
快/慢两种状态，状态差约 33--36 us。单次小于该差值的 commit 比较不能用于
性能归因。

旧探针确认隐藏 Case2 在当时属于 logical key9、INT32、reused-SELF、other
contiguous 且 non-9A。该结论早于 key20--30 路由树，不能说明当前隐藏 Case2
实际落在 key9、10、20、21、22、23、25、27 中的哪一个。`f525694` 的单次
`429.299 -> 417.3185 us` 是正向观察，不再被视作 compact-gather 身份证明。

当前唯一重要的 Case2 可观测性缺口，是现行生产包中的物理 key 身份。key22
Level-0 和 key27 的大幅 B1 收益均已随后代包上过 OJ，但没有出现相称的 Case2
降幅，说明隐藏覆盖未知且可能很小。physical key census 只确认最终 executor
family，不自动确认该 key 内 fast leaf 的工作覆盖率。

## 已关闭方向

- 全局 L2 bypass、全局 UB padding/bank phase、减少 AIV、window stagger；
- 只减少二维 DataCopy API 次数而不改变物理 block geometry；
- 普通 double-buffer/tile/batch 扫描和 Case5 Count-vs-repeat；
- CANN 8.5 下 direct INT32 GT、native BF16/INT8 compare、direct byte select；
- Case5 高层 dense transaction/API 调整。其 transport-only 上界约 7.9 us，
  现有候选没有通过 8% 结构收益门槛。

## 后续实验门槛

- B1 目标代理 Task 至少改善 8%--10%，对称方向和 controls 同时通过；
- 有限 B4 只验证完整 baseline/candidate，不逐提交拆分；
- OJ 只承担 correctness、route amplification 和最终分数抽样；
- 新物理 planner 能力必须记录 GM block geometry、512B window、UB phase 与
  实际 physical key，不能只统计 API/Vector 发射次数。
