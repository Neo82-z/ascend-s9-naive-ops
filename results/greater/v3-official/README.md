# Greater v3 official result

这份记录冻结 key 8 非对齐连续 repeat 优化后的官方隐藏 case 结果。提交包
`greater-v3-key8.zip` 的外层 kernel 与提交 `163459b` 的源码哈希一致，`.run`
内含五个 `ascend910b` kernel instance。

## 提交身份

| 项目 | 值 |
| --- | --- |
| source commit | `163459b02f4f327619e21dee9d8b088e86d1d73c` |
| source kernel SHA256 | `9865a73b633fd9f9ee9eaed0dd141474fcbac1f8971c9c40285054fd2c212d86` |
| submission archive | `greater-v3-key8.zip` |
| archive SHA256 | `c6014f1359553a9e1503418508287a9f4d563c9f6beeee7c505adf479a1808a6` |
| run package SHA256 | `6c48cfebe66718d28627fa7ae874f69b5c90580e80b1831f80ccb05dfa77a43e` |
| target | CANN 8.5.0, `ascend910b` |
| official result date | 2026-08-07 CST |

## 官方结果

五个隐藏 case 全部通过，总耗时由 v2 的 `166429.536 us` 降至
`163833.552 us`，减少 `2595.984 us`（`1.5598%`）。

| Case | Accuracy | v2 (us) | v3 (us) | Delta (us) | v3 占比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Case1 | Pass | 4.1000 | 4.5920 | +0.4920 | 0.0028% |
| Case2 | Pass | 151168.4105 | 148738.0800 | **-2430.3305** | **90.7861%** |
| Case3 | Pass | 14986.3495 | 14809.1400 | -177.2095 | **9.0391%** |
| Case4 | Pass | 74.5220 | 78.9000 | +4.3780 | 0.0482% |
| Case5 | Pass | 196.1540 | 202.8400 | +6.6860 | 0.1238% |
| **Sum** | **5 / 5 Pass** | **166429.5360** | **163833.5520** | **-2595.9840** | **100%** |

## 结论与下一实验

本地 FP16 `[2024,3000]` row broadcast 的 key 8 优化达到 `62.86x`，但官方
Case2 只下降 `1.6077%`。因此 Case2 并非主要由该单一 FP16 非对齐 row pattern
构成，至少还有更慢的 dtype 或 shape class 主导。

目前最强证据指向 INT32：本地 INT32 同 shape `[2024,3000]` 为
`2766.879883 us`，其中每核 Scalar 平均 `2743.682 us`；当前 kernel 仍逐元素
执行精确 `GetValue > GetValue -> SetValue`。下一独立实验将其改为全范围精确的
INT32 向量比较，不通过有损的 INT32-to-FP32 转换，并用边界值和广播矩阵验证。

