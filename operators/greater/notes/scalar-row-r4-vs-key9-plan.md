# Greater scalar-row r4 / key 9 最终门禁

上一轮只证明 `mono-r4` 优于 `pipe-r8c4`，没有证明 `mono-r4` 优于当前正式
key 9。下一轮只回答这一个问题；在答案出来前，不增加 `2x2`、动态 chunk、
第三种 slot 数或新的 trace 变量。

## 两个固定状态

| State | scalar-row batching | logical/physical rows | 预期 key |
| --- | --- | ---: | --- |
| `key9` | OFF | 逐 row | 9 |
| `mono-r4` | ON | 4 / 4 | self 12、other 13 |

两者固定 `core cap=0`、普通 MTE3 rows=8、已有 INNER_RUN 局部 double buffer
ON，并沿用已经通过 `380/380` 的 direct scalar GM `GetValue`。唯一变量是
scalar-row 的四行 monolithic batching；`pipe-r8c4` 不参加实验。

## 执行与采样

1. 在同一 clean commit 上各自 build/install 一次，记录 build identity、RUN
   SHA256 和实际加载的 `libcust_opapi.so`；
2. 五 dtype compile probe 一次，两个状态分别运行完整 `--large` correctness；
3. forward 固定 `key9 -> mono-r4`，reverse 固定 `mono-r4 -> key9`；
4. 四个 scalar probe 与三个现有 control 每个 state/profile 7 次，保存全部
   `PipeUtilization.csv` 和 `OpBasicInfo.csv`；
5. 先做硬件 A/B，不自动运行 simulator trace。只有通过性能门禁的 path 才用
   10,880 元素小 probe 补一对同核 trace；不得再 trace 百万元素性能 shape；
6. controller 启动前要求工作盘至少 1.5GiB 可用；trace 单独要求 2GiB，并在
   失败时保留已完成 profile，不触发重建或重跑。

使用 7 次而不是继续沿用 5 次，是因为本轮候选的单组 raw Task 有明显长尾，
而我们要判断的是几个百分点的收益。评估仍以每个顺序的中位数和两顺序几何
平均为主，不把 pooled median 当成顺序漂移的替代品。

## key 12 / key 13 独立门禁

每个方向只有同时满足下列条件才保留 `mono-r4`：

- 两个状态完整 correctness 均通过，candidate/control tiling key 与 manifest
  静态身份完全匹配；
- short probe 的 forward 与 reverse Task 都低于 key 9，balanced 改善至少 3%；
- long probe 的 balanced Task 回退不超过 3%，任一单序回退不超过 5%；
- short probe 的 balanced Scalar active time 低于 key 9；
- 三个 control 的 balanced 绝对变化不超过 3%，稳定 key 11 control 的任一
  单序绝对变化不超过 3%；
- candidate 的最大 core spread 不超过 20%。

`3%` 是实际收益门槛，不是统计显著性声明。低于该值的变化不足以抵消当前 raw
profile 方差、维护一套新增 tiling key 的复杂度，也不值得据此改变 submission。

## 结果收敛

- key 12、13 都失败：删除 key 12/13 Device/Host 分支、实验 CMake 变量和最终
  controller，正式代码只保留 key 9；
- 只有一个通过：仅该 stride orientation 开启 r4，另一方向明确回退 key 9；
- 两个都通过：r4 成为唯一 scalar-row fast path，删除 r8c4、实验 selector 和
  对照模式；
- 任一通过后的小 trace 只用于解释，不得推翻硬件 Task/correctness 门禁。

完成这轮后冻结 scalar-row 调参。若 r4 仍未过 key 9，就把冲榜主线转回 layout
signature 覆盖：先用 pattern reporter 找到仍落入 General/短 segment 的合法
广播类，再把整类从逐元素地址生成提升到 period/run 或 2D DMA；不继续围绕
未知 Case2 猜更多 queue 粒度。
