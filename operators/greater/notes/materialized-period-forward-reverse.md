# Materialized-period 正反序 A/B

## 实验边界

本报告只记录 commit
`2815c204df04bfda2911abee5274ed8df5d59ca9` 上的 key14--17：

- key14/15：32B 对齐 compact repeat 的 packed materialized-period；
- key16/17：只在 UB 中扩展 row pitch 的 padded materialized-period；
- key9：未改变的 two-sided control。

本轮不包含、没有编译或测试后续 commit `9a54505` 引入的 key18/19
cross-scalar-period，不能用这里的数据证明 key18/19 的正确性或性能。

候选为
`materialized-padded-on-20260818T091133Z-p10021`，基线为
`materialized-period-off-20260818T092210Z-p27303`。两者均为 clean
worktree，运行在物理 Ascend910B4、CANN/Ops 8.5.0、driver 25.5.1，且
profile manifest 的 build commit、实际加载 op-api SHA256、硬件与工具链
身份均已绑定。候选完整 correctness matrix 通过 `410/410`。

## Task Duration

每个点独立采集 5 次并取中位数。正序为 OFF -> ON，反序为 ON -> OFF。
“综合变化”是两个顺序 `ON/OFF` 比值的几何平均，避免把固定测试顺序的
漂移全部归因于代码。

| Probe | 正序 OFF/ON (us) | 正序变化 | 反序 OFF/ON (us) | 反序变化 | 综合变化 | 综合加速比 |
|---|---:|---:|---:|---:|---:|---:|
| aligned-other, key11 -> key15 | 138.320 / 34.800 | -74.841% | 138.480 / 34.700 | -74.942% | **-74.892%** | **3.983x** |
| aligned-self, key10 -> key14 | 138.340 / 35.220 | -74.541% | 137.760 / 35.480 | -74.245% | **-74.393%** | **3.905x** |
| padded-other, key11 -> key17 | 151.700 / 104.780 | -30.929% | 149.880 / 105.940 | -29.317% | **-30.128%** | **1.431x** |
| padded-self, key10 -> key16 | 149.680 / 103.460 | -30.879% | 149.760 / 105.720 | -29.407% | **-30.147%** | **1.432x** |
| key9 control | 16.280 / 16.640 | +2.211% | 17.960 / 17.820 | -0.780% | **+0.705%** | 0.993x |

四个目标 baseline 在两个顺序间的变化范围为 `-1.20%..+0.12%`；候选目标
在两个顺序间的最大变化约 `2.18%`。key9 短 kernel 单点波动较大，但双顺序
综合漂移只有 `+0.705%`，远小于目标路径收益。

## 流水归因

正序 profile 中，aligned 两个方向的 Scalar/MTE2/Vector/MTE3 active time
分别约下降 `84% / 73% / 89--90% / 88%`。padded 两个方向的 Scalar 和
Vector 约下降 `84--85%`，MTE3 约下降 `44--45%`；MTE2 只下降约 `9%`，说明
非对齐 policy 的剩余主成本已转向 padded row-pitch 的二维输入搬运。
各 stage active time 存在重叠，不能相加为 Task Duration；这里仅使用一致的
方向变化进行归因。

self/other 两个方向的结果高度对称，且候选 core spread 保持在约
`0.06--0.10`，没有出现用负载失衡换取平均时延的迹象。

## 决定

正反序证据满足 correctness、实际 key、两个操作数方向、Task Duration 和
control 漂移门禁：保留 key14/15 packed policy 与 key16/17 padded policy。
这证明把该广播类从 row executor 提升为完整 period work unit 是有效方向；
它不证明官方隐藏 Case2 命中该广播类，也不证明尚未测试的 key18/19 有收益。

服务器证据根目录：

- 正序 controller：
  `profiles/greater/materialized-period-ab-20260818T092207Z`
- 反序 controller：
  `profiles/greater/materialized-period-reverse-20260818T095437Z`
- 正序 ON summary：
  `profiles/greater/review-input/materialized-padded-on-20260818T091133Z-p10021/materialized-period-20260818T093417Z/profile-summary-medians.csv`
- 反序 ON summary：
  `profiles/greater/review-input/materialized-padded-on-20260818T091133Z-p10021/materialized-period-20260818T095437Z/profile-summary-medians.csv`
- 正序 OFF summary：
  `profiles/greater/review-input/materialized-period-off-20260818T092210Z-p27303/materialized-period-20260818T092315Z/profile-summary-medians.csv`
- 反序 OFF summary：
  `profiles/greater/review-input/materialized-period-off-20260818T092210Z-p27303/materialized-period-20260818T100525Z/profile-summary-medians.csv`
