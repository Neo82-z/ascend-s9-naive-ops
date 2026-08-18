# Cross-scalar-period OFF/ON A/B

## 实验边界

本报告记录 commit `34ce986c9e75b990bd7f0f8b5a9f7f113f4a04e3` 上
key18/19 的单变量 OFF -> ON A/B。两组都保持：

- `core cap=0`；
- `MTE3 batch rows=8`；
- INNER_RUN double buffer=ON；
- materialized-period=ON，因此 middle-axis control 保持 key17；
- 物理 Ascend910B4、CANN/Ops 8.5.0、driver 25.5.1；
- 每个 profile 点独立采集 5 次并取中位数。

基线为 `cross-period-baseline-20260818T103502Z-p216701`，候选为
`cross-period-candidate-20260818T104836Z-p261962`。profile manifest 与
installed OPP identity 均通过，候选 profile 只在完整 `--large` correctness
命令成功返回后启动。实际 tiling key 由 controller 显式验证。

## 结果

| Probe | OFF key/us | ON key/us | Task 变化 | 加速比 |
|---|---:|---:|---:|---:|
| scalar-strip self | 9 / 624.680 | 18 / 161.840 | **-74.092%** | **3.860x** |
| scalar-strip other | 9 / 576.180 | 19 / 161.900 | **-71.901%** | **3.559x** |
| long-run self control | 9 / 51.140 | 9 / 50.360 | -1.525% | 1.015x |
| long-run other control | 9 / 50.600 | 9 / 49.200 | -2.767% | 1.028x |
| materialized control | 17 / 104.680 | 17 / 103.780 | -0.860% | 1.009x |
| two-sided key9 control | 9 / 17.100 | 9 / 17.940 | +4.912% | 0.953x |

两个目标方向同时显著下降；四个 control 中只有最短的 key9 probe 回退，且
仍在预设约 5% 门槛内。候选 core spread 为 `0.090/0.078`，没有出现严重
核间失衡。

目标路径的 active-time 变化为：

| 方向 | Scalar | MTE2 | Vector | MTE3 |
|---|---:|---:|---:|---:|
| self scalar | -73.92% | -96.90% | +0.01% | -80.99% |
| other scalar | -74.00% | -95.98% | +0.01% | -80.91% |

Vector 几乎不变，符合实现仍逐行执行 60720 次 CompareScalar 的静态模型；
收益来自 dense period 每核常驻、scalar strip 每 period 一次 MTE2，以及二维
MTE3 将 queue/DMA 生命周期从 row 粒度提升到 period 粒度。active time 之间
存在重叠，不能相加为 Task Duration。

## 决定

保留 key18/19，并与已经通过正反序验证的 key14--17 一起进入一次干净的
官方打包与完整 correctness/official suite。该 A/B 证明合法
`(M,R,1) <-> (1,R,N)` 广播类受益，不证明官方隐藏 Case2 一定命中该类；
官方总分仍是最终门槛。

服务器证据：

- controller：
  `profiles/greater/cross-scalar-period-ab-20260818T103333Z`
- OFF summary：
  `profiles/greater/review-input/cross-period-baseline-20260818T103502Z-p216701/cross-scalar-period-20260818T103539Z/profile-summary-medians.csv`
- ON summary：
  `profiles/greater/review-input/cross-period-candidate-20260818T104836Z-p261962/cross-scalar-period-20260818T104941Z/profile-summary-medians.csv`
