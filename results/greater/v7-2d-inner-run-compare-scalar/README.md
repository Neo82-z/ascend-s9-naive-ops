# Greater v7 2D INNER_RUN + CompareScalar

这是首个经过以下三方一致性审计的 `a1efd1c` 核心实现结果：

- ZIP 外层 `op_host`/`op_kernel` 匹配提交 `25cdb3b01a50`；
- run 内嵌 kernel 与 ZIP 外层 kernel 逐字节一致；
- kernel 含 `CompareScalar`/`computeLength`，Host 含 INNER_RUN tile cap。

`25cdb3b` 相比 `a1efd1c` 只增加测试、profiling 和结果记录，没有改变
Host/Device 核心代码。

## 官方隐藏 case

全部五个 case 正确性通过。

| Case | v5 2D INNER_RUN (us) | v7 (us) | Change |
| --- | ---: | ---: | ---: |
| Case1 | 5.472 | 3.650 | -33.30% |
| Case2 | 1346.500 | 881.370 | -34.54% |
| Case3 | 77.748 | 58.040 | -25.35% |
| Case4 | 79.568 | 77.450 | -2.66% |
| Case5 | 204.112 | 193.630 | -5.14% |
| **sum** | **1713.400** | **1214.140** | **-29.14%** |

隐藏 case 只能证明完整候选版本的总效果，不能单独区分 tile cap、真实
`computeLength` 和 `CompareScalar`。归因采用下面的同 shape pipeline A/B。

## v5 → v7 pipeline A/B

环境保持 CANN 8.5.0、Ascend 910B、1650 MHz、`PipeUtilization` 一致。
v7 profile 时间戳为 `20260813T141404Z`。所有 probe 正确性通过；
`40x3072` 和 `80x3072` 的 BlockDim 分别从 `14/27` 变成 `40/40`，证明
运行时加载的是带 INNER_RUN tile cap 的新 Host tiling。

| Probe | v5 Task (us) | v7 Task (us) | Task change | Scalar change | Vector change |
| --- | ---: | ---: | ---: | ---: | ---: |
| same-shape | 37.24 | 38.84 | +4.3% | -12.0% | 0.0% |
| global other scalar | 24.88 | 24.48 | -1.6% | +0.8% | -28.0% |
| global self scalar | 27.12 | 22.48 | -17.1% | -27.0% | -28.1% |
| middle-axis nonscalar | 671.82 | 424.20 | **-36.9%** | -0.9% | **-76.0%** |
| two-sided 2024x3072 | 28.16 | 21.18 | **-24.8%** | **-45.1%** | **-62.6%** |
| two-sided 2024x3000 | 32.92 | 28.72 | -12.8% | -43.0% | -62.6% |
| reverse two-sided 2024x3000 | 33.30 | 26.22 | -21.3% | -45.2% | -62.6% |
| two-sided 760x8192 | 14.82 | 15.12 | +2.0% | -39.8% | -26.7% |
| two-sided 760x8193 | 25.48 | 23.52 | -7.7% | -42.1% | -53.2% |
| two-sided 608x10000 | 25.34 | 19.98 | -21.2% | -41.5% | -48.1% |

### 可严格归因的结论

1. `middle-axis-2024x30x100` 两侧都不是 scalar，因此不会进入
   `CompareScalar`。Task 降低 `36.9%`、Vector 降低 `76.0%`，而 Scalar
   和 MTE2 基本不变。这独立证明 INNER_RUN tile cap/真实
   `computeLength` 消除了大量无效 Vector 计算。
2. scalar-contiguous probe 同时受 `CompareScalar` 与 compute-length 缩短
   影响。`2024x3072` 的 Scalar 降低 `45.1%`、Vector 降低 `62.6%`；要把
   两者继续拆开，仍需一个“保留 cap、关闭 CompareScalar”的消融版本。
3. `40x3072`/`80x3072` 分别为 `8.06/7.88 us`，比 v5 回退
   `59.9%/18.3%`，同时 BlockDim 从 `14/27` 增到 `40/40`。二者存在强
   相关，但当前版本还同时改变了 scalar 路径，不能直接宣称回退完全由
   满核导致；需要在同一 v7 kernel 上固定 `14/27/40` 做 BlockDim A/B。
4. `8193` 的 core spread 为 `78.5%`，相对 `8192` 仍慢 `55.6%`；这是
   `8192+1` segment 不等长导致的核间负载不均，不能靠 double buffer
   修复。
5. middle-axis 在 Vector 缩短后，Task 仍为 `424.2 us`，且 Scalar、MTE2、
   MTE3 占用突出。下一步应融合短 inner rows/减少逐行队列生命周期，再
   根据 instruction trace 判断是否开启 double buffer。

## 当前性能归因边界

粗粒度上，二维 INNER_RUN 把官方总耗时从 `154694.5705 us` 降至
`1713.4 us`（`-98.89%`）；当前 cap/trim/CompareScalar 组合又降至
`1214.14 us`（`-29.14%`）。后三项内部目前只独立证明了 cap/trim 的
贡献，`CompareScalar` 的净贡献需要专门消融后才能给出。

完整 v7 原始汇总见 [`pipeline-summary.csv`](pipeline-summary.csv)，同 shape
的 v5→v7 差值见 [`pipeline-v5-v7-comparison.csv`](pipeline-v5-v7-comparison.csv)。
