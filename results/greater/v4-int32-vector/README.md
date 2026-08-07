# Greater v4 exact INT32 vector profile

这份记录验证提交 `79f184883350cfd739cd8e7ecb99230365ed5167` 将 INT32 Greater 从逐元素 Scalar 比较改为
全范围精确的向量比较。实现没有把 INT32 转成 FP32，而是通过符号、差值和
`Compare(EQ)` mask 组合 GT 结果，因此不会丢失 `2^24` 以上的相邻整数。

## 环境与正确性

| 项目 | 值 |
| --- | --- |
| implementation commit | `79f184883350cfd739cd8e7ecb99230365ed5167` |
| target | CANN 8.5.0, `ascend910b` |
| device | device 0, Ascend 910B environment |
| frequency | 1650 MHz |
| timestamp UTC | `20260807T083036Z` |
| metric | `PipeUtilization` |
| block dim | 40 |
| correctness matrix | **295 / 295 passed** |

正确性矩阵覆盖 FP16、FP32、BF16、INT32、INT8，同 shape、scalar、广播、
非对齐、跨 tile 和大 shape。INT32 专门覆盖 `INT_MIN`、`INT_MAX`、零、异号
以及 `+/-2^24` 附近的相邻整数。

服务器原始 profile 保存在：

```text
profiles/greater/case2-diagnostic-20260807T083036Z/
```

控制台证据的 SHA-256 记录在 [`raw-artifacts.sha256`](raw-artifacts.sha256)。

## INT32 前后对比

测试输入均为同 shape INT32 `[2024, 3000]`，共 6,072,000 个输出元素。

| Metric | v3 Scalar | v4 exact Vector | Delta |
| --- | ---: | ---: | ---: |
| Task Duration | 2766.879883 us | **74.081482 us** | **-97.3226%** |
| Scalar mean | 2743.682 us | **15.256 us** | **-99.4440%** |
| Vector mean | 0.024 us | **34.758 us** | +34.734 us |
| MTE2 mean | 21.640 us | 32.601 us | +50.6516% |

Task Duration 加速 **37.3491x**。旧版约 99% 的 Scalar 热点已经消失；新版的
Vector 与 MTE2 时间处于同一量级，说明计算真正进入了向量流水。

## FP16 控制组

同次 profile 中：

| Path | v3 (us) | v4 run (us) | Change |
| --- | ---: | ---: | ---: |
| FP16 `[2024,3000]` key 8 | 177.059998 | 182.183640 | +2.8937% |
| FP16 `[2024,3008]` key 6 | 146.059998 | 159.523193 | +9.2176% |

INT32 分支由 `if constexpr` 独立实例化，没有改变 FP16 指令路径。这两项变化应
暂按跨次 profile 波动处理；打官方包前继续保留它们作为回归观察项。

## 决策

该版本已经满足官方试投条件：五 dtype 泛化矩阵全部通过，目标 INT32 大 shape
取得数量级提升。下一步从干净提交生成 `.run` 和 ZIP，观察 Case2/Case3 的变化。
若官方 Case2 大幅下降，说明它包含 INT32 同 shape、scalar 或 repeat；若下降仍
有限，则继续定位 INT32 GENERAL broadcast 或其他尚未分类的慢 shape。
