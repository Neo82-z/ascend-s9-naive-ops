# INT32 P0 core / period / segment coverage

本报告记录 P0 coverage reporter 对公开代理 layout
`(2024, 30, 100) x (2024, 1, 100)`、INT32、40 AIV 的静态分析。
它不是硬件 profile，也不把静态调用数换算成微秒。

![INT32 P0 core-period-segment coverage](assets/int32-p0-core-period-coverage.svg)

## 输入与路径

```text
normalized runs = VV:2024 | VB:30 | VV:100
tiling key      = 9
policy          = INT32_UB_BROADCAST_FLAT
tileLength      = 128
periodRowCount  = 30
selectedBatch   = 30
limiter         = periodRowCount
```

输出共 `6,072,000` 个元素，只有一个长度为 100 的 run segment。
模型的 core、period chunk 与 segment 分区逐层通过守恒断言，最终
`coverage_exact=true`。

## Coverage 结论

- 60720 行全部进入 fast path，fallback 为 0；
- 2056 个实际 period chunk 中，1992 个是完整 30 行 period；
- 32 个 period 被 core 边界拆成 64 个 fragment，合计 960 行；
- fragment 尺寸为 6、12、18、24，仍全部大于 1，因此没有触发单行 fallback；
- 满 batch 行占 98.419%，平均实际 batch 为 29.533，slot 利用率为 98.444%；
- 每核 1518 行完全相等，静态 work units 仅为 51 或 52。

`boundary_fragment_rows=960` 不等于 960 行走慢路径。它只表示这些行属于
被核边界切开的 partial batch，仍执行同一个 UB-flat fast leaf。

## P1 收益上限

若 Host 强制按完整 period 分核，chunk 数会从 2056 降到理论下限 2024：

| 静态指标 | 当前 | period 对齐 | 变化 |
|---|---:|---:|---:|
| work units | 2056 | 2024 | -1.56% |
| MTE2 calls | 4112 | 4048 | -1.56% |
| Vector calls | 14392 | 14168 | -1.56% |
| MTE3 / Broadcast / six-stage chains | 2056 | 2024 | -1.56% |

主要输入输出字节数基本不变。同时当前 40 核每核恰好处理 1518 行；完整
period 分核会变为 16 核处理 1500 行、24 核处理 1530 行，引入约 2% 的字节
负载差异。因此不为这个 layout 优先实现 P1 period-aligned partition。

## 决定

该代理 layout 的当前 executor 几何已接近理想：单 segment、batch 等于 period、
100% fast coverage、接近满 slot、核间 work units 只差 1。它的 period/core
碎片不能解释本地约 126 us 与 OJ Case2 约 429 us 的差距。

下一步保持 tiling 与 kernel 不变，进入 P2 shadow-planner/layout-suite：先找出
真正具有高 fallback、singleton chunk、多 segment 或低 batch 利用率的合法
layout class，再决定是否增加新的 partition policy。
