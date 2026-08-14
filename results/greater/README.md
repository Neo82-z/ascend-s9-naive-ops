# Greater results

每次可比较的优化实验增加一条简短记录，至少包含：

- Git commit
- CANN 与设备信息
- official runner case
- `time_use`
- 相对上一版的变化
- accuracy 是否通过

大型 msprof 原始目录放在被忽略的 `profiles/`；需要复盘的纯文本日志由 `scripts/benchmark.sh` 写到本目录。

已冻结的实验记录：

- [`v0`](v0/README.md): 单核、单 buffer、同形状 FP16/FP32 correctness baseline。
- [`v1-multicore`](v1-multicore/README.md): 40 AIV、单 buffer、FP16
  `[2024, 3000]` 大 shape 多核基线。
- [`v2-official`](v2-official/README.md): 首次通过全部 5 个官方隐藏 case 的
  多核泛化版本；榜单快照第 65 名，总耗时 `166429.536 us`。
- [`v2-case2-diagnostic`](v2-case2-diagnostic/README.md): 对比 FP16 非对齐
  GENERAL、FP16 FlatRepeat 与 INT32 精确 Scalar Compare 的真机 profile。
- [`v3-unaligned-repeat`](v3-unaligned-repeat/README.md): 非对齐连续 repeat 从
  key 4 GENERAL 切换到 key 8 bulk-copy 路径后的 910B 真机结果。
- [`v3-official`](v3-official/README.md): key 8 提交的五个官方隐藏 case 结果；
  总耗时 `163833.552 us`，为下一轮 INT32 精确向量化建立官方基线。
- [`v4-int32-vector`](v4-int32-vector/README.md): 全范围精确 INT32 向量比较；
  `[2024,3000]` 从 `2766.880 us` 降至 `74.081 us`，加速 `37.35x`。
- [`v5-2d-inner-run`](v5-2d-inner-run/README.md): 将 key 9 从逐行 inner run
  调度扩展为二维周期 tile；FP16 `[2024,1]` vs `[1,3000]` 真机
  Task Duration 为 `33.521 us`，40 AIV 全部启用。
- [`v6-scalar-inner-run`](v6-scalar-inner-run/README.md): **无效归因记录**。
  审计确认当时提交包实际仍是 `ec591f2` 旧源码；`1782.0 us` 不可用于
  评价 `a1efd1c`，保留本目录仅用于记录打包事故。
- [`v7-2d-inner-run-compare-scalar`](v7-2d-inner-run-compare-scalar/README.md):
  首个经源码、run 内嵌 kernel 和 Git 提交三方一致性验证的 `a1efd1c`
  核心实现。官方隐藏 case 总耗时 `1214.14 us`；同口径 pipeline A/B
  证明 tile cap/真实 compute length 与 scalar fast path 均已生效。
- [`v8-inner-run-row-scheduling`](v8-inner-run-row-scheduling/README.md):
  INNER_RUN 改按完整 logical row 分核；`760x8193` 的 core spread 从
  `78.5%` 降至 `14.6%`，Task Duration 降低 `10.7%`。
- [`v9-mte3-row-batch`](v9-mte3-row-batch/README.md): 固定 40 AIV 比较
  MTE3 row batch `1/4/8`；r8 让两个 3000 方向的 Task 总和相对 r1
  降低 `37.32%`，并通过 `340/340` correctness matrix。
