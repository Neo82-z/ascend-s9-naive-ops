# Greater packed panel：B4 验证与交付

后续OJ：用户报告同包再次提交5/5 Pass，Case2=297.53μs、总分561.19μs。见[完整OJ记录与500μs差额](2026-09-10-packed-panel-oj-results.md)。下文是交付当时的B4记录。

源码、构建及实际测试提交：`a37d286d448ad079f50fefca392f364fe733cf43`（`a37d286`）。分支：`codex/greater-key10-packed-panel-20260910`。本轮没有修改上一轮 kernel；记录文档的后续提交不改变交付 RUN/ZIP 的源码身份。

20/20 精度组合及12个性能应用全部通过。本地下载后独立核验1162个证据文件、ZIP全部11个文件，并从原始CSV重新计算360次Greater的采样。每个应用为原始30组Mul→Greater，丢前10次Greater、后20次取中位数；表中为两次独立应用中位数的均值。

| 代理 | 原黄金 μs | 同提交 OFF μs | PACKED μs | 相对黄金降低 | 首尾黄金漂移 |
|---|---:|---:|---:|---:|---:|
| group4/R998 | 348.527 | 349.947 | 292.725 | 16.01% | 0.287% |
| group8/R999 | 348.942 | 349.077 | 304.136 | 12.84% | 0.618% |

两项均为 `[432,1,R] > [432,96,R]`、INT32 physical key10、40 AIV、T1024、原Host B12。设备packed planner分别选择16行和15行；没有修改Host或tiling ABI。完整对照顺序为golden→OFF→PACKED→PACKED→OFF→golden。仅测试这两个性能代理，没有新增OJ身份探针或性能shape网格。

## 流水统计

以下同样取每个应用后20次的中位数，再对两次应用求均值，单位μs。各队列可以重叠，列值不能相加成Task，也不能由MTE2活跃时间单独反推HBM流量或L2命中率。

| 代理 | 版本 | Vector | Scalar | MTE2 | MTE3 |
|---|---|---:|---:|---:|---:|
| group4 | golden | 63.209 | 39.943 | 328.762 | 76.534 |
| group4 | packed | 107.056 | 72.784 | 227.334 | 84.790 |
| group8 | golden | 63.209 | 39.792 | 328.701 | 76.436 |
| group8 | packed | 126.907 | 83.337 | 218.283 | 36.605 |

MTE2活跃时间明显缩短，但Vector和Scalar工作增加；group4的MTE3也略增。该结果支持继续研究连续搬运与小工作区的组合，不能把全部收益归因为更快的比较指令或输出带宽。本轮缓存角色仍为changing DISABLE、reused/output NORMAL，没有跨launch状态或持久化结果缓存。

## 正确性与二进制身份

- OFF与PACKED各10项：group1/2/4/8、cut-tail、all-gt、all-equal、roweq-off、key11-off、fp32-off；含完整INT32随机值、极值、相等与FP32隔离。通过原wrapper的最终返回值逐元素对比CPU oracle；没有声称每个中间launch的输出都单独校验。
- DEBUG日志核验每项30次Greater实际key、所选设备object及实际API库；性能应用BlockDim均为40。
- 同提交OFF五种dtype设备object全部等于原e143黄金RUN。PACKED仅INT32 object改变，Host/API/proto库及另外四种dtype object与OFF一致。
- 原e143 ZIP SHA256：`18b81ce64c1c818f202e6ad1813aa49f8c8fb40dc0a1f6a46955c781beb95a7d`。原包从本地上传，不以重编译包替代黄金控制。
- B4物理设备NPU0/chip0，driver25.5.1，CANN8.5.0；本次/cache为空，使用完整Git bundle恢复源码、保持原wrapper六份源文件不变并在B4重编译extension。构建时清除旧toolkit环境路径。
- CANN/Bisheng编译及设备执行通过。当前正常构建没有保留独立UB资源报告（清单为0），不能宣称已经获得compiler峰值UB证明。R998/R999显式planner预算分别181024/188256B，R999距184KiB上限160B；CPU资源检查及这次目标样例执行均通过。没有为获取报告重新编译并替换实际测试RUN。

## 交付

- [可提交的优化ZIP](/Users/neo/Downloads/greater-packed-panel-b4-20260910/release/greater.zip)
- [实际通过的RUN](/Users/neo/Downloads/greater-packed-panel-b4-20260910/release/custom_opp_euleros_aarch64.run)
- [独立核验](/Users/neo/Downloads/greater-packed-panel-b4-20260910/verification.json)
- [原始性能/精度结果](/Users/neo/Downloads/greater-packed-panel-b4-20260910/evidence/measurements/result.json)
- [完整B4证据包](/Users/neo/Downloads/greater-packed-panel-b4-20260910/greater-packed-panel-b4-evidence.tar.gz)
- [包内源码、RUN和编译配置清单](/Users/neo/Downloads/greater-packed-panel-b4-20260910/release/manifest.json)

ZIP SHA256：`e5c61b2cd8bb8b1b8d2f94a211c58ff9a4af4a7cd6f43358b29446ab3704b204`。
证据包：21487365字节，SHA256：`e992a215317dfd1b1bb1ae28ce2bdef2ea081fc1cfb6ce03aa4d5d877daab6c5`。

使用仓库沿用官方布局的`zip_op.sh`直接封装实际已验证RUN；没有在打包时再编译。ZIP内op_host/op_kernel全部文件与构建manifest、提交a37d286逐项一致。远端工作目录`/cache/greater-packed-panel-20260910`，测试exit-code=0，结束时NPU健康且无运行中NPU进程。

这轮值得用一个优化包进行OJ裁决。B4已证明两个R<T代理都有收益，但隐藏Case2的确切行宽/group仍未知，不能将12.8%～16.0%直接写成隐藏Case2收益；未做group1/2性能比较，未测量其他INT32回退路径的门禁耗时。未自动提交OJ，未关闭服务器。
