# B4 结果：提交 Transpose，淘汰 Greater 减核

推荐提交：`release/transpose/transpose.zip`。这是B4实测候选，尚未取得新OJ成绩。

- Transpose构建提交：`719200cec29d2a05824e49ff749d978b5d803ca5`。
- ZIP SHA256：`992fd7b7d63415750945745d55f563da6e931f425a81ab35db6219f94c66c5ea`。
- RUN SHA256：`c8fb05ce5cab6054e85d016a442e453c40799a77232b7def2b12841e686cb32b`。
- Greater构建提交：`6fac671a61b4ddb92aca9ee8532abe2d9d42ab58`，仅测试、不生成OJ包。5039493中的Host if constexpr触发C++14扩展警告后已中止首轮构建；新提交改为普通常量条件，C++14本地170个Host计划复验通过，并从空build目录重建。

## 计时

所有数值单位μs。每个独立进程沿用原始官方30轮Mul→目标算子，discard前10个目标任务，取后20次Task中位数；表中汇总两次同版本进程中位数的均值。顺序：原黄金/OFF/ON/ON/OFF/原黄金。详细每次值在对应result.json。

| 路径/代理 | 原黄金 | 同提交OFF | ON | ON相对原黄金 |
|---|---:|---:|---:|---:|
| Transpose slab，8 AIV |239.755|241.9145|223.23425|-6.89%|
| Transpose slab，40 AIV |365.8275|365.2175|334.772|-8.49%|
| Transpose output-group，40 AIV |790.176|789.21075|784.511|-0.72%|
| Greater FP32 key0，40→20 AIV |139.798|138.288|141.983|+1.56%|
| Greater INT32 key10控制，40 AIV |304.41125|303.18125|304.701|+0.10%|

较小slab只启动8核，因此补了唯一一个满核代表 `[65,257,1280]`, perm `[2,1,0]`, float16；40核由实际profiler Block Dim确认。没有扩大参数搜索，也没有新增OJ探针。两个slab结果均保留，不能只展示满核收益。

满核两次ON为334.367/335.177，原黄金366.1275/365.5275，OFF365.177/365.258。相对OFF改善8.34%，相对原黄金改善8.49%。前后控制稳定，达到8%的候选门槛。group控制没有可见回退，0.72%差异按噪声看待。

Greater ON两次141.813/142.153，实际20核；相对黄金慢1.56%，相对OFF慢2.67%。停止该候选，不追加核数搜索，生产继续使用原e143黄金ZIP。

## 正确性与身份

- Transpose原配方7项加满核补充1项，OFF/ON均通过返回输出的CPU bit-exact比较；Greater配方4项OFF/ON通过CPU精确比较。每项沿用官方30轮wrapper，验证其返回输出，不声称逐次检查了内部所有中间输出。
- 正确性阶段详细日志确认实际tiling key和选中的kernel .o；性能阶段日志等级降低，未拿debug运行计时。
- 两个算子的OFF所有dtype kernel objects都与原黄金逐字节相同。
- Greater ON所有5种dtype对象与OFF/原黄金相同，只有Host分核变化；Transpose ON四种dtype对象改变，Host/API/proto库与OFF逐字节相同。
- 包内op_host/op_kernel每个文件、嵌入CPP、实测RUN和最终ZIP均核验哈希；本地回传后再次通过。
- 环境：物理910B4，NPU7/chip0映射为逻辑device0，驱动25.5.1，CANN8.5.0，gcc10.3.0，CMake3.28.3，torch2.5.1/torch_npu2.5.1.post1。读取环境时设备空闲，结束后无NPU运行进程。

## 性能机制与边界

满核原包第一次与ON第一次的后20次profiler中位数：Scalar206.9655→163.183，Vector73.227→73.227，MTE2 138.108→143.6125，MTE3 110.2915→105.6055。

证据支持减少逐行MTE3调用的Scalar开销；没有减少GM字节或改变UB容量，也没有显示MTE2改善。各pipe可重叠，不能把这些时间直接相加当作Task。

隐藏Case3已由此前OJ探针定位到slab，但dtype、行数和tail占比仍未知，因此不能把代理的8.49%直接外推为OJ Case3收益。key2 output-group和尾行优化仍沿用黄金设置。

## 文件

- `release/transpose/transpose.zip`：唯一推荐的新OJ候选。
- `release/transpose/custom_opp_euleros_aarch64.run`：实测原RUN。
- `release/transpose/manifest.json`：提交、全部源文件/RUN/ZIP哈希、配置、正确性、运行时对象和全部对照数据。
- `greater-result.json`、`transpose-result.json`、`transpose-full-aiv-result.json`：进程级原始汇总。
- `build-audit-summary.json`、`pipe-metrics.json`、`environment.json`：构建身份和pipe/环境记录。
- `greater-transpose-optimization-b4-evidence.tar.xz`：核心证据归档；包含RUN、源码、日志和原始op_summary CSV。完整profiler二进制raw数据留在B4 `/cache/greater-transpose-optimization-20260909/measurements`，不是此本地精简归档的一部分。

本地交付目录：`/Users/neo/Downloads/greater-transpose-optimization-b4-20260909`。
