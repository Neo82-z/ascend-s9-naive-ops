# Greater 全周期复盘

最后更新：2026-08-31  
生产源码检查点：`ca3691b`  
当前仓库检查点：`82d4be7`（生产 Host/Kernel 与 `ca3691b` 相同）

本文回答四个问题：Greater 从哪里出发、哪些优化真正有效、哪些路线已经被
证据否定，以及现在应继续探针还是先去其他算子寻找新结构。所有微秒均为
官方 OJ 或标明设备的 `msprof` Task；没有把 Scalar/MTE/Vector 子项相加成
kernel 时间。

## 结论先行

- 从首个完整 v2 的 `166429.536 us` 到相同 `ca3691b` 包可复现的快态
  `734.570/737.620 us`，总耗时下降 `99.56%`，约 **225.6 倍**。
- Case2 从 `151168.4105 us` 到 `413.270/414.750 us`，约 **364 倍**；Case3
  从 `14986.3495 us` 到 `45.730/46.030 us`，约 **328 倍**。Case1、Case4、
  Case5 从早期到现在基本仍处于原数量级。
- 若从已经具备正确广播框架的 v7 `1214.140 us` 起算，当前快态仍下降
  `476.520 us`（`39.25%`）；其中 Case2 贡献约 `97.9%`。因此后半程几乎就是
  一场 INT32 INNER_RUN 专项战。
- 当前没有证据表明 Greater 已无优化空间；但高层 AscendC 下的 tile、batch、
  queue、L2 hint、UB padding、DataCopy API 和跨核错峰已经被充分校准。剩余大
  收益需要新的 **数据复用域、物理布局或 C220/PTO 指令表达**，不是再调一个
  参数。
- 建议现在 **冻结 Greater 的泛化探针，转去其他算子寻找可迁移的低层结构**。
  Greater 只保留一个重启入口：先确认现行生产包中隐藏 Case2 的 physical key；
  只有它仍落在未被优化的 key9/key20 多 segment 区域，或出现可删除至少 10%
  GM 字节/Vector 链的新方案，才重新投入。现行三位二进制 census 协议见
  [`current-physical-key-oj-probes`](notes/current-physical-key-oj-probes.md)。

## 证据口径

本项目曾因 OJ 波动过度归因。本文按以下顺序采信：

1. **同机严格 A/B**：相同 SoC、CANN、频率、blockDim、shape，五次预热后多次
   单 launch 中位数，并通过完整 correctness；用于证明机制。
2. **OJ 路由放大**：对某 dtype/key/leaf 重复执行或加延迟；只证明隐藏 Case
   包含该路径，不证明优化后能等比例提速。
3. **生产 OJ 分数**：证明完整包可运行及绝对表现；若不是同一运行状态的交错
   A/B，不能把十几微秒差异直接归给 commit。
4. **静态 planner / transaction census**：用于选择实验，不是性能结论。

相同 `ca3691b` 包三次得到 `734.570`、`770.268`、`737.620 us`。慢态比两个
快态慢 `32.648--35.698 us`，而且五个 Case 同向变慢；两个快态只差 `3.050 us`。
因此 `f525694` 相对旧 golden 的 `11.9805 us` Case2 下降只能保留为正向观察，
不能再作为 compact-gather 命中证明。详见
[`oj-runtime-variability`](../../evidence/greater/oj-runtime-variability-20260831/README.md)。

## 官方跑分主线

完整机器可读数据在
[`official-optimization-sensitivity.csv`](notes/data/official-optimization-sensitivity.csv)。
下表只列生产里程碑；dtype/key 放大包属于诊断，不参与最好成绩比较。

| 阶段 | commit | 关键变化 | Case2 | Case3 | 总计 | 相对上阶段 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| v2 | `67b07f4` | 多核基础与初始广播分类 | 151168.4105 | 14986.3495 | 166429.5360 | 基线 |
| v3 | `163459b` | key8 非对齐 repeat | 148738.0800 | 14809.1400 | 163833.5520 | -1.56% |
| v5 | `ec591f2` | 精确 INT32 Vector + 2D INNER_RUN | 1346.5000 | 77.7480 | 1713.4000 | -98.95% |
| v7 | `a1efd1c` | 真实 compute length、tile cap、scalar fast path | 881.3700 | 58.0400 | 1214.1400 | -29.14% |
| period tile | `0c9e59a` | row executor 改为 period-tile executor | 829.6320 | 58.2880 | 1178.1800 | -2.96% |
| period policies | `5776180` | key14--19 materialized/cross-period | 827.9100 | 55.0600 | 1156.3200 | -1.86% |
| INT32 dynamic batch | `27eec9f` | reused-row 动态批行 | 589.3600 | 58.6520 | 936.5520 | -19.01% |
| INT32 six-stage | `6361872` | signed Max/EQ 精确 lowering | 445.0690 | 56.1710 | 776.5955 | -17.08% |
| INT32 UB-flat | `7c782bc` | UB Broadcast + 单条 flat exact chain | 429.2990 | 54.7210 | 757.9850 | -2.40% |
| compact reciprocal | `f525694` | compact gather 的 reciprocal 索引生成 | 417.3185 | 56.9810 | 751.3545 | 单次观察 -0.87% |
| 当前快态 1 | `ca3691b` | narrow compact/cross-outer/multiperiod | 413.2700 | 46.0300 | **734.5700** | OJ 快态 |
| 当前慢态 | `ca3691b` | 与上行完全相同的包 | 427.9320 | 49.8520 | 770.2680 | OJ 慢态 |
| 当前快态 2 | `ca3691b` | 与上两行完全相同的包 | 414.7500 | 45.7300 | **737.6200** | 最新记录值 |

后期候选的单次 OJ 结果为：`39281e1=773.568`、`5458e89=769.400`、
`ba687d2=739.780`、`0f68522=772.476 us`。这些提交分别采到了慢态或快态，
不能按 `ba687d2 < 5458e89` 推导代码增量。它们仍证明所有候选能在正式环境通过
五个 Case；真正可归因的收益必须回到 B1/B4 同机 A/B。

以最新记录的快态 `737.620 us` 看当前时间分布：

| Case | Task | 总时间占比 |
| --- | ---: | ---: |
| 1 | 4.100 | 0.56% |
| 2 | 414.750 | **56.23%** |
| 3 | 45.730 | 6.20% |
| 4 | 76.610 | 10.39% |
| 5 | 196.430 | **26.63%** |

Case2 仍决定上限；Case5 是第二大项，但已有 roofline 证据限制了当前高层方案的
收益；Case3/4 合计只有 16.6%，适合作为低层方法的验证场而非单独承担 650 目标。

## 从 naive 到当前架构

### 1. 先把语义和广播做对

最初实现只有 FP16/FP32 意图、单核、固定 UB，并缺少可靠的广播、尾块和队列
同步。随后完成：

- FP16、FP32、BF16、INT32、INT8 五 dtype，输出统一为 bool；
- PyTorch 右对齐广播，最大 rank 8；
- contiguous、scalar、flat repeat、INNER_RUN、materialized period、
  cross-outer 等层次化分类；
- logical row 多核分割、period/segment 游标和精确 GM 尾部；
- INT32 `INT_MIN/MAX`、`2^24` 邻值和异号溢出安全比较。

当前枚举覆盖 key0--30，key12/13 已退役。key9 始终是 correctness fallback，
20--30 是 INT32/narrow dtype 的 single-buffer、compact、resident、pipeline 和
cross-outer 特化。完整映射见
[`current-state`](notes/current-state-20260831.md) 和
[`greater_tiling.h`](op_host/greater_tiling.h)。

### 2. 最大突破：把 INT32 从 Scalar 搬到 Vector

旧 INT32 `[2024,3000]` 每元素执行两次 `GetValue`、C++ 比较和一次 `SetValue`，
单个代理 Task 为 `2766.88 us`，约 99% 是 Scalar。直接转 FP32 不精确。

最终 exact identity 先按符号分流，再在同号时安全检查差值；后续收敛为
`Max -> EQ -> EQ -> Select -> Select -> Cast`，再通过 mask/half buffer 复用和
Level-0 VSEL 缩短。仅“精确 Vector + 2D INNER_RUN”就把 OJ 从 16 万微秒级降到
`1713.4 us`。推导和 UB 账本见
[`int32-exact-vector-plan`](notes/int32-exact-vector-plan.md)。

### 3. 第二个突破：按物理 reuse scope 批处理

优化从“每元素”继续上移到“每行、每 period、每 reuse domain”：

- 8 行二维 MTE3 在代理上将 Task 降约 `36%--38%`；
- key10/11 路径局部 double buffer 在两个 middle-axis 方向均约 `-19.5%`，
  收益来自 MTE2/Vector/MTE3 重叠，不是减少工作；
- INT32 reused-row 动态 batching 让 OJ Case2 `827.91 -> 589.36 us`；
- UB Broadcast 把 reused row 在片上展开后执行一次 flat exact chain，使 Case2
  `445.07 -> 429.30 us`。

这阶段也证明：batchRows 与 queue depth 是两个不同变量；同样的 UB 占用可能
选择“减少事务数”或“隐藏延迟”，不能只看是否装得下。

### 4. 第三个突破：compact physical layout 与 resident lifetime

row-pitched 布局每个 100-element INT32 行占 400B，却在 UB 中按 512B pitch
组织。后续 compact gather 把 changing period 和 bool 输出保持 packed，只为
reused row 构造索引：

- `f525694` 以 reciprocal quotient + chunked scratch 取代反复
  `CreateVecIndex`，B1 period4/run100 与 period30/run100 均 `-22.8%`，run300
  `-7.5%`，441/441 正确；
- 8-row aligned group 在 run300 上 `86.50 -> 66.34 us`（`-23.31%`）；16-row
  group 反而回退 `5.8%`，说明更大 group 不自动更好；
- resident key22 的 Level-0 VSEL `-10.34%`，再把 exact group 对齐到 128
  元素 `-9.75%`；合计 `31.341 -> 25.361 us`（`-19.08%`），441/441 正确。

关键进展不是“更大的 tile”，而是让 reused GM base 不变时跨 period 常驻，并
让计算直接消费 packed layout。证据见
[`reciprocal-gather`](../../evidence/greater/b1-reciprocal-gather-20260829/README.md)、
[`Level-0 VSEL`](../../evidence/greater/b1-resident-level0-select-20260830/README.md)
和 [`128 alignment`](../../evidence/greater/b1-resident-level0-alignment-20260830/README.md)。

### 5. 第四个突破：loop interchange / cross-outer

当一个完整 changing period 被许多 outer 坐标共享时，旧循环会反复搬同一段
GM。把循环次序改为“period/cell 常驻，流过 outer rows”带来本项目后期最大
的局部结构收益：

| 路径 | B1 baseline | candidate | 改善 |
| --- | ---: | ---: | ---: |
| INT32 reused-SELF key27 | 135.26 | 71.22 | -47.35% |
| INT32 key27 packed epilogue | 71.22 | 49.12 | 再 -31.03% |
| INT32 reused-OTHER key28 | 463.70 | 67.46 | -85.45% |
| BF16 narrow cross-outer | 155 左右 | 46--47 | -69.6%--70.0% |
| INT8 narrow cross-outer | 233 左右 | 34 左右 | -85.3%--85.6% |
| BF16 narrow multiperiod | 89--93 | 46 左右 | -48.3%--49.9% |
| INT8 narrow multiperiod | 88 左右 | 34--36 | -59.2%--61.9% |

这些收益同时伴随 MTE2/MTE3 大幅下降，属于减少真实搬运，不是 profiler 子项
漂移。对应证据为
[`single-period cross-outer`](../../evidence/greater/b1-bandwidth-atlas-20260830/single-period-cross-outer/README.md)、
[`narrow cross-outer`](../../evidence/greater/b1-narrow-compact-cross-outer-20260831/README.md)
和 [`narrow multiperiod`](../../evidence/greater/b1-narrow-cross-outer-multiperiod-20260831/README.md)。

## 五个隐藏 Case 的现有身份

| Case | 已证实身份 | 当前耗时区间 | 结论 |
| --- | --- | ---: | --- |
| 1 | 小型快速路径；未做必要的隐藏身份细分 | 3.67--5.85 | 已非优化目标 |
| 2 | INT32、旧 logical key9、reused-SELF、changing OTHER 连续且 row step 非零、非 9A | 413.27--430.84 | 当前最大瓶颈；现行 physical key 未知 |
| 3 | **BF16**（dtype 放大明确命中） | 45.73--56.98 | narrow 优化后下降可信，但 exact physical key 未证实 |
| 4 | 尚无单 dtype 的决定性放大证据；INT8 只是候选假设 | 74.15--80.78 | 不应再写成“已确认 INT8” |
| 5 | **FP32 key0 CONTIGUOUS multi-tile** | 195.66--208.36 | transport dominated，当前高层路线冻结 |

Case2 的旧路由证据非常干净：9A short 交集探针不命中，9B delay 使 Case2
增加约 `19.9--22.4 us`，其他 Case 只在约 `2 us` 内变化。但这些探针发生在
key20--30 出现之前；它们不能告诉我们当前包究竟进入 key9、10、20、21、22、
23、25 还是 27。这是目前唯一会直接改变后续技术路线的可观测性缺口。

Case5 的 dtype 与 key 已通过逐层放大闭环：FP32 全路径命中，key9--11 和
key14--19 不命中，key0/1 命中，最终 key0 单独命中。详情见
[`official-optimization-sensitivity`](notes/official-optimization-sensitivity.md)。

## 已保留的生产资产

| 能力 | 代表 commit | 最强受控证据 | 隐藏 OJ 覆盖 |
| --- | --- | --- | --- |
| logical-row 分核、period cursor、2D MTE | `ec591f2`--`0c9e59a` | OJ 数量级下降 | 已证实 |
| INT32 dynamic batch + exact Max/EQ | `27eec9f`、`6361872` | OJ Case2 827.91 -> 445.07 | 已证实 |
| INT32 UB Broadcast-flat | `7c782bc` | OJ Case2 445.07 -> 429.30 | 已证实 |
| cost-aware 2048×4 planner | 后续被 submission pin 限制 | B1/B4 约 5%--13% | 隐藏 legality 曾失败，不单独启用 |
| compact reciprocal gather | `f525694` | B1 -7.5%--22.8% | 单次正向，未证明 physical key |
| group8 + Level-0 + 128 align | `a48f33d`、`b80cc6d`、`29c502a` | key21 -23.3%，key22 合计 -19.1% | 未见相称 Case2 降幅，覆盖可能小 |
| resident / cross-outer INT32 | `b471851`、`e7855b8` | -47%--85% | 未证明 Case2 覆盖 |
| INT8 fused SubReluCast | `39281e1` | B1 -4.2%--11.9% | Case4 dtype 未确认 |
| BF16/INT8 compact/resident/cross-outer | `5458e89`--`ca3691b` | B1 -48%--86% | Case3 下降与 BF16 一致；具体 key 未证实 |

## 已关闭或降级的路线

下面的失败不是“没调到最好参数”，而是已经回答了对应机制问题。

| 路线 | 关键证据 | 决定 |
| --- | --- | --- |
| scalar key12/13 批行 | short 正序快但反序 `+1.72%`；key13 两轮 `+13.09%/+3.36%` | 删除实现，保留历史 |
| 继续缩 tile / 扩 batch | 2048×4 Vector `-17.2%`，但 B4 Task 仅 `-5.24%/-7.25%`；1024/512 回退 | 不再扫全局 tile/batch |
| joint planner 直接进 submission | 两个 OJ 包五 Case 全 failed，4096 bridge 正常 | submission 固定已验证 cap；planner 只作模型 |
| 仅减少 DataCopy API 次数 | 连续 row collapse 在主要 resident workload 约 -0.3% 到 +0.4% | API 数不等于物理事务数 |
| aligned DataCopy | compact 仅 `-1.62%`；FP32 大 shape 约 0% | 不再替换 API 而不改 geometry |
| 普通 double buffer / 更大 FP32 tile | FP32 8192 仅 2.5%--3.5%，control 同时漂移 2.8%；dense DB 被拒 | Case5 高层 tile/queue 冻结 |
| L2 bypass | input-only 约 `+8.6%`，streaming combined 约 `+24%` | streamed 数据仍保留 normal L2 |
| 全局 UB padding / phase | key22 +256B 冲突降 5.5%，Task 却 `+4.97%`；多个宽度/路径回退 | counter 降低不等于关键路径下降 |
| output/scratch alias | correctness 冲突或 Task `+3.74%/-1.23%/+0.41%` | 保留独立 scratch |
| 把 TPipe 移出对象 | key21/dense 约 `+1.7%--1.8%` | 已 revert；源码形式建议不能替代编译实测 |
| 512B 跨核重排 | collision 机制真实；phased quotient `+17.97%`，reverse/round-robin 更慢 | 保留单调 forward quotient |
| startup stagger | 最小 delay 仍 `+1.82%`，随 delay 单调恶化 | 关闭 Scalar 延时错峰 |
| 16-row/group4 大 grouping | 16 行 `+5.8%`；resident group4 完整 kernel 只省 0.781us | 保留 8-row measured sweet spot |
| direct BF16/INT8 compare、byte select | CANN 8.5 C220 编译期类型限制 | 高层/当前 intrinsic 路线关闭 |
| explicit predicate registers | `pset_b32` 不支持 `dav-c220-vec` | 不能移植新架构 register API |
| INT32 delta normalize | uint32 Mins、int32->uint8 Cast、int32 Abs 均不可用 | 继续使用已验证 Max/EQ |

完整拒绝证据集中在
[`b1-final-audit`](../../evidence/greater/b1-final-audit-20260829/README.md)、
[`bandwidth atlas`](../../evidence/greater/b1-bandwidth-atlas-20260830/FINAL_REPORT.md)
及各 `*-stop-*` 目录。

## 对 910B 的关键认识

### 一条二维 API 不等于一笔大 DMA

`DataCopyPad(blockCount=30, blockLen=400B)` 在源码中只有一次调用，但硬件仍
面对 30 个短 block。只统计 MTE API/Vector chain 数的 planner 会高估这种
“合并”。有效模型至少要记录 block bytes、stride、GM 起点 mod 512、触及的
512B window 和同序跨核冲突。

### 冲突存在，不代表消除冲突就会更快

512B same-window transport probe 将“所有核同地址”改成无边界共享时，带宽可
提升 4 倍；UB ResourceConflictRatio 也确实能测到 10% 以上冲突。但生产 forward
stream 已经同时优化了预取、顺序性和 reuse load 数。为了降低单个冲突指标而
打乱顺序或插 padding，往往损失更多。硬件计数器必须与完整 Task 同时过门槛。

### 最大的收益来自 lifetime 和 bytes，而不是指令发射外观

本项目后期超过 20% 的稳定收益几乎都来自：

- reused row 跨 period 常驻；
- changing period 跨 outer 共享；
- row-pitched 改为 packed，减少 padding/MTE3；
- 多行合并后真正减少 GM bytes、queue lifecycle 或完整 exact chain。

相反，只改 Count/repeat、DataCopy API、queue depth、bank phase，通常只能移动
Scalar/Vector 子项，Task 不动。

### roofline 必须按具体 shape 解释

run300 compact 代理的 mandatory-byte lower bound 约 `64.6 us`，生产 group8
为 `66.68 us`，已在约 3.3% 内；它没有再省 10% 原始带宽的空间，除非减少 GM
字节或改变 cache residency。Case5 生产 proxy `42.94 us`，transport-only
`35.04 us`，理论绝对上界约 `7.90 us`；direct repeat 没有缩短 Task。因此
Case5 不是当前通向 30--50 us 总收益的首选。

## 当前工程状态与债务

- 主线有 427 个直接涉及 Greater/evidence 的 first-parent commit，全部历史分支
  去重后约 601 个；其中 60 个是明确 revert。
- 当前 Host + Kernel + tiling 约 7396 行，31 个 key（含退役编号），33 个测试
  文件和 38 份 evidence README/总报告。
- main 的生产源码与 `ca3691b` 一致；`b01b992`、`0b00224` 和后续提交主要是
  测试、evidence 与文档。
- correctness fallback、dtype 语义和物理特化边界已经较成熟；主要债务不再是
  “缺少一个模板”，而是 hidden route 可观测性、feature/package identity 以及
  B1/B4/OJ 三套性能状态无法完全对齐。
- B1 适合机制和严格 A/B；B4 才接近评测 stepping；OJ 还叠加约 4.9% 的快/慢
  运行状态。三者的绝对微秒不能混为一个序列。

## 是否继续 Greater

### 继续泛化探针的预期价值：低

当前缺口不是不知道“还可以测什么”，而是缺少能把代理收益映射到隐藏 Case2
调用权重的观测。再做 short/medium/long、tile、batch、padding、L2、错峰类探针，
大概率只增加路由信息或个位数局部收益；OJ 又按最后一次提交计分，诊断包还会
覆盖已有快态成绩。

从最新快态 `737.620 us` 出发：到 705 需 `32.620 us`，到 675 需 `62.620 us`，
到 650 需 `87.620 us`。仓库中没有一个尚未兑现、同时又已证明覆盖隐藏 Case2
的 30us 级资产。把多个 B1 proxy 百分比直接相加不是可信路线。

### 转去其他算子的预期价值：更高

Greater 已把 AscendC 高层可见的广播分类、UB 装箱、MTE2/3、double buffer、
resident、compact gather、bank/L2/512B census 基本走过一遍。新的算子更可能
暴露此前没遇到的 PTO/ISA 模式：直接 predicate 输出、地址生成、reduction、
多级 cache 复用或不同 MTE geometry。若形成可复用的 C220 lowering，再回灌
Greater，比继续在同一 key 上扫描参数更有机会产生结构收益。

### 推荐排期

1. **冻结当前生产包**：以 `ca3691b` 源码、`82d4be7` 文档状态为恢复点；不再
   用诊断提交覆盖有效排行榜成绩。
2. **主要精力转向下一算子**：优先选能迫使我们研究 PTO/ISA、predicate 或
   transport geometry 的算子，而不是另一个普通逐元素模板。
3. **Greater 只保留一个窄任务**：执行现行 Case2 physical-key census。它先用
   A/B/C 三次提交区分 key9/20/21/22/23/25/27；`000` 时才追加已打好的 key10
   fallback 包。census 只确认最终 executor family，不自动确认 key 内 fast leaf
   的工作覆盖率。
4. **满足重启门槛才回来**：
   - Case2 明确仍在 key9/key20 多 segment 主路径；或
   - 新设计能静态删除至少 10% mandatory bytes / exact chains，并在 B1 严格
     A/B 中让完整 Task 降 10%；或
   - 从其他算子得到 CANN 8.5/C220 上已编译、已反汇编验证的新低层 primitive。
5. **回归时先 B4 交错 A/B**：baseline/candidate/baseline/candidate 同一开机窗口，
   固定频率、warmup、cache protocol；OJ 只做正确性和最终抽样。

一句话决策：**Greater 暂停“找形状、调参数”的探针，但不封存算法。下一笔大
收益更可能来自别的算子教会我们的新 ISA/布局方法，再带回这里。**

## 继续阅读

- 当前事实入口：[`notes/current-state-20260831.md`](notes/current-state-20260831.md)
- 早期逐函数审查：[`notes/review-ledger.md`](notes/review-ledger.md)
- OJ 敏感性与 Case5 身份：
  [`notes/official-optimization-sensitivity.md`](notes/official-optimization-sensitivity.md)
- Case2 原路线与停止条件：[`notes/case2-optimization-roadmap.md`](notes/case2-optimization-roadmap.md)
- B1 最终候选审计：
  [`evidence/greater/b1-final-audit-20260829`](../../evidence/greater/b1-final-audit-20260829/README.md)
- bandwidth/512B/roofline 总结：
  [`evidence/greater/b1-bandwidth-atlas-20260830`](../../evidence/greater/b1-bandwidth-atlas-20260830/FINAL_REPORT.md)
- OJ 同 commit 波动：
  [`evidence/greater/oj-runtime-variability-20260831`](../../evidence/greater/oj-runtime-variability-20260831/README.md)
