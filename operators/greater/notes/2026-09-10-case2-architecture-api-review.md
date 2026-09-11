# Greater Case2：架构、API 复核与 rowpad 阳性闭环

日期：2026-09-10。范围：本地源码审查、官方文档检索、PTO 实现阅读和静态资源算术；未新增诊断包，未修改 kernel/Host，未执行新一轮 B4 或 OJ 测试。

## 1. 判断与优先级

当前最值得实现的候选，是针对 `R<T` 重做 packed superrow 的资源与计算设计，补上旧实现对较宽 group4/group8 的覆盖缺口：大 changing 输入和输出保持连续，小 reused 输入按复用周期准备，再跨 batch 使用。不是简单解除旧门禁；group8 还有实质性的 UB 容量障碍。

公开文档和本次读取的 PTO 源码没有提供可直接替换现有链的 A2 原生 signed INT32 GT→predicate。因此暂时保留已经验证的 `Max → EQ → Select → Cast` 精确算法，把主要改动放在该算法如何消费连续 panel、以及中间区的大小和生命周期上。没有证据可以宣称某个未实测方案已经是“最快”。

这次需要修正三条旧判断：

1. **“packed 没命中，所以连续布局无效”证据不足。** 旧 group2 扩展仍明确排除超过步长限制的 group4/group8，后者尚未被当前物理范围排除。
2. **“必须找到新原语，才能释放足够 UB”过于绝对。** 将大搬运 panel 与小计算 scratch 分离，也能改变空间随 batch 扩张的关系，但可能增加向量指令和同步成本。
3. **“多 repeat、changing 向前推进，就不能 in-place”读得过严。** 通用约束重点是跨 repeat 的覆盖依赖；真正挡住直接集成的另一个问题是 broadcast INT32 EQ 的正确性和布局。

## 2. 当前物理范围与证据边界

采用历次探针覆盖同一主导工作负载的假设，现有结果支持：

```text
dtype / route：INT32，physical key10
UB 行 pitch T：832、896、960、1024 个元素
有效连续 run R：0 < R < T，roweq 阴性、rowpad 阳性互补支持
完整 period 行数 P：65～128
batch 容量 B：B >= 7，4*B < P
输出元素 N：33,554,432 <= N < 67,108,864
```

R 不等于已经恢复的逻辑末维；T 不等于 GM 行长；P 不是核边界截断后的 chunk。至少五个名义 batch 不等于恰好五个。此前“R 约 1.8K～2K、B 约 6、P=30”的画像已不适合作为本轮主代理。

前四项新返回均优先判阴性；T768 的 601.68 μs 低点保留，但不是一次已证实的优化。研究进行期间，用户返回 rowpad：3.99 / 867.62 / 45.87 / 74.53 / 137.86 μs，全部 Pass，总和 1129.87 μs。Case2 是 roweq 的约 2.507 倍，增加 521.50 μs；其他四 Case 合计变化为 -0.48 μs。它是明确的目标放大，补齐 R<T 的互补证据。这里是跨包描述性比较，不是同期 ABBA，也不据此精确分解每次重复的成本。详见[OJ 返回记录](/Users/neo/code/ascend-s9-greater-key10-row-layout-probes-20260910/operators/greater/notes/2026-09-10-case2-five-probes-oj.md)。

五项既有诊断结果已全部返回，本日诊断预算结束。rowpad 阳性支持重做 R<T 路线，但不揭示 R 的模 8 余数、group4/group8 身份或具体 T，也不证明 padding 就是整个性能差距的原因。

## 3. 文档版本与目标架构

接口兼容性主要核对 CANN 8.5 文档；架构和优化建议同时阅读 `asc.gitcode.com` 的 2201 页面。后者页脚明确是 asc-devkit **master 持续开发预览**，本次架构页显示 `2abedf2488b8`，不能冒称为用户此前指定的 `9.2.0-beta.2` 文档，也不能把新选项直接套到本轮 CANN 8.5。

2201 将 AIC/Cube 与 AIV/Vector 分开；AIV 的向量操作数来自 UB，基础地址要求 32B 对齐。物理 UB 为 192 KiB。文档给出的 AIV 指令队列深度为 Vector 64、MTE2 16、MTE3 16；这是硬件队列深度，不是 TQue 深度，也不是每周期吞吐量。L1/L0 不能当成 AIV 的额外 UB 直接借用。[官方 2201 架构说明](https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_2201.html)

本地已有 CANN 8.5 头文件证据：`TOTAL_VEC_LOCAL_SIZE=184*1024`，`TMP_UB_OFFSET=184*1024`，物理总量 `192*1024`。本轮资源分析继续使用 **184 KiB 显式分配预算**。master 文档中的释放框架预留 UB 选项不构成本版本可用的证据。[本地 C220 ABI 记录](/Users/neo/code/ascend-s9-greater-key10-row-layout-probes-20260910/results/greater/b4-int32-strided-minmax-20260827/cann85-c220-ub-abi.txt)

对 Greater 有用的关系是：

```mermaid
flowchart LR
    A[小 reused SELF] -->|MTE2| U[UB 中保留并复用]
    B[大 changing OTHER] -->|MTE2 / allocation bypass| I[UB changing 双缓冲]
    U --> V[Vector 精确比较]
    I --> V
    V --> S[UB extrema / predicate / bool]
    S -->|MTE3| O[GM 稠密 uint8 输出]
```

这里的 cache hint 控制 L2 缓存行为，不把不同流量变成彼此独立的物理通道。没有从公开文档恢复出该 B4 的 L2 slice 地址散列、稳定核亲和关系或内存队列映射；这些不能作为已知条件设计 swizzle。

## 4. API 能力：哪些捷径实际存在

| 目标 | 本次核对 | 对当前实现的影响 |
|---|---|---|
| signed INT32 GT 直接生成 predicate | CANN 8.5 A2 `Compare<int32_t>` 仅支持 EQ | 不能仅替换 CMPMODE 获得正确 GT |
| 换成 PTO TCMP | A2/A3 的 INT32 分支仍调用 `vcmpv_eq`；NE 在后面反相 | PTO 没有自动消除 extrema |
| predicate 直接写每元素一个 U8 | Compare 的 U8 容器保存的是 packed bits | 不能直接作为 OJ 的稠密 bool 输出 |
| Select 直接输出 U8 | CANN 8.5 A2 Select 公开数据类型是 half/float；所读 PTO TSEL 限 2/4 字节 | 未找到可直接删掉转换阶段的公开替代 |
| INT32 Min/Max | CANN 8.5 A2 支持 | 现有精确算法的基础仍成立 |
| GetCmpMask | 读取比较寄存器的位结果 | 不是 packed predicate→逐元素 U8 的展开操作 |

接口依据：[CANN 8.5 Compare](https://www.hiascend.com/document/detail/en/canncommercial/850/API/ascendcopapi/atlasascendc_api_07_0066.html)、[Select](https://www.hiascend.com/document/detail/en/canncommercial/850/API/ascendcopapi/atlasascendc_api_07_0070.html)、[Min](https://www.hiascend.com/document/detail/en/canncommercial/850/API/ascendcopapi/atlasascendc_api_07_0040.html)。GetCmpMask 的检索结果为较旧版本，只用于核对其用途，不作为新增 8.5 能力的依据：[官方 GetCmpMask](https://www.hiascend.com/doc_center/source/zh/canncommercial/80RC3/apiref/ascendcopapi/atlasascendc_api_07_0213.html)。

PTO 实际读取并固定到提交 `e131fa0b0c5aa052c0926cfeca4369096898ce2b`：[A2/A3 TCmp.hpp](https://github.com/hw-native-sys/pto-isa/blob/e131fa0b0c5aa052c0926cfeca4369096898ce2b/include/pto/npu/a2a3/TCmp.hpp)、[TSel.hpp](https://github.com/hw-native-sys/pto-isa/blob/e131fa0b0c5aa052c0926cfeca4369096898ce2b/include/pto/npu/a2a3/TSel.hpp)。结论限于这些公开实现，不声称证明了所有未公开 ISA 都不存在 GT。

精确比较仍可使用：

```text
a > b  <=>  max(a,b) != b
```

直接将完整 INT32 转 FP32 会丢掉大整数间的区别；直接用有符号 `a-b>0` 会遇到溢出。它们不能凭随机输入通过替代全域正确的链。稀疏表、量化值域或缓存上次输出，也没有当前输入契约支持。

## 5. 当前代码已经完成的优化，不重复计算收益

当前 key10 direct path 先按列条带做多行 Max，再对整个 batch 做 flat EQ，最后 Select/Cast。T=832～1024 时，对一个 batch 的 Max 源码调用数为 13～16；这是调用数，不是完整硬件动态指令数。[CompareReusedRows](/Users/neo/code/ascend-s9-greater-key10-row-layout-probes-20260910/operators/greater/op_kernel/greater.cpp:2222)

更重要的是，key10 已启用 output/scratch lifetime alias：

```text
同一块 4*D 字节区域：INT32 extrema → half Select 结果 → U8 输出
独立区域：half zero、packed mask、两个 changing slot、小 reused row
D = B*T
```

所以不能把“INT32 scratch”和“half 结果”当成两块独立 batch-sized 区域，再分别宣称删除后的容量收益。half **zero source** 仍是独立区；它与 half **result** 是两回事。[结果别名实现](/Users/neo/code/ascend-s9-greater-key10-row-layout-probes-20260910/operators/greater/op_kernel/greater.cpp:2405)

在本轮 direct leaf、无额外 materialized reused 的模型下，忽略细小对齐和相位项：

```text
U_current ≈ 4*T + 8*D + 4*D + 2*D + D/8 + 32
          = 4*T + 14.125*D + 32 bytes
```

其中 8D 是两个 changing slot；4D 是 extrema/half result/output 共用区。Host 的估算还包含其他路由的保守小项，编译报告才是最终依据。[Host 资源公式](/Users/neo/code/ascend-s9-greater-key10-row-layout-probes-20260910/operators/greater/op_host/greater.cpp:1193)

当前 direct path 已经每 batch 发出一条多行 MTE2 和一条多行 MTE3，并非逐行各发一次 DMA。把它写成一条 1D 调用，不能宣称命令数从 B 条降到一条。[现有批量搬运](/Users/neo/code/ascend-s9-greater-key10-row-layout-probes-20260910/operators/greater/op_kernel/greater.cpp:5640)

Max、EQ、Select、Cast 的中间数据也已留在 UB，并未每一步往返 GM。通用“UB 内融合”建议在此不是尚未实施的大收益来源。

## 6. 最具体的覆盖缺口：group4/group8

旧 superrow 用 `g=8/gcd(R,8)`，令 `span=g*R` 成为 8 个 INT32 的倍数，从而保证连续 superrow 起点满足 32B 对齐。它将小 reused 行展开成 span，changing/output 则连续搬运。

旧 group2-count 扩展的 Host 门禁明确保留：

```cpp
if (plan.span / 8U > 255U && plan.group != 2U) { return false; }
```

这是源代码中的现存限制：[旧 planner](/Users/neo/code/ascend-s9-greater-key10-panel-pipeline/operators/greater/op_host/key10_packed_superrow_plan.h:80)。group4/group8 并没有随 group2 一起得到宽 span count 计算的支持。

以下都是静态例子，不是在声明隐藏 R 已恢复。均取 T=1024；只计算步长门禁和旧预算，其他 Host 条件另行满足才有实际路径。

| R | g | span | 旧 repeat stride，32B block | group2 扩展后的步长门禁 | 旧预算允许的最大 q |
|---:|---:|---:|---:|---|---:|
| 1000 | 1 | 1000 | 125 | 通过 | 12 |
| 996 | 2 | 1992 | 249 | 通过 | 5 |
| 998 | 4 | 3992 | 499 | 拒绝 | 2，尚未考虑步长拒绝 |
| 999 | 8 | 7992 | 999 | 拒绝 | 0 |

旧资源账本为：

```text
capacity = Align64(span*q)
extra = g==1 ? 0 : 2*Align32(4*R) + 4*span
U_old = 8*span + extra + 14*capacity + Align32(capacity/8) + 256
```

它保留两个展开后的 reused owner、两个原始 reused 行、常驻 Gather index、changing 双缓冲、output 双缓冲及计算区。R999/g8 即使 q=1 也需 **217,184 B ≈212.09 KiB**，超过 188,416 B 预算。故“把 group2 的 if 改成也允许 group8”不是一个可用的实现。

旧 wide-count compute 已有可借鉴的结构：每个连续 span 调一次 count Max，最后对连续结果做 flat EQ。它避免用大于 255 的跨 span repeat stride；但旧模板只为 group2 开放。[旧连续计算实现](/Users/neo/code/ascend-s9-greater-key10-panel-pipeline/operators/greater/op_kernel/key10_packed_superrow_compute.h:34)

旧 B1 R1000/P30、R300/P128、R100/P256 以及较宽 group2 上的收益，证明过某些布局值得做；其 P、T 或 N 并不完整覆盖现在的交集。旧控制也不是本轮 e143 原包。既不能将旧收益直接映射 OJ，也不能由当时 OJ 未改善关闭所有 R<T 连续布局。[旧实验记录](/Users/neo/code/ascend-s9-greater-key10-panel-pipeline/operators/greater/notes/2026-09-05-case2-memory-structure-round.md)

## 7. 访存架构如何约束新设计

**GM 对齐与 burst。** 官方针对 A2 建议关注 GM 的 512B 对齐；这是性能建议，和 UB 的 32B 地址合法性、INT32 常见 64 元素/256B 向量块不是同一个条件。[GM 512B 对齐指南](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/gm_address_512b_alignment.html)

如果 GM changing 行是紧密连续的，第 r 行起点按 `4R` 字节前进。例如 R999 时每行相对 512B 边界前进 412B，行首对齐相位循环为 128 行。一个连续 panel 可以跨越这些逻辑行界，减少显式分行；但它没有改变 GM 总字节数，也不能仅靠这个算式承诺带宽收益。

官方建议将小搬运合并成较大块，给出约 16 KiB 以上通常更有效的经验。当前 batch 的聚合输入量已经可能超过它；未决问题是内部按行的子块处理效率，不能把 16 KiB 当成硬阈值，也不能证明当前硬件一定无法合并邻接请求。[较大数据块搬运指南](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/transfer_larger_data_blocks.html)

**R<T 不等于 GM 多读了 padding。** DataCopyPad 的 blockLen 和 GM stride 按字节，UB stride 按 32B block；输入侧可补 UB 对齐，输出侧可丢弃 dummy。需要读实际参数才能算物理传输，不能直接将 `B*T-B*R` 全计为 HBM 浪费。[CANN 8.5 DataCopyPad](https://www.hiascend.com/document/detail/en/canncommercial/850/API/ascendcopapi/atlasascendc_api_07_0265.html)

**UB 布局可能影响同周期并行访问。** 2201 有 48 个 bank，分为 16 个 group；读读/写写与读写冲突规则不同。应检查编译后的各区域起始地址、访问跨度和生命周期。不要套 CUDA shared-memory 规则，也不要把 `地址/32 % 48` 当成已经验证的物理 bank 映射。[官方 2201 UB bank 指南](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/avoid_bank_conflict_npu_arch_2201.html)

当前源码已有部分输入相位 padding；某些 legacy 输出相位逻辑只在更大 T 生效。不能说此前完全没有考虑 bank，但同样没有证据证明当前 Case2 的主要瓶颈就是 bank 冲突。

**缓存角色保持 e143。** 官方对一次性流量的建议与 changing allocation bypass 的历史收益一致；这不能证明还存在一组未试 CacheMode 可以再省三成。[L2 配置指南](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/l2_cache_mode_config.html)

## 8. 可落实的结构性候选

### A. 首选：重做宽 group4/group8 的连续 superrow

在真实 Host 元数据满足连续 changing、reused SELF、R<T 等契约时启用，不硬编码隐藏 shape。

1. 保持 changing 进入 UB 后仍为连续 panel，输出也连续积累和写回；GM 总字节量不额外增加。
2. 小 reused 模板按 period/owner 边界准备一次，跨 batch 使用；避免每个 batch 重做 broadcast。
3. 采用连续 count Max 或明确分段的计算，避免把 `span/8` 截断到 8 位 stride。保留 flat EQ 的已验证契约。
4. 重做资源生命周期：优先审核第二个 expanded reused owner 是否必要；Gather index 是否必须整个 kernel 常驻；准备阶段的索引/商临时区能否复用随后才使用的 compute/changing arena。
5. 对大 g 将搬运 panel 与较小 compute scratch 分离，再决定 output 用一份还是两份。不能为了释放 UB 让每小块结果都触发一次 GM store。

这些交换不是免费的。将 index 与 scratch 共用，可能要求在 period 边界重新生成 index，并延后某些 MTE2 预取；去掉第二个 reused owner 可能损失跨 period 重叠。资源账本必须同时列出空间节约、准备指令与新增等待。单是减少一个 R999/g8 expanded owner，可少约 31.2 KiB，但这不是 Task 收益估计。

尾部还需分别处理：period 不是 g 的倍数、core 从 period 中段开始、superrow 非 64 元素整倍、输出不足 32B 的结尾。现有旧实现的尾部逻辑不能因为放宽 group 直接假定全部适用。

### B. 可组合的资源手段：大搬运 panel、小计算块

此处先用 row-pitched 模型隔离容量效应，不冒充 group4/group8 的完整资源计划。

令搬运量 `D=B*T`，计算 scratch 只覆盖 `M=4*T`，独立积累一个 D 字节输出。保持 changing 双缓冲，得到理想化预算：

```text
U_decoupled ≈ 4*T + 8*D + D + 4*M + 2*M + M/8 + 32
            = 4*T + 9*D + 6.125*M + 32
```

| T | 当前近似公式的 B 上限 | 小计算区为 4 行时的算术 B 上限 |
|---:|---:|---:|
| 832 | 15 | 21 |
| 896 | 14 | 20 |
| 960 | 13 | 18 |
| 1024 | 12 | 17 |

这不是实际 Host 计划或 compiler UB report；没有包含新增模板、index、额外相位对齐或双 output。若用于 packed 方案，必须重新计算。它只证明即使不发现新 ISA，也有办法降低“增加一行 transport batch”对应的中间区增量。

代价是计算块变多，Max/EQ/Select/Cast 和同步可能随之增加。T1024 从整批计算改为 4 行一组，可能把多轮条带 Max 发射重复数倍。因此不能只以 B 提升 40% 作为成功条件。

例如 P96、B12 的名义批数是 8，B17 是 6；不是旧设想中一律“五批降到三批”。最终应计算每个实际 core chunk 的 MTE2/MTE3 次数和 vector 发射成本，以完整 Task 裁决。

### C. 次选：重新评估 in-place，但先解决比较参考值

CANN 8.5 的通用重叠约束区分同一次迭代的完全重叠和多迭代间依赖。不同 repeat 若各自原地更新且不覆盖后续未读源，不应仅因 repeat stride 非零就判违法；还需满足具体 Min/Max 接口条件。[通用约束](https://www.hiascend.com/document/detail/en/canncommercial/850/API/ascendcopapi/atlasascendc_api_07_0004.html)

数学上可令 changing `b=min(a,b)`，然后计算 `b!=a`。但 a 是复用行：原来的 flat EQ 比较 extrema 与连续 changing，改为与 a 比较后需要正确的广播比较或展开模板。历史多 repeat INT32 Compare 曾从第二行开始产生错误 mask，不能直接恢复使用。[历史失败记录](/Users/neo/code/ascend-s9-greater-key10-row-layout-probes-20260910/operators/greater/notes/review-ledger.md:743)

如果为 flat EQ 再物化一整个 batch 的 a，可能重新消耗刚释放的 4D。PTO TCMP 的连续行分段实现也不证明广播 stride-zero INT32 EQ 可用。因此先将它作为后续原语正确性问题，优先级低于已有正确链上的布局重做；本日不新增微探针。

## 9. 收敛方式与停止条件

rowpad 已阳性，后续按已有结果进入实现，不继续二分 R 的奇偶或具体 P。group4/group8 是需要补足的通用支持范围，不是已知隐藏身份。用户明确认可将小输入展开、scratch 生命周期、连续计算作为同一轮结构性设计；候选也应维持 group1/group2 的可用性，不能将新快路径仅限于未经证实的 group 身份。

后续 B4 只需为每个实质变化选择一个明确主样例，例如选择落在当前 T/P/N 范围内的 g4 或 g8 布局；另保留必要的不命中回归。有限尾部、INT32 极值和左右语义精度检查仍要做，但不扩成几十个性能 shape。

验证顺序：

1. Host 计划与 kernel 分配账本一致，确认没有 stride 截断、UB 超限或异步读写重叠。
2. 精确结果验证，特别覆盖尾部和 INT32 边界；不以随机小值通过替代。
3. 使用原 e143 ZIP、同提交 OFF 和候选做双顺序测试；若 OFF 相关设备对象逐字节等于黄金，可保留这项身份依据而省掉重复性能控制。
4. 记录完整 Task、实际 batch/DMA 数、展开次数和 vector 成本。重叠流水时间不能直接相加作预测。
5. 若布局改变仍只有噪声范围内的小收益，停止本候选；不自动改成再次扫 CacheMode、event、queue depth 或大批量 OJ 探针。

不预设 15%/30% 一定能达到，也不从群聊波动推断请求已打满。实际有用字节、L2/GM 流量和争用需要对应证据。

## 10. 本轮产物与身份

- 当前交付探针源码/RUN：`74b2b2b2be22afeb7cdd0f545adc34157aba96da`；当前分支 HEAD 的 `ee6d998` 为事后文档提交。
- 原 e143 ZIP SHA256：`18b81ce64c1c818f202e6ad1813aa49f8c8fb40dc0a1f6a46955c781beb95a7d`，保持唯一原始控制。
- [B4 五包结果及交付身份](/Users/neo/code/ascend-s9-greater-key10-row-layout-probes-20260910/operators/greater/notes/2026-09-10-case2-five-probes-b4-results.md)。本次未改动这些 ZIP/RUN。
- [研究下载与索引](/Users/neo/Downloads/greater-case2-architecture-review-20260910/README.md)：固定 PTO 源码、部分官方 HTML/文本与下载哈希。
- [静态资源算术](/Users/neo/Downloads/greater-case2-architecture-review-20260910/static-budget-model.json)：仅为公式复算，不是编译或设备结果。

rowpad 已完成 R<T 的互补核对，性能收益仍待候选实现和 B4 实测；本轮已把“再找一个更快 API”的开放问题收敛为一个可审查的实现缺口：在不扩大大输入处理工作量的前提下，支持旧门禁排除的连续布局，并让 compute 中间区不再随整个 transport panel 一起增长。
