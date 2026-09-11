# Greater key10 packed panel：本地结构性候选

日期：2026-09-10。分支：`codex/greater-key10-packed-panel-20260910`。

后续状态：a37d286 已完成 B4 构建、20/20精度检查及两个性能代理验证并打包，见[实测结果与交付](2026-09-10-packed-panel-b4-results.md)。下文保留本地准备阶段的历史状态。

本轮按用户授权完成本地实现。**尚未进行 CANN/Bisheng 编译、B4 正确性或性能测试，没有可提交 OJ 的新 RUN/ZIP。** 本地 CPU 测试不替代目标设备验证。

## 输入证据与设计范围

最后一个既有 rowpad 包返回：3.99 / 867.62 / 45.87 / 74.53 / 137.86 μs，全部 Pass，prof_sum=1129.87 μs。Case2 约为 roweq 的 2.5067 倍；其他四 Case 合计变化 -0.48 μs。结合 roweq 阴性，支持 `R<T`。

联合范围仍采用历次覆盖同一主导工作负载的假设：INT32 physical key10；T=832/896/960/1024；R<T；P=65～128；B≥7 且 4B<P；33,554,432≤N<67,108,864。**没有恢复 R mod 8 或 group 身份**，所以候选支持 group1/2/4/8，没有把某个猜测 shape 写进 kernel。

[前一轮架构/API研究](/Users/neo/code/ascend-s9-greater-key10-row-layout-probes-20260910/operators/greater/notes/2026-09-10-case2-architecture-api-review.md)指出旧 group2 扩展仍排除较宽 group4/group8；R999/group8 的旧方案甚至需要约212 KiB。本候选一起调整小输入展开、scratch 生命周期和连续计算。

## 实现变化

### 1. 连续输入/输出 panel

保留原 Host、tiling ABI、physical key10 和原来的每核行范围/period iterator。在 `RunKey` 的 INT32 key10 实例中尝试新 planner，不符合条件时执行原 kernel。

新门禁：单 segment、两侧为 contiguous run、SELF 行步长为0、changing 行步长为 R、32≤R<T、原计划 multi-batch，以及整数资源计划可容纳不小于原 batch 的 panel。R≥32限制了展开与 reciprocal 初始化开销；资源不足或其他布局保留原路径。不依据 P/N 的探针区间硬编码门禁。

每个 panel 一条连续 changing MTE2、一条连续 U8 MTE3；不额外往返 GM，不改变 output 格式。原实现也已每 batch 发出一条2D描述符，因此此处不宣称从“每行一个DMA”降为一个DMA。变化是去掉 UB 行 pitch、加大 panel、将描述符改为连续区间。

### 2. 小输入循环模板，消除大 repeat stride

```text
M = 2048                         # 固定计算元素数
g = 8 / gcd(R,8)
span = g*R                       # 8个INT32的倍数，32B对齐
F = Align64(span + M)             # 模板附加一个计算块的循环余量
template[i] = reused[i % R]
```

每个计算块从 changing 的 `done` 开始，读取模板的 `phase=done%span`。done 每次增加2048，span是8的倍数，所以 phase总是8的倍数，INT32源地址保持32B对齐。模板额外M元素使跨span边界也能一次连续Max，无需每块Gather。

steady-state循环不做除法：planner提前计算 `phaseStep=M%span`，每块通过一次加法和必要的一次减法推进phase。每个panel从逻辑行首开始，phase重置为0。

它解决的不只是旧 `span/8>255` 门禁；即使g8，连续Max仍使用常规count，U8输出块的起点也保持32B对齐。没有将过大的stride强转为uint8。

### 3. 临时索引复用 changing[0]

模板按原iterator提供的period/core chunk准备一次。准备阶段：

1. 等两个changing slot此前的Vector读完成。
2. 将新的小SELF行搬入raw。
3. changing[0]临时保存Gather索引；旧template空间临时保存商。
4. 使用有界精确reciprocal生成 `4*(i%R)` 索引，待raw到达后Gather出循环模板。
5. 等Gather读完索引，再将changing[0]交还MTE2。

没有常驻的额外index arena，也没有两个展开后reused owner。索引每个chunk重新生成，准备开销明确计入后续B4比较；本版取消了跨period的changing预取以保证这项别名的所有权。

### 4. 固定scratch、单输出panel

Max/EQ/Select/Cast保留全INT32精确语义。每块最多2048元素，extrema与half结果共享8 KiB；mask为256B；重复zero为256B。U8输出另外连续积累到一个完整panel，再发MTE3。

复用输出前等待上一条MTE3完成；两个changing slot仍预取下一panel。没有为每个小计算块单独发GM store。这个取舍保持单份output，Vector和MTE3不在同一output panel上重叠。

尾部先按真实n元素做Max，再将EQ长度对齐到64；UB尾部在开始时定义，最终只写真实字节数。repeated-zero Select沿用已验证的32B mask基址处理；奇数个128-half repeat后的64元素尾部，通过回退一个repeat避免未对齐的mask地址。

## 完整资源账本

```text
C = Align64(panelRows*R)
I0 = max(C,F)
raw = Align8(R)

UB = 4*raw + 4*F + 4*I0 + 4*C + C + 4*M + Align32(M/8) + 256
```

分别对应raw、循环template、changing[0]、changing[1]、一个U8输出、extrema/half共享scratch、mask与zero。每项满足32B对齐；不另分配Gather索引/商。planner以9B/元素的必要存储给出搜索上界，再用完整对齐账本收紧。所有32位尺寸在收窄前先通过64位预算边界。

预算沿用CANN8.5/dav-c220显式UB的184 KiB上限；不是把物理192 KiB全拿来用。新planner支持传入更低预算作本地检查，设备候选针对固定910B架构使用184 KiB。最终仍须核验compiler UB report和API预留区。

以下来自**真实Host lowering + 新planner在CPU上的执行**，不是NPU耗时。shape形式 `[432,1,R] > [432,96,R]`，四项都是physical key10、40 AIV、T1024，输出约41M元素：

| R / group | 原Host batch | 新panel行数 | 模板元素F | 显式UB字节 | 完整P96名义批数 |
|---|---:|---:|---:|---:|---|
| 1000 / 1 | 12 | 18 | 3072 | 187424 | 8→6 |
| 996 / 2 | 12 | 17 | 4096 | 181728 | 8→6 |
| 998 / 4 | 12 | 16 | 6080 | 181024 | 8→6 |
| 999 / 8 | 12 | 15 | 10048 | 188256 | 8→7 |

R999方案距188416B上限仅160B。这个结果有意义，但也是B4编译时必须认真核对的一项：不得忽略隐式分配、绕过编译器资源错误，或凭CPU公式宣称已可运行。

## 本地验证

已执行：

- `scripts/doctor.sh`、metadata配置/构建通过；没有在Mac上冒充device doctor。
- planner通过严格C++14编译；OFF/ON的CMake配方通过，ON与重复执行探针组合被拒绝。
- OFF预处理token与`74b2b2b`控制源码相同；Host `greater.cpp`和tiling ABI文件逐字节未变。这不是设备object相同的声明，B4仍要求二进制核验。
- 2036个本地行宽资源/地址/精确reciprocal检查通过，覆盖group1/2/4/8及预算/拒绝边界。它们是快速CPU边界检查，不新增NPU性能shape或OJ探针。
- 直接编译**实际新kernel header**并执行16组CPU语义检查，启用AddressSanitizer和UndefinedBehaviorSanitizer。替换的仅为CANN数据/指令执行后端；Host与period iterator来自实际源码。
- 检查含INT32极值、相等、大于、超过FP32精确整数范围的值、奇数R、非完整period/core截断、高维广播、1/3/40个核的分区，以及即时/延迟两种执行队列模式。
- 逐元素对照独立ND索引oracle；检查UB/GM范围、32B基址、输出哨兵、event成对使用、索引释放后才能覆写。输入字节核对为`4*N + 4*R*chunk数`，输出字节为N；模板构建次数等于chunk数，未随计算块数增长。
- 预备B4配方的10项Host路径/核数及新planner命中/回退条件均已本地核对。

CPU后端不模拟C220 bank争用、真实掩码寄存器、编译器自动同步或API实际lowering，因此还不能称设备正确。相关日志归档于[本地验证结果](/Users/neo/Downloads/greater-packed-panel-local-20260910/cpu-validation.json)。

## B4最小验证已准备

[配方](/Users/neo/code/ascend-s9-greater-key10-packed-panel-20260910/operators/greater/tests/packed-panel-round.json)只有OFF、PACKED两个构建变体；所有诊断重复执行、旧phase、compact-zero独立实验关闭。缓存角色固定e143，原黄金ZIP SHA256为`18b81ce64c1c818f202e6ad1813aa49f8c8fb40dc0a1f6a46955c781beb95a7d`。

使用现有`build-physical-probes.py --recipe operators/greater/tests/packed-panel-round.json --variants main`进行构建；脚本名称保留，但该配方明确为optimization，不包含放大探针。它要求干净提交与原黄金ZIP，并检查OFF所有dtype对象等于黄金、ON只允许INT32对象变化、两者Host库一致。

[验证脚本](/Users/neo/code/ascend-s9-greater-key10-packed-panel-20260910/scripts/validate-greater-packed-panel.py)默认只输出计划；显式`--run`才上设备。只选group4/R998和group8/R999两个性能样例，每个按`golden→OFF→PACKED→PACKED→OFF→golden`运行，合计12个profiling应用。另做10个必要精度/隔离输入，分别跑OFF和PACKED，不增加性能矩阵。

计时继续用原始30组Mul→Greater wrapper，丢前10次，取后20次Task中位数。DEBUG运行核对实际key与object，记录构建manifest哈希。**这轮不自动交OJ，也不重编译一个“逻辑等价黄金”替代e143原包。**

构建入口使用JSON配方直接传CMake参数；旧`build-greater-request-order.sh`及其重编译打包链不认识本选项，不能用于构建这个候选。待B4验证后从实际通过的RUN用官方`zip_op.sh`封装并逐文件核验，不能重新默认OFF构建。

## 尚未验证的收益与代价

此处改善了可覆盖的布局、UB容量和名义batch数，没有减少算法必须处理的GM有效字节数。小模板展开会增加Vector工作；固定小scratch也增加EQ/Select/Cast调用次数。准备阶段无跨period预取，单output需要等待上次store。这些代价可能抵消连续搬运的收益。

后续以完整Task裁决，保留失败信息；不把batch增大比例当作加速比例，不承诺30%收益。新候选不改变case身份探针结论，也不证明隐藏Case2属于group4或group8。
