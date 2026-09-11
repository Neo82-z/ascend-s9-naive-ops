# Scratch bank：保持 OWNER 搬运几何，只验证一个 UB 地址假设

后续：B4已完成，Vector缩短约11.3%，Task持平，按门槛停止扩展。详见[设备结果与证据](2026-09-11-scratch-bank-b4.md)。下文保留上机前计划快照。

状态：本地实现和 CPU 检查通过，尚未在 CANN/B4 编译运行。没有性能结论，没有新 OJ ZIP。生产控制仍是 fb08d2f OWNER 原 ZIP（最近 OJ 总分557.76us）。

## 这轮的决定

暂停增加输出槽、改变计算块和更多黑盒探针。先验证当前 packed OWNER 的 EQ 双输入地址关系。若这条窄路线没有稳定收益，就收住，不承诺依靠它节省几十微秒，也不进行大规模 padding 扫描。

官方2201架构文档明确列出 UB 双src读取同一bank group的冲突。参考：

- [A2/2201 UB bank 冲突](https://asc.gitcode.com/guide/operator_practice/simd_operator_optimization/memory_access/avoid_ub_bank_conflict/avoid_bank_conflict_npu_arch_2201.html)
- [CANN 8.0 同类最佳实践](https://www.hiascend.com/document/detail/zh/canncommercial/800/developmentguide/opdevg/ascendcbestP/atlas_ascendc_best_practices_10_0025.html)

本文用 `floor(address/32) mod 16` 描述地址的bank-group相位，用256B窗口的组集合比较提出假设。它不是逐拍硬件模型，不能将地址集合重叠率直接称为实测bank冲突率。

## 地址线索与实现

EQ每个计算块读取`maximum`和`changing[done]`。M=4096 INT32，故`done*4`总是512B的整数倍。输入容量对齐到64 INT32。

若旧版独立TBuf按源码顺序连续放置，scratch紧随两个输入槽；它相对输入槽0/1的距离分别是`4*(input0Elements+capacity)`及`4*capacity`。旧版实际分配位置仍需要B4产物或地址信息确认。

新实验将两个输入槽和scratch放在同一块TBuf中，直接保证这些相对距离，不依赖不同TBuf的分配顺序。只在原最大panel规划完成后，检查是否还剩256B：有空间才追加64个INT32，空间不足就保持零偏移，绝不缩小panel换取padding。

COLOR在每批开始时选择scratch视图，使其相对当前输入槽满足：

```
(scratch_address - changing_address) mod 512B = 256B
```

对应源地址相位相隔8个bank group。这个条件针对EQ双输入；不保证Max、Select、Cast和MTE之间没有其他冲突。scratch切换的标量成本、编译器变化及其他操作受到的影响，都必须计入真实Task。

| 代理 | 计算块 | panelRows / P96批数 | 旧布局推算的EQ相位差：槽0/槽1 | COLOR相位差 | OFF显式UB | ARENA/COLOR显式UB |
| --- | ---: | --- | --- | --- | ---: | ---: |
| R998/G4 | 4096 | 16 / 6 | 0B / 0B | 256B / 256B | 181664B | 181920B |
| R999/G8 | 4096 | 14 / 7 | 0B / 256B | 256B / 256B | 181664B | 181920B |

R998的两个scratch视图均相对arena内scratch起点偏移256B；R999分别偏移256B和0B。它们相互重叠，但始终由同一Vector流水顺序消费，沿用原有barrier；没有跨批并发使用scratch。输入和输出别名关系、事件依赖、每panel一次MTE2/一次MTE3、小输入Gather及模板扩展均保留。changing仍DISABLE，reused/output仍沿用黄金角色。

## 三份构建的作用

- OFF：同提交关闭实验，必须与冻结OWNER ZIP的五个dtype object完全一致，否则停止计时并查明原因。
- ARENA：同一块TBuf、相同额外256B及初始化，但scratch偏移恒为零，用于控制合并分配和资源规划本身的影响。
- COLOR：与ARENA相同资源和DMA几何，只按输入槽选择scratch偏移。

默认开关`ASCEND_S9_GREATER_KEY10_SCRATCH_BANK=OFF`。ARENA/COLOR必须配合PACKED_OWNER，禁止同时启用OUTPUT_SLOTS；既有packed配置约束继续禁止诊断放大、其他缓存/phase实验混用。Host tiling和ABI未改。这里的Plan为device私有资源规划结构。

## 本地验证

- 实际Host规划器与kernel的CPU异步模型：OFF/ARENA/COLOR各64次，共192次，ASan/UBSan通过，覆盖G1/2/4/8、尾批、多period、多核、广播外轴及完整INT32边界数据。
- 三种配置的输出、GM字节、DMA次数、Max次数、panel及模板几何相同；ARENA/COLOR的显式UB也相同。
- 32～2112行宽范围的资源与地址检查：1952个可追加padding的规划、56个保持零偏移的规划通过；包含精确预算边界，不因padding缩小panel。
- OFF预处理token与fb08d2f的原greater.cpp和原OWNER headers一致。它还不是CANN object一致性证明。
- 三种配置CMake metadata配置和构建通过；doctor本地检查通过。
- 未模拟真实bank仲裁、比较指令lowering和CANN自动同步，尚无compiler峰值UB报告。

本地日志与离线材料目录：`/Users/neo/Downloads/greater-scratch-bank-local-20260911`。

## 有限B4计划

源码和冻结原包从本地上传。脚本默认只计时R998/G4一个代理，顺序为：

```
OFF → ARENA → COLOR → COLOR → ARENA → OFF
```

准确性为三份构建各10项，共30项；计时仅6个application。仍使用原样官方30对Mul→Greater，舍弃前10次Greater，取后20次中位数，并记录Vector/Scalar/MTE2/MTE3。各流水字段不能相加或相减推导可回收Task。

只有COLOR两次结果均优于OFF与ARENA，且对两种控制的平均改善均至少约2%（本代理约6us），才追加R999/G8反序确认。小于这个幅度不自动视为无物理效果，但本轮停止扩展和OJ提交；不为无法区分的1～2us继续扫参。即使本地改善，也不预先宣称命中隐藏Case2或有相同OJ收益。

`scripts/prepare-greater-scratch-bank.py`生成离线payload；`run-b4.sh`完成构建和有限验证，最后停止等待结果审阅。追加G8时可给`validate-greater-scratch-bank.py`传`--performance-cases group8`并选择新的输出目录。没有自动提交或打包行为。

冻结OWNER ZIP SHA256：`923064fef316ddcd047e0d448609d22d07fe0f8d64de9290ff97f0c3d15fe163`。
