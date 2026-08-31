# Greater 两阶段结对审查台账

最后更新：2026-08-16；本轮审查起点为 `c2c4150`，本文件随实验
提交一起保存，不在文档中嵌入会因 amend 改变的“当前提交哈希”。

本文件只记录可复盘的契约、证据、决定和未决风险。原始构建、正确性、
profile 与 trace 保存在 Git 忽略的
`profiles/greater/review-input/<variant>/`；没有真机证据的结论不得写成
“已经提速”或“已经通过”。当前可引用的已验证性能基线仍是 v7：五个官方
case 全正确，总耗时 `1214.14 us`。

本轮路径局部 double-buffer 的五次数据、归一化计算和流水图单独归档在
[`double-buffer-ab-f36b4b6.md`](double-buffer-ab-f36b4b6.md)。
反序复验、四份固定 instruction trace 和 Case2 key 分流契约记录在
[`double-buffer-reverse-trace-plan.md`](double-buffer-reverse-trace-plan.md)。
scalar-row batching 的正序快照保存在
[`scalar-row-batch-forward-3b52ccb.md`](scalar-row-batch-forward-3b52ccb.md)；
完整正反序数据、140 份原始 Pipe 复核、流水图和最终拒绝决定归档在
[`scalar-row-batch-forward-reverse.md`](scalar-row-batch-forward-reverse.md)。
最后一轮冻结的 direct-scalar `mono-r4 / pipe-r8c4` 两配置、镜像顺序、trace 与
实验后删减规则记录在
[`scalar-pipeline-final-plan.md`](scalar-pipeline-final-plan.md)。

## 当前结论

- 代码债务收敛决定已经执行：正式实现只保留 tiling key 0–11。正反序门槛
  已拒绝的 key 12/13、pipeline-row tiling ABI、相关 CMake 开关与一次性 A/B
  控制器已从工作树删除；历史性能数据、图和失败原因继续保留在本目录。
- 已修复第一轮阻断问题：key 9 不再把 `(row tile, segment)` 当成可独立
  分核的 work unit，而是均分全部 logical rows；每核完成自己行的所有
  segment。`periodCount > 1` 时同样在核内跨 period 切 chunk。
- 固定反例 `(3,1,9001)` vs `(1,100,1)` 的输出是 `3x100x9001`，有
  `300` 行、`3` 个 period 和 `8192+809` 两段。旧模型在 40 核上的元素
  工作量为 `63007..137544`；新模型为 `63007..72008`，差值至多一整行
  `9001`，且每个输出恰好覆盖一次。
- 已修复第二轮发现的分类退化：两输入元素数都等于输出、仅 size-1 轴或
  rank 写法不同的 shape（如 `(1,16385)` vs `(16385,)`）是线性一一映射，
  应走普通连续多核路径；不能作为一个超长 INNER_RUN 压到单核。
- 二维 `DataCopyPad` 的步长计算与华为接口契约一致：VECOUT -> GM 时
  `blockLen`/`dstStride` 单位为 byte，`srcStride` 单位为 32B data block。
  因此 3000B 行、3072B UB pitch 使用 `srcStride=(3072-3008)/32=2`。
- MTE3 8 行静态 UB 上界是 `115712B`，小于 128KiB；这不是编译通过证明，
  仍须以 CANN 8.5.0 的各 dtype 编译产物和 UB 报告为准。
- CANN 8.5.0 / 910B 的 `core0-mte3r1/r4/r8` 使用同一提交和相同
  Host/Kernel 源码，各通过五 dtype `--large` matrix（`340/340`）。三个
  FP16 probe 均为 key 9、实际 40 AIV；r8 相对 r1 的两个 3000 方向 Task
  分别下降 `36.40%/38.26%`，MTE3 mean 分别下降 `70.80%/73.15%`，3072
  control Task 下降 `26.16%`。因此正式默认选择 `core0-mte3r8`。
- 三个实验的 dirty patch 均为空且 source SHA256 一致；dirty 标志只来自
  历史 OPP、日志和结果等未跟踪文件。正式提交仍必须从 clean worktree
  重新构建、验证和打包。
- build 会生成唯一 `experiment.env`，后续 profile、trace、correctness 与
  官方五 case 应先加载它；即使遗漏，脚本也会给 `default/manual` 添加
  UTC 与进程号，避免重复实验目录，但这种证据不应用于正式 A/B 归因。
- 路径局部 double buffer 已在 CANN 8.5.0 / 910B 完成 `db0 -> db1` 五次
  A/B。key 10 表示 self 常驻单 slot、other/output 双 slot，key 11 表示其
  对称布局；Host 门禁之外仍回退 key 9。两个 middle-axis 方向的 Task 中位数
  分别从 `425.029/424.048 us` 降到 `342.147/341.327 us`，均约下降
  `19.50%`；三个未改路径的 key 9 control 均未回退。按预设门槛保留 db1，
  并进入正式提交包；是否长期保留仍等官方隐藏 case 验证。
- clean commit `7748394` 已显式以 `core0-mte3r8-db1` 生成正式 ZIP；完整
  correctness 为 `350/350`，公开 Case1 为 `3.85 us`，ZIP SHA256 为
  `6c7d2a0c...b90b9fda0`。下载回本机的 ZIP、其中 Host/Kernel 源码和 RUN
  内嵌 kernel 已逐字节复核；隐藏 Case2--5 成绩尚未作为证据写入。
- Host 模型新增 key 4 可达性门禁：rank 1..4 合法非空 dense broadcast
  穷举，加 rank 5..8 固定 seed 随机检查，均必须得到
  `innerRunLength > 1`。因此若高耗时官方 Case2 报告 key 4，应先审计
  metadata/分类拒绝原因，而不是把它当作普通广播直接优化 GENERAL loop。
- 新增纯 Host `stride-pattern reporter`，输出右对齐 output/effective stride、
  合并轴、tiling key、run/period/segment、对齐填充、核行数和 fast-path
  拒绝原因。它把“是否覆盖更多 Case2”从 shape 枚举改成有限 stride 模式
  检查；C++ tiler 仍是真机 build 的唯一事实来源。
- 历史 key 12/13 候选曾在默认关闭状态实现：一侧是逐行连续 scalar strip（row step
  `1`），另一侧是逐行连续矩阵（row step `innerRunLength`）时，每批 4/8 行
  只建立一次输入/输出队列生命周期，用一维 scalar-strip MTE2、二维矩阵
  MTE2 和二维 MTE3。`[2024,30,1]` vs `[1,30,100]` 的 Host 模型把每核
  估算 row queue lifecycle 从 `1518` 降到 `203`（计入 period 边界），
  静态 UB 为 `3648B`；
  CANN 8.5.0 / 910B 正反序四个状态的完整 matrix 均为 `360/360`；四个候选
  Scalar mean 在两个顺序中都下降约 `44%..60%`，说明批行机制确实减少了
  队列生命周期。但所有候选的 stage overlap 也在两个顺序中下降。short-run
  key 12 的 Task 正序 `-11.91%`、反序 `+1.72%`，收益不能复现；key 13 两轮
  分别回退 `13.09%/3.36%`。两轮自动规则均拒绝组合候选，正式配置继续
  `db1-rb0`；该实验实现现已删除。
- 最后一轮开跑前的 P1 审查曾补齐四项门禁：compile probe 当时跟随 Device
  `Init` 的 pipeline-row 参数；独立 probe 将正式 framework kernel 入口裁掉，
  并按 CANN 的单源单 kernel 约束分别编译五个 dtype，避免缺失 kernel-info；
  评估器实际读取 control Task，并以 3% 的平衡
  漂移和稳定 key 11 逐序漂移为硬门禁；六阶段 manifest 与 summary 逐项绑定
  commit、tracked worktree、顺序、重复数、build/profile experiment、静态
  probe 身份和原始 Pipe 路径；`--large` matrix 新增 FP16/FP32 key 12/13 的
  完整 r8、5/6/7 行尾批次及 core/period 切分形状。对应 Host 回归明确断言
  `blockDim=40, batch_rows=8, pipeline_rows=4`，不再用会自动降为 r4 的
  `(32,8,1) x (1,8,17)` 代替 2x4 分支覆盖。实验结束后 pipeline-row ABI
  与专用评估器一并删除，compile probe 再次与稳定 `Init` 签名一致。

## 第二轮代码债务清理（不改变算法）

本轮只重排 C++ 职责与编译期映射，不改变 Host 分类、tiling 数值、核分工、
DMA 长度、Vector count、queue 操作顺序或 public ABI。结构决定如下：

- `OperandSide` 是唯一的 self/other 方向参数。scalar、flat repeat、unaligned
  repeat、inner-run input、scalar segment、reused segment 和 pipelined reused
  segment 的十组镜像实现已经合并；方向判断均为 `if constexpr`，热循环不
  新增运行时分支。
- `InputTileIterator`、`GreaterCompute`、`GreaterEpilogue` 分别独占 MTE2 输入
  queue/GM、Vector TBuf/五 dtype 语义、MTE3 输出 queue/GM；`KernelGreater`
  只保留 metadata、路径循环和阶段编排。广播地址生成和行分区另由无状态的
  `DenseBroadcastAddressing` 和有状态的 `InnerRunWorkIterator` 管理。
- 对外只保留一个 `Init`。BASIC/BROADCAST/INNER_RUN 的字段装载通过
  `KernelPolicy<Key>::METADATA` 在编译期决定，旧的三段式 public Init、显式
  metadata 模板参数和调用顺序依赖已删除；compile probe 直接构造正式
  `GreaterTilingData`。
- key 9 的运行时 strategy 只在 `ProcessInnerRunSegment` 选择一次，所有叶子
  executor 不再反向路由。key 10/11 使用完整的 `if constexpr ... else`，
  编译期丢弃 key 9 fallback 树，并继续保留 `rowCount==1` 的逐行行为。
- `InnerRunPipeline` 是 queue 配置的唯一上游；`QueueConfiguration` 集中映射
  NONE=`1/1/1`、REUSED_SELF=`1/2/2`、REUSED_OTHER=`2/1/2`，并以
  `static_assert` 固定契约。queue depth 模板只留在真正拥有 UB queue 的
  transport 内，不再作为整个 God class 的三个自由配置参数。
- `GreaterTilingKey` 成为 Host/Device 共用枚举；`RunGreaterKey` 集中维护
  key -> metadata/pipeline/handler 映射。生产入口仍须列出十二个
  `TILING_KEY_IS(<literal>)`，这是 CANN 宏要求，但分支中不再手写 Init 与
  Process 组合。

本地门禁：21 个 INNER_RUN 模型与 3 个 trace 比较测试通过；临时 C++17
AscendC 接口桩已强制实例化 12 key × 5 dtype，模板/名称解析通过；
`git diff --check` 通过。接口桩不等于 CANN 证明，合入或打包前仍必须在
CANN 8.5.0 / 910B 依次运行五 dtype compile probe 和完整 correctness matrix。
本轮没有新性能结论；即使全部函数 `inline`，正式二进制仍需比较 compiler
temp/反汇编，不能预设重构后性能完全相同。

## 第一轮：逐函数契约与审查

### Host / `BuildInnerRunMetadata`

契约：从输出尾维向前找最大 suffix，使每个输入在 suffix 内要么连续
（stride 等于当前 suffix 长度），要么是标量（stride 为 0）。输出
`innerRunLength/innerRunRowCount`、紧邻非 1 外轴形成的
`innerRunPeriodRowCount`，以及两输入沿该行轴的 period step。

不变量：

- `innerRunLength > 1` 且整除 `totalLength`；
- `innerRunRowCount = totalLength / innerRunLength`；
- `innerRunPeriodRowCount > 0` 且整除 `innerRunRowCount`；
- suffix 内地址等于 `runBase + innerOffset`（连续）或 `runBase`（标量）；
- period 内第 `r` 行地址等于 `periodBase + r * step`；跨 period 必须按
  output 坐标逐维进位，不能用固定线性 carry 代替 N-D 回绕。

证据：host 模型对 rank 0..4 小 shape 穷举状态化游标地址，对 rank 5..8
固定 seed 随机广播检查多级进位；`periodCount>1 x segments>1` 有独立回归。

决定：保留“最大连续/标量 suffix”的思想；它等价于 TensorIterator 一类
stride 分析，但不复制外部硬件 API。无扩张的一一映射在进入此函数前归为
连续路径。

### Host / `ConfigureInnerRunMultiCoreTiling`

契约：直接计算 logical row partition 数，不做 segment 分区。`blockDim` 为
`min(innerRunRowCount, availableAiv, max(totalLength/tileLength, 1))`，并遵守
实验 core cap；`blockLength=0` 明确表示 key 9 不使用普通扁平 block 寻址。

旧实现问题：曾把 `rowsPerTile/rowTileCount/workUnitCount` 作为 Host 内部中间
字段，最后仍只得到相同的 `blockDim`。这些字段没有 Device 消费点，且容易
令人误以为 segment 会参与核间调度，现已删除。Device 直接用
quotient/remainder 均分 `innerRunRowCount`。

决定：默认 cap `0` 等于硬件可用 AIV；只用 `14/27/40` 的同源码变体做
A/B。大 shape 两探针 Task Duration 中位数之和最快者为基准，3% 内选择较少
核；该规则由 `scripts/evaluate-greater-experiments.py core` 固化。

### Host / `TilingFunc`

契约：校验同 dtype 和支持类型，生成广播元数据，分类 12 个 tiling key，
计算 16KiB 输入上限和 256B Vector 对齐 tile，设置 blockDim/workspace。

审查结果：

- 空 tensor 在 GM/UB 初始化前返回；所有新增 metadata 在分类前显式归零；
- INNER_RUN tile 先限制到真实 run 再对齐，避免 3000 FP16 被放大到 8192
  个 Vector 元素；长 run 继续分 segment；
- MTE3 batch 只对 FP16/FP32、单 segment、scalar-contiguous 且连续输入可跨
  行复用时启用，其他 dtype/shape 保持单行 fallback；
- 同 shape 或无扩张 shape alias 使用 key 0/1；GENERAL key 4 始终保留。

### Device / `Init`

契约：只初始化当前 dtype/key 真正消费的队列与 TBuf；普通路径的
`blockOffset/coreLength` 不能越过 `totalLength`；key 9 的输出 batch 参数只对
支持 CompareScalar 的类型生效。

静态 UB 模型：FP16、`tileLength=8192`、batch 8 时，一侧输入 16KiB、输出
64KiB、packed mask 1KiB、ones/select 32KiB，共 115712B。未计入编译器隐藏
开销，因此 CANN 编译报告是硬门槛。key 10/11 的最坏 FP16 源码模型为
99328B：常驻/双缓冲输入合计 48KiB、双 VECOUT 16KiB、其余公共临时区
约 33KiB；重临时区 dtype 不实例化该 specialization。

### Device / INNER_RUN 三层调度

- `GetCoreRowRange`：以 `innerRunRowCount` 对 block 数做 quotient/remainder
  分割，每个 block 得到连续且不重叠的 `[rowBegin, rowEnd)`；
- `InnerRunBroadcastCursor` / `ProcessInnerRunPeriodChunk`：每核起点联合解码
  一次 ND 坐标，period 边界按高维坐标混合进位；chunk 内处理全部
  segment。稳态 chunk 推进不含除法/取模，但每核的 `CoreRows` 分工和
  起点坐标初始化仍分别包含 quotient/remainder 与按-rank 解码；
- `ProcessInnerRunSegment`：只选择 CompareScalar、输入复用或逐行队列策略，
  不再参与核分工与 period 切分。

证明边界：blockDim 由 Host 限制为 `<= innerRunRowCount`，故不会产生空核；
所有 block 行数最多差 1；segment 循环完整覆盖 `[0, innerRunLength)`；各行
输出区间天然互斥。Host 模型测试中包含整理前后
block/chunk/segment 映射的逐项比较，用于固定当前重构不改变调度映射。

### Device / 路径局部 double buffer

真机证据来自提交 `f36b4b6` 的 `core0-mte3r8-db0/db1` 独立 build/install；
两组实际加载各自隔离目录下的 `libcust_opapi.so`，频率均为 1650MHz，两个
RUN 内部 SHA256 分别为 `f06aea23...e4bf` 与 `534bd9f1...9e83`。两套五
dtype `--large` correctness 均通过 `350/350`；db0 两个候选都是 key 9，
db1 对称地命中 key 11/key 10，三个 scalar control 在两组都保持 key 9。

五次 Task 数据稳定：reuse-other 的 db0/db1 CV 为 `0.094%/0.095%`，
reuse-self 为 `0.276%/0.199%`。两个方向原始改善分别为
`19.500%/19.508%`；即使用三个 control 中对 db1 最有利的 `-3.527%`
漂移做最保守归一化，仍改善 `16.557%/16.565%`。40 个核心的逐核中位
AIV time 全部下降，单核降幅范围约 `16.48%..18.56%`；记录的 core spread
从 `4.96%/4.81%` 降为 `1.26%/1.39%`。

流水解释与设计目标一致：MTE2+VEC+MTE3 stage sum 只下降约 `2.1%`，但
`stage sum / AIV mean` 从约 `1.459` 升到 `1.734/1.737`，说明主要收益来自
重叠而非减少工作；MTE2 mean 下降约 `4%`、MTE3 mean 下降不足 `1%`、
Vector 基本不变。db1 的 Scalar mean 已接近 AIV mean，后续若继续优化应先
检查 key 10/11 指令 trace 中的 Scalar 指令和 queue wait，不能仅凭
PipeUtilization 把 Scalar ratio 当成可直接消除的计算量。

证据限制：profile summary 把 worktree 标为 dirty，当前分析包没有携带两组
build evidence 中的 `dirty.patch`、CMakeCache 和 compiler temp，因此这轮
足以做 A/B 保留决定，但不能代替最终 clean submission 的三方一致性证明。

### Device / 两种 scalar-inner-run 分支

契约：FP16/FP32 使用 `CompareScalar`，标量侧不建输入队列；连续侧仍通过
TQue 表达 MTE2 -> Vector 依赖。外层 step 为 0 时连续输入可跨多行复用；
否则逐行搬入。BF16/INT8/INT32 保持通用输入展开或精确 Vector fallback。

未决：多行循环连续复用 mask/select TBuf 的 Vector hazard 依赖
`--cce-auto-sync` 生成的同步；必须从 save-temp/instruction trace 检查，不能
仅凭源码推断已流水化。

### Device / key 12/13 scalar-row batching（正反序已拒绝）

契约：只接受 FP16/FP32、单 segment、period 至少 4 行、每核至少 4 行，且
effective row step 精确为 `scalar=1`、`contiguous=innerRunLength` 的模式。
Host 按 128KiB 源码模型在 8/4/1 行中选择；任一门禁失败仍使用 key 9。

Device 在 period 边界内工作，因此 scalar strip 和矩阵行在 GM 中均为连续
区间。每批先将 4/8 个 scalar 一次搬入 packed UB strip，再以二维
`DataCopyPad` 把矩阵行搬到 `tileLength*sizeof(T)` pitch；Vector 逐行复用
mask/select 临时区，最后由已有 `CopyOutRows` 一次搬出多行。key 12/13 使用
同一个布尔模板实现对称方向，未复制两套调度循环。

真机结果：二维 MTE2 能在 CANN 8.5.0 编译，尾批与五 dtype matrix 全部通过；
正反序候选 core spread 最大 `11.30%`。四个候选在两个顺序中都显著减少
Scalar mean，却也一致降低 `stage sum / AIV mean`；当前八行实现减少总工作
但把依赖粗化为整批 MTE2 -> 整批 Vector -> 整批 MTE3。key 12 short 只有
正序 MTE2 降幅足以覆盖 overlap 损失，反序 Task 回退 `1.72%`；key 13 两轮
均回退。首要诊断从单独的 operand copy 顺序上移到 batch 粒度与 batch 级
流水；先做同核 trace，再比较 r4/r8，不能直接增加新的双缓冲复杂度。

### Device / `ProcessBatchedMte3ScalarRows` 与 `GreaterEpilogue::CopyRows`

契约：`CanUseBatchedMte3FastPath` 只在 batch row count 大于 1、单 segment、
且 `validLength==innerRunLength` 时放行。每批最多 8 行，结果写入同一 VECOUT
tensor 的 `tileLength` 字节 row slot，EnQue 后一次二维 MTE3 写到紧密连续
GM；任一条件不满足都立即回到单行 `GreaterEpilogue::Copy` 稳定路径。

已核对：3000B 非对齐行由 MTE3 从 UB 读取 3008B，再跳 2 个 32B block 到
下一 3072B slot；GM 侧 `dstStride=0`，自动丢弃每行 padding。batch 4/8
已完成 correctness 和性能 A/B，r8 通过接受条件；编译器详细 UB 分配报告
仍作为最终归档证据保留。

## 第二轮：完整 Greater 审查

### shape、dtype 与 key 完备性

| Key | 分类 | 保底/风险 |
| ---: | --- | --- |
| 0 | 同 shape 或无扩张 shape alias，普通连续 | 多 tile、非对齐尾部安全 |
| 1 | 同类且单 tile、输入/输出对齐 | 只用 aligned `DataCopy` |
| 2/3 | 全局 self/other scalar | FP16/FP32 CompareScalar；其他类型通用 |
| 4 | 任意合法 ND 广播 | 逐元素地址计算，慢但保正确 |
| 5/6 | 对齐 flat repeat | 完整连续块周期重复 |
| 7/8 | 非对齐 flat repeat | 每轮停在 period 边界 |
| 9 | 最大 scalar/contiguous inner suffix | row 分核、period chunk、全 segment |
| 10 | INNER_RUN self 跨行复用 | self 单 slot，other/output 双缓冲实验 |
| 11 | INNER_RUN other 跨行复用 | other 单 slot，self/output 双缓冲实验 |

公共接口仍为 `Greater(self, other) -> bool`；支持 FP16、FP32、BF16、INT32、
INT8，同输入 dtype 不一致时报错，输出始终 DT_BOOL/ND，rank 上限 8。

### 五 dtype 数值语义

- FP16/FP32：原类型 Greater；NaN 按硬件 compare 的有序 GT 返回 false。
- BF16：无损转 FP32 后比较；BF16 的有限值/Inf/NaN 都可精确表示。
- INT8：无损转 FP16 后比较；标量填充使用 `SetValue` 保底。
- INT32：不能转 FP32。异号时取 self 符号；同号时 `self-other` 不溢出，
  用 sign 和 zero mask 得到严格 GT。测试包含 INT_MIN/MAX、`2^24` 邻值和负邻值。

### GM 尾部与 UB 峰值

- 所有 `DataCopyPad` 的 GM `blockLen` 使用真实 `validLength*sizeof(T)`；输出
  只写 `validLength` 字节，对齐补位只存在于 UB；
- GENERAL 对整个 UB 补位显式写 0。快速搬入路径的 GM `blockLen` 仍是
  `validLength*sizeof(T)`，因此不会越过逻辑 tensor；但 `computeLength` 按
  256B Vector 粒度对齐，可能超过 DataCopyPad 覆盖的最后一个 32B block。
  例如 FP16 长度 3000 会计算到 3072 个元素，额外 lane 的输入值未在当前
  源码中显式定义；其结果不会被 `CopyOut` 写回 GM，暂不构成可见输出错误，
  但这是待单独处理和验证的 UB 尾部卫生风险；
- `blockLength` 和普通 blockDim 二次计算避免最后一个空核；key 9 独立按行；
- rank/shape 乘法使用 uint64 溢出检查。极端 tensor 的可分配性由框架负责。

### 当前仍开放的真机门禁

1. 先用已验证的 db1 隔离安装运行五个官方 case；记录每 case 与总耗时，
   确认没有因 host 分类或 UB 压力产生榜单回退。
2. 为排除固定 `db0 -> db1` 顺序带来的系统漂移，用独立 build/install 执行
   `db1 -> db0` 反序确认；保持 probe 顺序不变。两轮 raw/control-normalized
   改善同号、差值不超过 5 个百分点后，才把约 19.5% 作为稳定机制收益。
3. 复用反序 controller 的两个 `experiment.env`，采集 middle-axis 两个方向
   的 key `9 -> 11` 与 `9 -> 10` simulator trace；按相同 core 比较 lane
   overlap、sync duration、flow distance 和 instruction count。
4. clean db1 package、`350/350` matrix、公开 Case1 和 ZIP 三方一致性已完成；
   继续保存服务器 stage/evidence 中的 dirty.patch、CMakeCache、compiler
   temp、RUN/安装文件 SHA256 和实际加载路径，等待官方 Case2--5 返回。
5. 最终五个官方 case 都正确且总耗时低于 `1214.14 us` 才完成冲榜门禁；
   Case2 的实际 `Greater_<key>` 决定 trace 和下一条优化路径。

### 已关闭的 scalar-row 实验

6. scalar-row-batch 已完成 `OFF -> ON` 与 `ON -> OFF`：两轮均正确命中
   `9 -> 12/13` 且 Scalar mean 同降，但 Task 门槛失败，feature 保持 OFF。
   最后一轮比较了同为 direct-scalar 的 monolithic r4 与 logical-r8/physical-r4
   两 slot 流水；旧 packed-scalar mono-r8、`2x2` 与动态 chunk 均已排除。
   key 12/13 分开输出机制决定；被拒绝模式随后已删除并收敛回 key 9。
7. 最终实验首次覆盖 true r8 后，mono-r8/FP16 先在
   `(40,13,1) x (1,13,17)` 的 `[0,8,2]` 失败；将 5 行逻辑尾部拆成 `4+1`
   后，新增的 period=16 对照又从 `[0,0,0]` 失败（`count=2674`）。这推翻了
   “只有 r5 尾部错误”的初步猜想：monolithic 8 行物理组本身不正确，旧的
   scalar-row-batch correctness 证据不能再视为覆盖充分。隔离后的
   `pipe-r8c4` 也从 `[0,0,0]` 失败（`count=2805`），因此 8 行连续输入、
   Vector 和 MTE3 的物理高度不是充分原因；最可疑的共同状态收缩到 8 元素
   scalar UB strip。移除这条 strip、改用 key 9 已验证的逐行 GM GetValue 后，
   保留 2 x r4 连续输入/输出流水的候选已在 910B 通过完整 `380/380` matrix，
   包括 FP16/FP32 的完整 r8、5/6/7 行尾批次和跨 core/period 边界形状。这证明
   logical-r8 与 2x4 物理拆分受硬件支持，错误属于 packed scalar strip 的
   搬运/同步生命周期。下一步只允许同代码 direct-scalar `mono-r4 -> pipe-r8c4`
   正反序 profile 与 key 12/13 trace；得到性能证据前仍不得纳入 submission。
8. 两状态实验的 build、`380/380` correctness、四个正反序 profile 和 evaluation
   已完成后，首份 simulator trace 错用 6,072,000 元素性能 probe；运行约 36
   分钟后 `visualize_data.bin` 写失败，随后 controller 的 `tee` 明确报告
   `ENOSPC`。该 trace 已失败，但之前硬件证据不受影响。trace probe 收缩为
   correctness 已覆盖的 `(40,16,1) <-> (1,16,17)`：同样命中 key 12/13，
   40 核各执行两个完整 r8，输出仅 10,880 元素。新增 trace-only 恢复入口，
   必须复用原 controller 的两套 OPP，不得重跑或拼接 profile。
9. `mono-r4 <-> pipe-r8c4` 正反序结果已归档：key 12 short/long 的 balanced
   Task 分别回退 `0.35%/1.16%`，key 13 short 回退 `4.19%`，只有 key 13 long
   改善 `0.79%` 且正反序异号。`pipe-r8c4` 的四条路径 overlap 均增加
   `8.09%..13.88%`，但 Scalar 均增加 `4.19%..8.22%`、MTE2 均增加
   `11.65%..24.66%`，因此恢复 overlap 没有转化为稳定 Task 收益，候选正式
   拒绝。三项 control balanced 变化不超过 `0.12%`；失败不能归因于全局漂移。
   大 trace 因 `ENOSPC` 失败，小 trace 仅产生 core duration 而没有有效 manifest，
   不再补采已拒绝候选。可复盘图、80 个 raw Task 和 summary 已写入
   `scalar-pipeline-r4-vs-r8c4.md`。证据已足以拒绝该方向，不再执行新的
   scalar-row A/B；专用实现和控制器已删除。

## 工具链与证据链

### 2026-08-17 INNER_RUN period-tile 候选（待 910B 验证）

混合进位游标版本已通过 `390/390`，但新旧寻址没有同环境 A/B，不能把
middle-axis 的约 `339/347 us` 单独归因于游标。已验证的旧 double-buffer
A/B 才能说明 row pipeline 相对 key 9 约有 19.5% 收益；当前剩余结构性热点
仍是每个 100 元素 logical row 各自产生 MTE2、Vector 输出 queue 和 MTE3
生命周期。

本轮把 key 10/11 的执行粒度从 row 提升为 period tile，不新增 rank/shape
分支：Host 只对既有“单 segment、两侧 run 连续、恰有一侧跨行复用”的
stride class 选择 1--8 行；选择同时受 period、每核行数、GM stride 表达范围
和 128 KiB 保守 UB 预算约束。Device 保证 tile 不跨 core range 或 period
chunk：变化输入用一条二维 MTE2 搬入带对齐 row pitch 的 UB slot，多行
Vector 结果共用一个 VECOUT slot，再由一条二维 MTE3 紧凑写回。`r1` 保留
原 row executor，作为同代码、同 key10/11、同 double-buffer 的归因基线；
任何 gate 失败仍回退到原实现或 key 9。

纯模型已覆盖 r8 full tile、5/6/7 行尾部、core/period 中间切分、精确一次
覆盖和 UB 选择：FP16 run=100 选择 r8，run=3000 在 128 KiB 下选择 r6，
run=8192 只容纳 r1。上述均不是 device correctness 或性能结论；正式保留前
必须完成五 dtype compile probe、完整 matrix，以及 `r1 -> r8` 与
`r8 -> r1` 的 key10/key11 独立 profile。

固定执行顺序：v7 干净基线；core0/core40 r1；core14/27/40 r1；选 core；
该 core 的 r1/r4/r8。每个性能点独立 profile 5 次，脚本逐次保存原始
`PipeUtilization.csv`/`OpBasicInfo.csv` 和日志，再按字段取中位数。

相关脚本：

- `scripts/build-greater-experiment.sh`：独立 build/install、源码 patch、
  CMakeCache、构建/安装日志、RUN 与安装文件 SHA256、npu-smi（含 AICore
  频率查询）、compiler temp；
- `scripts/test-greater-matrix.sh`：完整 correctness 及实际加载 op-api 路径；
- `scripts/profile-greater-case2.sh`：5 次 raw profile、中位数 summary、实际
  op-api 与 kernel 名；当前协议让 application 只发射一次 Greater，并在同一
  输出上做 correctness，频率预热交给 `msprof --warm-up`，从而无需 MSTX 或
  launch-skip 即可唯一选择目标。脚本拒绝零份/多份或行数、核标识、
  Task/Block 不一致的 `OpBasicInfo.csv`/`PipeUtilization.csv`；
- `scripts/capture_ascend_identity.py`：从 `npu-smi` 强制解析物理 SoC/芯片版本，
  同时独立记录 package compile target、CANN Toolkit/Ops、`ASCEND_OPP_PATH`
  和 driver；物理 910B4、通用 `ascend910b` 与 simulator `Ascend910B1`
  不再混为一个 device 字段；
- `scripts/report-greater-pattern.py`：无需 NPU 的 stride signature、合并轴、
  tiling/run/period/核负载与 fast-path 拒绝原因报告；
- `scripts/trace-greater-experiment.sh`：关键候选的 simulator instruction trace。
- `scripts/compare-greater-traces.py`：比较 JSON trace 的 lane overlap、同步、
  flow 和 instruction delta；
- `scripts/run-greater-official-suite.sh`：不改 organizer runner，依次保存五个
  case 的 accuracy/performance 日志并汇总官方 `time_use`。

已完成使命的 feature A/B、scalar pipeline、专用评估与证据打包脚本已随
key 12/13 一起删除；历史命令可从产生对应证据的 Git 提交中恢复，不再作为
当前工具入口。

`ASCEND_CUSTOM_OPP_PATH` 在 source 候选 set_env 前清空，之后强制设为唯一
candidate vendor 路径；Python 明确 `ctypes.CDLL` 该 candidate 的
`libcust_opapi.so`，脚本再比对运行日志中的真实路径。仅设置环境变量仍不能
证明 kernel 对应源码，所以 RUN、安装文件、dirty patch 和 compiler temp
必须一起保留。安装后若 package 暴露 source，构建脚本会做 basename+byte
comparison；没有暴露 source 时只标记证据缺口，不能据此宣称内嵌源码已匹配。

2026-08-17 对 mixed-radix 构建做 codegen 复查时，预期路径中的
`compiler-temps.tar.gz` 实际不存在；随后解压得到的 `/tmp` 目录为空，因而
空文件清单和空搜索结果都不是“没有生成 IR/汇编”的证据。该构建的 codegen
归因暂记为未验证，只有从仍存在的原始 build tree 重新归档，或以同一 commit、
CMake 参数和 CANN 环境重建后才能补齐。服务器不预设安装 `rg`，取证命令使用
`grep -RInE`；临时分析可以放在 `/tmp`，但供下载的归档与 SHA256 必须复制到
仓库下的 `profiles/greater/`。构建脚本现在会在开启 kernel temps 时验证文件
manifest 非空、原子生成归档，并明确输出归档及 SHA256 路径。进一步检查补档
归档 `268b6bc54d27db4f05f2da4a69d9de35c21a1a9eac759125a8fae1f78a232da5`
发现，其中 48 个文件只有最终 `.o/.json` 和 Host 对象，没有 `.ll/.s/.cce/.bc`；
因此“artifact manifest 非空”仍不能证明保留了 compiler intermediate。脚本已
改为另行生成 `compiler-intermediate-files.txt` 与 `compiler-temp-status.txt`。

最终 ELF/JSON 可以证明五个 dtype 都包含 key 0--11。FP16 的 key10/key11
各为 7196 bytes，FP32 分别为 7208/7216 bytes，说明两个 pipeline key 确实
产生了非平凡 device code。int32、BF16、int8 的 key10/key11 均只有 132 bytes，
与 Host 不为这些类型选择 pipeline key、Device `if constexpr` 不实例化主体
一致。ELF 符号/section 无法证明 mixed-radix 热循环中的除法是否消失，也不能
证明 cursor 被分配到寄存器；这两个性能归因继续保持未验证，必须依赖真实
中间汇编、编译器报告或 instruction trace。

2026-08-16 审计发现，旧 profile application 的第一次 Greater 是 correctness
launch，而旧协议为 `warmup=0 / launch-count=1`，没有证明采到后续 timed
launch。旧数据保留为 `legacy-unverified`，可用于复盘历史决策，但不得直接
进入新的 cost-model 标定集。新 profile summary 的静态身份包含
`physical_soc / compile_target / simulator_target / CANN / driver` 以及
`profile_protocol / single-launch scope / warmup / selected_op_count`；任一字段在
repeats 间变化都会使 reducer 失败。

2026-08-17 在 CANN 8.5.0 / 物理 910B4 上对 MSTX 做了三次最小探针：独立
`mstx.so` 的 `--application` 与 positional 启动、以及
`torch_npu.npu.mstx + current_stream` 均返回 `range_id=0`。因此 MSTX backend
在该服务器环境不可用；这不是 Greater kernel 失败。`msprof op` 在子进程失败时
仍返回状态 0，故退出码也不能作为成功证据。`greater-msprof-mstx-v1` 未产生任何
verified 数据，已由 `greater-msprof-single-launch-v2` 替代。没有采用
`launch-skip-before-match`，因为 CANN 8.5 文档明确其计数发生在 kernel-name
过滤之前，框架初始化算子会使序号脆弱。

新数据门禁还要求先 `source` 干净构建生成的 `experiment.env`：Greater 的
实际 CMake/host/kernel 构建输入必须与 build commit 一致；测试与证据脚本可在
tooling commit 中独立修复，避免无意义重编译。CMakeCache、物理卡/PCIe、
Toolkit/Ops/OPP、driver、安装目录与
完整 installed-OPP 文件集合/SHA256 任一不一致都会终止；实际加载的 case
wrapper 也固定路径与 SHA。执行前会清理并记录旧 CANN 7.0 package 路径。
硬件 profile 只接受 npu-smi 与 ACL 两侧都单设备可见的 910B 家族环境；
物理 B4 子型号仍以 `npu-smi` 为权威。旧版或未绑定构建的 `experiment.env`
不再降级为 verified 数据。

2026-08-17 period-tile commit `0c9e59a` 的五次 profile 将 FP16
middle-axis key11 从 `339.487885 us` 降到中位数 `149.660004 us`，
reverse key10 从 `346.549316 us` 降到 `150.339996 us`；key9 3000
control 从 `17.403481 us` 到 `17.820000 us`。这证明 period-tile 对该
layout class 有效，但官方五 case 为
`5.58 / 829.632 / 58.288 / 80.092 / 204.588 us`，总计
`1178.18 us`，劣于已记录的 `1151.773 us`。因此不得把
period-tile 宣称为命中隐藏 Case2，也不得以本次官方数据单独
归因中间多轮重构的其他 case 回退。

官方提交要求 kernel 保持单文件，后续架构收敛因而在同一
`greater.cpp` 内通过 policy/transport/executor 做逻辑分层，不拆分为新的
提交依赖。收敛第一步删除 key10/11 独立 row executor：
`batchRows=1` 、多行和尾 tile 共用一个
`ProcessPipelinedReusedInnerRunTiles`，同时把 materialized reuse 选择拉回
`ProcessInnerRunSegment` 这个唯一路由点。当时尚缺 CANN/device
证据；后续证据与剩余门禁记录如下。

2026-08-18 的 `core0/mte3r1/db1` production build 已在物理
Ascend910B4 上成功，实际加载的 OPP 来自隔离安装目录
`greater-910b-unified-period-r1-db1-20260818T014019Z-p9368`。FP16/FP32
的 middle-axis 两个操作数方向各执行 `20 warmup + 1000 iterations`，
四组均 `accuracy=pass`；这是 batchRows=1 统一 executor 的重复运行
正确性证据。其 `20.97--21.21 ms` 是 Python/ACLNN batched wall mean，
不是 kernel Task Duration；该日志也没有打印 tiling key，因而不单独
证明 key10/11 归因。完整 matrix 和 profile summary 仍需与这份
build identity 一起归档。

第二轮收敛将 continuous/materialized-scalar/general/flat-repeat/
unaligned-repeat 的重复 tile loop 折叠为一个编译期
`DenseTileLoader` policy mainloop，并集中单 block MTE2 参数、左右
LocalTensor pair 与 ordered compare 胶水。未修改 tiling data/key、UB 容量、
queue depth、DMA 顺序或 period-tile 主循环；kernel 从 2049 行降到
1993 行。本地 43 个非 NPU 测试、doctor、metadata 和 diff check
通过；此轮新 diff 仍需 CANN production build 与 device matrix。

第二轮的下一步把上述组件稳定为同一文件内的
`KernelPolicy -> InputTileIterator/InnerRunWorkIterator -> KernelGreater::Run
-> GreaterEpilogue`。`RunGreaterKey` 现在只完成一次
`KernelPolicy<Key>` 实例化、`Init` 和 `Run`；key 对应的 metadata、dense
loader、左右 side、mainloop 与 key10/11 pipeline 均集中在 policy，生产入口
只保留 `TILING_KEY_IS` 要求的十二个字面量选择点。`QueueInitPlan` 是 policy
与动态 tiling 的唯一资源交界，保持原有 self/other/output/Vector 的
`InitBuffer` 顺序，并保持 key2/3、key9 scalar side 不建输入 queue 以及
key10/11 的 `1/2/2`、`2/1/2` 深度/批行契约。

INNER_RUN 的 scheduler、routing 和 executor 之间不再传递六至七个独立
整数：iterator 产出 `InnerRunPeriodWork`，segment 路由形成
`InnerRunTileWork`，scalar MTE3 批处理使用 `ScalarBatchWork`。metadata 也由
`BroadcastMetadata`/`InnerRunMetadata` 一次装载，旧的字段镜像、loader 和
side getter 已删除。该变化刻意不修改 period 边界、segment/tail 长度、GM
基址递增、queue 生命周期和 DMA 参数。本地 43 个非 NPU 测试、doctor、
metadata 与 diff check 通过；CANN 8.5 五 dtype compile probe、production
build、完整 matrix 和同环境性能对照仍是合入/打包前门禁，本轮尚无新的
device correctness 或性能结论。完成上述显式结构后 kernel 为 1991 行，较
上一提交的 1993 行继续小幅下降；这不是性能指标，只用于防止架构层再次靠
复制代码膨胀。

2026-08-18 在不修改 C++ tiler、kernel、tiling key 或 public ABI 的前提下，
Host-only pattern reporter 增加 `BroadcastRun` layout IR 和保守成本模型。
它先右对齐 shape/effective stride、删除 size-1 轴，再仅在两侧分别满足
`stride=0` 广播连续或 `outerStride=innerStride*innerExtent` 物理连续时合并
相邻同状态 `VV/VB/BV` 轴。模型可以处理 raw rank 大于当前 C++ 上限的 shape，
但会同时明确标记 production Host 仍将其拒绝，不能把模型可表达性误记为
device correctness。

对 `2024x30x100` middle-axis 两个方向，当前模型保持 key11/key10，并得到
`VV|VB|VV` / `VV|BV|VV` 三个 run；从后两个 run 形成 3000 元素 period 时，
候选 `MATERIALIZED_PERIOD_OTHER/SELF` 的单 slot 保守 UB 估算分别为
`34176B`（3000 个 FP16 元素按 Vector 粒度补到 3072，并为不重叠的
Broadcast destination 保留第三个 input-sized TBuf），40 核 work-unit
从当前二维 row batch 的约 `202..203/core`
降为 `50..51/core`。源码级 API issue 估算从 `79000` 降为 `18216`；这只是
用于决定是否值得写实验 kernel，未包含真实指令展开、UB Copy 吞吐和同步
代价，不构成速度提升结论。scalar-strip 的 materialization 每 period 估算
需要 30 次展开，因 `materialization-too-fragmented` 被门禁拒绝，避免重新
包装已经失败的 key12/13 实验。

`scripts/report-greater-policy-suite.py` 固定输出主要 layout class 的完整 JSON
和一行一 probe 的 CSV。2026-08-18 已据此加入默认关闭的实验 key14/15：Host
只接受“连续侧等于完整输出、物化侧等于 periodCount 个连续 repeat、suffix
状态为 B...B,V...V、FP16/FP32、UB 与 issue 门槛同时通过”的 INNER_RUN。
Device 以完整 period 为 work unit，compact repeat 通过 CANN 二维 Broadcast
展开到独立 TBuf，再执行一次 Compare 和一次 MTE3；key0--11 的 fallback
保持不变。实现采用显式 C++ Policy/Iterator/Mainloop/Epilogue 模板，不采用
SegmentReduceGrad 式宏组合。CANN compile、完整 matrix 和同环境 A/B 尚未
执行，因此当前只称为实验实现，不记为性能提升。

首次 CANN 8.5/910B4 ON correctness 在
`(32,8,17) x (32,1,17)` 的第二个逻辑行起失败。根因不是 period offset，
而是 `Broadcast<T,2,0>` 的公开契约要求 `srcShape[1]` 数据跨度为 32B
整数倍；FP16 repeat=17/100 分别为 34B/200B，均不合法。Host/model 现已
增加 fail-closed 门禁，非对齐 repeat 回退 key10/11。该失败 candidate 不得
用于性能结论；后续先用 repeat=96 等合法布局验证 period 粒度本身，再决定
是否值得单独实现 padded-period。

非对齐支持随后被隔离为 key16/17，而没有放宽 key14/15 的 Broadcast 契约。
Host 令 `paddedRepeatLength=AlignUp(repeatLength, 256B/typeSize)`，并只在
`repeatFactor<=65535`、FP16/FP32、issue/并行度门禁和 64KiB 已知 UB 上界
同时满足时选择 padded policy。Device 用一条二维 MTE2 把连续侧从 packed
GM 行写入 padded UB pitch；compact 侧只搬一个有效 repeat，再以合法的 padded
`srcShape[1]` 做 Broadcast；Compare 覆盖完整 padded period，二维 MTE3 只把
每行有效 bool 字节压回连续 GM。UB tail 从不映射到 GM，因此不能用 padding
读取越界来换对齐。该实现当时仍需 CANN compile probe、ON 完整 matrix 和
OFF/ON `materialized-period` suite 验证。

上述门禁随后在 commit `2815c204df04bfda2911abee5274ed8df5d59ca9`
完成：物理 Ascend910B4 / CANN 8.5.0 上候选完整 matrix 通过 `410/410`，
正反序各 5 次中位数均命中预期 key。两个顺序 `ON/OFF` 比值的几何平均显示，
aligned other/self 分别下降 `74.892%/74.393%`（`3.983x/3.905x`），padded
other/self 分别下降 `30.128%/30.147%`（均约 `1.43x`），key9 control 综合
漂移为 `+0.705%`。共同决定是保留 key14--17；完整身份、流水归因和服务器
证据路径见 [`materialized-period-forward-reverse.md`](materialized-period-forward-reverse.md)。
这轮数据只属于 key14--17，不包含后续 key18/19，不能用于宣称
cross-scalar-period 已通过真机验证。

2026-08-18 新增默认关闭的 key18/19 cross-scalar-period 实验，目标是
`(M,R,1) <-> (1,R,N)` 这一仍停留在 key9 的严格 layout class，而不是恢复
已拒绝的 key12/13 逐批实现。Host 只接受单 segment FP16/FP32、scalar
`rowStep=1`、dense `rowStep=innerRunLength`、scalar 输入长度精确为
`periodCount*periodRows`、dense 输入长度精确为 `periodRows*innerRunLength` 的
布局；同时门禁二维 DMA block count、uint32 queue 大小、128KiB UB 和相对
key9 的每核源码级 issue。Device 按完整 `[R,N]` period 分核：dense period
每核只搬一次并常驻 UB，每个 outer period 只搬一次 packed scalar strip，逐行
执行 CompareScalar，并以一次二维 MTE3 写回。目标 `2024x30x100` 的 Host
模型从 key9 的 `60720/60720` 次 MTE2/MTE3 估算为 `2064/2024` 次；Compare
仍为 60720 次。`256x8x3000` 因 UB 门禁继续回退 key9。该实现当前只有本地
Host 模型、metadata 和 shell 静态证据，CANN compile、ON/OFF 完整 matrix、
正反序 profile 和 instruction trace 均未完成，不构成正确性或性能结论。

commit `34ce986c9e75b990bd7f0f8b5a9f7f113f4a04e3` 随后的同环境
OFF -> ON 五次中位数 A/B 完成了 key18/19 第一轮真机验证。self scalar
从 key9 `624.680 us` 降到 key18 `161.840 us`（`-74.092%`, `3.860x`），
other scalar 从 key9 `576.180 us` 降到 key19 `161.900 us`
（`-71.901%`, `3.559x`）。两方向 MTE2 active time 下降约 `96%`、MTE3
下降约 `81%`、Scalar 下降约 `74%`，Vector 基本不变，与“保留逐行
CompareScalar，只合并 period 级输入/输出生命周期”的设计一致。两个 long
key9 control 和 key17 control 均下降；最短 key9 control 回退 `4.912%`，仍在
预设约 5% 门槛内。共同决定是保留 key18/19 并进入干净官方打包；完整身份、
逐项数据与证据路径见
[`cross-scalar-period-ab.md`](cross-scalar-period-ab.md)。该结论仍不等于命中
隐藏 Case2，官方总分必须单独记录。

2026-08-19 官方提交 `5776180f6166` 的 Case2 为 `827.91 us`，与此前
`823.5765/829.632 us` 基本处于同一量级；与此同时 key14--19 的公开布局
probe 已有明显改善。这构成“Case2 长期未进入新增 Policy”的负面证据，但
尚不能证明它具体属于 key9、key4 或某种 dtype。第一轮 OJ 身份探针因此只
增加默认关闭的 `ASCEND_S9_GREATER_DIAGNOSTIC_INT32_KEY9_CORE_CAP`：Host 在
所有 Policy 决策完成后，仅当 dtype 为 INT32 且最终 tiling key 精确为 9 时
将 launch blockDim 限到指定值。它不修改 key、metadata、tileLength 或
Device executor；默认值 0 保持正式配置不变。首个候选使用 cap=4，目标是
通过 Case2 是否产生远超计时噪声的延迟变化验证 `INT32 -> key9`，不是获取
更好的成绩。未获得 OJ 结果前，不得把该假设记为已定位。

首轮探针 commit `7f114873e640` 将上述联合路径从最多 40 核限到 4 核；OJ
Case2 从 `827.91 us` 上升到 `7819.76 us`（`9.445x`），而 Case1/3/4/5
分别为 `3.86/55.49/74.77/195.71 us`，没有同量级扰动。由此确认隐藏
Case2 的 dtype 为 INT32、final key 为 9，且原路径接近随 40→4 核线性
缩放；这尚未区分 key9 内的 reused 与 per-row executor，也不证明 exact
INT32 Compare 本身就是主要瓶颈。第二轮将探针收窄为
`ASCEND_S9_GREATER_DIAGNOSTIC_INT32_KEY9_PER_ROW_CORE_CAP`：只有 period 恒为
单行，或 self/other rowStep 均非零，使 Device 在任意核数下必然执行
per-row leaf 时才限核。这样避免诊断本身通过改变 core rowCount 把 reused
布局切换到另一 executor。

第二轮 per-row 探针 OJ Case2 为 `829.368 us`，恢复到未限核基线；其余
Case1/3/4/5 为 `5.592/57.72/79.324/199.58 us`。因此 Case2 不属于上述
“任意分核下必然 per-row”类。结合首轮已确认的 INT32 key9，可继续推出
`innerRunPeriodRowCount > 1` 且至少一侧 period rowStep 为 0。但这仍不能
直接推出实际动态叶子：key9 按每个 period chunk 的 `tile.rowCount > 1`
选择 reused，改变 blockDim 会同时改变 core range、period 切分和叶子混合。
因此后续不再用限核识别 executor。统一的默认关闭选项
`ASCEND_S9_GREATER_DIAGNOSTIC_INT32_KEY9_REPEAT_LEAF` 在 blockDim、metadata、
partition 和分支判断全部不变的前提下，只把实际命中的 per-row、reused-self
或 reused-other executor 原地再执行一次；第二次写回相同确定性结果。三个
leaf 分别打包，哪个候选产生增量就证明真实执行包含哪个叶子；多个候选均有
增量则表示 Case2 是混合叶子。完整 matrix 是重复写回及 queue 生命周期安全
的必要门禁，未通过时不得提交 OJ。

Device 原地 leaf 探针随后给出了决定性结果。per-row 重复包的 OJ Case2 为
`830.46 us`，与同轮未扰动范围一致；reused-self 重复包则升到
`1528.62 us`，相对 `830.46 us` 增加 `698.16 us`（`1.841x`），其余四个
case 未出现同量级变化。因此隐藏链路已经收敛为
`INT32 -> key9 -> reused-self`；在 key9 的有序判断中，reused-self 命中后
立即返回，所以无需再用 reused-other 包重复证明不可达分支。若暂按
`T=F+R, T'=F+2R` 的加性模型，reused-self 整体 executor 约占原时延
`84.1%`；流水重叠会使这个比例只是近似，不能解释为某个单独 stage 的精确
占比。

下一轮默认关闭的诊断变量只把 key9 INT32 的 `ComputeExactInt32Vector`
从一次放大为四次。输入已经在 UB，输出仍只 enqueue/copy 一次，因此
blockDim、period/chunk、MTE2、MTE3 和 queue 生命周期不变；leaf amplification
与 compute amplification 在 CMake、构建脚本和 kernel static_assert 三层
强制互斥。若基线为 `T1=F+C`、候选为 `T4=F+4C`，则 exact compute 占比估算
为 `(T4/T1-1)/3`。正式解释 OJ 结果前还必须确认 INT32 key9 对象确实增大，
排除额外三次调用被 Bisheng 消除。

compute-only x4 包的静态审计确认只有 INT32 对象改变：对象从 leaf probe 的
`75240B` 增至 `79336B`，INT32 key9 符号从 `13408/13448B` 增至
`19444B`，其余 dtype 和 INT32 其他 key 均逐字节或逐符号大小不变。OJ
Case2 从未扰动的 `830.46 us` 增至 `2100.25 us`。按
`T1=F+C, T4=F+4C` 估算，单次 exact compute 为 `423.26 us`，占基线
`50.97%`，非 compute 部分约 `407.20 us`。因此 A（exact compare）与 B
（逐行搬运/queue/MTE3）都是一级问题；只完全消除 A 的理想上限也只有约
`2.04x`，不能单独接近 200us。

最后一个 branch dye 只在已经确认的 INT32 key9 reused-self leaf 内、且
`otherMode==INNER_RUN_SCALAR` 时把同一 executor 再执行一次。若 Case2 再次
升到 reused-self amplification 的约 1.5ms，说明 changing OTHER 是逐行
`GM GetValue + Duplicate`；若保持约 0.83ms，则在 Host metadata 只允许
scalar/contiguous 两种 mode 的契约下确认 OTHER contiguous，应转向 2D MTE2
与 batched MTE3。该染色不得与 compute x4 同时开启。

`otherMode==SCALAR` 染色包的 OJ Case2 为 `830.432 us`，相对未扰动
`830.460 us` 只变化 `-0.028 us`（`-0.003%`）；静态审计已确认条件代码
进入 INT32 key9，因此确认 changing OTHER 的 run 内模式为 CONTIGUOUS，而非
逐行 `GM GetValue + Duplicate`。但 CONTIGUOUS 不代表跨行地址变化：Host
`GetInnerRunTilingKey()` 明确把 `selfPeriodRowStep==0 &&
otherPeriodRowStep==0` 留在 key9，Device 又先检查 self step，故 both-reused
会伪装成 reused-self，并在循环中重复搬同一 OTHER、重复 exact compare，只有
输出地址变化。

最后一轮把已经完成使命的 scalar-mode 染色替换为
`reused-self-other-zero-step`：正常执行 reused-self 后，仅当
`otherRowStep==0` 再执行一次同一 executor。若 Case2 接近约 1.5ms，则新增
both-reused executor 应成为最高优先级；若保持约 0.83ms，则确认 OTHER 真正
逐行变化，进入 INT32 single-buffer 2D MTE2 / batched MTE3 设计。该判断完成后
停止黑盒染色。

一次诊断包的隔离官方验收在 kernel 启动前失败：CANN 报
`storage_limit=199MB`，低于允许的 `200MB`，错误发生在 `aclInit`，不属于
Greater correctness。提交控制器现将隔离 worktree 默认放到 `${TMPDIR:-/tmp}`，
最终 ZIP 和证据仍回写仓库 `submissions/`；同时默认关闭不影响来源/哈希审计
的大体积 compiler temps，并在构建前和官方 msprof 前分别要求 2GiB/1GiB
空间。需要汇编证据时仍可显式设置
`ASCEND_S9_SUBMISSION_SAVE_KERNEL_TEMPS=ON`。

`otherRowStep==0` 最终染色包的 OJ Case2 为 `829.58 us`，相对同轮
`830.46 us` 基线只变化 `-0.88 us`（`-0.106%`）；静态审计已确认条件代码
存在于 INT32 key9。由此排除 both-reused，最终锁定为
`INT32 -> key9 -> reused-self -> other CONTIGUOUS -> otherRowStep != 0`。
2026-08-19 在结论锁定后，CMake、Host/Kernel 构建参数、Device 重复执行、
compute amplification、打包参数及其单元测试中的主动探针全部删除；本节只保留
历史证据，不再提供可启用的诊断开关。下一轮正式设计记录在
[`int32-reused-period-tile-plan.md`](int32-reused-period-tile-plan.md)。

INT32 single-buffer period row batch 随后把本地 `reuse-self/reuse-other`
探针从约 `848 us` 降到约 `740 us`（固定 batch=2），动态 batch 覆盖完整
`periodRows=30` 后进一步降到约 `512 us`；六阶段 Max/EQ 精确比较又降到约
`271 us`。OJ 六阶段黄金包把 Case2 从约 `830 us` 稳定降到约 `445 us`，因此
截至 2026-08-20 仍以“动态 period row batch + 逐行六阶段 Max/EQ”为正确基线。

独立 FP16 `8 x 128` micro-probe 验证了普通 Compare/Select/Cast 的多行发射：
row-loop、repeat-stride、flat-count 均正确，simulator 的三类动态事件分别为
`8/8/8`、`1/1/1`、`1/1/1`。随后尝试把该思路迁移到 INT32 六阶段链，但
多-repeat `Compare<int32>` 的 packed mask 从第 2 行开始错误；调整 mask stride、
逐行消费 mask、交换左右 source 槽位均未改变 mismatch。操作级二分证明多-repeat
Max 本身双方向正确，故问题收敛到 INT32 Compare packed-mask 的生成/布局契约，
而不是 MTE、period cursor、rowPitch、Max 或 stride-zero source 槽位。

仅保留多行 Max 的候选虽正确，却在 `2024 x 30 x 100` probe 上把 Task 从黄金版
约 `271 us` 增至 `421--423 us`，Vector 从约 `169 us` 增至约 `294 us`。原因是
对齐后的 128 元素行含两个 64-element INT32 strip：黄金版每 batch 发射 `6R`
次 Vector API，而 Max-only 变为 `2 * (1 + 5R)`；`R=30` 时即从 180 增至
302 次，与 Vector 实测增幅吻合。因此正式代码撤掉整个
`INT32_MULTI_ROW_VECTOR` feature，恢复六阶段黄金路径；下一方向只在独立 probe
验证“UB 物化 reused rows 后按连续 flat count 发射”，通过 correctness、UB 和
至少 8% Task 门禁前不再进入 Greater 主路径。

独立 INT32 flat-materialization probe 随后通过上述门禁。物理 910B4 上，固定
`30 x 128`、warmup 20、1000 次独立 launch 的 row-loop 与 flat 版本均完全正确，
中位批量 wall mean 分别为 `5.1994 us` 与 `3.53677 us`，flat 在已经计入 30 次
reused-row GM->UB 物化后仍下降约 `31.98%`。simulator 进一步观察到动态事件从
`VMAX/VCMP/VSEL/VCONV = 30/60/60/30` 收敛为 `1/2/2/1`，同步事件从 315 降至
25，Vector active 从 `4.399658 us` 降至 `0.747757 us`，kernel span 从
`5.36 us` 降至 `2.099 us`。因此收益可归因于用普通 count API 消除逐行六阶段
发射，而不是手写 repeat stride、packed-mask ABI 或计时漂移。该结果只授权下一轮
default-OFF Greater A/B：复用输入在 UB 中物化成与 changing 相同的连续 batch，
调用一次既有六阶段 Max/EQ；不得复活已回退的 multi-repeat Compare。

2026-08-20 按该授权加入 default-OFF `INT32_FLAT_MATERIALIZATION` 候选。它只
作用于既有 INT32 key9 one-side-reused row batch，不增加 tiling key、不改变
queue depth，也不使用 repeat-stride 或手工同步。每批由普通 `DataCopyPad`
把复用行复制到 row-pitched UB，变化侧仍使用一条二维 MTE2；随后对
`currentRows * tileLength` 调用一次既有六阶段 Max/EQ，并由一条二维 MTE3
只写回每行 `validLength`。OFF 继续逐行执行黄金 executor。

Host UB 预算同步改为真实 flat 生命周期：两侧 batch 输入 queue、一个 batch
输出 queue、一个 INT32 maximum、两个 packed mask 和四个 half tensor。对于
`tileLength=128, batchRows=30`，模型占用 `81,600 B`；对于
`tileLength=4096`，192 KiB 平台预算只允许 batch 2。Host 模型 25/25 已通过，
并新增 period=31、core/period 尾部和 self/other 对称的大矩阵 case；目标机完整
correctness、compiler UB report 与同机 A/B 仍是保留该候选的前置门禁。

目标机完整 correctness 为 `420/420`，但 flat-materialization 性能门禁明确
失败。相对同一套 `int32-row-batch` probe 的六阶段黄金记录，reuse-other 从
`271.305 us` 退化到 `475.370 us`，reuse-self 从 `271.725 us` 退化到
`476.070 us`，两方向均约回退 75%。与此同时 Vector 从约 `168.8 us`
下降到 `22.245 us`、Scalar 从约 `162--163 us` 下降到约 `33 us`，证明一次
flat count 的确消除了逐行六阶段发射；但 30 次重复 GM->UB 复用行物化把 MTE2
从约 `57 us` 推高到约 `432--433 us`，Task 因而转为 MTE2 主导。MTE3 计数也
从约 `41 us` 上升到约 `103 us`，在没有 instruction trace 前不把该变化独立
归因为额外输出字节或某一种等待机制。

同轮 per-row control 为 `612.352 us`、dense control 为 `72.621 us`，与此前
`607.752 us`、`72.761 us` 接近，排除足以解释 75% 回退的整轮漂移。因此不再
重建 OFF 基线，正式拒绝“每个 batch 从 GM 重读复用行”的实现。下一轮若继续
flat count，只允许在独立 micro-probe 中验证“一次 GM load + disjoint UB
Broadcast/复制”；它必须同时保持 correctness、显著压低 MTE2 且超过 8% Task
门禁，才可再次进入 Greater 主路径。

后续独立 `int32_ub_broadcast_flat` probe 通过该门禁。物理 910B4、同次构建、
warmup 20、1000 次 launch 下，row-loop、repeated-GM flat、UB-Broadcast flat
分别为 `5.22550 us`、`2.67067 us`、`3.40536 us`，三者均零 mismatch；
UB-Broadcast 相对 row-loop 下降约 `34.83%`。单次 simulator trace 显示
MTE2 仅有两条 `MOV_OUT_TO_UB`（复用行一次、changing rectangle 一次），MTE3
仅一条 `MOV_UB_TO_OUT`；六阶段链仍为 `VMAX/VCMPV/VSEL/VCONV = 1/2/2/1`。
Scalar、MTE2、Vector、MTE3 active union 分别约为
`1.067/0.482/1.098/0.562 us`，kernel span `2.219 us`。Broadcast 内部产生
`MOVEV/MOVEMASK/VOR` 与 14 个 Vector barrier，但没有退化成 30 次 GM MTE2。

因此主路径移除 repeated-GM executor，并把实验身份重命名为 default-OFF
`INT32_UB_BROADCAST_FLAT`。新 executor 只扩大 changing/output queue 与 flat
compute scratch；复用 queue 始终保留单行，独立 TBuf 承载 Broadcast 结果。
Host UB 模型相应计入“单行复用输入 + changing flat + materialized flat + maximum
flat + output/mask/half scratch”：`tileLength=128, batchRows=30` 为 `82,112 B`，
`tileLength=4096` 在 192 KiB 下仍只选择 batch 2。完整目标机 correctness 和
正式 `int32-row-batch` profile 仍是进入 OJ 前的最终门禁。

目标机最终门禁全部通过。物理 910B4、CANN 8.5 的完整 correctness 为
`420/420`。同机五次 profile 中，reuse-other 从六阶段黄金版的 `271.305 us`
降至 `127.403 us`（`-53.04%`），reuse-self 从 `271.725 us` 降至
`126.563 us`（`-53.42%`）。对应 Scalar 从约 `162--163 us` 降至约
`27 us`，Vector 从约 `168.8 us` 降至约 `36.4 us`；MTE2 从约
`57 us` 上升至 `80--81 us`，MTE3 从约 `41 us` 上升至约 `51 us`。
这说明 UB Broadcast 的内部搬运并非免费，但一次 flat 六阶段发射消除的逐行
控制和 Vector issue 远大于新增成本。

同轮 per-row control 为 `620.712 us`，相对六阶段记录 `607.752 us` 回退
`2.13%`；dense control 为 `72.161 us`，相对 `72.761 us` 改善 `0.82%`，
均在 5% 门禁内。两方向 core spread 为 `6.8%/6.4%`。因此正式接受
`INT32_UB_BROADCAST_FLAT` 为当前 INT32 one-side-reused 冠军候选；下一步先做
干净官方包验证 OJ，不在该路径上叠加 double buffer、L2 或新同步变量。

官方 OJ 验证通过并将排名推进至第 16。六阶段上一最佳总分为
`776.5955 us`，UB-Broadcast 包为 `757.985 us`，总计改善 `18.6105 us`
（`-2.40%`）。Case2 从 `445.069 us` 降至 `429.299 us`，改善
`15.770 us`（`-3.54%`），约占总收益的 84.7%；Case1--5 分别为
`4.15/429.299/54.721/74.151/195.664 us`。这证明隐藏 Case2 确实触发了
该优化类，但本地 `2024 x 30 x 100` probe 的 `-53%` 不能外推到隐藏 shape。
当前更可能的差异是隐藏 layout 的 `tileLength/periodRowCount/minRowsPerCore`
限制了实际 batchRows，或只有部分 period/chunk 满足 one-side-reused fast-path
门槛；在拿到新的 Host policy 报告或可归因探针前，不把差距解释成 OJ 漂移。

为把上述假设变成可计算问题，新增与 C++ Host 公式逐项对照的 INT32 batch
coverage reporter。它同时输出四个独立上限（`periodRowCount`、
`minRowsPerCore`、`DataCopyPad.blockCount`、UB）、最终 batchRows、core/period
切分后的 fast/fallback 行覆盖、满 batch 行比例、平均实际 batch 和 slot 利用率。
Device 规则也被纳入：全局 batchRows 大于 1 并不保证所有 chunk 都走新路径；
core 边界产生的单行 period chunk 仍走普通 per-row leaf。

`2024 x 30 x 100` 本地冠军类的模型结果为 `tile=128`、`period=30`、
`minRowsPerCore=1518`、`UB cap=72`，故 period 是唯一 limiter，选择 batch 30；
fast-path 行覆盖 100%，满 batch 行比例约 98.42%，平均实际 batch 约 29.53。
192 KiB 下 UB cap 随 tile 增长迅速下降：tile `64/128/256/512/1024/2048/
3008/4096` 分别最多容纳 `144/72/35/17/8/4/2/2` 行。因此隐藏 Case2 若
run 较长（例如 tile 约 3008）会被硬限制为 batch 2，即使 period 和 core 行数
都很大；这已成为解释 OJ 仅改善 3.54% 的首要可检验假设，而非既定结论。

随后只针对上述假设做了一次默认关闭的 OJ 染色：INT32 key9、reused-self、
UB-Broadcast flat、`batchRowCount == 2`，并要求 period 与每核行数上限都大于
2，从而严格把 batch 2 归因为 UB。命中时完整 leaf 额外执行一次，不改变
blockDim、partition、key 或首次执行。提交包 SHA256 为
`cfecb04d0416bdb32bb8d22cba5bc7fe936ea6bfa15958c5ebac73eda62de90d`；包内
源码与提交 `81324ff` 一致，RUN 内嵌源码一致，INT32 `.text` 从黄金包的
`0xd09c` 增至 `0xdb54`，确认探针确实进入机器码而非被默认宏关闭。

OJ Case1--5 为 `4.28/430.078/55.101/73.681/195.454 us`，总计
`758.594 us`。相对黄金 UB-Broadcast 的
`4.15/429.299/54.721/74.151/195.664 us`，Case2 仅增加 `0.779 us`
（`+0.18%`），总计仅增加 `0.609 us`；其余 case 同时发生正负小幅漂移。
因此该探针明确未命中：隐藏 Case2 不是“period/core 允许更多行、但 UB 把
reused-self flat 的全局 batch 限制为 2”这一类，至少该类不占可观比例。
不能由此排除 period/core 自身限制为 2、batch 大于 2 或单行边界 fallback，
但不再为 Case2 优先开发“缩短 tile 以解除 UB batch-2 cap”。诊断开关、构建
透传和专用大 correctness case 随即全部移除，正式逻辑逐文件恢复至
`c6c9e9f` 的黄金 UB 版本；实验事实只留在本台账。后续不继续枚举 batch 3/4/8
染色，转入可解释的 planner 与 coverage 基础设施，详见
`dynamic-planner-transition.md`。

P0 coverage reporter 已从全局平均值扩展到 core → period chunk → run segment
三级证据树，且保持默认关闭详细树，不影响 960-shape sweep 的体积。每个 core
报告连续 row range、chunk/batch 直方图、fast/fallback、work units 与静态
MTE2/MTE3；每个 chunk 报告 period 坐标、三侧 offset、leaf 和实际 batch；
每个 segment 报告有效长度及 MTE2/Broadcast/six-stage/MTE3 调用数。模型对
core、chunk、segment 分区与调用量逐层做守恒断言，并输出
`coverage_exact`。`41 x 3 x 100` 的固定反例显示 40 核会产生 43 个 chunk：
39 个完整 period、4 个核边界 fragment（共 6 行），其中 2 行进入 fallback；
这说明 reporter 已能把“平均 fast ratio 98.37%”还原为确切的碎片位置。
`80 x 8 x 9001` 长 run 则分为 `4096/4096/809` 三个 segment，每段的静态
调用量回加与全局完全一致。此提交只新增模型、CLI/CSV 字段和回归测试，未改
Host tiling、tiling data、key 或 device kernel。

服务器在提交 `01ab43b` 上复现了公开代理 layout 的完整详细报告，数值与本地
模型一致。对应结论图与可复用说明已固化为
[`int32-p0-core-period-coverage.md`](int32-p0-core-period-coverage.md) 和
[`assets/int32-p0-core-period-coverage.svg`](assets/int32-p0-core-period-coverage.svg)。
该图明确区分“960 行属于 boundary fragment”与“0 行进入 fallback”，并把
period 对齐的静态收益上限固定为 32/2056，即 1.56%；因此不为此代理 layout
优先实现 P1 partition mutation，转入 P2 layout-suite/shadow planner。

P2 shadow planner 首轮只读实现完成。默认 suite 枚举 1152 个两侧对称 layout，
其中 960 个属于 INT32 key9 one-side-reused scope，共生成 25414 个有限合法
候选；完整候选写 CSV，JSON 只保留 current 与 Pareto，避免约 40 MB 的重复
证据。82 个 layout 的当前 policy 在未加权成本向量上被严格支配，self/other
各 41 个。公开 `2024 x 30 x 100` 仍为 Pareto，说明模型没有因偏好小 tile
否定现有冠军。最干净的新校准点为 `80 x 8 x 9001`：当前 UB-flat
`tile4096/batch2` 与 shadow `tile2048/batch4` 的 MTE2 calls 同为 1200，后者
MTE3 与 six-stage chains 从 960 降至 800（-16.67%），峰值 UB 从 190464 B
降至 182272 B，且 core spread 均为 0。该结论只用于选择设备 A/B，不是性能
声明；生产 tiling 与 kernel 未修改。详细边界、字段和止损门禁见
[`int32-shadow-layout-suite.md`](int32-shadow-layout-suite.md)。

首版默认 suite 在服务器表现为长时间无输出，用户中断栈停在逐 batch 循环；
这不是 NPU 卡死，而是 Host Python 对每个候选按真实 chunk 行数反复模拟。
报告器现改为每核 period-chunk 尺寸直方图与 `divmod` 闭式 batch 计数，并默认
每 100 个 layout 输出进度。500 组随机 core 子区间验证直方图与原 mixed-radix
cursor 精确枚举等价；完整 1152-layout 结果的 960 eligible、25414 candidates、
82 dominated 和全部风险计数保持不变，本地运行时间约 3.7 秒。该修复仍只影响
分析基础设施，不修改生产 Host/Kernel。

P2 的第一个设备校准点固定为 `80 x 8 x 9001` 两个 operand 方向，只比较
生产 `tile4096/batch2` 与候选 `tile2048/batch4`。新增默认 0 的 Host-only
tile cap；它只作用于 INT32、contiguous/contiguous、恰好一侧跨行复用的
INNER_RUN，batch 仍由现有 UB planner 自动推导。Device key、executor、tiling
ABI、同步与计算链均不变。A/B 强制同 commit/hardware/toolchain、key9、40 AIV、
5 次中位数；两个目标都至少下降 8%、两个 `2024x30x100` control 回退不超过
5%、core spread 不超过 20% 才进入反序复验。详见
[`int32-tile-batch-calibration.md`](int32-tile-batch-calibration.md)。

上述正序设备 A/B 已完成并触发止损。`tile2048/batch4` 相对生产
`tile4096/batch2`，reuse-other Task 从 `51.841038 us` 降至
`48.080963 us`（`-7.253%`），reuse-self 从 `51.541031 us` 降至
`48.840977 us`（`-5.239%`）；两个 `2024x30x100` control 的变化为
`0.000%/+0.144%`，目标 core spread 为 `9.11%/9.66%`。两个方向都低于预先
固定的 8% 保留门槛，故 `retain_int32_tile_batch=false`，不做反序复验，不试
`1024x8`，不新增生产 Policy。

该结果同时给 shadow model 提供了关键校准：six-stage chains 的静态
`-16.67%` 准确对应设备 Vector active `-17.20%`，但总 Task 仅兑现其中约
三至四成。候选把 segment 从 3 增至 5、总 GM 字节保持不变，MTE2 active
反而增加 `1.93%/2.63%`，MTE3 仅下降 `3.26%/0.10%`。因此“调用数 Pareto
严格支配”不是“设备时延严格支配”；今后的 shadow candidate 必须同时展示
segment inflation 与 transfer bytes，且设备证据未过门禁时不得自动生成
tiling key、executor 或动态选择规则。证据 controller 为
`/cache/ma-user/ascend-s9-naive-ops/profiles/greater/controllers/int32-tile-batch-20260822T082331Z-p58100`。

第一次 Host 流水线重构因保留全部旧逻辑又增加五层脚手架，使
`op_host/greater.cpp` 从 1573 增至 1674 行，已判定偏离“消除代码债务”的目标。
修正版删除 `ScheduleFacts`、结构源码测试和独立架构说明，只保留
`BroadcastAnalysis`、`TargetInfo` 与唯一 `SelectedPlan`；tile、segment、key 和
blockDim 在一个 `BuildSelectedPlan` 中完成，backend 只序列化结果。生产 Host
文件现为 1556 行，比黄金版少 17 行；ABI、Device 和选择公式未改。CANN 8.5
compile/build 与完整设备 correctness 仍是等价性门禁，未通过前不声明性能不变。

第二个小步消除了 `BroadcastAnalysis` 与 `SelectedPlan` 各持有一份完整
`GreaterTilingData` 的双重所有权。语义分析现在直接填充最终 plan 唯一拥有的
兼容 payload，调度阶段只在该对象上补充 tile、segment、key 和 blockDim，未再
复制或重置整份 ABI。字段消费者审计同时确认 Device 已按 key 将公共物理 ABI
装载为 `BroadcastMetadata`、`InnerRunMetadata` 和
`MaterializedPeriodMetadata`；因此本轮不冒险引入 union 或改变字段布局。下一步
只有在正式 CANN build/correctness 证明 Host 等价后，才考虑让 queue plan 也只
读取 key-specific metadata。函数签名与短调用同步压紧，但没有新增框架类型。

随后完成纯命名收敛。生产 Host、Kernel 与 compile probe 不再出现
`ASCEND_S9_GREATER_*`、`GREATER_MAX_*` 或 `GreaterTiling*`：编译开关统一为
`CONFIG_*`，内部选择统一为 `USE_*`，共享契约改为 `BroadcastKey` 与
`BroadcastTiling`。ABI 字段按单位和角色缩短，例如 `totalElements`、
`runElements`、`periodRows`、`tileElements`、`segmentCount` 和 `batchRows`；Device
组件同时收敛为 `device::Kernel`、`CompareCompute`、`OutputEpilogue`、
`MetadataKind`、`LoaderKind` 与 `PipelineKind`。字段类型、顺序、数组长度及 18 个
key 数值经脚本逐项确认未变。旧的比赛式 CMake cache 名只留在仓库顶层兼容
边界，保证历史实验命令仍可复现，不再渗入 op_host/op_kernel 源码。

第三轮结构收敛把“语义、物理计划、资源、数据布局变换、计算”分成了可检查的
边界，但仍在编译期静态融合，不引入运行时虚函数或新的 tiling key。Host 的
`LayoutIR` 唯一拥有规范化广播 metadata，`LowerLayout` 只把它降低为既有
`BroadcastTiling + key + blockDim` 设备契约；18 个 key 的 Device 映射改为显式
`PolicySpec`，不再由嵌套三元表达式反推 backend 行为。`ResourcePlan` 统一决定
queue 行数、compute 元素数和 materializer 容量，`InputMaterializer` 独占 reused-row
的 UB 展开，`CompareCompute` 只接收连续 tensor，不再知道输入如何物化。

INT32 single-buffer 的 row-wise 与 UB-flat executor 合并为同一 transport mainloop，
只由编译期 `MaterializeKind` 选择 compute 视图；可能含 scalar changing input 的
batch-1 通用 leaf 和 double-buffer pipeline 刻意保持独立，避免扩大行为变化。
同时删除所有 dtype policy 都不会实例化的 exact-scalar 死分支。Host/Kernel 合计由
3961 行降至 3891 行，净减 70 行。23 个 tiling ABI 字段的类型与顺序、18 个 key
数值和 policy 映射、`InitBuffer` 资源顺序均保持不变；本地 85 项模型/证据测试、
policy suite、脚本语法和 diff 门禁通过。由于组件边界变化仍可能影响 Bisheng
内联与对象布局，只有完成 CANN 8.5 五 dtype compile probe、正式构建、完整设备
correctness 与同环境 profile 后，才能声明生成代码和性能等价。

FP32 key0 的 4096-element depth-2 queue 实验已在同一 CANN 8.5 /
Ascend 910B4 session 上完成并拒绝。相对 4096 single-buffer，80/160-tile
proxy 分别变化 `-2.16%/-6.41%`，两个大尺寸只变化
`-1.58%/-0.76%`，单 tile 尾部回退 `+1.73%`，key1 control 为
`-3.24%`。候选未达预先固定的 8% 门槛，不做 OJ，不继续 8192
double-buffer。生产恢复 4096 single-buffer；仅保留 UB 预算模型作为
planner 证据，移除未命中的 Device/CMake 实验分支。

INT32 reused-row 的跨 batch UB 物化复用实验在设备 correctness 阶段即被拒绝。
`(80,8,9001) > (80,1,9001)` 的 reuse-other 校准用例出现 7606 个错误，
首个位置为 `[0,3,3588]`；`batchRows=2`，故首错位于第二个 batch、首个
4096-element segment 内，排除了尾 segment 与 period/core 边界。该变化唯一
删除了每个 batch 前的 UB Broadcast，因此只能确认当前 queue/Vector 依赖下
物化结果不能无条件跨 batch 常驻，不能把原因夸大为某一种确定的硬件覆盖或
compiler alias。公开 Case2 代理本来每个 chunk 只有一个 batch，静态可省调用为
0；不为零预期收益引入 `PipeBarrier` 或手动 flag。未运行 profile/OJ，实验开关、
Device 分支及临时 reporter 字段全部移除，恢复每 batch 物化的黄金实现。

INT32 compact-period micro-probe 随后在独立 CANN 8.5 / Ascend 910B1
环境触发 correctness 止损。逐行 `128` 元素对齐基线对全部 `3000` 个逻辑
输出为 `mismatches=0`；把 `30 x 100` period 只在整批末尾补到 `3008`
元素后，高阶 Broadcast 版本出现 `900` 个错误，首错为线性元素 `96`。该边界
与非 32B 对齐的 `400B` inner row 一致，但只能据此确认该 Broadcast 布局不受
当前 API/codegen 组合支持，不能断言具体内部舍入规则。作为可行性复核，逐行
`Adds` 显式物化版本在 stream 同步返回 ACL `507035`；奇数行起点为 `400B`
偏移、仅 16B 对齐，与设备异常相符。两种候选都未通过 correctness，未运行
warm profile/OJ，不进入生产 Greater。probe 中无歧义的 `AlignUp` 调用改为显式
整数对齐表达式，以兼容 910B1 的 BiSheng overload lookup；该变化不影响生产
Host/Kernel。

INT32 tile×batch 在新增长 period 校准后重新进入生产候选。Ascend910B1 的
`40×30×4097` 两方向三次中位数中，旧 `4096×2` 为 `39.860/39.920 us`，
`2048×4` 为 `35.980/36.160 us`（`-9.73%/-9.42%`）；`1024×8` 回退到
`41.300/41.700 us`，`512×15` 回退到 `44.740/44.920 us`。同一 2048 点在
`80×8×9001` 交叉筛查中仍为正收益，并与此前 Ascend910B4 的
`-7.25%/-5.24%` 同向。生产 planner 不按 shape 硬编码：它比较当前与 2048
候选的 blockDim、实际 UB batch，只有候选 batch 至少为 4 且严格增大时缩短
tile；batch-1/core-limited 布局继续保留旧 tile。未增加 key、Device 代码、ABI
或同步，完整 CANN build/correctness 与生产配置 profile 仍是最终门禁。

上述生产门禁现已完成。默认覆盖值 0 的正式 CANN 8.5 构建成功并通过
`422/422` 完整设备矩阵；`40×30×4097` 两方向三次中位数为
`34.660/35.700 us`，相对同机旧 `4096×2` 约下降 `13.05%/10.57%`；
`80×8×9001` 为 `36.960/37.920 us`，短 run `2024×30×100` control 为
`89.660/89.420 us`，与旧计划参考 `89.220/90.160 us` 一致。正式保留该
cost-aware Host planner；显式 4096 继续作为可复现回退，Device 与 ABI 不变。

严格 2048 planner 的隐藏 Case2 染色随后给出阴性结果。commit `800deaa`
只在 INT32 key9、reused-self、changing side contiguous、`tileElements=2048`
且 `batchRows>=4` 时把同一完整 executor 再执行一次；blockDim、partition、
queue 与地址均未改变。OJ 为 `5.48/445.648/58.52/77.98/205.1 us`，总计
`792.728 us`；相对最近可比的 4096 正式包，Case2 和总分都只增加约
`3.3 us`，远低于完整 leaf 被实质覆盖时应有的放大量，也处于已知 OJ 波动内。
因此隐藏 Case2 主体不进入 2048、batch>=4 的 medium/long-run 分流；本地
`4097/9001` 正收益不能作为继续扩大该 policy 的依据。下一轮只验证 4096、
`runElements<=256`、`batchRows>=8` 的 short-inner 9A 区域，不再保留旧探针。

首版 short-inner 染色 commit `733893e` 的谓词随后经 Host lowering 复核判定为
不可达：它同时要求 `tileElements==4096` 与 `runElements<=256`，但 INNER_RUN
实际先计算 `tileElements=AlignUp(min(runElements, 4096), 64)`，短 run 的 tile
至多为 256。该包 OJ 为 `5.34/443.24/60.248/79.208/205.1 us`，总计
`793.136 us`，只能作为当前黄金路径的重复测量，不能用于排除 9A。修正版删除
错误的 tile 等值条件，改用 `runElements<=256 && segmentCount==1 &&
batchRows>=8`；显式 4096 cap 只作为与已接受生产包一致的 Host 配置，不再误作
Device 短 run 的实际 tile 长度。

修正版 short-batch 染色 commit `8cf7b7d` 的第 55 次 OJ 提交给出阴性结果：
`5.372/443.36/58.048/78.184/203.704 us`，总计 `788.668 us`。提交包
`greater-20260826T125649Z-8cf7b7d9219f.zip` 的 SHA256 为
`b8b33729adfd1bd5085644835a3878ec745ca397e847592da3ae74f80660d0c5`；ZIP CRC、
包内源码与 commit、RUN 内嵌 kernel 三方一致，五个 dtype binary 齐全，实际编译
选项为 `CONFIG_INT32_MAX_EQ=1`、`CONFIG_INT32_UB_BROADCAST=1` 和
`CONFIG_INT32_SHORT_BATCH_PROBE=1`。该探针仅在 INT32 exact key9、reused-self、
changing side contiguous 且变化、`runElements<=256`、单 segment、`batchRows>=8`
时把同一完整 executor 再执行一次；Case2 仍处于同轮约 `442--446 us` 的正常区间，
未出现完整 leaf 被重复时应有的放大。因此隐藏 Case2 主体不进入该 short-batch
交集。该结论只排除完整交集，不能继续外推某个 planner leaf。下一轮改做粗粒度
routing census：只限定 INT32 exact 的逻辑 key9，在输入已进入 UB、输出尚未 EnQue
时把同一 Vector exact chain 共执行 50 次；MTE2、MTE3、queue、tiling、blockDim 和
partition 均不变。若命中，再依次二分 `runElements<=256`、reused side，最后才分析
batch/period；若整个 key9 仍不动，则离开 key9 检查 INT32 dense/GENERAL 或其他
dtype。此前相同源码包两次五 case 全部 Run failed、随后同阶段提交又正常出分的
记录按 OJ 判题链异常处理，不纳入性能归因。

粗粒度 key9 compute census 在 B4 correctness 阶段被否决，未提交 OJ。把所有
INT32 逻辑 key9 的 exact chain 重复 50 次后，`(40,30,4097)` medium reuse
出现 9891 个 mismatch；增加 `PIPE_V` barrier 仍不能修复。因此重复同一 UB
compute 不能仅凭逻辑 key9 视为安全，原因也不能简化成 Vector 指令乱序。commit
`f009fe2` 只保留为失败实验身份，禁止用于打包。探针重新收紧到 Host 已证明的
9A leaf：reused-self、changing other contiguous 且变化、`runElements<=256`、
单 segment、`batchRows>=8`，并且仍只重复 Vector exact chain，不重复 transport。

精确 9A 版本的 B4 单 launch profile 与 correctness 校准通过：short reused-self
从 `126.423 us` 增至 `1175.283 us`（`9.30x`），Vector 从 `36.422 us` 增至
`1045.638 us`；short reused-other 为 `126.203 -> 126.083 us`，medium
reused-self 为 `51.761 -> 52.321 us`，long reused-self 为
`51.821 -> 52.601 us`，FP16 key17 control 为 `104.262 -> 106.742 us`。
四个关键 INT32 shape correctness 均通过。这证明 50 次 Vector 计算未被 compiler
消除，且当前谓词能隔离目标方向；正式 OJ 仍待执行，阴性结果只能判定该 9A leaf
未覆盖或占比很小，不能继续外推整个 key9。

第 56 次 OJ 随后确认精确 9A leaf 未命中隐藏 Case2：结果为
`5.624/445.896/56.736/79.808/203.148 us`，总计 `791.212 us`。本地同一谓词会
把 short reused-self 从 `126.423 us` 放大到 `1175.283 us`，而 OJ Case2 仍在
近期 `442--446 us` 区间，因此不是“放大量不足”，而是该 leaf 在隐藏 Case2 中
没有实质覆盖。至此停止 short-run、batch、period 和 persistent-period 的 OJ
染色；9A probe 的 CMake、Device 与打包开关全部移除，恢复只含已接受优化的生产
构建。下一阶段只研究对所有 INT32 exact shape 都成立的计算 lowering，候选必须
先在独立 micro-probe 证明语义与 Vector 指令收益，再进入 Greater 主路径。

第 57 次 OJ 使用 commit `3f2eb48` 的 9B route-delay 包，结果为
`5.280/465.804/58.760/79.128/204.092 us`，总计 `813.064 us`。相对最近两次
无探针 Case2 的 `445.896 us` 和 `443.360 us`，分别增加 `19.908 us` 和
`22.444 us`；B4 上同一 1000 cycle-counter-unit selector 对非 9A key9 的校准
增量为 `18.58--21.24 us`。其余四个 OJ case 仅有约 `-0.7--+2.1 us` 波动，
因此这是一次干净的 Case2 命中，而不是全局频率或 runner 漂移。提交 ZIP 为
`greater-20260826T163045Z-3f2eb48cc557.zip`，SHA-256 为
`3ddcfa6a35bf62b2e3bea32ead6470c2ede16ea76b598f3878410600b1b83005`。

结合此前已经隔离的 operand 身份，隐藏 Case2 现在可高置信度描述为：INT32
logical key9、reused-self、other contiguous 且 `otherRowStep != 0`，并处在 9A
补集，即 `runElements <= 256`、`segmentCount == 1`、`batchRows >= 8` 三项中
至少一项不成立。9A 阴性与 9B 阳性共同说明错误在于过早把 reused-self 收窄为
short leaf，而不是 key9/reused-self 总方向错误。到此终止 key9 的 OJ 路由染色，
不再拆 medium、long 或 scalar 子类；`3f2eb48` 及 9B delay 只保留为诊断证据，
生产基线继续使用已移除 9A/9B probe 的 `ffe6010`。

下一阶段只提交真实性能优化，覆盖完整的非 9A reused-self 区域。优先顺序为：
先减少 INT32 Max/EQ flat compute 的有效 Vector chain，再处理多 segment/小 batch
下的重复 chain，最后处理每 segment 的 MTE/queue 固定开销。第一个 micro-probe
验证 `a > b <=> max(a, b) != b` 的单 EQ mask lowering，以极值、跨符号、相等值
和随机 INT32 正确性为前置门槛；没有公开 B4 Vector/Task 收益就不得提交 OJ。

后续 Host 已把旧 logical key9 的 reused-self 区域细分为 physical key
20/21/22/23/25/27，但旧 9B 阳性不能自动证明隐藏 Case2 当前进入其中哪一个；
源码审计还确认 single-segment double-buffer 条件满足时 key10 仍然可达。最终方案
不再使用六个约 20 us 的独立 delay 包，而用三个编译期 bitmask 正交放大：
A={9,21,23,27}、B={20,21,25,27}、C={22,23,25,27}。匹配的 exact INT32
executor 在同一 Init 后总共 Run 三次，只用于得到显著 yes/no 信号，不将倍率解释
为线性成本。A/B/C 的 `000` 才提交预先打好的 D={10}；D 也阴性时先修复候选集或
可观测性。mask 0 为编译期删除重复分支的基线。CMake、build identity、
PACKAGE_INFO 和打包矩阵全部绑定 mask，批量脚本显式传
`--int32-tile-elements 0`，避免旧默认 10752 改变 12160-capable auto planner。
每个非零 mask 都必须通过 `--large` correctness，覆盖 long/multisegment、compact、
resident、pipeline-width 与 cross-outer；任何 mismatch/hang 都否决完整 repeat
机制。census 只确认最终 executor family，不确认 key 内 fast leaf 覆盖率。完整
协议见 `current-physical-key-oj-probes.md`，当前尚无 OJ 结果。

## 回退实验、异常与猜想

- v6 曾因提交包内嵌旧 kernel/source 而产生无法归因的结果；数字保留在
  `results/greater/v6-scalar-inner-run/`，不得用于性能结论。这是强制做三方
  一致性检查的直接原因。
- v7 的 `760x8193` core spread 约 78.5%，与 8192 仅多 760 元素却明显变慢；
  当前解释是 full/tail 分核，新的反例与 row 调度针对这个原因。
- v7 的 40x3072/80x3072 满 40 核有回退，core cap 是待验证假设，不应提前
  固定为 14 或 27。
- 3000 FP16 的 MTE3 占比约 52%，3072 control 约 40%；二维搬出是合理假设，
  但 ratio 下降本身不代表 Task 下降。
- double buffer 不做全局 `BUFFER_NUM=2`。key 9 对 key 10/11 的单变量 A/B
  已满足“middle-axis 两方向同时下降、scalar r8 三个 control 最大回退不
  超过 3%”的门槛；决定保留路径局部实现并进入官方 suite。固定 A 后 B 的
  顺序使 control 中位数出现 `-3.53%/-0.47%/-0.54%` 漂移，故同时记录最
  保守归一化改善约 `16.56%`，不把全部原始降幅直接归因于代码。

## 公开一手灵感

- PyTorch [`TensorIterator.cpp`](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/TensorIterator.cpp)：只借鉴维合并、stride 与广播分类的思想；
- PyTorch [`OffsetCalculator.cuh`](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/cuda/detail/OffsetCalculator.cuh)：用于比较“逐元素线性索引反解”与“tile
  左上角一次寻址 + stride 递增”的代价；
- NVIDIA [CUTLASS](https://github.com/NVIDIA/cutlass) / [CCCL](https://github.com/NVIDIA/cccl)：借鉴以完整工作组/实际工作量为调度单位；
- [Triton-Ascend tutorials](https://github.com/triton-lang/triton-ascend/tree/main/python/tutorials)：借鉴 tile、mask、尾部和编译结果观察方法；
- 华为 Ascend C [`DataCopyPad` API](https://www.hiascend.com/document/detail/zh/canncommercial/800/apiref/ascendcopapi/atlasascendc_api_07_0265.html)：硬件参数单位和合法范围的权威来源。

这些来源只提供算法与验证思路；AscendC API、同步和 UB 结论只以当前 CANN
8.5.0 编译器与华为文档为准。
