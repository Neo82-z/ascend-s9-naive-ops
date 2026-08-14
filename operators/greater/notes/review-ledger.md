# Greater 两阶段结对审查台账

最后更新：2026-08-14；本轮审查起点为 `c2c4150`，本文件随实验
提交一起保存，不在文档中嵌入会因 amend 改变的“当前提交哈希”。

本文件只记录可复盘的契约、证据、决定和未决风险。原始构建、正确性、
profile 与 trace 保存在 Git 忽略的
`profiles/greater/review-input/<variant>/`；没有真机证据的结论不得写成
“已经提速”或“已经通过”。当前可引用的已验证性能基线仍是 v7：五个官方
case 全正确，总耗时 `1214.14 us`。

## 当前结论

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
- 已增加默认关闭的路径局部 double-buffer A/B：key 10 表示 self 常驻单
  slot、other/output 双 slot，key 11 表示其对称布局。Host 只为 FP16/FP32、
  单 segment、两侧 run 内连续、恰好一侧跨行复用、period 与每核行数至少
  4 且静态 UB 不超过 128KiB 的形态选择它；其他形态继续使用 key 9。
  这只是待真机验证的候选，尚无提速结论。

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
- period 内第 `r` 行地址等于 `periodBase + r * step`，跨 period 必须重新做
  ND offset。

证据：host 模型对 rank 0..4 小 shape 穷举 period 地址，对 rank-8 和固定
seed 随机广播检查覆盖；`periodCount>1 x segments>1` 有独立回归。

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
- `GetPeriodChunkRowCount` / `ProcessInnerRunPeriodChunk`：在 period 边界切
  chunk，每个 chunk 只做一次两侧 ND offset，并在核内处理全部 segment；
- `ProcessInnerRunSegment`：只选择 CompareScalar、输入复用或逐行队列策略，
  不再参与核分工与 period 切分。

证明边界：blockDim 由 Host 限制为 `<= innerRunRowCount`，故不会产生空核；
所有 block 行数最多差 1；segment 循环完整覆盖 `[0, innerRunLength)`；各行
输出区间天然互斥。15 个 Host 模型测试中包含整理前后
block/chunk/segment 映射的逐项比较，用于固定当前重构不改变调度映射。

### Device / 两种 scalar-inner-run 分支

契约：FP16/FP32 使用 `CompareScalar`，标量侧不建输入队列；连续侧仍通过
TQue 表达 MTE2 -> Vector 依赖。外层 step 为 0 时连续输入可跨多行复用；
否则逐行搬入。BF16/INT8/INT32 保持通用输入展开或精确 Vector fallback。

未决：多行循环连续复用 mask/select TBuf 的 Vector hazard 依赖
`--cce-auto-sync` 生成的同步；必须从 save-temp/instruction trace 检查，不能
仅凭源码推断已流水化。

### Device / `ProcessBatchedMte3ScalarRows` 与 `CopyOutRows`

契约：`CanUseBatchedMte3FastPath` 只在 batch row count 大于 1、单 segment、
且 `validLength==innerRunLength` 时放行。每批最多 8 行，结果写入同一 VECOUT
tensor 的 `tileLength` 字节 row slot，EnQue 后一次二维 MTE3 写到紧密连续
GM；任一条件不满足都立即回到单行 `CopyOut` 稳定路径。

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

1. 从选择 r8 为默认值后的 clean commit 重新生成 CANN 8.5.0 package，保存
   compiler temp、UB report、RUN/安装文件 SHA256 和实际加载路径。
2. clean r8 package 再跑完整 matrix 加 `--large`；`(3,1,9001)` 反例和
   `(1,16385)` shape alias 必须通过。
3. 最终候选五个官方 case 都正确，总耗时以低于 `1214.14 us` 为目标。

## 工具链与证据链

固定执行顺序：v7 干净基线；core0/core40 r1；core14/27/40 r1；选 core；
该 core 的 r1/r4/r8。每个性能点独立 profile 5 次，脚本逐次保存原始
`PipeUtilization.csv`/`OpBasicInfo.csv` 和日志，再按字段取中位数。

相关脚本：

- `scripts/build-greater-experiment.sh`：独立 build/install、源码 patch、
  CMakeCache、构建/安装日志、RUN 与安装文件 SHA256、npu-smi（含 AICore
  频率查询）、compiler temp；
- `scripts/test-greater-matrix.sh`：完整 correctness 及实际加载 op-api 路径；
- `scripts/profile-greater-case2.sh`：5 次 raw profile、中位数 summary、实际
  op-api 与 kernel 名；
- `scripts/evaluate-greater-experiments.py`：balance/core/MTE3 接受条件；
- `scripts/trace-greater-experiment.sh`：关键候选的 simulator instruction trace。
- `scripts/run-greater-official-suite.sh`：不改 organizer runner，依次保存五个
  case 的 accuracy/performance 日志并汇总官方 `time_use`。

`ASCEND_CUSTOM_OPP_PATH` 在 source 候选 set_env 前清空，之后强制设为唯一
candidate vendor 路径；Python 明确 `ctypes.CDLL` 该 candidate 的
`libcust_opapi.so`，脚本再比对运行日志中的真实路径。仅设置环境变量仍不能
证明 kernel 对应源码，所以 RUN、安装文件、dirty patch 和 compiler temp
必须一起保留。安装后若 package 暴露 source，构建脚本会做 basename+byte
comparison；没有暴露 source 时只标记证据缺口，不能据此宣称内嵌源码已匹配。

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
- double buffer 不做全局 `BUFFER_NUM=2`。当前实现以构建开关做 key 9 对
  key 10/11 的单变量 A/B；middle-axis 两方向必须同时下降，scalar r8 三个
  control 最大回退不超过 3%，再进入官方 suite。

## 公开一手灵感

- PyTorch [`TensorIterator.cpp`](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/TensorIterator.cpp)：只借鉴维合并、stride 与广播分类的思想；
- PyTorch [`OffsetCalculator.cuh`](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/cuda/detail/OffsetCalculator.cuh)：用于比较“逐元素线性索引反解”与“tile
  左上角一次寻址 + stride 递增”的代价；
- NVIDIA [CUTLASS](https://github.com/NVIDIA/cutlass) / [CCCL](https://github.com/NVIDIA/cccl)：借鉴以完整工作组/实际工作量为调度单位；
- [Triton-Ascend tutorials](https://github.com/triton-lang/triton-ascend/tree/main/python/tutorials)：借鉴 tile、mask、尾部和编译结果观察方法；
- 华为 Ascend C [`DataCopyPad` API](https://www.hiascend.com/document/detail/zh/canncommercial/800/apiref/ascendcopapi/atlasascendc_api_07_0265.html)：硬件参数单位和合法范围的权威来源。

这些来源只提供算法与验证思路；AscendC API、同步和 UB 结论只以当前 CANN
8.5.0 编译器与华为文档为准。
