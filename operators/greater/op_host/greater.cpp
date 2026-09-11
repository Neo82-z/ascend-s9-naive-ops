#include <algorithm>
#include <cstdint>
#include <limits>

#include "greater_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#ifndef CONFIG_CORE_CAP
#define CONFIG_CORE_CAP 0
#endif
#ifndef CONFIG_KEY10_CURRENT_ZERO
#define CONFIG_KEY10_CURRENT_ZERO 0
#endif
#if CONFIG_KEY10_CURRENT_ZERO == 2
#include "key10_current_zero_plan.h"
#endif
#ifndef CONFIG_BATCH_ROWS
#define CONFIG_BATCH_ROWS 8
#endif
#ifndef CONFIG_DOUBLE_BUFFER
#define CONFIG_DOUBLE_BUFFER 0
#endif
#ifndef CONFIG_INT32_ROW_BATCH
#define CONFIG_INT32_ROW_BATCH 0
#endif
#ifndef CONFIG_INT32_MAX_EQ
#define CONFIG_INT32_MAX_EQ 0
#endif
#ifndef CONFIG_INT32_UB_BROADCAST
#define CONFIG_INT32_UB_BROADCAST 0
#endif
#ifndef CONFIG_INT32_TILE_CAP
#define CONFIG_INT32_TILE_CAP 0
#endif
#ifndef CONFIG_FP32_DENSE_TILE
#define CONFIG_FP32_DENSE_TILE 4096
#endif
#ifndef CONFIG_FP32_DENSE_HALF_CORES
#define CONFIG_FP32_DENSE_HALF_CORES 0
#endif
static_assert(CONFIG_FP32_DENSE_HALF_CORES == 0 || CONFIG_FP32_DENSE_HALF_CORES == 1,
    "FP32 dense half-core option must be boolean");
#ifndef CONFIG_MATERIALIZED_PERIOD
#define CONFIG_MATERIALIZED_PERIOD 0
#endif
#ifndef CONFIG_CROSS_SCALAR_PERIOD
#define CONFIG_CROSS_SCALAR_PERIOD 0
#endif
#ifndef CONFIG_INT32_CROSS_OUTER_OUTPUT_GROUP
#define CONFIG_INT32_CROSS_OUTER_OUTPUT_GROUP 1
#endif
#ifndef CONFIG_INT8_COMPACT_PRIORITY
#define CONFIG_INT8_COMPACT_PRIORITY 0
#endif

namespace {

// VECTOR_BYTES 用于保证 Vector 指令的计算长度满足 256B 对齐；
// DATA_COPY_ALIGN_BYTES 对应 GM/UB 搬运的 32B 对齐。
constexpr uint32_t FALLBACK_BLOCK_DIM = 1;
constexpr uint32_t VECTOR_BYTES = 256;
constexpr uint32_t DATA_COPY_ALIGN_BYTES = 32;
constexpr uint32_t MAX_INPUT_TILE_BYTES = 16 * 1024;
constexpr uint64_t KeyValue(BroadcastKey key)
{
    return static_cast<uint64_t>(key);
}

constexpr uint32_t INNER_RUN_SCALAR = 0;
constexpr uint32_t INNER_RUN_CONTIGUOUS = 1;
constexpr uint32_t CORE_CAP = CONFIG_CORE_CAP;
// 同时限制 scalar key 9 的 MTE3 batch 和 key 10/11 的 period tile 行数。
constexpr uint32_t BATCH_ROWS = CONFIG_BATCH_ROWS;
constexpr bool USE_DOUBLE_BUFFER = CONFIG_DOUBLE_BUFFER != 0;
constexpr bool USE_INT32_ROW_BATCH = CONFIG_INT32_ROW_BATCH != 0;
constexpr bool USE_INT32_MAX_EQ = CONFIG_INT32_MAX_EQ != 0;
constexpr bool USE_INT32_UB_BROADCAST = CONFIG_INT32_UB_BROADCAST != 0;
constexpr uint32_t INT32_TILE_CAP = CONFIG_INT32_TILE_CAP;
constexpr uint32_t INT32_BATCH_TILE_CANDIDATE = 2048;
constexpr uint32_t INT32_FOUR_ROW_TILE_CANDIDATE = 2560;
constexpr uint32_t INT32_BASE_TILE_CANDIDATE = 4096;
constexpr uint32_t INT32_TWO_ROW_TILE_CANDIDATE = 4864;
constexpr uint32_t INT32_WIDE_TILE_CANDIDATE = 12160;
constexpr uint32_t INT32_MAX_REPEAT_ELEMENTS =
    VECTOR_BYTES / sizeof(int32_t);
constexpr uint32_t MAX_BINARY_REPEAT_STRIDE_BLOCKS = 255;
constexpr uint64_t CROSS_OUTER_MIN_DMA_BYTES = 16 * 1024;
constexpr uint64_t CROSS_OUTER_SINGLE_PERIOD_MIN_DMA_BYTES = 12000;
constexpr uint32_t CROSS_OUTER_MAX_BATCHES_PER_PERIOD = 2;
constexpr uint32_t INT32_CROSS_OUTER_OUTPUT_GROUP =
    CONFIG_INT32_CROSS_OUTER_OUTPUT_GROUP;
constexpr bool USE_INT8_COMPACT_PRIORITY =
    CONFIG_INT8_COMPACT_PRIORITY != 0;
constexpr uint32_t INT32_DIRECT_COUNT_ELEMENTS =
    2 * INT32_MAX_REPEAT_ELEMENTS;
// dav-c220 exposes 192 KiB of physical UB, but CANN 8.5 reserves the top
// 8 KiB for Level-2 helpers at TMP_UB_OFFSET. TPipe allocations must remain
// below TOTAL_VEC_LOCAL_SIZE (184 KiB), even when GetLocalMemSize reports the
// physical 192 KiB capacity.
constexpr uint64_t ASCENDC_TPIPE_UB_LIMIT = 184 * 1024;
constexpr uint32_t FP32_DENSE_TILE = CONFIG_FP32_DENSE_TILE;
constexpr bool USE_MATERIALIZED_PERIOD = CONFIG_MATERIALIZED_PERIOD != 0;
constexpr bool USE_CROSS_SCALAR_PERIOD = CONFIG_CROSS_SCALAR_PERIOD != 0;
constexpr uint64_t FAST_PATH_UB_LIMIT = 128 * 1024;
constexpr uint64_t FAST_PATH_MIN_ROWS = 4;
constexpr uint32_t MAX_MATERIALIZE_CALLS = 8;
// CANN Broadcast 的无 sharedTmpBuffer 重载还会使用框架临时区。已知 queue/
// TBuf 只允许占一半 UB，余下空间留给该实现细节；production build 的
// compiler UB report 仍是最终门禁。
constexpr uint64_t MATERIALIZE_UB_LIMIT = 64 * 1024;
static_assert(
    BATCH_ROWS >= 1 &&
        BATCH_ROWS <=
            MAX_PIPELINED_BATCH_ROWS,
    "INNER_RUN batch rows exceed the supported period-tile cap");
static_assert(
    FP32_DENSE_TILE == 4096 || FP32_DENSE_TILE == 8192,
    "FP32 dense tile must be 4096 or 8192 elements");
static_assert(
    INT32_CROSS_OUTER_OUTPUT_GROUP == 1 ||
        INT32_CROSS_OUTER_OUTPUT_GROUP == 2 ||
        INT32_CROSS_OUTER_OUTPUT_GROUP == 4,
    "INT32 cross-outer output group must be 1, 2, or 4");

// Host 侧先按广播形态分类，再通过 tiling key 让 device 侧只执行对应路径。
// 这样常见形态不必全部退化到逐元素地址计算的 GENERAL 路径。
enum class BroadcastPattern : uint8_t {
    SAME_SHAPE,
    SELF_SCALAR,
    OTHER_SCALAR,
    SELF_FLAT_REPEAT,
    OTHER_FLAT_REPEAT,
    SELF_UNALIGNED_REPEAT,
    OTHER_UNALIGNED_REPEAT,
    INNER_RUN,
    GENERAL,
};

// Semantic layout IR. It owns normalized broadcast metadata but contains no
// tile, core or executor decision.
struct LayoutIR {
    ge::DataType dataType = static_cast<ge::DataType>(-1);
    uint32_t typeSize = 0;
    bool shapesEqual = false;
    BroadcastPattern pattern = BroadcastPattern::GENERAL;
    BroadcastTiling metadata{};
};

struct TargetInfo {
    uint32_t hardwareAiv = FALLBACK_BLOCK_DIM;
    uint64_t ubBytes = 0;
};

// The only physical Device contract produced by lowering LayoutIR.
struct LoweredPlan {
    BroadcastTiling tiling{};
    uint64_t tilingKey = KeyValue(BroadcastKey::GENERAL_BROADCAST);
    uint32_t blockDim = FALLBACK_BLOCK_DIM;
};

uint64_t UsableTpipeUbBytes(uint64_t platformUbBytes)
{
    return std::min<uint64_t>(platformUbBytes, ASCENDC_TPIPE_UB_LIMIT);
}

struct RightAlignedBroadcastAxis {
    // selfIndex/otherIndex 为原 tensor 中的轴下标；负数表示该前导轴不存在，
    // 按 PyTorch 规则视为长度为 1 的广播轴。
    int64_t selfIndex;
    int64_t otherIndex;
    int64_t selfDim;
    int64_t otherDim;
    int64_t outputDim;
};

bool ShapesEqual(const gert::Shape &lhs, const gert::Shape &rhs)
{
    // 这里只判断 rank 和每一维是否完全相同，不执行广播对齐。
    // 完全相同的 shape 可以进入连续搬运的快速路径。
    if (lhs.GetDimNum() != rhs.GetDimNum()) {
        return false;
    }
    for (size_t i = 0; i < lhs.GetDimNum(); ++i) {
        if (lhs.GetDim(i) != rhs.GetDim(i)) {
            return false;
        }
    }
    return true;
}

uint32_t TypeSize(ge::DataType dataType)
{
    // tileElements 以“元素个数”为单位，Host 需要先知道元素字节数，才能
    // 计算 256B Vector 对齐长度以及按字节预算得到的 tile 元素数。
    switch (dataType) {
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
            return sizeof(uint16_t);
        case ge::DT_FLOAT:
            return sizeof(float);
        case ge::DT_INT32:
            return sizeof(int32_t);
        case ge::DT_INT8:
            return sizeof(int8_t);
        default:
            return 0;
    }
}

bool IsInt32OneSideReusedInnerRun(const BroadcastTiling &tiling, ge::DataType dataType)
{
    if (dataType != ge::DT_INT32 ||
        tiling.selfMode != INNER_RUN_CONTIGUOUS ||
        tiling.otherMode != INNER_RUN_CONTIGUOUS) {
        return false;
    }
    const bool reuseSelf = tiling.selfRowStep == 0 &&
        tiling.otherRowStep != 0;
    const bool reuseOther = tiling.otherRowStep == 0 &&
        tiling.selfRowStep != 0;
    if (reuseSelf == reuseOther) {
        return false;
    }
    const uint64_t changingRowStep = reuseSelf
        ? tiling.otherRowStep
        : tiling.selfRowStep;
    return changingRowStep >= tiling.runElements;
}

uint64_t AlignUp(uint64_t value, uint64_t alignment)
{
    return (value + alignment - 1U) / alignment * alignment;
}

uint64_t CeilDiv(uint64_t value, uint64_t divisor)
{
    return value / divisor + static_cast<uint64_t>(value % divisor != 0);
}

TargetInfo GetTargetInfo(gert::TilingContext *context)
{
    auto platform =
        platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    TargetInfo target{};
    target.hardwareAiv =
        std::max<uint32_t>(platform.GetCoreNumAiv(), FALLBACK_BLOCK_DIM);
    platform.GetCoreMemSize(
        platform_ascendc::CoreMemType::UB, target.ubBytes);
    return target;
}

uint32_t GreatestCommonDivisor(uint32_t lhs, uint32_t rhs)
{
    while (rhs != 0) {
        const uint32_t remainder = lhs % rhs;
        lhs = rhs;
        rhs = remainder;
    }
    return lhs;
}

uint32_t GetAvailableInnerRunAiv(const TargetInfo &target)
{
    // 仅用于同一份 INNER_RUN kernel 的核数 A/B。默认 0 不改变正式包；
    // 构建时传 14/27/40 可验证小 row tile 是否真的需要满 40 核。
    return CORE_CAP == 0
        ? target.hardwareAiv
        : std::max<uint32_t>(
              std::min<uint32_t>(
                  target.hardwareAiv, CORE_CAP),
              FALLBACK_BLOCK_DIM);
}

uint32_t ConfigureMultiCoreTiling(const TargetInfo &target, BroadcastTiling &tiling, uint32_t vectorElements)
{
    // 每个核至少分到约一个完整 UB tile，避免小 tensor 为了“用满核”而
    // 产生大量启动开销。blockElements 对齐到 Vector 元素数，因此普通核的
    // 输入起点满足 256B 对齐，bool 输出起点也自然满足 32B 对齐。
    const uint64_t usefulCoreCount =
        std::max<uint64_t>(tiling.totalElements / tiling.tileElements, 1);
    const uint32_t targetCoreCount = static_cast<uint32_t>(
        std::min<uint64_t>(target.hardwareAiv, usefulCoreCount));

    const uint64_t logicalBlockLength =
        CeilDiv(tiling.totalElements, targetCoreCount);
    tiling.blockElements = AlignUp(logicalBlockLength, vectorElements);

    // 对齐可能让最后一个计划中的核变成空核，因此根据最终 blockElements
    // 再计算一次真正需要启动的逻辑核数。
    return static_cast<uint32_t>(
        CeilDiv(tiling.totalElements, tiling.blockElements));
}

uint32_t ConfigureInnerRunMultiCoreTiling(const TargetInfo &target, BroadcastTiling &tiling)
{
    // blockDim 只表示 row partition 数。Device 用 quotient/remainder
    // 直接均分 rowCount，不再通过旧的 row tile/work unit 字段
    // 间接传递相同信息。
    const uint32_t availableAiv = GetAvailableInnerRunAiv(target);
    // 延续普通路径“每核至少约一个完整 UB tile”的门槛，避免几十个元素
    // 的小广播因为 run 数较多就启动多个 AIV。大 shape 再同时受完整
    // logical-row 数和实际 AIV 数约束。
    const uint64_t sizeLimitedCoreCount =
        std::max<uint64_t>(tiling.totalElements / tiling.tileElements, 1);
    const uint64_t usefulCoreCount = std::max<uint64_t>(
        std::min<uint64_t>(
            std::min<uint64_t>(
                tiling.rowCount, sizeLimitedCoreCount),
            availableAiv),
        FALLBACK_BLOCK_DIM);

    // INNER_RUN 的 Device 调度直接以 logical row 为单位，普通 blockElements
    // 不参与寻址；保留 0 可以避免误把扁平区间调度用于该路径。
    tiling.blockElements = 0;
    return static_cast<uint32_t>(usefulCoreCount);
}

uint32_t ConfigureCompactGatherMultiCoreTiling(
    const TargetInfo &target, BroadcastTiling &tiling)
{
    // A compact-gather work item is one complete broadcast period.  Splitting
    // a period at an arbitrary logical-row boundary destroys the packed GM
    // rectangle that key21 is built to move with one MTE transaction and can
    // leave two cores owning different fragments of the same source period.
    const uint64_t periodCount = tiling.rowCount / tiling.periodRows;
    const uint32_t availableAiv = GetAvailableInnerRunAiv(target);
    tiling.blockElements = 0;
    return static_cast<uint32_t>(std::max<uint64_t>(
        std::min<uint64_t>(periodCount, availableAiv),
        FALLBACK_BLOCK_DIM));
}

uint32_t ConfigureMaterializedPeriodMultiCoreTiling(const TargetInfo &target, BroadcastTiling &tiling)
{
    const uint32_t availableAiv = GetAvailableInnerRunAiv(target);
    tiling.blockElements = 0;
    return static_cast<uint32_t>(std::max<uint64_t>(
        std::min<uint64_t>(tiling.periodCount, availableAiv),
        FALLBACK_BLOCK_DIM));
}

uint32_t ConfigureCrossScalarPeriodMultiCoreTiling(const TargetInfo &target, BroadcastTiling &tiling)
{
    const uint32_t availableAiv = GetAvailableInnerRunAiv(target);
    const uint64_t periodCount =
        tiling.rowCount / tiling.periodRows;
    tiling.blockElements = 0;
    return static_cast<uint32_t>(std::max<uint64_t>(
        std::min<uint64_t>(periodCount, availableAiv),
        FALLBACK_BLOCK_DIM));
}

bool MultiplyWithoutOverflow(uint64_t lhs, uint64_t rhs, uint64_t &result)
{
    // shape 各维连乘可能超过 32 位，因此统一使用 uint64_t，并在乘法前
    // 检查溢出，避免错误的 totalElements 继续传入 kernel。
    if (lhs != 0 && rhs > std::numeric_limits<uint64_t>::max() / lhs) {
        return false;
    }
    result = lhs * rhs;
    return true;
}

bool AddWithoutOverflow(uint64_t lhs, uint64_t rhs, uint64_t &result)
{
    if (rhs > std::numeric_limits<uint64_t>::max() - lhs) {
        return false;
    }
    result = lhs + rhs;
    return true;
}

bool GetShapeLength(const gert::Shape &shape, uint64_t &length)
{
    // 任意一维为 0 时 tensor 为空；空 tensor 的逻辑元素数为 0，但仍需
    // 正常完成 shape inference 和 tiling，kernel 入口随后直接返回。
    bool hasZero = false;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        const int64_t dim = shape.GetDim(i);
        if (dim < 0) {
            return false;
        }
        if (dim == 0) {
            hasZero = true;
        }
    }
    if (hasZero) {
        length = 0;
        return true;
    }

    length = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        if (!MultiplyWithoutOverflow(
                length,
                static_cast<uint64_t>(shape.GetDim(i)),
                length)) {
            return false;
        }
    }
    return true;
}

bool GetBroadcastDimension(int64_t selfDim, int64_t otherDim, int64_t &outputDim)
{
    // 单轴广播规则：两维相等，或者其中一维为 1；否则 shape 不合法。
    if (selfDim < 0 || otherDim < 0) {
        return false;
    }
    if (selfDim == otherDim) {
        outputDim = selfDim;
        return true;
    }
    if (selfDim == 1) {
        outputDim = otherDim;
        return true;
    }
    if (otherDim == 1) {
        outputDim = selfDim;
        return true;
    }
    return false;
}

// PyTorch 广播从尾维开始右对齐。缺失的前导维视为 1；每一对维度必须
// 相等或至少一侧为 1。例如 [5] 与 [2, 3, 1] 会对齐成
// [1, 1, 5] 与 [2, 3, 1]，输出 shape 为 [2, 3, 5]。
bool ResolveRightAlignedBroadcastAxis(const gert::Shape &selfShape, const gert::Shape &otherShape,
    size_t outputRank, size_t outputIndex, RightAlignedBroadcastAxis &axis)
{
    if (outputIndex >= outputRank ||
        outputRank < selfShape.GetDimNum() ||
        outputRank < otherShape.GetDimNum()) {
        return false;
    }

    axis.selfIndex = static_cast<int64_t>(outputIndex)
        - static_cast<int64_t>(outputRank - selfShape.GetDimNum());
    axis.otherIndex = static_cast<int64_t>(outputIndex)
        - static_cast<int64_t>(outputRank - otherShape.GetDimNum());
    axis.selfDim = axis.selfIndex < 0
        ? 1
        : selfShape.GetDim(static_cast<size_t>(axis.selfIndex));
    axis.otherDim = axis.otherIndex < 0
        ? 1
        : otherShape.GetDim(static_cast<size_t>(axis.otherIndex));
    return GetBroadcastDimension(axis.selfDim, axis.otherDim, axis.outputDim);
}

bool GetContiguousStrides(const gert::Shape &shape, uint64_t strides[MAX_BROADCAST_DIMS])
{
    // 为连续 ND tensor 生成以“元素”为单位的 stride。
    // 例如 [2, 3, 4] 的 stride 为 [12, 4, 1]。
    uint64_t stride = 1;
    for (size_t i = shape.GetDimNum(); i > 0; --i) {
        const size_t index = i - 1;
        const int64_t dim = shape.GetDim(index);
        if (dim < 0) {
            return false;
        }
        strides[index] = stride;
        if (!MultiplyWithoutOverflow(
                stride, static_cast<uint64_t>(dim), stride)) {
            return false;
        }
    }
    return true;
}

bool BuildBroadcastMetadata(const gert::Shape &selfShape, const gert::Shape &otherShape,
    BroadcastTiling &tiling)
{
    // 该函数生成 kernel 通用广播路径所需的核心元数据：输出 shape、
    // 两个输入映射到输出各轴后的 stride，以及三个 tensor 的元素总数。
    const size_t selfRank = selfShape.GetDimNum();
    const size_t otherRank = otherShape.GetDimNum();
    const size_t outputRank = std::max(selfRank, otherRank);
    if (selfRank > MAX_BROADCAST_DIMS || otherRank > MAX_BROADCAST_DIMS ||
        outputRank > MAX_BROADCAST_DIMS) {
        return false;
    }

    if (!GetShapeLength(selfShape, tiling.selfElements) ||
        !GetShapeLength(otherShape, tiling.otherElements)) {
        return false;
    }

    uint64_t selfContiguousStride[MAX_BROADCAST_DIMS] = {};
    uint64_t otherContiguousStride[MAX_BROADCAST_DIMS] = {};
    if ((tiling.selfElements != 0 &&
         !GetContiguousStrides(selfShape, selfContiguousStride)) ||
        (tiling.otherElements != 0 &&
         !GetContiguousStrides(otherShape, otherContiguousStride))) {
        return false;
    }

    tiling.rank = static_cast<uint32_t>(outputRank);
    tiling.totalElements = 1;
    for (uint32_t i = 0; i < MAX_BROADCAST_DIMS; ++i) {
        // stride=0 表示该输入在对应输出轴上广播：输出坐标变化时，
        // 输入地址不前进。未使用的高维槽位也初始化为安全值。
        tiling.outputShape[i] = 1;
        tiling.selfStride[i] = 0;
        tiling.otherStride[i] = 0;
    }

    for (size_t outputIndex = 0; outputIndex < outputRank; ++outputIndex) {
        RightAlignedBroadcastAxis axis{};
        if (!ResolveRightAlignedBroadcastAxis(selfShape, otherShape, outputRank, outputIndex, axis)) {
            return false;
        }

        tiling.outputShape[outputIndex] =
            static_cast<uint64_t>(axis.outputDim);
        // 输入维度与输出维度相等时保留连续 stride；输入维度为 1 且
        // 输出维度更大时保持 stride=0，从而表达广播地址复用。
        if (axis.selfIndex >= 0 && axis.selfDim == axis.outputDim) {
            tiling.selfStride[outputIndex] =
                selfContiguousStride[static_cast<size_t>(axis.selfIndex)];
        }
        if (axis.otherIndex >= 0 && axis.otherDim == axis.outputDim) {
            tiling.otherStride[outputIndex] =
                otherContiguousStride[static_cast<size_t>(axis.otherIndex)];
        }
        if (!MultiplyWithoutOverflow(
                tiling.totalElements,
                static_cast<uint64_t>(axis.outputDim),
                tiling.totalElements)) {
            return false;
        }
    }
    return true;
}

bool IsFlatRepeatPattern(uint64_t inputLength, const BroadcastTiling &tiling,
    const uint64_t inputStride[MAX_BROADCAST_DIMS])
{
    // FlatRepeat 表示输入的完整连续扁平块只需要周期性重复，例如
    // [64] 广播到 [32, 64]。这种形态可以分段 DataCopy，而无需对每个
    // 输出元素执行多维除法、取模和 GM GetValue。
    if (inputLength <= 1 || inputLength >= tiling.totalElements) {
        return false;
    }

    uint64_t expectedStride = 1;
    bool sawBroadcastDimension = false;
    // 从尾维向前检查：尾部非广播轴必须连续；一旦遇到广播轴，前面不能
    // 再出现非广播轴，否则它就不是“完整扁平块周期重复”。
    for (uint32_t dimension = tiling.rank; dimension > 0; --dimension) {
        const uint32_t index = dimension - 1;
        if (tiling.outputShape[index] <= 1) {
            continue;
        }
        if (inputStride[index] == 0) {
            sawBroadcastDimension = true;
            continue;
        }
        if (sawBroadcastDimension || inputStride[index] != expectedStride) {
            return false;
        }
        if (!MultiplyWithoutOverflow(
                expectedStride,
                tiling.outputShape[index],
                expectedStride)) {
            return false;
        }
    }
    return sawBroadcastDimension && expectedStride == inputLength;
}

bool BuildInnerRunMetadata(BroadcastTiling &tiling)
{
    // 从尾维向前寻找最大的 suffix，使每个输入在这个 suffix 内要么完全
    // 连续，要么始终指向同一个标量。这样每个 run 的基址可由核内游标
    // 递增得到，run 内可使用 DataCopy 或 Duplicate，不再逐元素反解坐标。
    if (tiling.rank == 0 || tiling.totalElements == 0) {
        return false;
    }

    uint64_t suffixLength = 1;
    bool selfCanBeScalar = true;
    bool selfCanBeContiguous = true;
    bool otherCanBeScalar = true;
    bool otherCanBeContiguous = true;

    uint64_t bestLength = 1;
    uint32_t bestSuffixBegin = tiling.rank;
    uint32_t bestSelfMode = INNER_RUN_CONTIGUOUS;
    uint32_t bestOtherMode = INNER_RUN_CONTIGUOUS;

    for (uint32_t dimension = tiling.rank; dimension > 0; --dimension) {
        const uint32_t index = dimension - 1;
        const uint64_t outputDim = tiling.outputShape[index];

        // 长度为 1 的轴不改变地址关系；其他轴上，stride=0 表示整个
        // suffix 保持标量，stride=suffixLength 表示与扁平输出连续。
        if (outputDim > 1) {
            selfCanBeScalar =
                selfCanBeScalar && tiling.selfStride[index] == 0;
            selfCanBeContiguous = selfCanBeContiguous &&
                tiling.selfStride[index] == suffixLength;
            otherCanBeScalar =
                otherCanBeScalar && tiling.otherStride[index] == 0;
            otherCanBeContiguous = otherCanBeContiguous &&
                tiling.otherStride[index] == suffixLength;
        }

        if ((!selfCanBeScalar && !selfCanBeContiguous) ||
            (!otherCanBeScalar && !otherCanBeContiguous)) {
            break;
        }
        if (!MultiplyWithoutOverflow(
                suffixLength, outputDim, suffixLength)) {
            return false;
        }
        bestLength = suffixLength;
        bestSuffixBegin = index;
        bestSelfMode = selfCanBeContiguous
            ? INNER_RUN_CONTIGUOUS
            : INNER_RUN_SCALAR;
        bestOtherMode = otherCanBeContiguous
            ? INNER_RUN_CONTIGUOUS
            : INNER_RUN_SCALAR;
    }

    // runElements=1 仍会退化为每个输出元素计算一次地址，没有优化价值。
    if (bestLength <= 1 || tiling.totalElements % bestLength != 0) {
        return false;
    }

    tiling.runElements = bestLength;
    tiling.rowCount = tiling.totalElements / bestLength;
    tiling.selfMode = bestSelfMode;
    tiling.otherMode = bestOtherMode;

    // suffix 外紧邻的第一个非 1 轴是二维 tile 的“行轴”。
    // 它的完整长度构成一个 period。Host 把轴号交给 Device；Device
    // 每核初始化一次坐标，随后在跨 period 时按更高维坐标混合进位。
    int32_t outerAxis = static_cast<int32_t>(bestSuffixBegin) - 1;
    while (outerAxis >= 0 &&
           tiling.outputShape[static_cast<uint32_t>(outerAxis)] <= 1) {
        --outerAxis;
    }
    if (outerAxis < 0) {
        tiling.periodRows = 1;
        tiling.selfRowStep = 0;
        tiling.otherRowStep = 0;
        tiling.periodAxis = MAX_BROADCAST_DIMS;
    } else {
        const uint32_t outerIndex = static_cast<uint32_t>(outerAxis);
        tiling.periodRows = tiling.outputShape[outerIndex];
        tiling.selfRowStep = tiling.selfStride[outerIndex];
        tiling.otherRowStep = tiling.otherStride[outerIndex];
        tiling.periodAxis = outerIndex;
    }
    if (tiling.periodRows == 0 ||
        tiling.rowCount % tiling.periodRows != 0) {
        return false;
    }
    return true;
}

BroadcastPattern ClassifyBroadcastPattern(bool shapesEqual, BroadcastTiling &tiling,
    ge::DataType dataType, uint32_t typeSize)
{
    // 分类顺序由最便宜、最常见的路径到最通用路径。Scalar 必须先于
    // FlatRepeat 判断；GENERAL 是所有合法但无法整块重复的保底实现。
    if (shapesEqual ||
        (tiling.selfElements == tiling.totalElements &&
         tiling.otherElements == tiling.totalElements)) {
        // 仅由 size-1 轴或 rank 表示差异造成的“广播”不会扩张任一输入。
        // 两侧线性内存都与输出一一对应，直接走普通连续多核路径。否则
        // INNER_RUN 的整行调度会把 (1, very_long) vs (very_long,) 压到 1 核。
        return BroadcastPattern::SAME_SHAPE;
    }
    if (tiling.selfElements == 1) {
        return BroadcastPattern::SELF_SCALAR;
    }
    if (tiling.otherElements == 1) {
        return BroadcastPattern::OTHER_SCALAR;
    }

    const uint64_t alignedElements = DATA_COPY_ALIGN_BYTES / typeSize;
    // 另一个输入必须与输出等长，才能直接按 output offset 连续搬运。
    const bool selfFlatRepeat =
        tiling.otherElements == tiling.totalElements &&
        IsFlatRepeatPattern(
            tiling.selfElements, tiling, tiling.selfStride);
    const bool otherFlatRepeat =
        tiling.selfElements == tiling.totalElements &&
        IsFlatRepeatPattern(
            tiling.otherElements, tiling, tiling.otherStride);

    // BF16/INT8 comparison already pays a mandatory Cast/Compare/Select/Cast
    // chain. Re-reading a complete repeated row for every output row makes
    // key 7/8 transport dominate that useful Vector work. Re-express a true
    // row-repeat as INNER_RUN when its metadata proves that exactly one GM row
    // is zero-stride: the resident executor then loads that row once per AIV
    // range and streams only the dense operand. Broadcast semantics and the
    // generic repeat fallbacks are unchanged.
    if ((dataType == ge::DT_BF16 || dataType == ge::DT_INT8) &&
        (selfFlatRepeat || otherFlatRepeat)) {
        BroadcastTiling resident = tiling;
        if (BuildInnerRunMetadata(resident)) {
            const bool reuseSelf =
                resident.selfRowStep == 0 && resident.otherRowStep != 0;
            const bool reuseOther =
                resident.otherRowStep == 0 && resident.selfRowStep != 0;
            if (reuseSelf != reuseOther &&
                resident.rowCount >= FAST_PATH_MIN_ROWS) {
                tiling = resident;
                return BroadcastPattern::INNER_RUN;
            }
        }
    }
    // 周期满足 32B 对齐时沿用可在一个 tile 内拼接多个周期的 FlatRepeat；
    // 非对齐周期改走分段路径，每轮只搬到周期边界且始终写入对齐的 UB 起点。
    if (selfFlatRepeat) {
        return tiling.selfElements % alignedElements == 0
            ? BroadcastPattern::SELF_FLAT_REPEAT
            : BroadcastPattern::SELF_UNALIGNED_REPEAT;
    }
    if (otherFlatRepeat) {
        return tiling.otherElements % alignedElements == 0
            ? BroadcastPattern::OTHER_FLAT_REPEAT
            : BroadcastPattern::OTHER_UNALIGNED_REPEAT;
    }
    if (BuildInnerRunMetadata(tiling)) {
        return BroadcastPattern::INNER_RUN;
    }
    // 当前 shape-only、dense-contiguous 契约下，任意合法非空广播至少能
    // 提取一个 INNER_RUN；GENERAL 仅为未来 stride/layout 扩展保留。
    return BroadcastPattern::GENERAL;
}

uint64_t GetTilingKey(BroadcastPattern pattern, bool useAlignedOneTile)
{
    // SAME_SHAPE 还会继续区分“对齐且单 tile”和普通多 tile；其他广播
    // pattern 与 device 侧 Process* 方法一一对应。
    switch (pattern) {
        case BroadcastPattern::SAME_SHAPE:
            return KeyValue(useAlignedOneTile
                ? BroadcastKey::ALIGNED_ONE_TILE
                : BroadcastKey::CONTIGUOUS);
        case BroadcastPattern::SELF_SCALAR:
            return KeyValue(BroadcastKey::SELF_SCALAR);
        case BroadcastPattern::OTHER_SCALAR:
            return KeyValue(BroadcastKey::OTHER_SCALAR);
        case BroadcastPattern::SELF_FLAT_REPEAT:
            return KeyValue(BroadcastKey::SELF_FLAT_REPEAT);
        case BroadcastPattern::OTHER_FLAT_REPEAT:
            return KeyValue(BroadcastKey::OTHER_FLAT_REPEAT);
        case BroadcastPattern::SELF_UNALIGNED_REPEAT:
            return KeyValue(BroadcastKey::SELF_UNALIGNED_REPEAT);
        case BroadcastPattern::OTHER_UNALIGNED_REPEAT:
            return KeyValue(BroadcastKey::OTHER_UNALIGNED_REPEAT);
        case BroadcastPattern::INNER_RUN:
            return KeyValue(BroadcastKey::INNER_RUN);
        case BroadcastPattern::GENERAL:
        default:
            return KeyValue(BroadcastKey::GENERAL_BROADCAST);
    }
}

uint32_t CeilLog2(uint64_t value)
{
    uint32_t result = 0;
    uint64_t covered = 1;
    while (covered < value) {
        covered <<= 1U;
        ++result;
    }
    return result;
}

bool IsContiguousOutputSuffix(const BroadcastTiling &tiling,
    const uint64_t strides[MAX_BROADCAST_DIMS], uint32_t begin)
{
    uint64_t expectedStride = 1;
    for (uint32_t dimension = tiling.rank; dimension > begin; --dimension) {
        const uint32_t index = dimension - 1;
        const uint64_t extent = tiling.outputShape[index];
        if (extent <= 1) {
            continue;
        }
        if (strides[index] != expectedStride ||
            !MultiplyWithoutOverflow(
                expectedStride, extent, expectedStride)) {
            return false;
        }
    }
    return true;
}

bool AnalyzeRepeatedBlockSuffix(const BroadcastTiling &tiling,
    const uint64_t strides[MAX_BROADCAST_DIMS], uint32_t begin, uint64_t &repeatElements)
{
    uint64_t expectedStride = 1;
    repeatElements = 1;
    bool sawBroadcast = false;
    for (uint32_t dimension = tiling.rank; dimension > begin; --dimension) {
        const uint32_t index = dimension - 1;
        const uint64_t extent = tiling.outputShape[index];
        if (extent <= 1) {
            continue;
        }
        if (!sawBroadcast && strides[index] == expectedStride) {
            if (!MultiplyWithoutOverflow(
                    repeatElements, extent, repeatElements) ||
                !MultiplyWithoutOverflow(
                    expectedStride, extent, expectedStride)) {
                return false;
            }
        } else if (strides[index] == 0) {
            sawBroadcast = true;
        } else {
            // 物化侧必须是 B...B,V...V：一个连续尾块被外层广播轴
            // 重复。交错变化/广播仍留给 INNER_RUN 或 GENERAL。
            return false;
        }
    }
    return sawBroadcast && repeatElements > 1;
}

uint64_t EstimateMaterializedPeriodUbBytes(
    uint32_t tileElements, uint32_t typeSize, ge::DataType dataType)
{
    // 单 slot 两侧输入 + 独立 Broadcast destination + bool 输出 +
    // FP16/FP32 Compare 的 mask/ones/select。tileElements 已按 256B
    // Vector 粒度对齐。Broadcast 的 src/dst 不允许地址重叠，因此第三个
    // input-sized TBuf 是契约的一部分，不是可忽略的临时开销。
    const uint64_t inputBytes =
        static_cast<uint64_t>(tileElements) * typeSize;
    const uint64_t outputBytes =
        AlignUp(tileElements, DATA_COPY_ALIGN_BYTES);
    const uint64_t maskBytes = AlignUp(
        CeilDiv(tileElements, 8), DATA_COPY_ALIGN_BYTES);
    const uint64_t selectBytes =
        static_cast<uint64_t>(tileElements) * sizeof(uint16_t);
    uint64_t castBytes = 0;
    if (dataType == ge::DT_BF16) {
        // BF16 compares in FP32 and owns two FP32 conversion tiles.
        castBytes = 2 * static_cast<uint64_t>(tileElements) * sizeof(float);
    } else if (dataType == ge::DT_INT8) {
        // INT8 values are exactly represented in half; both operands are
        // converted before the supported half Compare.
        castBytes = 2 * static_cast<uint64_t>(tileElements) * sizeof(uint16_t);
    }
    return 3 * inputBytes + outputBytes + maskBytes + 2 * selectBytes +
        castBytes;
}

bool ConfigureMaterializedPeriod(const TargetInfo &target, BroadcastTiling &tiling,
    ge::DataType dataType, BroadcastKey &key)
{
    if (!USE_MATERIALIZED_PERIOD ||
        (dataType != ge::DT_FLOAT16 && dataType != ge::DT_FLOAT &&
         dataType != ge::DT_BF16 && dataType != ge::DT_INT8) ||
        tiling.rank == 0 || tiling.totalElements == 0) {
        return false;
    }

    const uint32_t typeSize = TypeSize(dataType);
    const uint32_t vectorElements = VECTOR_BYTES / typeSize;
    const uint32_t availableAiv = GetAvailableInnerRunAiv(target);
    const uint64_t currentSizeLimitedCores = std::max<uint64_t>(
        tiling.totalElements / tiling.tileElements, 1);
    const uint64_t currentCoreCount = std::max<uint64_t>(
        std::min<uint64_t>(
            std::min<uint64_t>(
                tiling.rowCount, currentSizeLimitedCores),
            availableAiv),
        FALLBACK_BLOCK_DIM);
    uint64_t bestPeriodLength = 0;
    uint64_t bestRepeatLength = 0;
    uint32_t bestPaddedRepeatLength = 0;
    bool bestMaterializedSelf = false;

    for (uint32_t begin = 0; begin < tiling.rank; ++begin) {
        uint64_t periodElements = 1;
        bool validPeriod = true;
        for (uint32_t dimension = begin;
             dimension < tiling.rank;
             ++dimension) {
            if (!MultiplyWithoutOverflow(
                    periodElements,
                    tiling.outputShape[dimension],
                    periodElements)) {
                validPeriod = false;
                break;
            }
        }
        if (!validPeriod || periodElements <= bestPeriodLength ||
            periodElements > std::numeric_limits<uint32_t>::max() ||
            tiling.totalElements % periodElements != 0) {
            continue;
        }

        const bool selfContiguous = IsContiguousOutputSuffix(
            tiling, tiling.selfStride, begin);
        const bool otherContiguous = IsContiguousOutputSuffix(
            tiling, tiling.otherStride, begin);
        if (selfContiguous == otherContiguous) {
            continue;
        }

        const bool materializedSelf = otherContiguous;
        const uint64_t *materializedStrides = materializedSelf
            ? tiling.selfStride
            : tiling.otherStride;
        uint64_t repeatElements = 0;
        if (!AnalyzeRepeatedBlockSuffix(
                tiling, materializedStrides, begin, repeatElements) ||
            periodElements % repeatElements != 0) {
            continue;
        }

        const uint64_t repeatBytes = repeatElements * typeSize;
        const bool needsPaddedRows =
            repeatBytes % DATA_COPY_ALIGN_BYTES != 0;
        const uint64_t repeatFactor = periodElements / repeatElements;
        // Padded policy uses one 2D DataCopyPad block per repeated row in
        // both MTE2 and MTE3; blockCount is uint16_t on dav-c220.
        if (needsPaddedRows &&
            repeatFactor > std::numeric_limits<uint16_t>::max()) {
            continue;
        }

        const uint64_t periodCount = tiling.totalElements / periodElements;
        const uint64_t materializedLength = materializedSelf
            ? tiling.selfElements
            : tiling.otherElements;
        const uint64_t contiguousLength = materializedSelf
            ? tiling.otherElements
            : tiling.selfElements;
        uint64_t expectedMaterializedLength = 0;
        if (contiguousLength != tiling.totalElements ||
            !MultiplyWithoutOverflow(
                periodCount, repeatElements, expectedMaterializedLength) ||
            materializedLength != expectedMaterializedLength) {
            continue;
        }

        const uint32_t expansionCalls = CeilLog2(repeatFactor);
        // 与现有逐 row mainloop 相比，候选至少要在源码级 API issue
        // 模型中有净减少；小 repeat factor 不为粗粒度改写承担风险。
        if (expansionCalls > MAX_MATERIALIZE_CALLS ||
            static_cast<uint64_t>(expansionCalls) + 4 >=
                2 * repeatFactor) {
            continue;
        }
        const uint64_t candidateCoreCount = std::max<uint64_t>(
            std::min<uint64_t>(periodCount, availableAiv),
            FALLBACK_BLOCK_DIM);
        uint64_t currentIssueCount = 0;
        uint64_t candidateIssueCount = 0;
        if (!MultiplyWithoutOverflow(
                2 * repeatFactor, periodCount, currentIssueCount) ||
            !MultiplyWithoutOverflow(
                static_cast<uint64_t>(expansionCalls) + 4,
                periodCount,
                candidateIssueCount)) {
            continue;
        }
        const uint64_t currentIssuePerCore = CeilDiv(
            currentIssueCount, currentCoreCount);
        const uint64_t candidateIssuePerCore = CeilDiv(
            candidateIssueCount, candidateCoreCount);
        if (candidateIssuePerCore >= currentIssuePerCore) {
            // 整 period 不得以明显丢失并行度换取较少的单 period issue。
            // 例如 [30,100] x [1,100] 会从约 23 核坍缩到 1 核。
            continue;
        }

        const uint64_t paddedRepeatElements = needsPaddedRows
            ? AlignUp(repeatElements, vectorElements)
            : 0;
        uint64_t executionPeriodLength = 0;
        if (needsPaddedRows) {
            if (!MultiplyWithoutOverflow(
                    paddedRepeatElements,
                    repeatFactor,
                    executionPeriodLength)) {
                continue;
            }
        } else {
            executionPeriodLength = AlignUp(periodElements, vectorElements);
        }
        const uint64_t materializeUbLimit =
            dataType == ge::DT_BF16 || dataType == ge::DT_INT8
            ? UsableTpipeUbBytes(target.ubBytes)
            : MATERIALIZE_UB_LIMIT;
        if (executionPeriodLength > std::numeric_limits<uint32_t>::max() ||
            EstimateMaterializedPeriodUbBytes(
                static_cast<uint32_t>(executionPeriodLength), typeSize,
                dataType) >
                materializeUbLimit) {
            continue;
        }

        bestPeriodLength = periodElements;
        bestRepeatLength = repeatElements;
        bestPaddedRepeatLength = static_cast<uint32_t>(paddedRepeatElements);
        bestMaterializedSelf = materializedSelf;
    }

    if (bestPeriodLength == 0) {
        return false;
    }

    tiling.periodElements = bestPeriodLength;
    tiling.repeatElements = bestRepeatLength;
    tiling.periodCount =
        tiling.totalElements / bestPeriodLength;
    tiling.paddedRepeatElements = bestPaddedRepeatLength;
    const uint64_t bestRepeatFactor =
        bestPeriodLength / bestRepeatLength;
    tiling.tileElements = bestPaddedRepeatLength == 0
        ? static_cast<uint32_t>(
            AlignUp(bestPeriodLength, vectorElements))
        : static_cast<uint32_t>(
            bestRepeatFactor * bestPaddedRepeatLength);
    tiling.segmentCount = 0;
    if (bestPaddedRepeatLength == 0) {
        key = bestMaterializedSelf
            ? BroadcastKey::MATERIALIZED_PERIOD_SELF
            : BroadcastKey::MATERIALIZED_PERIOD_OTHER;
    } else {
        key = bestMaterializedSelf
            ? BroadcastKey::PADDED_MATERIALIZED_PERIOD_SELF
            : BroadcastKey::PADDED_MATERIALIZED_PERIOD_OTHER;
    }
    return true;
}

uint64_t EstimateCrossScalarPeriodUbBytes(const BroadcastTiling &tiling,
    uint32_t typeSize, uint64_t periodRows)
{
    // Both VECIN queues and VECOUT use one row-pitched period slot.  The
    // scalar queue is intentionally sized like the dense queue so the common
    // transport can keep one allocation contract; only its first periodRows
    // elements are populated.  CompareScalar scratch is reused row by row.
    const uint64_t inputRowBytes =
        static_cast<uint64_t>(tiling.tileElements) * typeSize;
    const uint64_t outputRowBytes =
        AlignUp(tiling.tileElements, DATA_COPY_ALIGN_BYTES);
    const uint64_t maskBytes = AlignUp(
        CeilDiv(tiling.tileElements, 8), DATA_COPY_ALIGN_BYTES);
    const uint64_t selectBytes =
        static_cast<uint64_t>(tiling.tileElements) * sizeof(uint16_t);
    return periodRows * (2 * inputRowBytes + outputRowBytes) +
        maskBytes + 2 * selectBytes;
}

bool ConfigureCrossScalarPeriod(const TargetInfo &target, BroadcastTiling &tiling,
    ge::DataType dataType, BroadcastKey &key)
{
    if (!USE_CROSS_SCALAR_PERIOD ||
        (dataType != ge::DT_FLOAT16 && dataType != ge::DT_FLOAT) ||
        tiling.segmentCount != 1 ||
        tiling.periodRows < FAST_PATH_MIN_ROWS ||
        tiling.periodRows >
            std::numeric_limits<uint16_t>::max() ||
        tiling.rowCount % tiling.periodRows != 0) {
        return false;
    }

    const bool selfScalar =
        tiling.selfMode == INNER_RUN_SCALAR &&
        tiling.otherMode == INNER_RUN_CONTIGUOUS;
    const bool otherScalar =
        tiling.selfMode == INNER_RUN_CONTIGUOUS &&
        tiling.otherMode == INNER_RUN_SCALAR;
    if (selfScalar == otherScalar) {
        return false;
    }

    // This key is deliberately narrower than the removed row-batch keys.
    // One side must be a packed scalar strip, while the other is one packed
    // dense [periodRows, runElements] matrix shared by every outer period.
    // Exact input lengths prove that neither side has an unmodelled higher-
    // dimensional broadcast or carry.
    const uint64_t scalarStep = selfScalar
        ? tiling.selfRowStep
        : tiling.otherRowStep;
    const uint64_t denseStep = selfScalar
        ? tiling.otherRowStep
        : tiling.selfRowStep;
    if (scalarStep != 1 || denseStep != tiling.runElements) {
        return false;
    }

    const uint64_t periodRows = tiling.periodRows;
    const uint64_t periodCount = tiling.rowCount / periodRows;
    uint64_t denseLength = 0;
    uint64_t scalarLength = 0;
    if (!MultiplyWithoutOverflow(
            periodRows, tiling.runElements, denseLength) ||
        !MultiplyWithoutOverflow(periodCount, periodRows, scalarLength)) {
        return false;
    }
    const uint64_t actualScalarLength = selfScalar
        ? tiling.selfElements
        : tiling.otherElements;
    const uint64_t actualDenseLength = selfScalar
        ? tiling.otherElements
        : tiling.selfElements;
    if (actualScalarLength != scalarLength ||
        actualDenseLength != denseLength) {
        return false;
    }

    const uint64_t availableAiv = GetAvailableInnerRunAiv(target);
    const uint64_t currentSizeLimitedCores = std::max<uint64_t>(
        tiling.totalElements / tiling.tileElements, 1);
    const uint64_t currentCoreCount = std::max<uint64_t>(
        std::min<uint64_t>(
            std::min<uint64_t>(
                tiling.rowCount, currentSizeLimitedCores),
            availableAiv),
        FALLBACK_BLOCK_DIM);
    const uint64_t candidateCoreCount = std::max<uint64_t>(
        std::min<uint64_t>(periodCount, availableAiv),
        FALLBACK_BLOCK_DIM);
    uint64_t currentIssueCount = 0;
    uint64_t candidateIssueCount = 0;
    // key9 issues one MTE2, one scalar GM read, one CompareScalar and one
    // MTE3 per row.  The candidate adds one dense-period MTE2 per active core,
    // then one scalar-strip MTE2 and one MTE3 per period while retaining the
    // same row-wise CompareScalar count.
    if (!MultiplyWithoutOverflow(
            tiling.rowCount, 4, currentIssueCount) ||
        !MultiplyWithoutOverflow(periodCount, 2, candidateIssueCount) ||
        candidateIssueCount >
            std::numeric_limits<uint64_t>::max() -
                tiling.rowCount) {
        return false;
    }
    candidateIssueCount += tiling.rowCount;
    if (candidateIssueCount >
        std::numeric_limits<uint64_t>::max() - candidateCoreCount) {
        return false;
    }
    candidateIssueCount += candidateCoreCount;
    if (CeilDiv(candidateIssueCount, candidateCoreCount) >=
        CeilDiv(currentIssueCount, currentCoreCount)) {
        return false;
    }

    const uint32_t typeSize = TypeSize(dataType);
    uint64_t executionPeriodElements = 0;
    if (typeSize == 0 ||
        !MultiplyWithoutOverflow(
            periodRows, tiling.tileElements, executionPeriodElements) ||
        executionPeriodElements >
            std::numeric_limits<uint32_t>::max() / typeSize ||
        executionPeriodElements > std::numeric_limits<uint32_t>::max() ||
        EstimateCrossScalarPeriodUbBytes(
            tiling, typeSize, periodRows) >
            FAST_PATH_UB_LIMIT) {
        return false;
    }

    tiling.batchRows = static_cast<uint32_t>(periodRows);
    key = selfScalar
        ? BroadcastKey::CROSS_PERIOD_SELF_SCALAR
        : BroadcastKey::CROSS_PERIOD_OTHER_SCALAR;
    return true;
}

uint64_t EstimateInnerRunDoubleBufferUbBytes(const BroadcastTiling &tiling,
    uint32_t typeSize, uint32_t batchRows)
{
    // period tile 让跨行变化的一侧和输出各持有两个 batchRows slot；
    // 复用侧只保留一个 row slot。FP16/FP32 共用的 mask/ones/select
    // TBuf 仍各保留一份，因为每个 tile 内的 Vector 行顺序执行。
    const uint64_t inputBytes =
        static_cast<uint64_t>(tiling.tileElements) * typeSize;
    const uint64_t outputBytes =
        AlignUp(tiling.tileElements, DATA_COPY_ALIGN_BYTES);
    const uint64_t maskBytes = AlignUp(
        CeilDiv(tiling.tileElements, 8), DATA_COPY_ALIGN_BYTES);
    const uint64_t selectBytes =
        static_cast<uint64_t>(tiling.tileElements) * sizeof(uint16_t);
    return (1 + 2 * static_cast<uint64_t>(batchRows)) * inputBytes +
        2 * static_cast<uint64_t>(batchRows) * outputBytes +
        maskBytes + 2 * selectBytes;
}

bool HasAdjacentPeriodReuse(const BroadcastTiling &tiling, bool reuseSelf);

uint64_t EstimateInt32SingleBufferRowBatchUbBytes(const BroadcastTiling &tiling, uint32_t batchRows)
{
    if (USE_INT32_UB_BROADCAST) {
        // The reused input queue retains one row; changing/output queues stay
        // row-pitched. Rows wider than dav-c220's 8-bit repeat-stride field
        // still need a disjoint materialized TBuf. Within that limit, reused
        // SELF feeds VMAX and reused OTHER feeds VMIN with repeat stride zero,
        // so neither owns a materialized copy. Min/Max+EQ still owns one flat
        // int32 scratch, one packed mask and one half zero tensor. Reused SELF
        // may additionally route to key20, whose explicit VSEL lowering owns
        // one persistent 32-byte scalar-one block. The result aliases the dead
        // scratch. Queue depth stays one; compiler UB reports remain authoritative.
        const uint64_t flatElements =
            static_cast<uint64_t>(tiling.tileElements) * batchRows;
        const uint64_t reusedRowBytes =
            static_cast<uint64_t>(tiling.tileElements) * sizeof(int32_t);
        const uint64_t flatInputBytes =
            flatElements * sizeof(int32_t);
        const uint64_t flatOutputBytes =
            static_cast<uint64_t>(batchRows) *
            AlignUp(tiling.tileElements, DATA_COPY_ALIGN_BYTES);
        const uint64_t flatMaskBytes = AlignUp(
            CeilDiv(flatElements, 8), DATA_COPY_ALIGN_BYTES);
        const uint64_t flatHalfBytes =
            flatElements * sizeof(uint16_t);
        const bool reuseSelf =
            tiling.selfRowStep == 0 && tiling.otherRowStep != 0;
        const bool aliasOutputScratch =
            reuseSelf && !HasAdjacentPeriodReuse(tiling, true);
        constexpr uint64_t UB_BANK_CYCLE_BYTES =
            48U * DATA_COPY_ALIGN_BYTES;
        const uint64_t legacyScratchPhase =
            (flatOutputBytes + flatMaskBytes) % UB_BANK_CYCLE_BYTES;
        const uint64_t outputStorageBytes =
            !aliasOutputScratch
            ? flatOutputBytes
            : tiling.tileElements >= INT32_BASE_TILE_CANDIDATE
            ? legacyScratchPhase : 0;
        const uint64_t rowStrideBlocks =
            static_cast<uint64_t>(tiling.tileElements) * sizeof(int32_t) /
            DATA_COPY_ALIGN_BYTES;
        const bool oneSideReused =
            (tiling.selfRowStep == 0 && tiling.otherRowStep != 0) ||
            (tiling.otherRowStep == 0 && tiling.selfRowStep != 0);
        const bool useStridedMinMax =
            oneSideReused &&
            tiling.tileElements % INT32_MAX_REPEAT_ELEMENTS == 0 &&
            rowStrideBlocks <= MAX_BINARY_REPEAT_STRIDE_BLOCKS;
        const uint64_t materializedReusedBytes =
            batchRows > 1 && !useStridedMinMax
            ? flatInputBytes
            : 0;
        const uint64_t specializedSelectOneBytes =
            reuseSelf ? DATA_COPY_ALIGN_BYTES
            : 0;
        return reusedRowBytes + 2 * flatInputBytes +
            materializedReusedBytes + outputStorageBytes + flatMaskBytes +
            flatHalfBytes + specializedSelectOneBytes;
    }

    // Queue depth remains one.  The reused input owns one INT32 row; the
    // changing input and bool output each own one batchRows-row slot.
    // CompareCompute<int32_t> scratch follows the selected exact lowering.
    // Max/EQ owns one packed mask, one INT32 scratch row and one half row;
    // reused SELF key20 adds one 32-byte scalar-one block. The dead extrema
    // scratch is reinterpreted as the Select result;
    // the legacy sign-difference chain owns four masks, three INT32 rows and
    // five half rows. This is a source-level budget; the compiler UB report
    // remains authoritative.
    const uint64_t inputRowBytes =
        static_cast<uint64_t>(tiling.tileElements) * sizeof(int32_t);
    const uint64_t outputRowBytes =
        AlignUp(tiling.tileElements, DATA_COPY_ALIGN_BYTES);
    const uint64_t maskBytes = AlignUp(
        CeilDiv(tiling.tileElements, 8), DATA_COPY_ALIGN_BYTES);
    const uint64_t halfRowBytes =
        static_cast<uint64_t>(tiling.tileElements) * sizeof(uint16_t);
    if (USE_INT32_MAX_EQ) {
        const uint64_t specializedSelectOneBytes =
            tiling.selfRowStep == 0 && tiling.otherRowStep != 0
            ? DATA_COPY_ALIGN_BYTES
            : 0;
        return (2 + static_cast<uint64_t>(batchRows)) * inputRowBytes +
            static_cast<uint64_t>(batchRows) * outputRowBytes +
            maskBytes + halfRowBytes + specializedSelectOneBytes;
    }
    return (4 + static_cast<uint64_t>(batchRows)) * inputRowBytes +
        static_cast<uint64_t>(batchRows) * outputRowBytes +
        4 * maskBytes + 5 * halfRowBytes;
}

uint64_t EstimateInt32DoubleBufferFlatUbBytes(
    const BroadcastTiling &tiling, uint32_t batchRows)
{
    // The flat INT32 executor already accounts for one changing-input slot
    // and one output slot in the single-buffer estimate. The INT32 key10/11
    // specialization ping-pongs only the changing input; VECOUT and the
    // compact reused row remain single-buffered.
    const uint64_t flatInputBytes =
        static_cast<uint64_t>(tiling.tileElements) * batchRows * sizeof(int32_t);
    return EstimateInt32SingleBufferRowBatchUbBytes(tiling, batchRows) +
        flatInputBytes;
}

uint64_t EstimateInt32GroupedCrossOuterUbBytes(
    const BroadcastTiling &tiling, uint32_t batchRows,
    uint32_t outputGroupRows)
{
    // The bounded cross-outer executor owns one row-pitched reused group,
    // one packed changing batch and one complete packed output panel.  Its
    // exact INT32 chain keeps a disjoint extrema tensor, packed mask and half
    // result; unlike key10, the output panel cannot alias extrema because it
    // survives across every changing batch in the period.
    const uint64_t inputRowBytes =
        static_cast<uint64_t>(tiling.tileElements) * sizeof(int32_t);
    const uint64_t computeElements =
        static_cast<uint64_t>(batchRows) * tiling.tileElements;
    const uint64_t reusedQueueBytes =
        static_cast<uint64_t>(outputGroupRows) * inputRowBytes;
    const uint64_t changingQueueBytes =
        static_cast<uint64_t>(batchRows) * inputRowBytes;
    // G=2 can retain a complete output panel and issue one contiguous MTE3.
    // G=4 would spend most of UB on that lifetime, so it retains only one
    // G x batch panel and writes it with one bounded-stride MTE3 per batch.
    // Both layouts preserve the final (outer,row,column) order.
    const bool streamOutputByBatch = outputGroupRows >= 4;
    const uint64_t outputRows = static_cast<uint64_t>(outputGroupRows) *
        (streamOutputByBatch ? batchRows : tiling.periodRows);
    const uint64_t outputQueueBytes = outputRows *
        AlignUp(tiling.tileElements, DATA_COPY_ALIGN_BYTES);
    const uint64_t extremaBytes = computeElements * sizeof(int32_t);
    const uint64_t maskBytes = AlignUp(
        CeilDiv(computeElements, 8), DATA_COPY_ALIGN_BYTES);
    const uint64_t halfBytes = computeElements * sizeof(uint16_t);
    const bool reuseSelf =
        tiling.selfRowStep == 0 && tiling.otherRowStep != 0;
    const uint64_t selectOneBytes =
        reuseSelf ? DATA_COPY_ALIGN_BYTES : 0;
    // Reused-OTHER policies retain the established 256-byte SELF bank phase.
    const uint64_t reusedOtherPhaseBytes = reuseSelf ? 0 : 256;
    return reusedQueueBytes + changingQueueBytes + outputQueueBytes +
        extremaBytes + maskBytes + halfBytes + selectOneBytes +
        reusedOtherPhaseBytes;
}

uint64_t EstimateInt32CompactGatherUbBytes(
    const BroadcastTiling &tiling, uint32_t batchRows,
    uint32_t gatherIndexCount)
{
    const uint64_t computeGroupRows = std::min<uint64_t>(
        batchRows,
        DATA_COPY_ALIGN_BYTES / GreatestCommonDivisor(
            static_cast<uint32_t>(tiling.runElements), DATA_COPY_ALIGN_BYTES));
    const uint64_t computeElements = AlignUp(
        computeGroupRows * tiling.runElements,
        INT32_MAX_REPEAT_ELEMENTS);
    const uint64_t reusedQueueBytes =
        static_cast<uint64_t>(tiling.tileElements) * sizeof(int32_t);
    const uint64_t changingQueueBytes =
        static_cast<uint64_t>(tiling.tileElements) * batchRows * sizeof(int32_t);
    const uint64_t changingGuardBytes = AlignUp(
        static_cast<uint64_t>(INT32_MAX_REPEAT_ELEMENTS - 1U) *
            sizeof(int32_t),
        DATA_COPY_ALIGN_BYTES);
    const uint64_t outputQueueBytes =
        static_cast<uint64_t>(batchRows) *
        AlignUp(tiling.tileElements, DATA_COPY_ALIGN_BYTES);
    const uint64_t maskBytes = AlignUp(
        CeilDiv(computeElements, 8), DATA_COPY_ALIGN_BYTES);
    const uint64_t halfScratchBytes = computeElements * sizeof(uint16_t);
    const uint64_t materializedBytes = computeElements * sizeof(int32_t);
    const uint64_t maximumBytes = computeElements * sizeof(int32_t);
    const uint64_t lookupBytes =
        static_cast<uint64_t>(gatherIndexCount) * sizeof(uint32_t);
    // key21 pipelines complete periods: changing VECIN and packed VECOUT use
    // two physical slots so the next MTE2 and previous MTE3 can overlap the
    // current Vector chain.  The compact reused row remains single-buffered.
    return reusedQueueBytes + 2 * (changingQueueBytes + changingGuardBytes) +
        2 * outputQueueBytes +
        maskBytes + halfScratchBytes +
        materializedBytes + maximumBytes + lookupBytes +
        DATA_COPY_ALIGN_BYTES;
}

uint64_t EstimateBf16CompactGatherUbBytes(
    const BroadcastTiling &tiling, uint32_t batchRows,
    uint32_t gatherIndexCount)
{
    const uint32_t typeSize = sizeof(uint16_t);
    const uint64_t computeGroupRows = std::min<uint64_t>(
        batchRows,
        DATA_COPY_ALIGN_BYTES / GreatestCommonDivisor(
            static_cast<uint32_t>(tiling.runElements),
            DATA_COPY_ALIGN_BYTES));
    const uint64_t computeAlignment = VECTOR_BYTES / typeSize;
    const uint64_t computeElements = AlignUp(
        computeGroupRows * tiling.runElements, computeAlignment);
    const uint64_t reusedQueueBytes =
        static_cast<uint64_t>(tiling.tileElements) * typeSize;
    const uint64_t changingQueueBytes =
        static_cast<uint64_t>(tiling.tileElements) * batchRows * typeSize;
    const uint64_t changingGuardBytes = AlignUp(
        (computeAlignment - 1U) * typeSize,
        DATA_COPY_ALIGN_BYTES);
    const uint64_t outputQueueBytes =
        static_cast<uint64_t>(batchRows) *
        AlignUp(tiling.tileElements, DATA_COPY_ALIGN_BYTES);
    const uint64_t maskBytes = AlignUp(
        CeilDiv(computeElements, 8), DATA_COPY_ALIGN_BYTES);
    const uint64_t halfScratchBytes =
        computeElements * sizeof(uint16_t);
    const uint64_t fp32CastBytes =
        2 * computeElements * sizeof(float);
    const uint64_t materializedBytes = computeElements * typeSize;
    const uint64_t lookupBytes =
        static_cast<uint64_t>(gatherIndexCount) * sizeof(uint32_t);

    // The compact policy owns depth-2 changing and output queues. BF16 keeps
    // the existing Cast -> Compare -> Select -> Cast compute contract; only
    // the physical row layout and the number of chain launches change.
    return reusedQueueBytes +
        2 * (changingQueueBytes + changingGuardBytes) +
        2 * outputQueueBytes + maskBytes + 2 * halfScratchBytes +
        fp32CastBytes + materializedBytes + lookupBytes;
}

uint64_t EstimateInt8CompactGatherUbBytes(
    const BroadcastTiling &tiling, uint32_t batchRows,
    uint32_t gatherIndexCount)
{
    const uint32_t typeSize = sizeof(int8_t);
    const uint64_t computeGroupRows = std::min<uint64_t>(
        batchRows,
        DATA_COPY_ALIGN_BYTES / GreatestCommonDivisor(
            static_cast<uint32_t>(tiling.runElements),
            DATA_COPY_ALIGN_BYTES));
    const uint64_t computeAlignment = VECTOR_BYTES / typeSize;
    const uint64_t computeElements = AlignUp(
        computeGroupRows * tiling.runElements, computeAlignment);
    const uint64_t reusedQueueBytes =
        static_cast<uint64_t>(tiling.tileElements) * typeSize;
    const uint64_t changingQueueBytes =
        static_cast<uint64_t>(tiling.tileElements) * batchRows * typeSize;
    const uint64_t changingGuardBytes = AlignUp(
        (computeAlignment - 1U) * typeSize,
        DATA_COPY_ALIGN_BYTES);
    const uint64_t outputQueueBytes =
        static_cast<uint64_t>(batchRows) *
        AlignUp(tiling.tileElements, DATA_COPY_ALIGN_BYTES);
    const uint64_t maskBytes = AlignUp(
        CeilDiv(computeElements, 8), DATA_COPY_ALIGN_BYTES);
    const uint64_t halfScratchBytes =
        computeElements * sizeof(uint16_t);
    const uint64_t halfCastBytes =
        2 * computeElements * sizeof(uint16_t);
    const uint64_t materializedBytes = computeElements * typeSize;
    const uint64_t lookupBytes =
        static_cast<uint64_t>(gatherIndexCount) * sizeof(uint32_t);

    // INT8 keeps the exact int8 -> half -> Compare -> Select -> uint8 chain.
    // Compact periods change only transport geometry and chain granularity.
    return reusedQueueBytes +
        2 * (changingQueueBytes + changingGuardBytes) +
        2 * outputQueueBytes + maskBytes + 2 * halfScratchBytes +
        halfCastBytes + materializedBytes + lookupBytes;
}

struct CompactGatherReciprocal {
    uint32_t multiplier = 0;
    uint32_t shift = 0;
};

bool FindExactCompactGatherReciprocal(
    uint32_t divisor, uint32_t indexCount,
    CompactGatherReciprocal &reciprocal)
{
    if (divisor == 0 || indexCount == 0) {
        return false;
    }
    const uint64_t maxIndex = static_cast<uint64_t>(indexCount - 1);
    const uint64_t maxQuotient = maxIndex / divisor;
    for (uint32_t shift = 1; shift < 31; ++shift) {
        const uint64_t scale = uint64_t{1} << shift;
        const uint64_t multiplier = CeilDiv(scale, divisor);
        if (multiplier > static_cast<uint64_t>(
                std::numeric_limits<int32_t>::max()) ||
            maxIndex * multiplier > static_cast<uint64_t>(
                std::numeric_limits<int32_t>::max())) {
            continue;
        }

        bool exact = true;
        for (uint64_t quotient = 0; quotient <= maxQuotient; ++quotient) {
            const uint64_t intervalEnd = std::min<uint64_t>(
                maxIndex, (quotient + 1) * divisor - 1);
            if ((intervalEnd * multiplier >> shift) != quotient) {
                exact = false;
                break;
            }
        }
        if (exact) {
            reciprocal.multiplier = static_cast<uint32_t>(multiplier);
            reciprocal.shift = shift;
            return true;
        }
    }
    return false;
}

bool ConfigureInt32CompactGather(const TargetInfo &target,
    BroadcastTiling &tiling, ge::DataType dataType, uint32_t blockDim)
{
    // This specialization removes row padding, so it is useful only for a
    // packed, one-segment changing rectangle. The kernel now builds uint32
    // byte offsets directly in UB, so admissibility is governed by the lookup
    // table and UB budgets rather than the old signed-byte index range.
    if (dataType != ge::DT_INT32 || !USE_INT32_ROW_BATCH ||
        !USE_INT32_MAX_EQ || !USE_INT32_UB_BROADCAST || blockDim == 0 ||
        tiling.segmentCount != 1 || tiling.batchRows < 2 ||
        tiling.selfMode != INNER_RUN_CONTIGUOUS ||
        tiling.otherMode != INNER_RUN_CONTIGUOUS ||
        tiling.runElements <= COMPACT_GATHER_REPEAT_ELEMENTS ||
        tiling.runElements >= tiling.tileElements) {
        return false;
    }
    const bool reuseSelf = tiling.selfRowStep == 0 &&
        tiling.otherRowStep == tiling.runElements;
    const bool reuseOther = tiling.otherRowStep == 0 &&
        tiling.selfRowStep == tiling.runElements;
    if (reuseSelf == reuseOther) {
        return false;
    }

    const uint32_t runElements = static_cast<uint32_t>(tiling.runElements);
    const uint32_t legacyPhaseCount = runElements /
        GreatestCommonDivisor(runElements, COMPACT_GATHER_REPEAT_ELEMENTS);
    const uint32_t legacyGatherIndexCount =
        legacyPhaseCount * COMPACT_GATHER_REPEAT_ELEMENTS;
    // GatherRows materializes one aligned compute group and restarts from the
    // beginning of the reused row for every group. It consumes only this
    // prefix of the modulo sequence; generating a complete lcm(run, 64) phase
    // cycle is unnecessary when that cycle is longer.
    const uint32_t computeGroupRows = std::min<uint32_t>(
        tiling.batchRows,
        DATA_COPY_ALIGN_BYTES / GreatestCommonDivisor(
            runElements, DATA_COPY_ALIGN_BYTES));
    // Resident key22 executes the exact chain repeatedly on the same compact
    // group.  Round that group's physical extent to a complete pair of INT32
    // repeats so Max/Cast can use their validated Level-0 lowering instead of
    // re-entering count mode for every 832-element group at run=100.  Key21
    // keeps its established 64-element lookup prefix and routing contract.
    const uint32_t gatherAlignment =
        HasAdjacentPeriodReuse(tiling, reuseSelf)
        ? INT32_DIRECT_COUNT_ELEMENTS
        : COMPACT_GATHER_REPEAT_ELEMENTS;
    const uint32_t gatherIndexCount = static_cast<uint32_t>(AlignUp(
        static_cast<uint64_t>(computeGroupRows) * runElements,
        gatherAlignment));
    const uint32_t gatherRepeatCount =
        gatherIndexCount / COMPACT_GATHER_REPEAT_ELEMENTS;
    // Preserve the established key21 routing envelope: use the former full
    // phase-cycle limit and UB budget for admission, then allocate and prepare
    // only the prefix the selected executor actually consumes. This prevents
    // freed lookup bytes from silently routing new hidden shapes to key21.
    if (legacyPhaseCount == 0 || legacyPhaseCount > 255 ||
        gatherRepeatCount == 0 || gatherRepeatCount > 255) {
        return false;
    }
    CompactGatherReciprocal reciprocal{};
    if (!FindExactCompactGatherReciprocal(
            runElements, gatherIndexCount, reciprocal)) {
        return false;
    }
    // Compact gather must earn its place without reducing the row batch chosen
    // by the row-pitched planner. A smaller batch adds period/queue work and,
    // for wide runs, can cost more than packed transport saves.
    if (EstimateInt32CompactGatherUbBytes(
            tiling, tiling.batchRows, legacyGatherIndexCount) >
        UsableTpipeUbBytes(target.ubBytes)) {
        return false;
    }
    // A resident reused row makes adjacent full periods independent slices
    // of one packed changing stream.  When two complete periods fit in the
    // established double-buffer budget, reserve one queue slot for both so
    // the Device can replace two sub-16KiB transfers with one larger MTE2 and
    // one larger MTE3.  The Device still validates physical contiguity and
    // falls back to a single period at domain/core boundaries.
    if (tiling.batchRows == tiling.periodRows &&
        tiling.periodRows <= std::numeric_limits<uint32_t>::max() / 2U &&
        HasAdjacentPeriodReuse(tiling, reuseSelf)) {
        const uint32_t pairedBatchRows =
            static_cast<uint32_t>(tiling.periodRows) * 2U;
        if (EstimateInt32CompactGatherUbBytes(
                tiling, pairedBatchRows, legacyGatherIndexCount) <=
            UsableTpipeUbBytes(target.ubBytes)) {
            tiling.batchRows = pairedBatchRows;
        }
    }
    tiling.gatherIndexCount = gatherIndexCount;
    // The smallest row group whose packed bool result starts on a 32-byte
    // boundary.  The same group also aligns INT32 input starts.
    tiling.repeatElements = computeGroupRows;
    // INNER_RUN keys do not consume the materialized-period fields. Reuse
    // their existing payload slots so this experiment does not increase the
    // 320-byte TilingData copied to every AIV.
    tiling.paddedRepeatElements = reciprocal.multiplier;
    tiling.periodCount = reciprocal.shift;
    return true;
}

bool ConfigureBf16CompactGather(const TargetInfo &target,
    BroadcastTiling &tiling, ge::DataType dataType, uint32_t blockDim)
{
    // Start with the already proven resident narrow-row family. Unlike the
    // established key23/24 executor, this candidate stores a complete changing
    // period in packed form and executes the BF16->FP32 comparison chain over
    // aligned eight-row groups instead of relaunching it once per row.
    if (dataType != ge::DT_BF16 || blockDim == 0 ||
        tiling.segmentCount != 1 || tiling.batchRows < 2 ||
        tiling.periodRows == 0 ||
        tiling.periodRows > std::numeric_limits<uint32_t>::max() ||
        tiling.selfMode != INNER_RUN_CONTIGUOUS ||
        tiling.otherMode != INNER_RUN_CONTIGUOUS ||
        tiling.runElements <= COMPACT_GATHER_REPEAT_ELEMENTS ||
        tiling.runElements >= tiling.tileElements) {
        return false;
    }
    const bool reuseSelf = tiling.selfRowStep == 0 &&
        tiling.otherRowStep == tiling.runElements;
    const bool reuseOther = tiling.otherRowStep == 0 &&
        tiling.selfRowStep == tiling.runElements;
    if (reuseSelf == reuseOther) {
        return false;
    }

    const uint32_t runElements = static_cast<uint32_t>(tiling.runElements);
    const uint32_t periodRows = static_cast<uint32_t>(tiling.periodRows);
    const uint32_t computeGroupRows = std::min<uint32_t>(
        BATCH_ROWS,
        DATA_COPY_ALIGN_BYTES / GreatestCommonDivisor(
            runElements, DATA_COPY_ALIGN_BYTES));
    const uint32_t computeAlignment =
        VECTOR_BYTES / static_cast<uint32_t>(sizeof(uint16_t));
    const uint32_t gatherRepeatElements = computeAlignment;
    const uint32_t gatherIndexCount = static_cast<uint32_t>(AlignUp(
        static_cast<uint64_t>(computeGroupRows) * runElements,
        computeAlignment));
    const uint32_t gatherRepeatCount =
        gatherIndexCount / gatherRepeatElements;
    const uint32_t legacyPhaseCount = runElements /
        GreatestCommonDivisor(runElements, gatherRepeatElements);
    const uint32_t legacyGatherIndexCount =
        legacyPhaseCount * gatherRepeatElements;
    if (computeGroupRows == 0 || legacyPhaseCount == 0 ||
        legacyPhaseCount > 255 || gatherRepeatCount == 0 ||
        gatherRepeatCount > 255) {
        return false;
    }

    CompactGatherReciprocal reciprocal{};
    if (!FindExactCompactGatherReciprocal(
            runElements, gatherIndexCount, reciprocal) ||
        EstimateBf16CompactGatherUbBytes(
            tiling, periodRows, legacyGatherIndexCount) >
            UsableTpipeUbBytes(target.ubBytes)) {
        return false;
    }

    // One slot now owns a complete period. This is the physical change under
    // test: one packed MTE2/MTE3 period and a small number of flat Vector
    // groups replace eight-row pitched transfers plus per-row compute chains.
    tiling.batchRows = periodRows;
    tiling.gatherIndexCount = gatherIndexCount;
    tiling.repeatElements = computeGroupRows;
    tiling.paddedRepeatElements = reciprocal.multiplier;
    tiling.periodCount = reciprocal.shift;
    return true;
}

bool ConfigureInt8CompactGather(const TargetInfo &target,
    BroadcastTiling &tiling, ge::DataType dataType, uint32_t blockDim)
{
    if (dataType != ge::DT_INT8 || blockDim == 0 ||
        tiling.segmentCount != 1 || tiling.batchRows < 2 ||
        tiling.periodRows == 0 ||
        tiling.periodRows > std::numeric_limits<uint32_t>::max() ||
        tiling.selfMode != INNER_RUN_CONTIGUOUS ||
        tiling.otherMode != INNER_RUN_CONTIGUOUS ||
        tiling.runElements <= COMPACT_GATHER_REPEAT_ELEMENTS ||
        tiling.runElements >= tiling.tileElements ||
        tiling.runElements % 2U != 0) {
        return false;
    }
    const bool reuseSelf = tiling.selfRowStep == 0 &&
        tiling.otherRowStep == tiling.runElements;
    const bool reuseOther = tiling.otherRowStep == 0 &&
        tiling.selfRowStep == tiling.runElements;
    if (reuseSelf == reuseOther) {
        return false;
    }

    const uint32_t runElements = static_cast<uint32_t>(tiling.runElements);
    const uint32_t periodRows = static_cast<uint32_t>(tiling.periodRows);
    // A compact group boundary must also be a 32-byte boundary in the packed
    // changing/output tensors.  Unlike row-pitched batching, this group may
    // not be capped at BATCH_ROWS: run=126 needs 16 rows (2016 bytes), while
    // a 12-row cap would place the next Vector input at byte 1512.
    const uint32_t computeGroupRows = std::min<uint32_t>(
        periodRows,
        DATA_COPY_ALIGN_BYTES / GreatestCommonDivisor(
            runElements, DATA_COPY_ALIGN_BYTES));
    const uint32_t computeAlignment =
        VECTOR_BYTES / static_cast<uint32_t>(sizeof(int8_t));
    // C220 Gather supports only 2-byte and 4-byte payload elements.  Pair
    // adjacent INT8 values into uint16_t gather units; the row is even-sized,
    // so no pair crosses a logical row boundary.
    constexpr uint32_t gatherUnitBytes = sizeof(uint16_t);
    const uint32_t gatherRunElements = runElements / gatherUnitBytes;
    const uint32_t gatherRepeatElements = VECTOR_BYTES / gatherUnitBytes;
    const uint32_t computeBytes = static_cast<uint32_t>(AlignUp(
        static_cast<uint64_t>(computeGroupRows) * runElements,
        computeAlignment));
    const uint32_t gatherIndexCount = computeBytes / gatherUnitBytes;
    const uint32_t gatherRepeatCount =
        gatherIndexCount / gatherRepeatElements;
    const uint32_t legacyPhaseCount = gatherRunElements /
        GreatestCommonDivisor(gatherRunElements, gatherRepeatElements);
    const uint32_t legacyGatherIndexCount =
        legacyPhaseCount * gatherRepeatElements;
    if (computeGroupRows == 0 || legacyPhaseCount == 0 ||
        legacyPhaseCount > 255 || gatherRepeatCount == 0 ||
        gatherRepeatCount > 255) {
        return false;
    }

    CompactGatherReciprocal reciprocal{};
    if (!FindExactCompactGatherReciprocal(
            gatherRunElements, gatherIndexCount, reciprocal) ||
        EstimateInt8CompactGatherUbBytes(
            tiling, periodRows, legacyGatherIndexCount) >
            UsableTpipeUbBytes(target.ubBytes)) {
        return false;
    }

    tiling.batchRows = periodRows;
    tiling.gatherIndexCount = gatherIndexCount;
    tiling.repeatElements = computeGroupRows;
    tiling.paddedRepeatElements = reciprocal.multiplier;
    tiling.periodCount = reciprocal.shift;
    return true;
}

bool HasAdjacentPeriodReuse(
    const BroadcastTiling &tiling, bool reuseSelf)
{
    if (tiling.periodAxis == 0 || tiling.periodAxis >= tiling.rank) {
        return false;
    }
    // A completed period increments the nearest non-trivial axis above the
    // row axis.  A zero SELF stride there proves that the next period starts
    // from the same reused GM row.  More distant carries are handled by a
    // base comparison in the resident executor.
    for (uint32_t dimension = tiling.periodAxis; dimension > 0; --dimension) {
        const uint32_t index = dimension - 1;
        if (tiling.outputShape[index] <= 1) {
            continue;
        }
        return reuseSelf
            ? tiling.selfStride[index] == 0
            : tiling.otherStride[index] == 0;
    }
    return false;
}

bool HasAdjacentCompactPeriodReuse(
    const BroadcastTiling &tiling, bool reuseSelf)
{
    return tiling.batchRows >= tiling.periodRows &&
        HasAdjacentPeriodReuse(tiling, reuseSelf);
}

bool ShouldUseCrossOuterReuse(
    BroadcastTiling &tiling, ge::DataType dataType, uint32_t blockDim,
    uint64_t usableUbBytes)
{
    if (dataType != ge::DT_INT32 || blockDim == 0 ||
        !USE_INT32_ROW_BATCH || !USE_INT32_MAX_EQ ||
        !USE_INT32_UB_BROADCAST || tiling.segmentCount != 1 ||
        tiling.batchRows < 2 || tiling.periodRows == 0 ||
        tiling.tileElements == 0 || tiling.periodAxis == 0 ||
        tiling.periodAxis >= tiling.rank ||
        !IsInt32OneSideReusedInnerRun(tiling, dataType)) {
        return false;
    }

    const bool reuseSelf = tiling.selfRowStep == 0;
    uint32_t crossAxis = MAX_BROADCAST_DIMS;
    for (uint32_t dimension = 0;
         dimension < tiling.periodAxis;
         ++dimension) {
        if (tiling.outputShape[dimension] <= 1) {
            continue;
        }
        const uint64_t reusedStride = reuseSelf
            ? tiling.selfStride[dimension]
            : tiling.otherStride[dimension];
        const uint64_t changingStride = reuseSelf
            ? tiling.otherStride[dimension]
            : tiling.selfStride[dimension];
        if (reusedStride != 0 && changingStride == 0) {
            if (crossAxis != MAX_BROADCAST_DIMS) {
                return false;
            }
            crossAxis = dimension;
        }
    }
    if (crossAxis == MAX_BROADCAST_DIMS) {
        return false;
    }

    for (uint32_t dimension = 0; dimension < crossAxis; ++dimension) {
        if (tiling.outputShape[dimension] > 1) {
            return false;
        }
    }
    for (uint32_t dimension = crossAxis + 1;
         dimension < tiling.periodAxis;
         ++dimension) {
        if (tiling.outputShape[dimension] <= 1) {
            continue;
        }
        const uint64_t reusedStride = reuseSelf
            ? tiling.selfStride[dimension]
            : tiling.otherStride[dimension];
        if (reusedStride != 0) {
            return false;
        }
    }

    const uint64_t outerCount = tiling.outputShape[crossAxis];
    if (outerCount < 2 || tiling.rowCount % outerCount != 0) {
        return false;
    }
    const uint64_t rowsPerOuter = tiling.rowCount / outerCount;
    if (rowsPerOuter % tiling.periodRows != 0) {
        return false;
    }
    const uint64_t uniquePeriodCount = rowsPerOuter / tiling.periodRows;
    uint64_t batchesPerPeriod =
        CeilDiv(tiling.periodRows, tiling.batchRows);

    if (INT32_CROSS_OUTER_OUTPUT_GROUP > 1) {
        const uint64_t groupCount = CeilDiv(
            outerCount,
            static_cast<uint64_t>(INT32_CROSS_OUTER_OUTPUT_GROUP));
        const uint64_t changingRowStep = reuseSelf
            ? tiling.otherRowStep
            : tiling.selfRowStep;
        const uint64_t reusedOuterStride = reuseSelf
            ? tiling.selfStride[crossAxis]
            : tiling.otherStride[crossAxis];
        const uint64_t rowStrideBlocks =
            static_cast<uint64_t>(tiling.tileElements) * sizeof(int32_t) /
            DATA_COPY_ALIGN_BYTES;
        if (uniquePeriodCount != 1 ||
            batchesPerPeriod <= CROSS_OUTER_MAX_BATCHES_PER_PERIOD ||
            batchesPerPeriod > 16 ||
            groupCount < blockDim ||
            tiling.runElements != tiling.tileElements ||
            changingRowStep != tiling.runElements ||
            reusedOuterStride < tiling.runElements ||
            (reusedOuterStride - tiling.runElements) >
                std::numeric_limits<uint32_t>::max() / sizeof(int32_t) ||
            tiling.tileElements % INT32_MAX_REPEAT_ELEMENTS != 0 ||
            rowStrideBlocks > MAX_BINARY_REPEAT_STRIDE_BLOCKS ||
            tiling.periodRows >
                std::numeric_limits<uint32_t>::max() /
                    INT32_CROSS_OUTER_OUTPUT_GROUP) {
            return false;
        }

        // A grouped panel may spend UB on output lifetime, but it may not buy
        // that lifetime by increasing the number of exact compute leaves.
        // Search the largest legal batch so the candidate's K is never above
        // the already-selected key10/key11 baseline K.
        const uint64_t baselineBatchesPerPeriod = batchesPerPeriod;
        uint32_t selectedBatchRows = 0;
        uint64_t selectedBatchesPerPeriod = 0;
        const uint32_t maximumCandidateRows = static_cast<uint32_t>(
            std::min<uint64_t>(tiling.batchRows, tiling.periodRows));
        for (uint32_t candidateRows = maximumCandidateRows;
             candidateRows >= 2;
             --candidateRows) {
            const uint64_t candidateBatches =
                CeilDiv(tiling.periodRows, candidateRows);
            if (candidateBatches <= CROSS_OUTER_MAX_BATCHES_PER_PERIOD ||
                candidateBatches > 16 ||
                candidateBatches > baselineBatchesPerPeriod) {
                continue;
            }
            const uint64_t tailRows = tiling.periodRows -
                (candidateBatches - 1) * candidateRows;
            const uint64_t minimumRows = std::min<uint64_t>(
                candidateRows, tailRows);
            const uint64_t maximumOutputGapBytes =
                (tiling.periodRows - minimumRows) * tiling.tileElements;
            if ((static_cast<uint64_t>(candidateRows) *
                    tiling.tileElements) %
                        INT32_DIRECT_COUNT_ELEMENTS != 0 ||
                (tailRows * tiling.tileElements) %
                        INT32_DIRECT_COUNT_ELEMENTS != 0 ||
                maximumOutputGapBytes >
                    std::numeric_limits<uint32_t>::max() ||
                minimumRows * tiling.runElements * sizeof(int32_t) <
                    CROSS_OUTER_SINGLE_PERIOD_MIN_DMA_BYTES ||
                EstimateInt32GroupedCrossOuterUbBytes(
                    tiling, candidateRows,
                    INT32_CROSS_OUTER_OUTPUT_GROUP) > usableUbBytes) {
                continue;
            }
            selectedBatchRows = candidateRows;
            selectedBatchesPerPeriod = candidateBatches;
            break;
        }
        if (selectedBatchRows == 0) {
            return false;
        }

        // Baseline key10/key11: one reused MTE2 plus K changing MTE2 and K
        // output MTE3 commands per outer coordinate. G=2 retains a complete
        // output panel and needs one packed MTE3 per group. G=4 retains only
        // one batch panel and uses K bounded-stride MTE3 commands per group.
        // Demand a 25% total command reduction before promotion.
        const uint64_t baselineCommands = outerCount *
            (1 + 2 * baselineBatchesPerPeriod);
        const uint64_t outputCommandsPerGroup =
            INT32_CROSS_OUTER_OUTPUT_GROUP >= 4
            ? selectedBatchesPerPeriod : 1;
        const uint64_t candidateCommands = groupCount *
            (1 + selectedBatchesPerPeriod + outputCommandsPerGroup);
        if (candidateCommands * 4 > baselineCommands * 3) {
            return false;
        }

        tiling.batchRows = selectedBatchRows;
        return true;
    }

    if (batchesPerPeriod > CROSS_OUTER_MAX_BATCHES_PER_PERIOD) {
        return false;
    }
    const uint64_t tailBatchRows = tiling.periodRows -
        (batchesPerPeriod - 1) * tiling.batchRows;
    const uint64_t fullBatchRows = batchesPerPeriod == 1
        ? tailBatchRows
        : tiling.batchRows;
    const uint64_t minimumBatchRows =
        std::min<uint64_t>(fullBatchRows, tailBatchRows);
    const uint64_t minimumBatchBytes =
        minimumBatchRows * tiling.runElements * sizeof(int32_t);
    const bool establishedSchedule =
        uniquePeriodCount >= blockDim &&
        minimumBatchBytes >= CROSS_OUTER_MIN_DMA_BYTES;
    const bool singlePeriodSchedule =
        uniquePeriodCount == 1 && outerCount >= blockDim &&
        minimumBatchBytes >= CROSS_OUTER_SINGLE_PERIOD_MIN_DMA_BYTES;
    if ((!establishedSchedule && !singlePeriodSchedule) ||
        (fullBatchRows * tiling.tileElements) %
            INT32_DIRECT_COUNT_ELEMENTS != 0 ||
        (tailBatchRows * tiling.tileElements) %
            INT32_DIRECT_COUNT_ELEMENTS != 0) {
        return false;
    }

    const uint64_t baselineChangingBlocks =
        outerCount * tiling.periodRows;
    const uint64_t removedChangingBlocks =
        (outerCount - 1) * tiling.periodRows;
    const uint64_t addedReusedBlocks =
        outerCount * batchesPerPeriod;
    if (removedChangingBlocks <= addedReusedBlocks ||
        removedChangingBlocks - addedReusedBlocks <
            baselineChangingBlocks / 4) {
        return false;
    }

    return true;
}

bool ShouldUseNarrowCompactCrossOuterReuse(
    const BroadcastTiling &tiling, ge::DataType dataType, uint32_t blockDim)
{
    // BF16/INT8 compact gather has already proved that one complete changing
    // period is physically packed and that its modulo lookup fits in UB. The
    // cross-outer executor can therefore interchange the outer and period
    // loops without introducing a new transport or index representation.
    // Every changing period has the same row geometry and reuses the same
    // compact lookup, so multiple periods differ only in their GM base.
    if ((dataType != ge::DT_BF16 && dataType != ge::DT_INT8) ||
        blockDim == 0 || tiling.gatherIndexCount == 0 ||
        tiling.segmentCount != 1 || tiling.periodRows == 0 ||
        tiling.batchRows < tiling.periodRows || tiling.periodAxis == 0 ||
        tiling.periodAxis >= tiling.rank ||
        tiling.selfMode != INNER_RUN_CONTIGUOUS ||
        tiling.otherMode != INNER_RUN_CONTIGUOUS) {
        return false;
    }

    const bool reuseSelf = tiling.selfRowStep == 0 &&
        tiling.otherRowStep == tiling.runElements;
    const bool reuseOther = tiling.otherRowStep == 0 &&
        tiling.selfRowStep == tiling.runElements;
    if (reuseSelf == reuseOther) {
        return false;
    }

    uint32_t crossAxis = MAX_BROADCAST_DIMS;
    for (uint32_t dimension = 0;
         dimension < tiling.periodAxis;
         ++dimension) {
        if (tiling.outputShape[dimension] <= 1) {
            continue;
        }
        const uint64_t reusedStride = reuseSelf
            ? tiling.selfStride[dimension]
            : tiling.otherStride[dimension];
        const uint64_t changingStride = reuseSelf
            ? tiling.otherStride[dimension]
            : tiling.selfStride[dimension];
        if (reusedStride != 0 && changingStride == 0) {
            if (crossAxis != MAX_BROADCAST_DIMS) {
                return false;
            }
            crossAxis = dimension;
        }
    }
    if (crossAxis == MAX_BROADCAST_DIMS) {
        return false;
    }

    for (uint32_t dimension = 0; dimension < crossAxis; ++dimension) {
        if (tiling.outputShape[dimension] > 1) {
            return false;
        }
    }
    for (uint32_t dimension = crossAxis + 1;
         dimension < tiling.periodAxis;
         ++dimension) {
        if (tiling.outputShape[dimension] <= 1) {
            continue;
        }
        const uint64_t reusedStride = reuseSelf
            ? tiling.selfStride[dimension]
            : tiling.otherStride[dimension];
        if (reusedStride != 0) {
            return false;
        }
    }

    const uint64_t outerCount = tiling.outputShape[crossAxis];
    if (outerCount < blockDim || tiling.rowCount % outerCount != 0) {
        return false;
    }
    const uint64_t rowsPerOuter = tiling.rowCount / outerCount;
    if (rowsPerOuter % tiling.periodRows != 0) {
        return false;
    }
    const uint64_t uniquePeriodCount = rowsPerOuter / tiling.periodRows;

    // Match the proven 30 x 100 proxy in element space. Expressing this in
    // bytes would accidentally require the INT32 12 KiB threshold from a
    // BF16/INT8 period that is semantically identical but physically smaller.
    constexpr uint64_t MINIMUM_PERIOD_ELEMENTS = 3000;
    if (tiling.periodRows * tiling.runElements < MINIMUM_PERIOD_ELEMENTS) {
        return false;
    }

    const uint64_t baselineChangingBlocks =
        uniquePeriodCount * outerCount * tiling.periodRows;
    const uint64_t removedChangingBlocks =
        uniquePeriodCount * (outerCount - 1) * tiling.periodRows;
    const uint64_t addedReusedBlocks = uniquePeriodCount * outerCount;
    return removedChangingBlocks > addedReusedBlocks &&
        removedChangingBlocks - addedReusedBlocks >=
            baselineChangingBlocks / 4;
}


uint32_t ChooseInt32ReusedRowBatchRows(const BroadcastTiling &tiling,
    uint32_t blockDim, uint64_t ubBytes)
{
    if (blockDim == 0 || ubBytes == 0) {
        return 1;
    }

    // period 是广播基址保持线性递增的最大语义边界；core range 和
    // DataCopyPad 的 uint16_t blockCount 再给出两个硬上限。实际 period
    // chunk 或尾批不足 batchRows 时，Device 会自动缩短 currentRows。
    const uint64_t minRowsPerCore = tiling.rowCount / blockDim;
    const uint64_t maximumRows = std::min<uint64_t>(
        std::min<uint64_t>(
            tiling.periodRows, minRowsPerCore),
        std::numeric_limits<uint16_t>::max());
    if (maximumRows < 2 ||
        EstimateInt32SingleBufferRowBatchUbBytes(tiling, 2) > ubBytes) {
        return 1;
    }

    // UB 占用对 batchRows 单调递增。二分得到可容纳的最大整批，避免在
    // 大 period 上逐行回退试算。compiler UB report 仍是正式构建门禁。
    uint32_t low = 2;
    uint32_t high = static_cast<uint32_t>(maximumRows);
    uint32_t selected = 1;
    while (low <= high) {
        const uint32_t middle = low + (high - low) / 2;
        if (EstimateInt32SingleBufferRowBatchUbBytes(tiling, middle) <=
            ubBytes) {
            selected = middle;
            low = middle + 1;
        } else {
            high = middle - 1;
        }
    }
    return selected;
}

uint32_t ChooseInt32PipelinedRowBatchRows(const BroadcastTiling &tiling,
    uint32_t blockDim, uint64_t ubBytes)
{
    if (blockDim == 0 || ubBytes == 0) {
        return 0;
    }
    const uint64_t minRowsPerCore = tiling.rowCount / blockDim;
    const uint64_t maximumRows = std::min<uint64_t>(
        std::min<uint64_t>(tiling.periodRows, minRowsPerCore),
        std::numeric_limits<uint16_t>::max());
    if (maximumRows == 0 ||
        EstimateInt32DoubleBufferFlatUbBytes(tiling, 1) > ubBytes) {
        return 0;
    }

    uint32_t low = 1;
    uint32_t high = static_cast<uint32_t>(maximumRows);
    uint32_t selected = 0;
    while (low <= high) {
        const uint32_t middle = low + (high - low) / 2;
        if (EstimateInt32DoubleBufferFlatUbBytes(tiling, middle) <= ubBytes) {
            selected = middle;
            low = middle + 1;
        } else {
            high = middle - 1;
        }
    }
    return selected;
}

void ConfigureInt32ReusedRowBatch(const TargetInfo &target, BroadcastTiling &tiling,
    ge::DataType dataType, uint32_t blockDim)
{
    if (!USE_INT32_ROW_BATCH || blockDim == 0 ||
        !IsInt32OneSideReusedInnerRun(tiling, dataType)) {
        return;
    }

    const bool reuseSelf = tiling.selfRowStep == 0 &&
        tiling.otherRowStep != 0;
    const bool reuseOther = tiling.otherRowStep == 0 &&
        tiling.selfRowStep != 0;
    if (reuseSelf == reuseOther) {
        return;
    }

    const uint64_t changingRowStep = reuseSelf
        ? tiling.otherRowStep
        : tiling.selfRowStep;
    if (changingRowStep < tiling.runElements) {
        return;
    }

    // AllocInnerRunRows expresses the gap after the actual segment length.
    // The final segment can be shorter than tileElements, so validate the
    // largest gap rather than only rowStep-runElements.
    const uint64_t tailLength = tiling.runElements % tiling.tileElements;
    const uint64_t shortestSegment = tailLength == 0
        ? std::min<uint64_t>(tiling.runElements, tiling.tileElements)
        : tailLength;
    const uint64_t maximumSourceGapElements =
        changingRowStep - shortestSegment;
    if (maximumSourceGapElements >
            std::numeric_limits<uint32_t>::max() / sizeof(int32_t) ||
        tiling.runElements - shortestSegment >
            std::numeric_limits<uint32_t>::max()) {
        return;
    }

    tiling.batchRows = ChooseInt32ReusedRowBatchRows(
        tiling, blockDim, UsableTpipeUbBytes(target.ubBytes));
}

struct Int32TileCost {
    uint64_t exactVectorChains = 0;
    uint64_t mte2Calls = 0;
    uint64_t mte3Calls = 0;
};

bool EstimateInt32TileCost(const BroadcastTiling &tiling, uint32_t blockDim,
    uint32_t batchRows, Int32TileCost &cost)
{
    if (blockDim == 0 || batchRows == 0 || tiling.tileElements == 0 ||
        tiling.periodRows == 0 || tiling.rowCount % tiling.periodRows != 0) {
        return false;
    }

    uint64_t chunkCount = 0;
    uint64_t fastBatchCount = 0;
    uint64_t fallbackRows = 0;
    const auto accumulateChunks = [&](uint64_t chunkRows,
                                      uint64_t frequency) -> bool {
        if (chunkRows == 0 || frequency == 0) {
            return true;
        }
        if (!AddWithoutOverflow(chunkCount, frequency, chunkCount)) {
            return false;
        }
        if (chunkRows == 1) {
            return AddWithoutOverflow(
                fallbackRows, frequency, fallbackRows);
        }
        uint64_t batches = 0;
        if (!MultiplyWithoutOverflow(
                CeilDiv(chunkRows, batchRows), frequency, batches)) {
            return false;
        }
        return AddWithoutOverflow(
            fastBatchCount, batches, fastBatchCount);
    };

    const uint64_t rowsPerBlock = tiling.rowCount / blockDim;
    const uint64_t extraRows = tiling.rowCount % blockDim;
    for (uint32_t blockIndex = 0; blockIndex < blockDim; ++blockIndex) {
        const uint64_t rowBegin =
            static_cast<uint64_t>(blockIndex) * rowsPerBlock +
            std::min<uint64_t>(blockIndex, extraRows);
        const uint64_t blockRows = rowsPerBlock +
            static_cast<uint64_t>(blockIndex < extraRows);
        if (blockRows == 0) {
            continue;
        }

        const uint64_t firstRows = std::min<uint64_t>(
            blockRows,
            tiling.periodRows - rowBegin % tiling.periodRows);
        if (!accumulateChunks(firstRows, 1)) {
            return false;
        }
        const uint64_t remainingRows = blockRows - firstRows;
        const uint64_t fullPeriods = remainingRows / tiling.periodRows;
        const uint64_t tailRows = remainingRows % tiling.periodRows;
        if (!accumulateChunks(tiling.periodRows, fullPeriods) ||
            !accumulateChunks(tailRows, static_cast<uint64_t>(tailRows != 0))) {
            return false;
        }
    }

    uint64_t mte3CallsPerSegment = 0;
    if (!AddWithoutOverflow(
            fastBatchCount, fallbackRows, mte3CallsPerSegment)) {
        return false;
    }
    uint64_t mte2CallsPerSegment = 0;
    if (!AddWithoutOverflow(
            chunkCount, mte3CallsPerSegment, mte2CallsPerSegment)) {
        return false;
    }
    const uint64_t segmentCount = CeilDiv(
        tiling.runElements, tiling.tileElements);
    return MultiplyWithoutOverflow(
               mte3CallsPerSegment, segmentCount, cost.exactVectorChains) &&
        MultiplyWithoutOverflow(
               mte2CallsPerSegment, segmentCount, cost.mte2Calls) &&
        MultiplyWithoutOverflow(
               mte3CallsPerSegment, segmentCount, cost.mte3Calls);
}

uint32_t ChooseInt32ReusedTileElements(const LayoutIR &layout,
    const TargetInfo &target, const BroadcastTiling &tiling,
    uint32_t currentTileElements, uint32_t vectorElements)
{
    if (!USE_INT32_ROW_BATCH || !USE_INT32_UB_BROADCAST ||
        !IsInt32OneSideReusedInnerRun(tiling, layout.dataType)) {
        return currentTileElements;
    }

    // The compact Max/EQ chain and scalar-one materialization open three UB
    // tiers with about 10 KiB headroom on a 192 KiB AIV: 12160 elements for a
    // direct single row, 4864 for a two-row flat batch and 2560 for roughly
    // four rows. Evaluate them together with the established 4096/2048
    // schedules. A wider tile wins only when segment removal offsets any lost
    // row batching in the exact Vector/MTE issue model.
    const uint32_t candidates[] = {
        currentTileElements,
        static_cast<uint32_t>(AlignUp(
            std::min<uint64_t>(
                currentTileElements, INT32_TWO_ROW_TILE_CANDIDATE),
            vectorElements)),
        static_cast<uint32_t>(AlignUp(
            std::min<uint64_t>(currentTileElements, INT32_BASE_TILE_CANDIDATE),
            vectorElements)),
        static_cast<uint32_t>(AlignUp(
            std::min<uint64_t>(
                currentTileElements, INT32_FOUR_ROW_TILE_CANDIDATE),
            vectorElements)),
        static_cast<uint32_t>(AlignUp(
            std::min<uint64_t>(currentTileElements, INT32_BATCH_TILE_CANDIDATE),
            vectorElements)),
    };

    uint32_t selectedTileElements = 0;
    Int32TileCost selectedCost{};
    for (uint32_t candidateTileElements : candidates) {
        if (candidateTileElements == 0 ||
            candidateTileElements == selectedTileElements) {
            continue;
        }

        BroadcastTiling candidate = tiling;
        candidate.tileElements = candidateTileElements;
        const uint32_t candidateBlockDim =
            ConfigureInnerRunMultiCoreTiling(target, candidate);
        const uint64_t usableUbBytes = UsableTpipeUbBytes(target.ubBytes);
        const uint32_t candidateBatchRows = ChooseInt32ReusedRowBatchRows(
            candidate, candidateBlockDim, usableUbBytes);
        if (EstimateInt32SingleBufferRowBatchUbBytes(
                candidate, candidateBatchRows) > usableUbBytes) {
            continue;
        }

        Int32TileCost candidateCost{};
        if (!EstimateInt32TileCost(
                candidate, candidateBlockDim, candidateBatchRows,
                candidateCost)) {
            continue;
        }

        const bool noWorse = selectedTileElements == 0 ||
            (candidateCost.exactVectorChains <= selectedCost.exactVectorChains &&
             candidateCost.mte2Calls <= selectedCost.mte2Calls &&
             candidateCost.mte3Calls <= selectedCost.mte3Calls);
        const bool strictlyBetter = selectedTileElements == 0 ||
            candidateCost.exactVectorChains < selectedCost.exactVectorChains ||
            candidateCost.mte2Calls < selectedCost.mte2Calls ||
            candidateCost.mte3Calls < selectedCost.mte3Calls;
        if (noWorse && strictlyBetter) {
            selectedTileElements = candidateTileElements;
            selectedCost = candidateCost;
        }
    }
    return selectedTileElements == 0
        ? currentTileElements
        : selectedTileElements;
}

void ConfigureScalarInnerRunOutputBatching(BroadcastTiling &tiling, ge::DataType dataType)
{
    const bool compareScalarType =
        dataType == ge::DT_FLOAT16 || dataType == ge::DT_FLOAT;
    if (!compareScalarType || tiling.segmentCount != 1) {
        return;
    }

    const bool selfScalar =
        tiling.selfMode == INNER_RUN_SCALAR &&
        tiling.otherMode == INNER_RUN_CONTIGUOUS;
    const bool otherScalar =
        tiling.selfMode == INNER_RUN_CONTIGUOUS &&
        tiling.otherMode == INNER_RUN_SCALAR;

    // 现有 key 9 路径：连续侧跨行不变时只批量 MTE3，常驻输入仍只占
    // 一个 row slot。把这个选择集中到 key 决策处，避免 TilingFunc 和
    // Device 初始化分别猜测相同条件。
    if ((selfScalar && tiling.otherRowStep == 0) ||
        (otherScalar && tiling.selfRowStep == 0)) {
        tiling.batchRows = BATCH_ROWS;
    }
}

uint32_t ChoosePipelinedInnerRunBatchRows(const BroadcastTiling &tiling,
    uint32_t typeSize, uint32_t blockDim, uint64_t changingRowStep)
{
    // DataCopyPad 的 GM stride 以字节计且在 dav-c220 上是 uint32_t。
    // period-tile executor 要求相邻变化行不重叠；更大的正 gap 可由二维
    // MTE2 的 srcStride 表达。任何不满足项都保留 row executor。
    if (changingRowStep < tiling.runElements || typeSize == 0) {
        return 1;
    }
    const uint64_t sourceGapElements =
        changingRowStep - tiling.runElements;
    if (sourceGapElements >
        std::numeric_limits<uint32_t>::max() / typeSize) {
        return 1;
    }

    const uint64_t minRowsPerCore = tiling.rowCount / blockDim;
    uint32_t batchRows = static_cast<uint32_t>(std::min<uint64_t>(
        std::min<uint64_t>(
            BATCH_ROWS, tiling.periodRows),
        minRowsPerCore));
    batchRows = std::max<uint32_t>(batchRows, 1);
    while (batchRows > 1 &&
           EstimateInnerRunDoubleBufferUbBytes(
               tiling, typeSize, batchRows) >
               FAST_PATH_UB_LIMIT) {
        --batchRows;
    }
    return batchRows;
}

uint64_t EstimateNarrowResidentBatchUbBytes(
    const BroadcastTiling &tiling, ge::DataType dataType, uint32_t batchRows)
{
    const uint32_t typeSize = TypeSize(dataType);
    if (typeSize == 0 || batchRows == 0) {
        return std::numeric_limits<uint64_t>::max();
    }
    const uint64_t inputRowBytes =
        static_cast<uint64_t>(tiling.tileElements) * typeSize;
    const uint64_t outputRowBytes =
        AlignUp(tiling.tileElements, DATA_COPY_ALIGN_BYTES);
    const uint64_t maskBytes = AlignUp(
        CeilDiv(tiling.tileElements, 8), DATA_COPY_ALIGN_BYTES);
    const uint64_t halfBytes =
        static_cast<uint64_t>(tiling.tileElements) * sizeof(uint16_t);
    const uint64_t castBytes = dataType == ge::DT_BF16
        ? 2 * static_cast<uint64_t>(tiling.tileElements) * sizeof(float)
        : 2 * halfBytes;
    const uint64_t computeScratchBytes =
        maskBytes + 2 * halfBytes + castBytes;
    return inputRowBytes +
        static_cast<uint64_t>(batchRows) *
            (inputRowBytes + outputRowBytes) +
        computeScratchBytes;
}

void ConfigureNarrowResidentRowBatch(
    const TargetInfo &target, BroadcastTiling &tiling,
    ge::DataType dataType, uint32_t blockDim)
{
    if ((dataType != ge::DT_BF16 && dataType != ge::DT_INT8) ||
        blockDim == 0 || tiling.segmentCount != 1 ||
        tiling.selfMode != INNER_RUN_CONTIGUOUS ||
        tiling.otherMode != INNER_RUN_CONTIGUOUS) {
        return;
    }
    const bool reuseSelf =
        tiling.selfRowStep == 0 && tiling.otherRowStep >= tiling.runElements;
    const bool reuseOther =
        tiling.otherRowStep == 0 && tiling.selfRowStep >= tiling.runElements;
    if (reuseSelf == reuseOther) {
        return;
    }
    const uint64_t rowsPerCore = tiling.rowCount / blockDim;
    uint32_t batchRows = static_cast<uint32_t>(std::min<uint64_t>(
        std::min<uint64_t>(BATCH_ROWS, tiling.periodRows), rowsPerCore));
    batchRows = std::max<uint32_t>(batchRows, 1);
    const uint64_t usableUbBytes = UsableTpipeUbBytes(target.ubBytes);
    while (batchRows > 1 &&
           EstimateNarrowResidentBatchUbBytes(
               tiling, dataType, batchRows) > usableUbBytes) {
        --batchRows;
    }
    tiling.batchRows = batchRows;
}

bool CanSelectInt8CompactGather(const TargetInfo &target,
    const BroadcastTiling &sourceTiling)
{
    if (!USE_INT8_COMPACT_PRIORITY) {
        return false;
    }

    // Evaluate the established compact-gather admission on a copy. This is
    // deliberately not a new shape predicate: the same block partition,
    // batch planner, reciprocal proof and exact UB budget used by the real
    // lowering must all pass before materialized-period may yield priority.
    BroadcastTiling compactTiling = sourceTiling;
    const uint32_t blockDim = ConfigureInnerRunMultiCoreTiling(
        target, compactTiling);
    ConfigureNarrowResidentRowBatch(
        target, compactTiling, ge::DT_INT8, blockDim);
    return ConfigureInt8CompactGather(
        target, compactTiling, ge::DT_INT8, blockDim);
}

uint64_t GetInnerRunTilingKey(const TargetInfo &target, BroadcastTiling &tiling,
    ge::DataType dataType, uint32_t blockDim)
{
    ConfigureScalarInnerRunOutputBatching(tiling, dataType);
    ConfigureInt32ReusedRowBatch(target, tiling, dataType, blockDim);
    ConfigureNarrowResidentRowBatch(target, tiling, dataType, blockDim);
    if (ConfigureInt32CompactGather(target, tiling, dataType, blockDim) ||
        ConfigureBf16CompactGather(target, tiling, dataType, blockDim) ||
        ConfigureInt8CompactGather(target, tiling, dataType, blockDim)) {
        const bool reuseSelf = tiling.selfRowStep == 0;
        const bool resident =
            HasAdjacentCompactPeriodReuse(tiling, reuseSelf);
        if (reuseSelf) {
            return KeyValue(resident
                ? BroadcastKey::INNER_RUN_REUSED_SELF_RESIDENT_GATHER
                : BroadcastKey::INNER_RUN_REUSED_SELF_COMPACT_GATHER);
        }
        return KeyValue(resident
            ? BroadcastKey::INNER_RUN_REUSED_OTHER_RESIDENT_GATHER
            : BroadcastKey::INNER_RUN_REUSED_OTHER_COMPACT_GATHER);
    }

    const bool reuseSelf = tiling.selfRowStep == 0 &&
        tiling.otherRowStep != 0;
    const bool reuseOther = tiling.otherRowStep == 0 &&
        tiling.selfRowStep != 0;
    const bool residentSelf = reuseSelf &&
        HasAdjacentPeriodReuse(tiling, true);
    const bool residentOther = reuseOther &&
        HasAdjacentPeriodReuse(tiling, false);
    const bool useNarrowResidentRepeat =
        (dataType == ge::DT_BF16 || dataType == ge::DT_INT8) &&
        tiling.segmentCount == 1 &&
        tiling.selfMode == INNER_RUN_CONTIGUOUS &&
        tiling.otherMode == INNER_RUN_CONTIGUOUS;
    if (useNarrowResidentRepeat && reuseSelf) {
        return KeyValue(
            BroadcastKey::INNER_RUN_REUSED_SELF_RESIDENT_SINGLE_BUFFER);
    }
    if (useNarrowResidentRepeat && reuseOther) {
        return KeyValue(
            BroadcastKey::INNER_RUN_REUSED_OTHER_RESIDENT_SINGLE_BUFFER);
    }

    const bool useInt32FlatPipeline =
        dataType == ge::DT_INT32 &&
        USE_INT32_ROW_BATCH && USE_INT32_MAX_EQ && USE_INT32_UB_BROADCAST;
    const bool useNativeComparePipeline =
        dataType == ge::DT_FLOAT16 || dataType == ge::DT_FLOAT;
    // This is a structural specialization of the established key9
    // single-buffer path, not another shape probe. Host has already proved
    // the contiguous one-side-reused INT32 contract and room for at least two
    // logical rows. Paths qualifying for key10/11 below keep the pipeline.
    const bool strictSingleBufferReused =
        useInt32FlatPipeline && (reuseSelf || reuseOther) &&
        tiling.batchRows > 1 &&
        tiling.selfMode == INNER_RUN_CONTIGUOUS &&
        tiling.otherMode == INNER_RUN_CONTIGUOUS &&
        (reuseSelf ? tiling.otherRowStep : tiling.selfRowStep) >=
            tiling.runElements;
    uint64_t singleBufferFallbackKey =
        strictSingleBufferReused && reuseSelf
        ? KeyValue(BroadcastKey::INNER_RUN_REUSED_SELF_SINGLE_BUFFER)
        : KeyValue(BroadcastKey::INNER_RUN);
    if (strictSingleBufferReused && residentSelf) {
        singleBufferFallbackKey = KeyValue(
            BroadcastKey::INNER_RUN_REUSED_SELF_RESIDENT_SINGLE_BUFFER);
    } else if (strictSingleBufferReused && residentOther) {
        singleBufferFallbackKey = KeyValue(
            BroadcastKey::INNER_RUN_REUSED_OTHER_RESIDENT_SINGLE_BUFFER);
    }
    if (!USE_DOUBLE_BUFFER || blockDim == 0 ||
        tiling.segmentCount != 1 ||
        tiling.selfMode != INNER_RUN_CONTIGUOUS ||
        tiling.otherMode != INNER_RUN_CONTIGUOUS ||
        (!useNativeComparePipeline && !useInt32FlatPipeline)) {
        return singleBufferFallbackKey;
    }

    // 只有一侧在 period 内跨行保持不变时，才能用一个常驻输入 slot
    // 配合另一侧的 ping-pong 输入。两侧都变化会增加 UB；两侧都不变
    // 则没有 MTE2 steady state，均继续走稳定的 key 9。
    if (reuseSelf == reuseOther) {
        return singleBufferFallbackKey;
    }

    // 预热和排空会吞掉短循环的收益。period 本身和每核总行数都至少为 4
    // 才进入实验路径；核边界产生的极短 chunk 仍可由 Device 正确处理。
    const uint64_t minRowsPerCore = tiling.rowCount / blockDim;
    if (tiling.periodRows < FAST_PATH_MIN_ROWS ||
        minRowsPerCore < FAST_PATH_MIN_ROWS) {
        return singleBufferFallbackKey;
    }

    const uint64_t changingRowStep = reuseSelf
        ? tiling.otherRowStep
        : tiling.selfRowStep;
    if (changingRowStep < tiling.runElements) {
        return singleBufferFallbackKey;
    }
    if (useInt32FlatPipeline) {
        const uint32_t singleBufferBatchRows = tiling.batchRows;
        const uint32_t pipelineCapacity = ChooseInt32PipelinedRowBatchRows(
            tiling, blockDim, UsableTpipeUbBytes(target.ubBytes));
        const uint64_t steadyRows = std::min<uint64_t>(
            tiling.periodRows, tiling.rowCount / blockDim);
        if (steadyRows < 4) {
            return singleBufferFallbackKey;
        }

        // When one batch covers a complete period, there is no next batch to
        // prefetch inside that period. If every core owns at least two period
        // chunks, key10/11 instead pipelines across period boundaries: the
        // large changing rectangle is prefetched while the current rectangle
        // executes, and only the compact reused row remains serial. Limit
        // this mode to zero-stride Min/Max so it never reintroduces the
        // BroadcastRows materialization that this schedule is intended to
        // remove.
        if (singleBufferBatchRows == steadyRows) {
            const uint64_t rowsPerCore = tiling.rowCount / blockDim;
            const uint64_t rowStrideBlocks =
                static_cast<uint64_t>(tiling.tileElements) *
                sizeof(int32_t) / DATA_COPY_ALIGN_BYTES;
            const bool useStridedMinMax =
                tiling.tileElements % INT32_MAX_REPEAT_ELEMENTS == 0 &&
                rowStrideBlocks <= MAX_BINARY_REPEAT_STRIDE_BLOCKS;
            if (rowsPerCore <= tiling.periodRows ||
                pipelineCapacity < singleBufferBatchRows ||
                !useStridedMinMax) {
                return singleBufferFallbackKey;
            }
            return KeyValue(reuseSelf
                ? BroadcastKey::INNER_RUN_REUSED_SELF_PIPELINE
                : BroadcastKey::INNER_RUN_REUSED_OTHER_PIPELINE);
        }

        // For a genuine multi-batch period, preserve the key9 batch length
        // when the ping-pong input/output budget fits and otherwise use the
        // largest legal pipeline batch.
        const uint32_t pipelinedBatchRows = static_cast<uint32_t>(
            std::min<uint64_t>(pipelineCapacity, singleBufferBatchRows));
        if (pipelinedBatchRows < 2 ||
            CeilDiv(steadyRows, pipelinedBatchRows) < 2) {
            return singleBufferFallbackKey;
        }
        tiling.batchRows = pipelinedBatchRows;
    } else {
        if (EstimateInnerRunDoubleBufferUbBytes(
                tiling, TypeSize(dataType), 1) > FAST_PATH_UB_LIMIT) {
            return singleBufferFallbackKey;
        }
        tiling.batchRows = ChoosePipelinedInnerRunBatchRows(
            tiling, TypeSize(dataType), blockDim, changingRowStep);
    }

    if (residentSelf) {
        return KeyValue(
            BroadcastKey::INNER_RUN_REUSED_SELF_RESIDENT_PIPELINE);
    }
    if (residentOther) {
        return KeyValue(
            BroadcastKey::INNER_RUN_REUSED_OTHER_RESIDENT_PIPELINE);
    }
    return KeyValue(reuseSelf
        ? BroadcastKey::INNER_RUN_REUSED_SELF_PIPELINE
        : BroadcastKey::INNER_RUN_REUSED_OTHER_PIPELINE);
}

bool BuildLayoutIR(const gert::Shape &selfShape, const gert::Shape &otherShape,
    ge::DataType selfType, ge::DataType otherType, LayoutIR &layout)
{
    // This stage resolves broadcast semantics only; it never selects a tile or key.
    if (selfType != otherType) {
        return false;
    }

    layout = LayoutIR{};
    layout.dataType = selfType;
    layout.typeSize = TypeSize(selfType);
    if (layout.typeSize == 0) {
        return false;
    }

    BroadcastTiling &tiling = layout.metadata;
    tiling = BroadcastTiling{};
    tiling.periodAxis = MAX_BROADCAST_DIMS;
    tiling.selfMode = INNER_RUN_CONTIGUOUS;
    tiling.otherMode = INNER_RUN_CONTIGUOUS;
    tiling.batchRows = 1;
    if (!BuildBroadcastMetadata(selfShape, otherShape, tiling)) {
        return false;
    }

    layout.shapesEqual = ShapesEqual(selfShape, otherShape);
    layout.pattern = ClassifyBroadcastPattern(
        layout.shapesEqual, tiling, layout.dataType, layout.typeSize);
    return true;
}

bool LowerLayout(const LayoutIR &layout, const TargetInfo &target, LoweredPlan &plan)
{
    plan = LoweredPlan{};
    plan.tiling = layout.metadata;
    BroadcastTiling &tiling = plan.tiling;
    if (tiling.totalElements == 0) {
        plan.tilingKey = GetTilingKey(layout.pattern, false);
        return true;
    }

    const uint32_t vectorElements = VECTOR_BYTES / layout.typeSize;
    // FP32 SAME_SHAPE keeps its dense-tile override. Compact INT32 Max/EQ
    // reused layouts may also evaluate a wider tile; all remaining
    // dtype/layout combinations retain the 16 KiB input-block limit.
    const bool useInt32AdaptiveReusedTile =
        layout.pattern == BroadcastPattern::INNER_RUN &&
        USE_INT32_ROW_BATCH && USE_INT32_MAX_EQ &&
        USE_INT32_UB_BROADCAST &&
        IsInt32OneSideReusedInnerRun(tiling, layout.dataType);
    const uint32_t int32AdaptiveTileLimit = INT32_TILE_CAP == 0
        ? INT32_WIDE_TILE_CANDIDATE
        : INT32_TILE_CAP;
    const uint32_t maxTileElements =
        layout.dataType == ge::DT_FLOAT &&
            layout.pattern == BroadcastPattern::SAME_SHAPE
        ? FP32_DENSE_TILE
        : useInt32AdaptiveReusedTile
        ? int32AdaptiveTileLimit
        : MAX_INPUT_TILE_BYTES / layout.typeSize;
    // A tile may not cross an unaligned repeat or INNER_RUN run boundary.
    uint64_t logicalTileLength = std::min<uint64_t>(tiling.totalElements, maxTileElements);
    if (layout.pattern == BroadcastPattern::SELF_UNALIGNED_REPEAT) {
        logicalTileLength = std::min<uint64_t>(logicalTileLength, tiling.selfElements);
    } else if (layout.pattern == BroadcastPattern::OTHER_UNALIGNED_REPEAT) {
        logicalTileLength = std::min<uint64_t>(logicalTileLength, tiling.otherElements);
    } else if (layout.pattern == BroadcastPattern::INNER_RUN) {
        logicalTileLength = std::min<uint64_t>(logicalTileLength, tiling.runElements);
        const uint32_t currentTileElements = static_cast<uint32_t>(
            AlignUp(logicalTileLength, vectorElements));
        logicalTileLength = ChooseInt32ReusedTileElements(
            layout, target, tiling, currentTileElements, vectorElements);
    }

    tiling.tileElements = static_cast<uint32_t>(AlignUp(logicalTileLength, vectorElements));
    if (layout.pattern == BroadcastPattern::INNER_RUN) {
        const uint64_t segmentCount = CeilDiv(tiling.runElements, tiling.tileElements);
        if (segmentCount > std::numeric_limits<uint32_t>::max()) {
            return false;
        }
        tiling.segmentCount = static_cast<uint32_t>(segmentCount);
    }

    const bool inputBytesAligned = tiling.totalElements % (DATA_COPY_ALIGN_BYTES / layout.typeSize) == 0;
    const bool outputBytesAligned = tiling.totalElements % DATA_COPY_ALIGN_BYTES == 0;
    const bool useAlignedOneTile = layout.shapesEqual &&
        tiling.totalElements <= MAX_INPUT_TILE_BYTES / layout.typeSize &&
        tiling.totalElements == tiling.tileElements &&
        inputBytesAligned && outputBytesAligned;

    // Evaluate materialized-period on a copy so its metadata is committed
    // only after route competition.  Aligned INT8 materialization remains
    // substantially cheaper than compact gather; only the padded executor
    // may yield when the exact existing compact plan also proves legal.
    BroadcastTiling materializedTiling = tiling;
    BroadcastKey materializedKey = BroadcastKey::MATERIALIZED_PERIOD_SELF;
    const bool hasMaterializedPeriod =
        layout.pattern == BroadcastPattern::INNER_RUN &&
        ConfigureMaterializedPeriod(
            target, materializedTiling, layout.dataType, materializedKey);
    const bool isPaddedMaterialized =
        materializedKey == BroadcastKey::PADDED_MATERIALIZED_PERIOD_SELF ||
        materializedKey == BroadcastKey::PADDED_MATERIALIZED_PERIOD_OTHER;
    const bool preferInt8Compact =
        hasMaterializedPeriod && isPaddedMaterialized &&
        layout.dataType == ge::DT_INT8 &&
        CanSelectInt8CompactGather(target, tiling);
    const bool useMaterializedPeriod =
        hasMaterializedPeriod && !preferInt8Compact;
    if (useMaterializedPeriod) {
        tiling = materializedTiling;
    }
    BroadcastKey crossScalarPeriodKey = BroadcastKey::CROSS_PERIOD_SELF_SCALAR;
    const bool useCrossScalarPeriod = !useMaterializedPeriod && layout.pattern == BroadcastPattern::INNER_RUN &&
        ConfigureCrossScalarPeriod(target, tiling, layout.dataType, crossScalarPeriodKey);

    if (useMaterializedPeriod) {
        plan.blockDim = ConfigureMaterializedPeriodMultiCoreTiling(target, tiling);
        plan.tilingKey = KeyValue(materializedKey);
    } else if (useCrossScalarPeriod) {
        plan.blockDim = ConfigureCrossScalarPeriodMultiCoreTiling(target, tiling);
        plan.tilingKey = KeyValue(crossScalarPeriodKey);
    } else if (layout.pattern == BroadcastPattern::INNER_RUN) {
        plan.blockDim = ConfigureInnerRunMultiCoreTiling(target, tiling);
        plan.tilingKey = GetInnerRunTilingKey(target, tiling, layout.dataType, plan.blockDim);
        if (plan.tilingKey == KeyValue(
                BroadcastKey::INNER_RUN_REUSED_SELF_COMPACT_GATHER) ||
            plan.tilingKey == KeyValue(
                BroadcastKey::INNER_RUN_REUSED_SELF_RESIDENT_GATHER) ||
            plan.tilingKey == KeyValue(
                BroadcastKey::INNER_RUN_REUSED_OTHER_COMPACT_GATHER) ||
            plan.tilingKey == KeyValue(
                BroadcastKey::INNER_RUN_REUSED_OTHER_RESIDENT_GATHER)) {
            // Re-evaluate the row batch after switching the partition domain
            // from rows to complete periods.  In particular, small public
            // shapes should use four period owners instead of 48 row owners,
            // while large hidden shapes retain all available AIVs.
            plan.blockDim = ConfigureCompactGatherMultiCoreTiling(
                target, tiling);
            plan.tilingKey = GetInnerRunTilingKey(
                target, tiling, layout.dataType, plan.blockDim);
        }
        // Preserve the generic fallback for cross-outer layouts that do not
        // satisfy compact-gather admission.  Symmetric compact keys are also
        // valid base plans and may still be promoted to the dedicated
        // loop-interchange executor below.
        const bool hasGenericReusedOtherBase =
            plan.tilingKey == KeyValue(BroadcastKey::INNER_RUN) &&
            tiling.otherRowStep == 0 && tiling.selfRowStep != 0;
        // Pipeline admission is not a terminal schedule decision. A layout
        // may satisfy key10's reused-SELF row-pipeline gates and still expose
        // an outer axis on which the changing period is invariant. Let the
        // existing legality/cost test compare that loop interchange as well;
        // otherwise the first legal pipeline key silently hides key27. The
        // production group=1 contract still keeps key11 on its established
        // schedule; the bounded experiment admits the exact key28 mirror so
        // operand symmetry is part of the A/B rather than an assumption.
        const bool hasCrossOuterBaseKey =
            hasGenericReusedOtherBase || plan.tilingKey == KeyValue(
                BroadcastKey::INNER_RUN_REUSED_SELF_PIPELINE) ||
            (INT32_CROSS_OUTER_OUTPUT_GROUP > 1 &&
             plan.tilingKey == KeyValue(
                 BroadcastKey::INNER_RUN_REUSED_OTHER_PIPELINE)) ||
            plan.tilingKey == KeyValue(
                BroadcastKey::INNER_RUN_REUSED_SELF_RESIDENT_SINGLE_BUFFER) ||
            plan.tilingKey == KeyValue(
                BroadcastKey::INNER_RUN_REUSED_OTHER_RESIDENT_SINGLE_BUFFER) ||
            plan.tilingKey == KeyValue(
                BroadcastKey::INNER_RUN_REUSED_SELF_COMPACT_GATHER) ||
            plan.tilingKey == KeyValue(
                BroadcastKey::INNER_RUN_REUSED_SELF_RESIDENT_GATHER) ||
            plan.tilingKey == KeyValue(
                BroadcastKey::INNER_RUN_REUSED_OTHER_COMPACT_GATHER) ||
            plan.tilingKey == KeyValue(
                BroadcastKey::INNER_RUN_REUSED_OTHER_RESIDENT_GATHER);
        if (hasCrossOuterBaseKey &&
            (ShouldUseCrossOuterReuse(
                 tiling, layout.dataType, plan.blockDim,
                 UsableTpipeUbBytes(target.ubBytes)) ||
             ShouldUseNarrowCompactCrossOuterReuse(
                 tiling, layout.dataType, plan.blockDim))) {
            plan.tilingKey = tiling.selfRowStep == 0
                ? KeyValue(BroadcastKey::INNER_RUN_REUSED_SELF_CROSS_OUTER)
                : KeyValue(BroadcastKey::INNER_RUN_REUSED_OTHER_CROSS_OUTER);
        }
    } else {
        TargetInfo flatTarget = target;
        if (CONFIG_FP32_DENSE_HALF_CORES) {
            // Match the golden kernel's >=1Mi-element input-allocation bypass
            // regime, not the inferred OJ size interval. Only request
            // concurrency changes: same key, tile, per-core UB, cache roles
            // and elementwise comparison. Existing flat partitioning retains
            // aligned, disjoint output ownership and exact logical tails.
            if (layout.dataType == ge::DT_FLOAT &&
                layout.pattern == BroadcastPattern::SAME_SHAPE &&
                !useAlignedOneTile && tiling.totalElements >= 1048576ULL) {
                flatTarget.hardwareAiv = std::max<uint32_t>(target.hardwareAiv / 2U, 1U);
            }
        }
        plan.blockDim = ConfigureMultiCoreTiling(flatTarget, tiling, vectorElements);
        plan.tilingKey = GetTilingKey(layout.pattern, useAlignedOneTile);
    }
#if CONFIG_KEY10_CURRENT_ZERO == 2
    // Preserve every original routing decision, including cross-outer
    // promotion. Only the final direct key10 batch capacity can change.
    tiling.batchRows = greater_current_zero::ChooseBatch(tiling, plan.tilingKey,
        layout.dataType == ge::DT_INT32, plan.blockDim,
        UsableTpipeUbBytes(target.ubBytes));
#endif
    return true;
}

void EmitPlan(gert::TilingContext *context, const LoweredPlan &plan)
{
    // Keep runtime tiling payload fixed-size. A previous 1.9 KiB appended LUT
    // introduced a roughly 10 ms launch-side penalty on B4 even when the
    // kernel did not read it; key21 therefore generates offsets once in UB.
    BroadcastTiling *tiling = context->GetTilingData<BroadcastTiling>();
    *tiling = plan.tiling;
    context->SetTilingKey(plan.tilingKey);
    context->SetBlockDim(plan.blockDim);
    size_t *workspaceSizes = context->GetWorkspaceSizes(1);
    workspaceSizes[0] = 0;
}

}  // namespace

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::Shape &selfShape = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape &otherShape = context->GetInputShape(1)->GetOriginShape();
    const ge::DataType selfType = context->GetInputDesc(0)->GetDataType();
    const ge::DataType otherType = context->GetInputDesc(1)->GetDataType();

    LayoutIR layout{};
    if (!BuildLayoutIR(selfShape, otherShape, selfType, otherType, layout)) {
        return ge::GRAPH_FAILED;
    }

    const TargetInfo target = layout.metadata.totalElements == 0 ? TargetInfo{} : GetTargetInfo(context);
    LoweredPlan plan{};
    if (!LowerLayout(layout, target, plan)) {
        return ge::GRAPH_FAILED;
    }
    EmitPlan(context, plan);
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

static graphStatus InferShape(gert::InferShapeContext *context)
{
    // 输出 rank 取两输入 rank 的最大值，然后逐轴复用与 tiling 完全相同的
    // 尾维右对齐规则，避免“推导成功但 kernel metadata 不一致”。
    const gert::Shape *selfShape = context->GetInputShape(0);
    const gert::Shape *otherShape = context->GetInputShape(1);
    gert::Shape *outputShape = context->GetOutputShape(0);

    const size_t selfRank = selfShape->GetDimNum();
    const size_t otherRank = otherShape->GetDimNum();
    const size_t outputRank = std::max(selfRank, otherRank);
    if (outputRank > MAX_BROADCAST_DIMS) {
        return GRAPH_FAILED;
    }
    outputShape->SetDimNum(outputRank);

    for (size_t outputIndex = 0; outputIndex < outputRank; ++outputIndex) {
        RightAlignedBroadcastAxis axis{};
        if (!ResolveRightAlignedBroadcastAxis(*selfShape, *otherShape, outputRank, outputIndex, axis)) {
            return GRAPH_FAILED;
        }
        outputShape->SetDim(outputIndex, axis.outputDim);
    }
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    // Greater 的输出逻辑类型始终为 bool；底层 GM 中按 1 字节 uint8_t 落盘。
    if (context->GetInputDataType(0) != context->GetInputDataType(1)) {
        return GRAPH_FAILED;
    }
    context->SetOutputDataType(0, ge::DT_BOOL);
    return GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

class Greater : public OpDef {
public:
    explicit Greater(const char *name) : OpDef(name)
    {
        // DataType/Format 列表按位置配对：每个输入 dtype 都对应一个 bool
        // 输出配置。Kernel 中再由 DTYPE_SELF 实例化相应的比较策略。
        this->Input("self")
            .ParamType(REQUIRED)
            .DataType({
                ge::DT_FLOAT16,
                ge::DT_FLOAT,
                ge::DT_BF16,
                ge::DT_INT32,
                ge::DT_INT8})
            .Format({
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_ND});
        this->Input("other")
            .ParamType(REQUIRED)
            .DataType({
                ge::DT_FLOAT16,
                ge::DT_FLOAT,
                ge::DT_BF16,
                ge::DT_INT32,
                ge::DT_INT8})
            .Format({
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_ND});
        this->Output("output")
            .ParamType(REQUIRED)
            .DataType({
                ge::DT_BOOL,
                ge::DT_BOOL,
                ge::DT_BOOL,
                ge::DT_BOOL,
                ge::DT_BOOL})
            .Format({
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};

OP_ADD(Greater);

}  // namespace ops
