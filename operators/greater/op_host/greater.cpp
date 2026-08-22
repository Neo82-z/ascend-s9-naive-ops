#include <algorithm>
#include <cstdint>
#include <limits>

#include "greater_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#ifndef ASCEND_S9_GREATER_INNER_RUN_CORE_CAP
#define ASCEND_S9_GREATER_INNER_RUN_CORE_CAP 0
#endif
#ifndef ASCEND_S9_GREATER_MTE3_BATCH_ROWS
#define ASCEND_S9_GREATER_MTE3_BATCH_ROWS 8
#endif
#ifndef ASCEND_S9_GREATER_INNER_RUN_DOUBLE_BUFFER
#define ASCEND_S9_GREATER_INNER_RUN_DOUBLE_BUFFER 0
#endif
#ifndef ASCEND_S9_GREATER_INT32_REUSED_ROW_BATCH
#define ASCEND_S9_GREATER_INT32_REUSED_ROW_BATCH 0
#endif
#ifndef ASCEND_S9_GREATER_INT32_UB_BROADCAST_FLAT
#define ASCEND_S9_GREATER_INT32_UB_BROADCAST_FLAT 0
#endif
#ifndef ASCEND_S9_GREATER_INT32_MAX_TILE_ELEMENTS
#define ASCEND_S9_GREATER_INT32_MAX_TILE_ELEMENTS 0
#endif
#ifndef ASCEND_S9_GREATER_MATERIALIZED_PERIOD
#define ASCEND_S9_GREATER_MATERIALIZED_PERIOD 0
#endif
#ifndef ASCEND_S9_GREATER_CROSS_SCALAR_PERIOD
#define ASCEND_S9_GREATER_CROSS_SCALAR_PERIOD 0
#endif

namespace {

// VECTOR_BYTES 用于保证 Vector 指令的计算长度满足 256B 对齐；
// DATA_COPY_ALIGN_BYTES 对应 GM/UB 搬运的 32B 对齐。
constexpr uint32_t FALLBACK_BLOCK_DIM = 1;
constexpr uint32_t VECTOR_BYTES = 256;
constexpr uint32_t DATA_COPY_ALIGN_BYTES = 32;
constexpr uint32_t MAX_INPUT_TILE_BYTES = 16 * 1024;
constexpr uint64_t KeyValue(GreaterTilingKey key)
{
    return static_cast<uint64_t>(key);
}

constexpr uint32_t INNER_RUN_SCALAR = 0;
constexpr uint32_t INNER_RUN_CONTIGUOUS = 1;
constexpr uint32_t INNER_RUN_CORE_CAP =
    ASCEND_S9_GREATER_INNER_RUN_CORE_CAP;
// 保留已有 CMake 参数名以便历史 r1/r4/r8 实验可复现；它现在同时限制
// scalar key 9 的 MTE3 batch 和 key 10/11 的完整 period tile 行数。
constexpr uint32_t INNER_RUN_BATCH_ROWS =
    ASCEND_S9_GREATER_MTE3_BATCH_ROWS;
constexpr bool INNER_RUN_DOUBLE_BUFFER_ENABLED =
    ASCEND_S9_GREATER_INNER_RUN_DOUBLE_BUFFER != 0;
constexpr bool INT32_REUSED_ROW_BATCH_ENABLED =
    ASCEND_S9_GREATER_INT32_REUSED_ROW_BATCH != 0;
constexpr bool INT32_UB_BROADCAST_FLAT_ENABLED =
    ASCEND_S9_GREATER_INT32_UB_BROADCAST_FLAT != 0;
constexpr uint32_t INT32_MAX_TILE_ELEMENTS =
    ASCEND_S9_GREATER_INT32_MAX_TILE_ELEMENTS;
constexpr bool MATERIALIZED_PERIOD_ENABLED =
    ASCEND_S9_GREATER_MATERIALIZED_PERIOD != 0;
constexpr bool CROSS_SCALAR_PERIOD_ENABLED =
    ASCEND_S9_GREATER_CROSS_SCALAR_PERIOD != 0;
constexpr uint64_t INNER_RUN_FAST_PATH_UB_LIMIT = 128 * 1024;
constexpr uint64_t INNER_RUN_FAST_PATH_MIN_ROWS = 4;
constexpr uint32_t MATERIALIZED_PERIOD_MAX_EXPANSION_CALLS = 8;
// CANN Broadcast 的无 sharedTmpBuffer 重载还会使用框架临时区。已知 queue/
// TBuf 只允许占一半 UB，余下空间留给该实现细节；production build 的
// compiler UB report 仍是最终门禁。
constexpr uint64_t MATERIALIZED_PERIOD_KNOWN_UB_LIMIT = 64 * 1024;
static_assert(
    INNER_RUN_BATCH_ROWS >= 1 &&
        INNER_RUN_BATCH_ROWS <=
            GREATER_MAX_PIPELINED_INNER_RUN_BATCH_ROWS,
    "INNER_RUN batch rows exceed the supported period-tile cap");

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

// Host compiler pipeline.  These structures deliberately do not cross the
// Host/Device ABI boundary:
//
// Frontend/analysis owns rich broadcast facts; scheduling adds target-aware
// choices; SelectedPlan is the single object lowered into GreaterTilingData.
// The first refactor stage keeps the existing ABI payload intact so every key,
// blockDim and field value remains byte-for-byte comparable with the golden
// implementation.
struct BroadcastAnalysis {
    GreaterTilingData metadata{};
    ge::DataType dataType = static_cast<ge::DataType>(-1);
    uint32_t typeSize = 0;
    bool shapesEqual = false;
    BroadcastPattern pattern = BroadcastPattern::GENERAL;
};

struct TargetInfo {
    uint32_t hardwareAiv = FALLBACK_BLOCK_DIM;
    uint64_t ubBytes = 0;
};

struct ScheduleFacts {
    uint32_t vectorElements = 0;
    uint32_t tileLength = 0;
    uint32_t innerRunSegmentCount = 0;
    bool empty = false;
    bool useAlignedOneTile = false;
};

struct SelectedPlan {
    GreaterTilingData tiling{};
    uint64_t tilingKey = KeyValue(GreaterTilingKey::GENERAL_BROADCAST);
    uint32_t blockDim = FALLBACK_BLOCK_DIM;
};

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
    // tileLength 以“元素个数”为单位，Host 需要先知道元素字节数，才能
    // 计算 256B Vector 对齐长度以及 16KiB 输入 tile 的最大元素数。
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

bool IsInt32OneSideReusedInnerRun(
    const GreaterTilingData &tiling,
    ge::DataType dataType)
{
    if (dataType != ge::DT_INT32 ||
        tiling.selfInnerRunMode != INNER_RUN_CONTIGUOUS ||
        tiling.otherInnerRunMode != INNER_RUN_CONTIGUOUS) {
        return false;
    }
    const bool reuseSelf = tiling.selfPeriodRowStep == 0 &&
        tiling.otherPeriodRowStep != 0;
    const bool reuseOther = tiling.otherPeriodRowStep == 0 &&
        tiling.selfPeriodRowStep != 0;
    if (reuseSelf == reuseOther) {
        return false;
    }
    const uint64_t changingRowStep = reuseSelf
        ? tiling.otherPeriodRowStep
        : tiling.selfPeriodRowStep;
    return changingRowStep >= tiling.innerRunLength;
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

uint32_t GetAvailableInnerRunAiv(const TargetInfo &target)
{
    // 仅用于同一份 INNER_RUN kernel 的核数 A/B。默认 0 不改变正式包；
    // 构建时传 14/27/40 可验证小 row tile 是否真的需要满 40 核。
    return INNER_RUN_CORE_CAP == 0
        ? target.hardwareAiv
        : std::max<uint32_t>(
              std::min<uint32_t>(
                  target.hardwareAiv, INNER_RUN_CORE_CAP),
              FALLBACK_BLOCK_DIM);
}

uint32_t ConfigureMultiCoreTiling(
    const TargetInfo &target,
    GreaterTilingData &tiling,
    uint32_t vectorElements)
{
    // 每个核至少分到约一个完整 UB tile，避免小 tensor 为了“用满核”而
    // 产生大量启动开销。blockLength 对齐到 Vector 元素数，因此普通核的
    // 输入起点满足 256B 对齐，bool 输出起点也自然满足 32B 对齐。
    const uint64_t usefulCoreCount =
        std::max<uint64_t>(tiling.totalLength / tiling.tileLength, 1);
    const uint32_t targetCoreCount = static_cast<uint32_t>(
        std::min<uint64_t>(target.hardwareAiv, usefulCoreCount));

    const uint64_t logicalBlockLength =
        CeilDiv(tiling.totalLength, targetCoreCount);
    tiling.blockLength = AlignUp(logicalBlockLength, vectorElements);

    // 对齐可能让最后一个计划中的核变成空核，因此根据最终 blockLength
    // 再计算一次真正需要启动的逻辑核数。
    return static_cast<uint32_t>(
        CeilDiv(tiling.totalLength, tiling.blockLength));
}

uint32_t ConfigureInnerRunMultiCoreTiling(
    const TargetInfo &target,
    GreaterTilingData &tiling)
{
    // blockDim 只表示 row partition 数。Device 用 quotient/remainder
    // 直接均分 innerRunRowCount，不再通过旧的 row tile/work unit 字段
    // 间接传递相同信息。
    const uint32_t availableAiv = GetAvailableInnerRunAiv(target);
    // 延续普通路径“每核至少约一个完整 UB tile”的门槛，避免几十个元素
    // 的小广播因为 run 数较多就启动多个 AIV。大 shape 再同时受完整
    // logical-row 数和实际 AIV 数约束。
    const uint64_t sizeLimitedCoreCount =
        std::max<uint64_t>(tiling.totalLength / tiling.tileLength, 1);
    const uint64_t usefulCoreCount = std::max<uint64_t>(
        std::min<uint64_t>(
            std::min<uint64_t>(
                tiling.innerRunRowCount, sizeLimitedCoreCount),
            availableAiv),
        FALLBACK_BLOCK_DIM);

    // INNER_RUN 的 Device 调度直接以 logical row 为单位，普通 blockLength
    // 不参与寻址；保留 0 可以避免误把扁平区间调度用于该路径。
    tiling.blockLength = 0;
    return static_cast<uint32_t>(usefulCoreCount);
}

uint32_t ConfigureMaterializedPeriodMultiCoreTiling(
    const TargetInfo &target,
    GreaterTilingData &tiling)
{
    const uint32_t availableAiv = GetAvailableInnerRunAiv(target);
    tiling.blockLength = 0;
    return static_cast<uint32_t>(std::max<uint64_t>(
        std::min<uint64_t>(tiling.materializedPeriodCount, availableAiv),
        FALLBACK_BLOCK_DIM));
}

uint32_t ConfigureCrossScalarPeriodMultiCoreTiling(
    const TargetInfo &target,
    GreaterTilingData &tiling)
{
    const uint32_t availableAiv = GetAvailableInnerRunAiv(target);
    const uint64_t periodCount =
        tiling.innerRunRowCount / tiling.innerRunPeriodRowCount;
    tiling.blockLength = 0;
    return static_cast<uint32_t>(std::max<uint64_t>(
        std::min<uint64_t>(periodCount, availableAiv),
        FALLBACK_BLOCK_DIM));
}

bool MultiplyWithoutOverflow(uint64_t lhs, uint64_t rhs, uint64_t &result)
{
    // shape 各维连乘可能超过 32 位，因此统一使用 uint64_t，并在乘法前
    // 检查溢出，避免错误的 totalLength 继续传入 kernel。
    if (lhs != 0 && rhs > std::numeric_limits<uint64_t>::max() / lhs) {
        return false;
    }
    result = lhs * rhs;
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
bool ResolveRightAlignedBroadcastAxis(
    const gert::Shape &selfShape,
    const gert::Shape &otherShape,
    size_t outputRank,
    size_t outputIndex,
    RightAlignedBroadcastAxis &axis)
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

bool GetContiguousStrides(
    const gert::Shape &shape,
    uint64_t strides[GREATER_MAX_DIMS])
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

bool BuildBroadcastMetadata(
    const gert::Shape &selfShape,
    const gert::Shape &otherShape,
    GreaterTilingData &tiling)
{
    // 该函数生成 kernel 通用广播路径所需的核心元数据：输出 shape、
    // 两个输入映射到输出各轴后的 stride，以及三个 tensor 的元素总数。
    const size_t selfRank = selfShape.GetDimNum();
    const size_t otherRank = otherShape.GetDimNum();
    const size_t outputRank = std::max(selfRank, otherRank);
    if (selfRank > GREATER_MAX_DIMS || otherRank > GREATER_MAX_DIMS ||
        outputRank > GREATER_MAX_DIMS) {
        return false;
    }

    if (!GetShapeLength(selfShape, tiling.selfLength) ||
        !GetShapeLength(otherShape, tiling.otherLength)) {
        return false;
    }

    uint64_t selfContiguousStride[GREATER_MAX_DIMS] = {};
    uint64_t otherContiguousStride[GREATER_MAX_DIMS] = {};
    if ((tiling.selfLength != 0 &&
         !GetContiguousStrides(selfShape, selfContiguousStride)) ||
        (tiling.otherLength != 0 &&
         !GetContiguousStrides(otherShape, otherContiguousStride))) {
        return false;
    }

    tiling.rank = static_cast<uint32_t>(outputRank);
    tiling.totalLength = 1;
    for (uint32_t i = 0; i < GREATER_MAX_DIMS; ++i) {
        // stride=0 表示该输入在对应输出轴上广播：输出坐标变化时，
        // 输入地址不前进。未使用的高维槽位也初始化为安全值。
        tiling.outputShape[i] = 1;
        tiling.selfStride[i] = 0;
        tiling.otherStride[i] = 0;
    }

    for (size_t outputIndex = 0; outputIndex < outputRank; ++outputIndex) {
        RightAlignedBroadcastAxis axis{};
        if (!ResolveRightAlignedBroadcastAxis(
                selfShape, otherShape, outputRank, outputIndex, axis)) {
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
                tiling.totalLength,
                static_cast<uint64_t>(axis.outputDim),
                tiling.totalLength)) {
            return false;
        }
    }
    return true;
}

bool IsFlatRepeatPattern(
    uint64_t inputLength,
    const GreaterTilingData &tiling,
    const uint64_t inputStride[GREATER_MAX_DIMS])
{
    // FlatRepeat 表示输入的完整连续扁平块只需要周期性重复，例如
    // [64] 广播到 [32, 64]。这种形态可以分段 DataCopy，而无需对每个
    // 输出元素执行多维除法、取模和 GM GetValue。
    if (inputLength <= 1 || inputLength >= tiling.totalLength) {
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

bool BuildInnerRunMetadata(GreaterTilingData &tiling)
{
    // 从尾维向前寻找最大的 suffix，使每个输入在这个 suffix 内要么完全
    // 连续，要么始终指向同一个标量。这样每个 run 的基址可由核内游标
    // 递增得到，run 内可使用 DataCopy 或 Duplicate，不再逐元素反解坐标。
    if (tiling.rank == 0 || tiling.totalLength == 0) {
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

    // runLength=1 仍会退化为每个输出元素计算一次地址，没有优化价值。
    if (bestLength <= 1 || tiling.totalLength % bestLength != 0) {
        return false;
    }

    tiling.innerRunLength = bestLength;
    tiling.innerRunRowCount = tiling.totalLength / bestLength;
    tiling.selfInnerRunMode = bestSelfMode;
    tiling.otherInnerRunMode = bestOtherMode;

    // suffix 外紧邻的第一个非 1 轴是二维 tile 的“行轴”。
    // 它的完整长度构成一个 period。Host 把轴号交给 Device；Device
    // 每核初始化一次坐标，随后在跨 period 时按更高维坐标混合进位。
    int32_t outerAxis = static_cast<int32_t>(bestSuffixBegin) - 1;
    while (outerAxis >= 0 &&
           tiling.outputShape[static_cast<uint32_t>(outerAxis)] <= 1) {
        --outerAxis;
    }
    if (outerAxis < 0) {
        tiling.innerRunPeriodRowCount = 1;
        tiling.selfPeriodRowStep = 0;
        tiling.otherPeriodRowStep = 0;
        tiling.innerRunPeriodAxis = GREATER_MAX_DIMS;
    } else {
        const uint32_t outerIndex = static_cast<uint32_t>(outerAxis);
        tiling.innerRunPeriodRowCount = tiling.outputShape[outerIndex];
        tiling.selfPeriodRowStep = tiling.selfStride[outerIndex];
        tiling.otherPeriodRowStep = tiling.otherStride[outerIndex];
        tiling.innerRunPeriodAxis = outerIndex;
    }
    if (tiling.innerRunPeriodRowCount == 0 ||
        tiling.innerRunRowCount % tiling.innerRunPeriodRowCount != 0) {
        return false;
    }
    return true;
}

BroadcastPattern ClassifyBroadcastPattern(
    bool shapesEqual,
    GreaterTilingData &tiling,
    uint32_t typeSize)
{
    // 分类顺序由最便宜、最常见的路径到最通用路径。Scalar 必须先于
    // FlatRepeat 判断；GENERAL 是所有合法但无法整块重复的保底实现。
    if (shapesEqual ||
        (tiling.selfLength == tiling.totalLength &&
         tiling.otherLength == tiling.totalLength)) {
        // 仅由 size-1 轴或 rank 表示差异造成的“广播”不会扩张任一输入。
        // 两侧线性内存都与输出一一对应，直接走普通连续多核路径。否则
        // INNER_RUN 的整行调度会把 (1, very_long) vs (very_long,) 压到 1 核。
        return BroadcastPattern::SAME_SHAPE;
    }
    if (tiling.selfLength == 1) {
        return BroadcastPattern::SELF_SCALAR;
    }
    if (tiling.otherLength == 1) {
        return BroadcastPattern::OTHER_SCALAR;
    }

    const uint64_t alignedElements = DATA_COPY_ALIGN_BYTES / typeSize;
    // 另一个输入必须与输出等长，才能直接按 output offset 连续搬运。
    // 周期满足 32B 对齐时沿用可在一个 tile 内拼接多个周期的 FlatRepeat；
    // 非对齐周期改走分段路径，每轮只搬到周期边界且始终写入对齐的 UB 起点。
    if (tiling.otherLength == tiling.totalLength &&
        IsFlatRepeatPattern(
            tiling.selfLength, tiling, tiling.selfStride)) {
        return tiling.selfLength % alignedElements == 0
            ? BroadcastPattern::SELF_FLAT_REPEAT
            : BroadcastPattern::SELF_UNALIGNED_REPEAT;
    }
    if (tiling.selfLength == tiling.totalLength &&
        IsFlatRepeatPattern(
            tiling.otherLength, tiling, tiling.otherStride)) {
        return tiling.otherLength % alignedElements == 0
            ? BroadcastPattern::OTHER_FLAT_REPEAT
            : BroadcastPattern::OTHER_UNALIGNED_REPEAT;
    }
    if (BuildInnerRunMetadata(tiling)) {
        return BroadcastPattern::INNER_RUN;
    }
    return BroadcastPattern::GENERAL;
}

uint64_t GetTilingKey(
    BroadcastPattern pattern,
    bool useAlignedOneTile)
{
    // SAME_SHAPE 还会继续区分“对齐且单 tile”和普通多 tile；其他广播
    // pattern 与 device 侧 Process* 方法一一对应。
    switch (pattern) {
        case BroadcastPattern::SAME_SHAPE:
            return KeyValue(useAlignedOneTile
                ? GreaterTilingKey::ALIGNED_ONE_TILE
                : GreaterTilingKey::CONTIGUOUS);
        case BroadcastPattern::SELF_SCALAR:
            return KeyValue(GreaterTilingKey::SELF_SCALAR);
        case BroadcastPattern::OTHER_SCALAR:
            return KeyValue(GreaterTilingKey::OTHER_SCALAR);
        case BroadcastPattern::SELF_FLAT_REPEAT:
            return KeyValue(GreaterTilingKey::SELF_FLAT_REPEAT);
        case BroadcastPattern::OTHER_FLAT_REPEAT:
            return KeyValue(GreaterTilingKey::OTHER_FLAT_REPEAT);
        case BroadcastPattern::SELF_UNALIGNED_REPEAT:
            return KeyValue(GreaterTilingKey::SELF_UNALIGNED_REPEAT);
        case BroadcastPattern::OTHER_UNALIGNED_REPEAT:
            return KeyValue(GreaterTilingKey::OTHER_UNALIGNED_REPEAT);
        case BroadcastPattern::INNER_RUN:
            return KeyValue(GreaterTilingKey::INNER_RUN);
        case BroadcastPattern::GENERAL:
        default:
            return KeyValue(GreaterTilingKey::GENERAL_BROADCAST);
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

bool IsContiguousOutputSuffix(
    const GreaterTilingData &tiling,
    const uint64_t strides[GREATER_MAX_DIMS],
    uint32_t begin)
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

bool AnalyzeRepeatedBlockSuffix(
    const GreaterTilingData &tiling,
    const uint64_t strides[GREATER_MAX_DIMS],
    uint32_t begin,
    uint64_t &repeatLength)
{
    uint64_t expectedStride = 1;
    repeatLength = 1;
    bool sawBroadcast = false;
    for (uint32_t dimension = tiling.rank; dimension > begin; --dimension) {
        const uint32_t index = dimension - 1;
        const uint64_t extent = tiling.outputShape[index];
        if (extent <= 1) {
            continue;
        }
        if (!sawBroadcast && strides[index] == expectedStride) {
            if (!MultiplyWithoutOverflow(
                    repeatLength, extent, repeatLength) ||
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
    return sawBroadcast && repeatLength > 1;
}

uint64_t EstimateMaterializedPeriodUbBytes(
    uint32_t tileLength,
    uint32_t typeSize)
{
    // 单 slot 两侧输入 + 独立 Broadcast destination + bool 输出 +
    // FP16/FP32 Compare 的 mask/ones/select。tileLength 已按 256B
    // Vector 粒度对齐。Broadcast 的 src/dst 不允许地址重叠，因此第三个
    // input-sized TBuf 是契约的一部分，不是可忽略的临时开销。
    const uint64_t inputBytes =
        static_cast<uint64_t>(tileLength) * typeSize;
    const uint64_t outputBytes =
        AlignUp(tileLength, DATA_COPY_ALIGN_BYTES);
    const uint64_t maskBytes = AlignUp(
        CeilDiv(tileLength, 8), DATA_COPY_ALIGN_BYTES);
    const uint64_t selectBytes =
        static_cast<uint64_t>(tileLength) * sizeof(uint16_t);
    return 3 * inputBytes + outputBytes + maskBytes + 2 * selectBytes;
}

bool ConfigureMaterializedPeriod(
    const TargetInfo &target,
    GreaterTilingData &tiling,
    ge::DataType dataType,
    GreaterTilingKey &key)
{
    if (!MATERIALIZED_PERIOD_ENABLED ||
        (dataType != ge::DT_FLOAT16 && dataType != ge::DT_FLOAT) ||
        tiling.rank == 0 || tiling.totalLength == 0) {
        return false;
    }

    const uint32_t typeSize = TypeSize(dataType);
    const uint32_t vectorElements = VECTOR_BYTES / typeSize;
    const uint32_t availableAiv = GetAvailableInnerRunAiv(target);
    const uint64_t currentSizeLimitedCores = std::max<uint64_t>(
        tiling.totalLength / tiling.tileLength, 1);
    const uint64_t currentCoreCount = std::max<uint64_t>(
        std::min<uint64_t>(
            std::min<uint64_t>(
                tiling.innerRunRowCount, currentSizeLimitedCores),
            availableAiv),
        FALLBACK_BLOCK_DIM);
    uint64_t bestPeriodLength = 0;
    uint64_t bestRepeatLength = 0;
    uint32_t bestPaddedRepeatLength = 0;
    bool bestMaterializedSelf = false;

    for (uint32_t begin = 0; begin < tiling.rank; ++begin) {
        uint64_t periodLength = 1;
        bool validPeriod = true;
        for (uint32_t dimension = begin;
             dimension < tiling.rank;
             ++dimension) {
            if (!MultiplyWithoutOverflow(
                    periodLength,
                    tiling.outputShape[dimension],
                    periodLength)) {
                validPeriod = false;
                break;
            }
        }
        if (!validPeriod || periodLength <= bestPeriodLength ||
            periodLength > std::numeric_limits<uint32_t>::max() ||
            tiling.totalLength % periodLength != 0) {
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
        uint64_t repeatLength = 0;
        if (!AnalyzeRepeatedBlockSuffix(
                tiling, materializedStrides, begin, repeatLength) ||
            periodLength % repeatLength != 0) {
            continue;
        }

        const uint64_t repeatBytes = repeatLength * typeSize;
        const bool needsPaddedRows =
            repeatBytes % DATA_COPY_ALIGN_BYTES != 0;
        const uint64_t repeatFactor = periodLength / repeatLength;
        // Padded policy uses one 2D DataCopyPad block per repeated row in
        // both MTE2 and MTE3; blockCount is uint16_t on dav-c220.
        if (needsPaddedRows &&
            repeatFactor > std::numeric_limits<uint16_t>::max()) {
            continue;
        }

        const uint64_t periodCount = tiling.totalLength / periodLength;
        const uint64_t materializedLength = materializedSelf
            ? tiling.selfLength
            : tiling.otherLength;
        const uint64_t contiguousLength = materializedSelf
            ? tiling.otherLength
            : tiling.selfLength;
        uint64_t expectedMaterializedLength = 0;
        if (contiguousLength != tiling.totalLength ||
            !MultiplyWithoutOverflow(
                periodCount, repeatLength, expectedMaterializedLength) ||
            materializedLength != expectedMaterializedLength) {
            continue;
        }

        const uint32_t expansionCalls = CeilLog2(repeatFactor);
        // 与现有逐 row mainloop 相比，候选至少要在源码级 API issue
        // 模型中有净减少；小 repeat factor 不为粗粒度改写承担风险。
        if (expansionCalls > MATERIALIZED_PERIOD_MAX_EXPANSION_CALLS ||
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

        const uint64_t paddedRepeatLength = needsPaddedRows
            ? AlignUp(repeatLength, vectorElements)
            : 0;
        uint64_t executionPeriodLength = 0;
        if (needsPaddedRows) {
            if (!MultiplyWithoutOverflow(
                    paddedRepeatLength,
                    repeatFactor,
                    executionPeriodLength)) {
                continue;
            }
        } else {
            executionPeriodLength = AlignUp(periodLength, vectorElements);
        }
        if (executionPeriodLength > std::numeric_limits<uint32_t>::max() ||
            EstimateMaterializedPeriodUbBytes(
                static_cast<uint32_t>(executionPeriodLength), typeSize) >
                MATERIALIZED_PERIOD_KNOWN_UB_LIMIT) {
            continue;
        }

        bestPeriodLength = periodLength;
        bestRepeatLength = repeatLength;
        bestPaddedRepeatLength = static_cast<uint32_t>(paddedRepeatLength);
        bestMaterializedSelf = materializedSelf;
    }

    if (bestPeriodLength == 0) {
        return false;
    }

    tiling.materializedPeriodLength = bestPeriodLength;
    tiling.materializedRepeatLength = bestRepeatLength;
    tiling.materializedPeriodCount =
        tiling.totalLength / bestPeriodLength;
    tiling.materializedPaddedRepeatLength = bestPaddedRepeatLength;
    const uint64_t bestRepeatFactor =
        bestPeriodLength / bestRepeatLength;
    tiling.tileLength = bestPaddedRepeatLength == 0
        ? static_cast<uint32_t>(
            AlignUp(bestPeriodLength, vectorElements))
        : static_cast<uint32_t>(
            bestRepeatFactor * bestPaddedRepeatLength);
    tiling.innerRunSegmentCount = 0;
    if (bestPaddedRepeatLength == 0) {
        key = bestMaterializedSelf
            ? GreaterTilingKey::MATERIALIZED_PERIOD_SELF
            : GreaterTilingKey::MATERIALIZED_PERIOD_OTHER;
    } else {
        key = bestMaterializedSelf
            ? GreaterTilingKey::PADDED_MATERIALIZED_PERIOD_SELF
            : GreaterTilingKey::PADDED_MATERIALIZED_PERIOD_OTHER;
    }
    return true;
}

uint64_t EstimateCrossScalarPeriodUbBytes(
    const GreaterTilingData &tiling,
    uint32_t typeSize,
    uint64_t periodRows)
{
    // Both VECIN queues and VECOUT use one row-pitched period slot.  The
    // scalar queue is intentionally sized like the dense queue so the common
    // transport can keep one allocation contract; only its first periodRows
    // elements are populated.  CompareScalar scratch is reused row by row.
    const uint64_t inputRowBytes =
        static_cast<uint64_t>(tiling.tileLength) * typeSize;
    const uint64_t outputRowBytes =
        AlignUp(tiling.tileLength, DATA_COPY_ALIGN_BYTES);
    const uint64_t maskBytes = AlignUp(
        CeilDiv(tiling.tileLength, 8), DATA_COPY_ALIGN_BYTES);
    const uint64_t selectBytes =
        static_cast<uint64_t>(tiling.tileLength) * sizeof(uint16_t);
    return periodRows * (2 * inputRowBytes + outputRowBytes) +
        maskBytes + 2 * selectBytes;
}

bool ConfigureCrossScalarPeriod(
    const TargetInfo &target,
    GreaterTilingData &tiling,
    ge::DataType dataType,
    GreaterTilingKey &key)
{
    if (!CROSS_SCALAR_PERIOD_ENABLED ||
        (dataType != ge::DT_FLOAT16 && dataType != ge::DT_FLOAT) ||
        tiling.innerRunSegmentCount != 1 ||
        tiling.innerRunPeriodRowCount < INNER_RUN_FAST_PATH_MIN_ROWS ||
        tiling.innerRunPeriodRowCount >
            std::numeric_limits<uint16_t>::max() ||
        tiling.innerRunRowCount % tiling.innerRunPeriodRowCount != 0) {
        return false;
    }

    const bool selfScalar =
        tiling.selfInnerRunMode == INNER_RUN_SCALAR &&
        tiling.otherInnerRunMode == INNER_RUN_CONTIGUOUS;
    const bool otherScalar =
        tiling.selfInnerRunMode == INNER_RUN_CONTIGUOUS &&
        tiling.otherInnerRunMode == INNER_RUN_SCALAR;
    if (selfScalar == otherScalar) {
        return false;
    }

    // This key is deliberately narrower than the removed row-batch keys.
    // One side must be a packed scalar strip, while the other is one packed
    // dense [periodRows, runLength] matrix shared by every outer period.
    // Exact input lengths prove that neither side has an unmodelled higher-
    // dimensional broadcast or carry.
    const uint64_t scalarStep = selfScalar
        ? tiling.selfPeriodRowStep
        : tiling.otherPeriodRowStep;
    const uint64_t denseStep = selfScalar
        ? tiling.otherPeriodRowStep
        : tiling.selfPeriodRowStep;
    if (scalarStep != 1 || denseStep != tiling.innerRunLength) {
        return false;
    }

    const uint64_t periodRows = tiling.innerRunPeriodRowCount;
    const uint64_t periodCount = tiling.innerRunRowCount / periodRows;
    uint64_t denseLength = 0;
    uint64_t scalarLength = 0;
    if (!MultiplyWithoutOverflow(
            periodRows, tiling.innerRunLength, denseLength) ||
        !MultiplyWithoutOverflow(periodCount, periodRows, scalarLength)) {
        return false;
    }
    const uint64_t actualScalarLength = selfScalar
        ? tiling.selfLength
        : tiling.otherLength;
    const uint64_t actualDenseLength = selfScalar
        ? tiling.otherLength
        : tiling.selfLength;
    if (actualScalarLength != scalarLength ||
        actualDenseLength != denseLength) {
        return false;
    }

    const uint64_t availableAiv = GetAvailableInnerRunAiv(target);
    const uint64_t currentSizeLimitedCores = std::max<uint64_t>(
        tiling.totalLength / tiling.tileLength, 1);
    const uint64_t currentCoreCount = std::max<uint64_t>(
        std::min<uint64_t>(
            std::min<uint64_t>(
                tiling.innerRunRowCount, currentSizeLimitedCores),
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
            tiling.innerRunRowCount, 4, currentIssueCount) ||
        !MultiplyWithoutOverflow(periodCount, 2, candidateIssueCount) ||
        candidateIssueCount >
            std::numeric_limits<uint64_t>::max() -
                tiling.innerRunRowCount) {
        return false;
    }
    candidateIssueCount += tiling.innerRunRowCount;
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
            periodRows, tiling.tileLength, executionPeriodElements) ||
        executionPeriodElements >
            std::numeric_limits<uint32_t>::max() / typeSize ||
        executionPeriodElements > std::numeric_limits<uint32_t>::max() ||
        EstimateCrossScalarPeriodUbBytes(
            tiling, typeSize, periodRows) >
            INNER_RUN_FAST_PATH_UB_LIMIT) {
        return false;
    }

    tiling.innerRunBatchRowCount = static_cast<uint32_t>(periodRows);
    key = selfScalar
        ? GreaterTilingKey::CROSS_PERIOD_SELF_SCALAR
        : GreaterTilingKey::CROSS_PERIOD_OTHER_SCALAR;
    return true;
}

uint64_t EstimateInnerRunDoubleBufferUbBytes(
    const GreaterTilingData &tiling,
    uint32_t typeSize,
    uint32_t batchRows)
{
    // period tile 让跨行变化的一侧和输出各持有两个 batchRows slot；
    // 复用侧只保留一个 row slot。FP16/FP32 共用的 mask/ones/select
    // TBuf 仍各保留一份，因为每个 tile 内的 Vector 行顺序执行。
    const uint64_t inputBytes =
        static_cast<uint64_t>(tiling.tileLength) * typeSize;
    const uint64_t outputBytes =
        AlignUp(tiling.tileLength, DATA_COPY_ALIGN_BYTES);
    const uint64_t maskBytes = AlignUp(
        CeilDiv(tiling.tileLength, 8), DATA_COPY_ALIGN_BYTES);
    const uint64_t selectBytes =
        static_cast<uint64_t>(tiling.tileLength) * sizeof(uint16_t);
    return (1 + 2 * static_cast<uint64_t>(batchRows)) * inputBytes +
        2 * static_cast<uint64_t>(batchRows) * outputBytes +
        maskBytes + 2 * selectBytes;
}

uint64_t EstimateInt32SingleBufferRowBatchUbBytes(
    const GreaterTilingData &tiling,
    uint32_t batchRows)
{
    if (INT32_UB_BROADCAST_FLAT_ENABLED) {
        // The reused input queue retains one row. A disjoint TBuf broadcasts
        // it to a flat batch; the changing/output queues remain row-pitched.
        // The six-stage lowering owns one int32 maximum, two packed masks and
        // four half tensors (ones, temporary, zero, final). Queue depth stays
        // one; compiler UB reports remain authoritative.
        const uint64_t flatElements =
            static_cast<uint64_t>(tiling.tileLength) * batchRows;
        const uint64_t reusedRowBytes =
            static_cast<uint64_t>(tiling.tileLength) * sizeof(int32_t);
        const uint64_t flatInputBytes =
            flatElements * sizeof(int32_t);
        const uint64_t flatOutputBytes =
            static_cast<uint64_t>(batchRows) *
            AlignUp(tiling.tileLength, DATA_COPY_ALIGN_BYTES);
        const uint64_t flatMaskBytes = AlignUp(
            CeilDiv(flatElements, 8), DATA_COPY_ALIGN_BYTES);
        const uint64_t flatHalfBytes =
            flatElements * sizeof(uint16_t);
        return reusedRowBytes + 3 * flatInputBytes + flatOutputBytes +
            2 * flatMaskBytes + 4 * flatHalfBytes;
    }

    // Queue depth remains one.  The reused input owns one INT32 row; the
    // changing input and bool output each own one batchRows-row slot.
    // GreaterCompute<int32_t> additionally owns four packed masks, three
    // INT32 scratch rows and five half rows (ones/select plus three exact-GT
    // intermediates).  This is a source-level budget; the compiler UB report
    // remains authoritative.
    const uint64_t inputRowBytes =
        static_cast<uint64_t>(tiling.tileLength) * sizeof(int32_t);
    const uint64_t outputRowBytes =
        AlignUp(tiling.tileLength, DATA_COPY_ALIGN_BYTES);
    const uint64_t maskBytes = AlignUp(
        CeilDiv(tiling.tileLength, 8), DATA_COPY_ALIGN_BYTES);
    const uint64_t halfRowBytes =
        static_cast<uint64_t>(tiling.tileLength) * sizeof(uint16_t);
    return (4 + static_cast<uint64_t>(batchRows)) * inputRowBytes +
        static_cast<uint64_t>(batchRows) * outputRowBytes +
        4 * maskBytes + 5 * halfRowBytes;
}

uint32_t ChooseInt32ReusedRowBatchRows(
    const GreaterTilingData &tiling,
    uint32_t blockDim,
    uint64_t ubBytes)
{
    if (blockDim == 0 || ubBytes == 0) {
        return 1;
    }

    // period 是广播基址保持线性递增的最大语义边界；core range 和
    // DataCopyPad 的 uint16_t blockCount 再给出两个硬上限。实际 period
    // chunk 或尾批不足 batchRows 时，Device 会自动缩短 currentRows。
    const uint64_t minRowsPerCore = tiling.innerRunRowCount / blockDim;
    const uint64_t maximumRows = std::min<uint64_t>(
        std::min<uint64_t>(
            tiling.innerRunPeriodRowCount, minRowsPerCore),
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

void ConfigureInt32ReusedRowBatch(
    const TargetInfo &target,
    GreaterTilingData &tiling,
    ge::DataType dataType,
    uint32_t blockDim)
{
    if (!INT32_REUSED_ROW_BATCH_ENABLED || blockDim == 0 ||
        !IsInt32OneSideReusedInnerRun(tiling, dataType)) {
        return;
    }

    const bool reuseSelf = tiling.selfPeriodRowStep == 0 &&
        tiling.otherPeriodRowStep != 0;
    const bool reuseOther = tiling.otherPeriodRowStep == 0 &&
        tiling.selfPeriodRowStep != 0;
    if (reuseSelf == reuseOther) {
        return;
    }

    const uint64_t changingRowStep = reuseSelf
        ? tiling.otherPeriodRowStep
        : tiling.selfPeriodRowStep;
    if (changingRowStep < tiling.innerRunLength) {
        return;
    }

    // AllocInnerRunRows expresses the gap after the actual segment length.
    // The final segment can be shorter than tileLength, so validate the
    // largest gap rather than only rowStep-innerRunLength.
    const uint64_t tailLength = tiling.innerRunLength % tiling.tileLength;
    const uint64_t shortestSegment = tailLength == 0
        ? std::min<uint64_t>(tiling.innerRunLength, tiling.tileLength)
        : tailLength;
    const uint64_t maximumSourceGapElements =
        changingRowStep - shortestSegment;
    if (maximumSourceGapElements >
            std::numeric_limits<uint32_t>::max() / sizeof(int32_t) ||
        tiling.innerRunLength - shortestSegment >
            std::numeric_limits<uint32_t>::max()) {
        return;
    }

    tiling.innerRunBatchRowCount = ChooseInt32ReusedRowBatchRows(
        tiling, blockDim, target.ubBytes);
}

void ConfigureScalarInnerRunOutputBatching(
    GreaterTilingData &tiling,
    ge::DataType dataType)
{
    const bool compareScalarType =
        dataType == ge::DT_FLOAT16 || dataType == ge::DT_FLOAT;
    if (!compareScalarType || tiling.innerRunSegmentCount != 1) {
        return;
    }

    const bool selfScalar =
        tiling.selfInnerRunMode == INNER_RUN_SCALAR &&
        tiling.otherInnerRunMode == INNER_RUN_CONTIGUOUS;
    const bool otherScalar =
        tiling.selfInnerRunMode == INNER_RUN_CONTIGUOUS &&
        tiling.otherInnerRunMode == INNER_RUN_SCALAR;

    // 现有 key 9 路径：连续侧跨行不变时只批量 MTE3，常驻输入仍只占
    // 一个 row slot。把这个选择集中到 key 决策处，避免 TilingFunc 和
    // Device 初始化分别猜测相同条件。
    if ((selfScalar && tiling.otherPeriodRowStep == 0) ||
        (otherScalar && tiling.selfPeriodRowStep == 0)) {
        tiling.innerRunBatchRowCount = INNER_RUN_BATCH_ROWS;
    }
}

uint32_t ChoosePipelinedInnerRunBatchRows(
    const GreaterTilingData &tiling,
    uint32_t typeSize,
    uint32_t blockDim,
    uint64_t changingRowStep)
{
    // DataCopyPad 的 GM stride 以字节计且在 dav-c220 上是 uint32_t。
    // period-tile executor 要求相邻变化行不重叠；更大的正 gap 可由二维
    // MTE2 的 srcStride 表达。任何不满足项都保留 row executor。
    if (changingRowStep < tiling.innerRunLength || typeSize == 0) {
        return 1;
    }
    const uint64_t sourceGapElements =
        changingRowStep - tiling.innerRunLength;
    if (sourceGapElements >
        std::numeric_limits<uint32_t>::max() / typeSize) {
        return 1;
    }

    const uint64_t minRowsPerCore = tiling.innerRunRowCount / blockDim;
    uint32_t batchRows = static_cast<uint32_t>(std::min<uint64_t>(
        std::min<uint64_t>(
            INNER_RUN_BATCH_ROWS, tiling.innerRunPeriodRowCount),
        minRowsPerCore));
    batchRows = std::max<uint32_t>(batchRows, 1);
    while (batchRows > 1 &&
           EstimateInnerRunDoubleBufferUbBytes(
               tiling, typeSize, batchRows) >
               INNER_RUN_FAST_PATH_UB_LIMIT) {
        --batchRows;
    }
    return batchRows;
}

uint64_t GetInnerRunTilingKey(
    const TargetInfo &target,
    GreaterTilingData &tiling,
    ge::DataType dataType,
    uint32_t blockDim)
{
    ConfigureScalarInnerRunOutputBatching(tiling, dataType);
    ConfigureInt32ReusedRowBatch(target, tiling, dataType, blockDim);

    if (!INNER_RUN_DOUBLE_BUFFER_ENABLED || blockDim == 0 ||
        tiling.innerRunSegmentCount != 1 ||
        tiling.selfInnerRunMode != INNER_RUN_CONTIGUOUS ||
        tiling.otherInnerRunMode != INNER_RUN_CONTIGUOUS ||
        (dataType != ge::DT_FLOAT16 && dataType != ge::DT_FLOAT)) {
        return KeyValue(GreaterTilingKey::INNER_RUN);
    }

    // 只有一侧在 period 内跨行保持不变时，才能用一个常驻输入 slot
    // 配合另一侧的 ping-pong 输入。两侧都变化会增加 UB；两侧都不变
    // 则没有 MTE2 steady state，均继续走稳定的 key 9。
    const bool reuseSelf = tiling.selfPeriodRowStep == 0 &&
        tiling.otherPeriodRowStep != 0;
    const bool reuseOther = tiling.otherPeriodRowStep == 0 &&
        tiling.selfPeriodRowStep != 0;
    if (reuseSelf == reuseOther) {
        return KeyValue(GreaterTilingKey::INNER_RUN);
    }

    // 预热和排空会吞掉短循环的收益。period 本身和每核总行数都至少为 4
    // 才进入实验路径；核边界产生的极短 chunk 仍可由 Device 正确处理。
    const uint64_t minRowsPerCore = tiling.innerRunRowCount / blockDim;
    if (tiling.innerRunPeriodRowCount < INNER_RUN_FAST_PATH_MIN_ROWS ||
        minRowsPerCore < INNER_RUN_FAST_PATH_MIN_ROWS ||
        EstimateInnerRunDoubleBufferUbBytes(tiling, TypeSize(dataType), 1) >
            INNER_RUN_FAST_PATH_UB_LIMIT) {
        return KeyValue(GreaterTilingKey::INNER_RUN);
    }

    const uint64_t changingRowStep = reuseSelf
        ? tiling.otherPeriodRowStep
        : tiling.selfPeriodRowStep;
    tiling.innerRunBatchRowCount = ChoosePipelinedInnerRunBatchRows(
        tiling, TypeSize(dataType), blockDim, changingRowStep);

    return KeyValue(reuseSelf
        ? GreaterTilingKey::INNER_RUN_REUSED_SELF_PIPELINE
        : GreaterTilingKey::INNER_RUN_REUSED_OTHER_PIPELINE);
}

bool BuildBroadcastAnalysis(
    const gert::Shape &selfShape,
    const gert::Shape &otherShape,
    ge::DataType selfType,
    ge::DataType otherType,
    BroadcastAnalysis &analysis)
{
    // Frontend: translate CANN descriptors into one Host-only semantic fact
    // bundle.  No tile, core, key or executor decision belongs here.
    if (selfType != otherType) {
        return false;
    }

    analysis = BroadcastAnalysis{};
    analysis.dataType = selfType;
    analysis.typeSize = TypeSize(selfType);
    if (analysis.typeSize == 0) {
        return false;
    }

    GreaterTilingData &metadata = analysis.metadata;
    metadata.innerRunPeriodAxis = GREATER_MAX_DIMS;
    metadata.selfInnerRunMode = INNER_RUN_CONTIGUOUS;
    metadata.otherInnerRunMode = INNER_RUN_CONTIGUOUS;
    metadata.innerRunBatchRowCount = 1;
    if (!BuildBroadcastMetadata(selfShape, otherShape, metadata)) {
        return false;
    }

    analysis.shapesEqual = ShapesEqual(selfShape, otherShape);
    analysis.pattern = ClassifyBroadcastPattern(
        analysis.shapesEqual, metadata, analysis.typeSize);
    return true;
}

bool BuildScheduleFacts(
    const BroadcastAnalysis &analysis,
    ScheduleFacts &facts)
{
    // Analysis pass: derive schedule-relevant facts without mutating semantic
    // metadata.  Profitability and executor selection remain in SelectPlan.
    facts = ScheduleFacts{};
    const GreaterTilingData &metadata = analysis.metadata;
    if (metadata.totalLength == 0) {
        facts.empty = true;
        return true;
    }

    facts.vectorElements = VECTOR_BYTES / analysis.typeSize;
    const uint32_t maxTileElements =
        MAX_INPUT_TILE_BYTES / analysis.typeSize;
    uint64_t logicalTileLength = std::min<uint64_t>(
        metadata.totalLength, maxTileElements);
    if (analysis.pattern == BroadcastPattern::SELF_UNALIGNED_REPEAT) {
        logicalTileLength = std::min<uint64_t>(
            logicalTileLength, metadata.selfLength);
    } else if (
        analysis.pattern == BroadcastPattern::OTHER_UNALIGNED_REPEAT) {
        logicalTileLength = std::min<uint64_t>(
            logicalTileLength, metadata.otherLength);
    } else if (analysis.pattern == BroadcastPattern::INNER_RUN) {
        logicalTileLength = std::min<uint64_t>(
            logicalTileLength, metadata.innerRunLength);
        // Default zero preserves the production rule.  The calibration cap
        // is analysis-only input to the existing batch planner; it does not
        // introduce a new executor or Device contract.
        if (INT32_MAX_TILE_ELEMENTS != 0 &&
            INT32_REUSED_ROW_BATCH_ENABLED &&
            INT32_UB_BROADCAST_FLAT_ENABLED &&
            IsInt32OneSideReusedInnerRun(
                metadata, analysis.dataType)) {
            logicalTileLength = std::min<uint64_t>(
                logicalTileLength, INT32_MAX_TILE_ELEMENTS);
        }
    }

    facts.tileLength = static_cast<uint32_t>(
        AlignUp(logicalTileLength, facts.vectorElements));
    if (analysis.pattern == BroadcastPattern::INNER_RUN) {
        const uint64_t segmentCount = CeilDiv(
            metadata.innerRunLength, facts.tileLength);
        if (segmentCount > std::numeric_limits<uint32_t>::max()) {
            return false;
        }
        facts.innerRunSegmentCount =
            static_cast<uint32_t>(segmentCount);
    }

    const bool inputBytesAligned = metadata.totalLength %
        (DATA_COPY_ALIGN_BYTES / analysis.typeSize) == 0;
    const bool outputBytesAligned =
        metadata.totalLength % DATA_COPY_ALIGN_BYTES == 0;
    facts.useAlignedOneTile = analysis.shapesEqual &&
        metadata.totalLength == facts.tileLength &&
        inputBytesAligned && outputBytesAligned;
    return true;
}

SelectedPlan SelectPlan(
    const BroadcastAnalysis &analysis,
    const ScheduleFacts &facts,
    const TargetInfo &target)
{
    // Scheduler: all profitability and legality choices converge here.  The
    // result is singular; backend emission must not reconsider the decision.
    plan = SelectedPlan{};
    plan.tiling = analysis.metadata;
    if (facts.empty) {
        plan.tiling.blockLength = 0;
        plan.tiling.tileLength = 0;
        plan.tilingKey = GetTilingKey(analysis.pattern, false);
        plan.blockDim = FALLBACK_BLOCK_DIM;
        return plan;
    }

    plan.tiling.tileLength = facts.tileLength;
    plan.tiling.innerRunSegmentCount = facts.innerRunSegmentCount;

    GreaterTilingKey materializedKey =
        GreaterTilingKey::MATERIALIZED_PERIOD_SELF;
    const bool useMaterializedPeriod =
        analysis.pattern == BroadcastPattern::INNER_RUN &&
        ConfigureMaterializedPeriod(
            target, plan.tiling, analysis.dataType, materializedKey);
    GreaterTilingKey crossScalarPeriodKey =
        GreaterTilingKey::CROSS_PERIOD_SELF_SCALAR;
    const bool useCrossScalarPeriod =
        !useMaterializedPeriod &&
        analysis.pattern == BroadcastPattern::INNER_RUN &&
        ConfigureCrossScalarPeriod(
            target,
            plan.tiling,
            analysis.dataType,
            crossScalarPeriodKey);

    if (useMaterializedPeriod) {
        plan.blockDim = ConfigureMaterializedPeriodMultiCoreTiling(
            target, plan.tiling);
        plan.tilingKey = KeyValue(materializedKey);
    } else if (useCrossScalarPeriod) {
        plan.blockDim = ConfigureCrossScalarPeriodMultiCoreTiling(
            target, plan.tiling);
        plan.tilingKey = KeyValue(crossScalarPeriodKey);
    } else if (analysis.pattern == BroadcastPattern::INNER_RUN) {
        plan.blockDim = ConfigureInnerRunMultiCoreTiling(
            target, plan.tiling);
        plan.tilingKey = GetInnerRunTilingKey(
            target,
            plan.tiling,
            analysis.dataType,
            plan.blockDim);
    } else {
        plan.blockDim = ConfigureMultiCoreTiling(
            target, plan.tiling, facts.vectorElements);
        plan.tilingKey = GetTilingKey(
            analysis.pattern, facts.useAlignedOneTile);
    }
    return plan;
}

void EmitSelectedPlan(
    gert::TilingContext *context,
    const SelectedPlan &plan)
{
    // Backend: a deliberately dumb lowering step.  It serializes exactly one
    // selected contract and never changes executor, tile or blockDim.
    GreaterTilingData *tiling =
        context->GetTilingData<GreaterTilingData>();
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
    // Explicit Host compiler pipeline.  Only frontend and backend know the
    // CANN context; intermediate stages exchange Host-only facts and one
    // selected execution contract.
    const gert::Shape &selfShape = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape &otherShape = context->GetInputShape(1)->GetOriginShape();
    const ge::DataType selfType = context->GetInputDesc(0)->GetDataType();
    const ge::DataType otherType = context->GetInputDesc(1)->GetDataType();

    BroadcastAnalysis analysis{};
    if (!BuildBroadcastAnalysis(
            selfShape,
            otherShape,
            selfType,
            otherType,
            analysis)) {
        return ge::GRAPH_FAILED;
    }

    ScheduleFacts facts{};
    if (!BuildScheduleFacts(analysis, facts)) {
        return ge::GRAPH_FAILED;
    }

    // Empty tensors never query target resources in the golden path.  Keep
    // that behavior while still passing a complete target object downstream.
    const TargetInfo target = facts.empty
        ? TargetInfo{}
        : GetTargetInfo(context);
    const SelectedPlan plan = SelectPlan(analysis, facts, target);
    EmitSelectedPlan(context, plan);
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
    if (outputRank > GREATER_MAX_DIMS) {
        return GRAPH_FAILED;
    }
    outputShape->SetDimNum(outputRank);

    for (size_t outputIndex = 0; outputIndex < outputRank; ++outputIndex) {
        RightAlignedBroadcastAxis axis{};
        if (!ResolveRightAlignedBroadcastAxis(
                *selfShape, *otherShape, outputRank, outputIndex, axis)) {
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
