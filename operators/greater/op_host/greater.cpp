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
#ifndef ASCEND_S9_GREATER_SCALAR_ROW_BATCH
#define ASCEND_S9_GREATER_SCALAR_ROW_BATCH 0
#endif
#ifndef ASCEND_S9_GREATER_SCALAR_ROW_BATCH_ROWS
#define ASCEND_S9_GREATER_SCALAR_ROW_BATCH_ROWS 8
#endif
#ifndef ASCEND_S9_GREATER_SCALAR_ROW_PIPELINE
#define ASCEND_S9_GREATER_SCALAR_ROW_PIPELINE 0
#endif

namespace {

// VECTOR_BYTES 用于保证 Vector 指令的计算长度满足 256B 对齐；
// DATA_COPY_ALIGN_BYTES 对应 GM/UB 搬运的 32B 对齐。
constexpr uint32_t FALLBACK_BLOCK_DIM = 1;
constexpr uint32_t VECTOR_BYTES = 256;
constexpr uint32_t DATA_COPY_ALIGN_BYTES = 32;
constexpr uint32_t MAX_INPUT_TILE_BYTES = 16 * 1024;
constexpr uint64_t GENERAL_TILING_KEY = 0;
constexpr uint64_t ALIGNED_ONE_TILE_TILING_KEY = 1;
constexpr uint64_t SELF_SCALAR_BROADCAST_TILING_KEY = 2;
constexpr uint64_t OTHER_SCALAR_BROADCAST_TILING_KEY = 3;
constexpr uint64_t GENERAL_BROADCAST_TILING_KEY = 4;
constexpr uint64_t SELF_FLAT_REPEAT_TILING_KEY = 5;
constexpr uint64_t OTHER_FLAT_REPEAT_TILING_KEY = 6;
constexpr uint64_t SELF_UNALIGNED_REPEAT_TILING_KEY = 7;
constexpr uint64_t OTHER_UNALIGNED_REPEAT_TILING_KEY = 8;
constexpr uint64_t INNER_RUN_BROADCAST_TILING_KEY = 9;
constexpr uint64_t INNER_RUN_REUSED_SELF_DOUBLE_BUFFER_TILING_KEY = 10;
constexpr uint64_t INNER_RUN_REUSED_OTHER_DOUBLE_BUFFER_TILING_KEY = 11;
constexpr uint64_t INNER_RUN_SELF_SCALAR_ROW_BATCH_TILING_KEY = 12;
constexpr uint64_t INNER_RUN_OTHER_SCALAR_ROW_BATCH_TILING_KEY = 13;

constexpr uint32_t INNER_RUN_SCALAR = 0;
constexpr uint32_t INNER_RUN_CONTIGUOUS = 1;
constexpr uint32_t INNER_RUN_CORE_CAP =
    ASCEND_S9_GREATER_INNER_RUN_CORE_CAP;
constexpr uint32_t INNER_RUN_OUTPUT_BATCH_ROWS =
    ASCEND_S9_GREATER_MTE3_BATCH_ROWS;
constexpr bool INNER_RUN_DOUBLE_BUFFER_ENABLED =
    ASCEND_S9_GREATER_INNER_RUN_DOUBLE_BUFFER != 0;
constexpr bool SCALAR_ROW_BATCH_ENABLED =
    ASCEND_S9_GREATER_SCALAR_ROW_BATCH != 0;
constexpr uint32_t SCALAR_ROW_BATCH_ROWS =
    ASCEND_S9_GREATER_SCALAR_ROW_BATCH_ROWS;
constexpr bool SCALAR_ROW_PIPELINE_ENABLED =
    ASCEND_S9_GREATER_SCALAR_ROW_PIPELINE != 0;
constexpr uint64_t INNER_RUN_FAST_PATH_UB_LIMIT = 128 * 1024;
constexpr uint64_t INNER_RUN_FAST_PATH_MIN_ROWS = 4;
static_assert(
    INNER_RUN_OUTPUT_BATCH_ROWS >= 1 &&
        INNER_RUN_OUTPUT_BATCH_ROWS <=
            GREATER_MAX_INNER_RUN_OUTPUT_BATCH_ROWS,
    "INNER_RUN output batch rows exceed the kernel UB allocation");
static_assert(
    SCALAR_ROW_BATCH_ROWS == 4 || SCALAR_ROW_BATCH_ROWS == 8,
    "scalar-row batch rows must be 4 or 8");
static_assert(
    !SCALAR_ROW_PIPELINE_ENABLED || SCALAR_ROW_BATCH_ROWS == 8,
    "scalar-row pipeline is the fixed logical-r8/physical-r4 experiment");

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

uint64_t AlignUp(uint64_t value, uint64_t alignment)
{
    return (value + alignment - 1U) / alignment * alignment;
}

uint64_t CeilDiv(uint64_t value, uint64_t divisor)
{
    return value / divisor + static_cast<uint64_t>(value % divisor != 0);
}

uint32_t GetAvailableInnerRunAiv(gert::TilingContext *context)
{
    auto platform =
        platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t hardwareAiv =
        std::max<uint32_t>(platform.GetCoreNumAiv(), FALLBACK_BLOCK_DIM);
    // 仅用于同一份 INNER_RUN kernel 的核数 A/B。默认 0 不改变正式包；
    // 构建时传 14/27/40 可验证小 row tile 是否真的需要满 40 核。
    return INNER_RUN_CORE_CAP == 0
        ? hardwareAiv
        : std::max<uint32_t>(
              std::min<uint32_t>(hardwareAiv, INNER_RUN_CORE_CAP),
              FALLBACK_BLOCK_DIM);
}

uint32_t ConfigureMultiCoreTiling(
    gert::TilingContext *context,
    GreaterTilingData &tiling,
    uint32_t vectorElements)
{
    // 每个核至少分到约一个完整 UB tile，避免小 tensor 为了“用满核”而
    // 产生大量启动开销。blockLength 对齐到 Vector 元素数，因此普通核的
    // 输入起点满足 256B 对齐，bool 输出起点也自然满足 32B 对齐。
    auto platform =
        platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t availableAiv =
        std::max<uint32_t>(platform.GetCoreNumAiv(), FALLBACK_BLOCK_DIM);
    const uint64_t usefulCoreCount =
        std::max<uint64_t>(tiling.totalLength / tiling.tileLength, 1);
    const uint32_t targetCoreCount = static_cast<uint32_t>(
        std::min<uint64_t>(availableAiv, usefulCoreCount));

    const uint64_t logicalBlockLength =
        CeilDiv(tiling.totalLength, targetCoreCount);
    tiling.blockLength = AlignUp(logicalBlockLength, vectorElements);

    // 对齐可能让最后一个计划中的核变成空核，因此根据最终 blockLength
    // 再计算一次真正需要启动的逻辑核数。
    return static_cast<uint32_t>(
        CeilDiv(tiling.totalLength, tiling.blockLength));
}

uint32_t ConfigureInnerRunMultiCoreTiling(
    gert::TilingContext *context,
    GreaterTilingData &tiling)
{
    // blockDim 只表示 row partition 数。Device 用 quotient/remainder
    // 直接均分 innerRunRowCount，不再通过旧的 row tile/work unit 字段
    // 间接传递相同信息。
    const uint32_t availableAiv = GetAvailableInnerRunAiv(context);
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
    // 连续，要么始终指向同一个标量。这样每个 run 只需计算一次 ND 基址，
    // run 内可以使用 DataCopy 或 Duplicate，不再逐元素反解坐标。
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
    // 它的完整长度构成一个 period；跨过 period 边界时更高维
    // 坐标可能进位，Device 才需要重新做一次 ND 基址计算。
    int32_t outerAxis = static_cast<int32_t>(bestSuffixBegin) - 1;
    while (outerAxis >= 0 &&
           tiling.outputShape[static_cast<uint32_t>(outerAxis)] <= 1) {
        --outerAxis;
    }
    if (outerAxis < 0) {
        tiling.innerRunPeriodRowCount = 1;
        tiling.selfPeriodRowStep = 0;
        tiling.otherPeriodRowStep = 0;
    } else {
        const uint32_t outerIndex = static_cast<uint32_t>(outerAxis);
        tiling.innerRunPeriodRowCount = tiling.outputShape[outerIndex];
        tiling.selfPeriodRowStep = tiling.selfStride[outerIndex];
        tiling.otherPeriodRowStep = tiling.otherStride[outerIndex];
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
            return useAlignedOneTile
                ? ALIGNED_ONE_TILE_TILING_KEY
                : GENERAL_TILING_KEY;
        case BroadcastPattern::SELF_SCALAR:
            return SELF_SCALAR_BROADCAST_TILING_KEY;
        case BroadcastPattern::OTHER_SCALAR:
            return OTHER_SCALAR_BROADCAST_TILING_KEY;
        case BroadcastPattern::SELF_FLAT_REPEAT:
            return SELF_FLAT_REPEAT_TILING_KEY;
        case BroadcastPattern::OTHER_FLAT_REPEAT:
            return OTHER_FLAT_REPEAT_TILING_KEY;
        case BroadcastPattern::SELF_UNALIGNED_REPEAT:
            return SELF_UNALIGNED_REPEAT_TILING_KEY;
        case BroadcastPattern::OTHER_UNALIGNED_REPEAT:
            return OTHER_UNALIGNED_REPEAT_TILING_KEY;
        case BroadcastPattern::INNER_RUN:
            return INNER_RUN_BROADCAST_TILING_KEY;
        case BroadcastPattern::GENERAL:
        default:
            return GENERAL_BROADCAST_TILING_KEY;
    }
}

uint64_t EstimateInnerRunDoubleBufferUbBytes(
    const GreaterTilingData &tiling,
    uint32_t typeSize)
{
    // 专用流水只给跨行变化的一侧两个 VECIN slot，复用侧保持一个；
    // VECOUT 使用两个 slot。FP16/FP32 共用的 mask/ones/select TBuf
    // 仍各保留一份，因为单条 Vector pipe 本身按顺序消费它们。
    const uint64_t inputBytes =
        static_cast<uint64_t>(tiling.tileLength) * typeSize;
    const uint64_t outputBytes =
        AlignUp(tiling.tileLength, DATA_COPY_ALIGN_BYTES);
    const uint64_t maskBytes = AlignUp(
        CeilDiv(tiling.tileLength, 8), DATA_COPY_ALIGN_BYTES);
    const uint64_t selectBytes =
        static_cast<uint64_t>(tiling.tileLength) * sizeof(uint16_t);
    return 3 * inputBytes + 2 * outputBytes + maskBytes + 2 * selectBytes;
}

uint64_t EstimateScalarRowBatchUbBytes(
    const GreaterTilingData &tiling,
    uint32_t typeSize,
    uint32_t batchRows)
{
    // key 12/13 每个 logical batch 只保留一条 packed scalar strip；连续
    // 输入与 bool 输出共驻留 batchRows 行。monolithic r8 是 1 x 8，局部
    // 流水是 2 x 4，因此两者使用同一预算。mask/ones/select 仍逐行复用，
    // 不随 batchRows 扩张。
    const uint64_t scalarBytes = AlignUp(
        static_cast<uint64_t>(batchRows) * typeSize,
        DATA_COPY_ALIGN_BYTES);
    const uint64_t inputRowBytes =
        static_cast<uint64_t>(tiling.tileLength) * typeSize;
    const uint64_t outputRowBytes =
        AlignUp(tiling.tileLength, DATA_COPY_ALIGN_BYTES);
    const uint64_t maskBytes = AlignUp(
        CeilDiv(tiling.tileLength, 8), DATA_COPY_ALIGN_BYTES);
    const uint64_t selectBytes =
        static_cast<uint64_t>(tiling.tileLength) * sizeof(uint16_t);
    return scalarBytes + batchRows * (inputRowBytes + outputRowBytes) +
        maskBytes + 2 * selectBytes;
}

uint32_t SelectScalarRowBatchCount(
    const GreaterTilingData &tiling,
    uint32_t typeSize,
    uint32_t blockDim)
{
    if (blockDim == 0) {
        return 1;
    }
    const uint64_t minRowsPerCore = tiling.innerRunRowCount / blockDim;
    uint32_t candidate = SCALAR_ROW_BATCH_ROWS;
    while (candidate > 1) {
        if (candidate <= tiling.innerRunPeriodRowCount &&
            candidate <= minRowsPerCore &&
            EstimateScalarRowBatchUbBytes(tiling, typeSize, candidate) <=
                INNER_RUN_FAST_PATH_UB_LIMIT) {
            return candidate;
        }
        candidate = candidate == 8 ? 4 : 1;
    }
    return 1;
}

uint64_t ConfigureScalarInnerRunBatching(
    GreaterTilingData &tiling,
    ge::DataType dataType,
    uint32_t blockDim)
{
    const bool compareScalarType =
        dataType == ge::DT_FLOAT16 || dataType == ge::DT_FLOAT;
    if (!compareScalarType || tiling.innerRunSegmentCount != 1) {
        return INNER_RUN_BROADCAST_TILING_KEY;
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
        tiling.innerRunOutputBatchRowCount = INNER_RUN_OUTPUT_BATCH_ROWS;
        tiling.innerRunPipelineRowCount = INNER_RUN_OUTPUT_BATCH_ROWS;
        return INNER_RUN_BROADCAST_TILING_KEY;
    }

    if (!SCALAR_ROW_BATCH_ENABLED || blockDim == 0 ||
        tiling.innerRunPeriodRowCount < INNER_RUN_FAST_PATH_MIN_ROWS) {
        return INNER_RUN_BROADCAST_TILING_KEY;
    }

    // 新模板只接收真正二维连续的双方变化 pattern：标量 strip 每行前进
    // 一个元素，矩阵侧每行前进一个完整 run。其他 step 继续由 key 9
    // 正确处理，避免把一般 stride 误当成二维 DMA。
    const bool batchSelfScalar = selfScalar &&
        tiling.selfPeriodRowStep == 1 &&
        tiling.otherPeriodRowStep == tiling.innerRunLength;
    const bool batchOtherScalar = otherScalar &&
        tiling.otherPeriodRowStep == 1 &&
        tiling.selfPeriodRowStep == tiling.innerRunLength;
    if (batchSelfScalar == batchOtherScalar) {
        return INNER_RUN_BROADCAST_TILING_KEY;
    }

    const uint32_t batchRows = SelectScalarRowBatchCount(
        tiling, TypeSize(dataType), blockDim);
    if (batchRows <= 1) {
        return INNER_RUN_BROADCAST_TILING_KEY;
    }
    tiling.innerRunOutputBatchRowCount = batchRows;
    tiling.innerRunPipelineRowCount =
        SCALAR_ROW_PIPELINE_ENABLED && batchRows == 8 ? 4 : batchRows;
    return batchSelfScalar
        ? INNER_RUN_SELF_SCALAR_ROW_BATCH_TILING_KEY
        : INNER_RUN_OTHER_SCALAR_ROW_BATCH_TILING_KEY;
}

uint64_t GetInnerRunTilingKey(
    GreaterTilingData &tiling,
    ge::DataType dataType,
    uint32_t blockDim)
{
    const uint64_t scalarBatchKey = ConfigureScalarInnerRunBatching(
        tiling, dataType, blockDim);
    if (scalarBatchKey != INNER_RUN_BROADCAST_TILING_KEY) {
        return scalarBatchKey;
    }

    if (!INNER_RUN_DOUBLE_BUFFER_ENABLED || blockDim == 0 ||
        tiling.innerRunSegmentCount != 1 ||
        tiling.selfInnerRunMode != INNER_RUN_CONTIGUOUS ||
        tiling.otherInnerRunMode != INNER_RUN_CONTIGUOUS ||
        (dataType != ge::DT_FLOAT16 && dataType != ge::DT_FLOAT)) {
        return INNER_RUN_BROADCAST_TILING_KEY;
    }

    // 只有一侧跨 period 行保持不变时，才能用一个常驻输入 slot 配合另一侧
    // 的 ping-pong 输入。两侧都变化会增加 UB；两侧都不变则没有 MTE2
    // steady state，均继续走稳定的 key 9。
    const bool reuseSelf = tiling.selfPeriodRowStep == 0 &&
        tiling.otherPeriodRowStep != 0;
    const bool reuseOther = tiling.otherPeriodRowStep == 0 &&
        tiling.selfPeriodRowStep != 0;
    if (reuseSelf == reuseOther) {
        return INNER_RUN_BROADCAST_TILING_KEY;
    }

    // 预热和排空会吞掉短循环的收益。period 本身和每核总行数都至少为 4
    // 才进入实验路径；核边界产生的极短 chunk 仍可由 Device 正确处理。
    const uint64_t minRowsPerCore = tiling.innerRunRowCount / blockDim;
    if (tiling.innerRunPeriodRowCount < INNER_RUN_FAST_PATH_MIN_ROWS ||
        minRowsPerCore < INNER_RUN_FAST_PATH_MIN_ROWS ||
        EstimateInnerRunDoubleBufferUbBytes(tiling, TypeSize(dataType)) >
            INNER_RUN_FAST_PATH_UB_LIMIT) {
        return INNER_RUN_BROADCAST_TILING_KEY;
    }

    return reuseSelf
        ? INNER_RUN_REUSED_SELF_DOUBLE_BUFFER_TILING_KEY
        : INNER_RUN_REUSED_OTHER_DOUBLE_BUFFER_TILING_KEY;
}

}  // namespace

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // TilingFunc 在 Host 上执行：校验 dtype/shape、准备广播元数据、计算
    // UB tile 大小并选择 tiling key。它不执行实际 Greater 比较。
    const gert::Shape &selfShape = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape &otherShape = context->GetInputShape(1)->GetOriginShape();

    const ge::DataType selfType = context->GetInputDesc(0)->GetDataType();
    const ge::DataType otherType = context->GetInputDesc(1)->GetDataType();
    if (selfType != otherType) {
        // 赛题约束要求两个输入同类型，mixed dtype 不在本算子内做类型提升。
        return ge::GRAPH_FAILED;
    }

    const uint32_t typeSize = TypeSize(selfType);
    if (typeSize == 0) {
        return ge::GRAPH_FAILED;
    }

    GreaterTilingData *tiling = context->GetTilingData<GreaterTilingData>();
    // 新增 fast path metadata 必须显式归零，避免普通路径把未使用字段打包
    // 成不确定值；BuildInnerRunMetadata 只会覆盖 INNER_RUN 所需字段。
    tiling->innerRunLength = 0;
    tiling->innerRunRowCount = 0;
    tiling->innerRunPeriodRowCount = 0;
    tiling->selfPeriodRowStep = 0;
    tiling->otherPeriodRowStep = 0;
    tiling->innerRunSegmentCount = 0;
    tiling->selfInnerRunMode = INNER_RUN_CONTIGUOUS;
    tiling->otherInnerRunMode = INNER_RUN_CONTIGUOUS;
    // 先保持单行输出；只有能够复用连续输入、且整个 inner run 只有一个
    // segment 的 FP16/FP32 路径，后面才会打开二维 MTE3 批量搬出。
    tiling->innerRunOutputBatchRowCount = 1;
    tiling->innerRunPipelineRowCount = 1;
    if (!BuildBroadcastMetadata(selfShape, otherShape, *tiling)) {
        return ge::GRAPH_FAILED;
    }

    const uint64_t totalLength = tiling->totalLength;
    const bool shapesEqual = ShapesEqual(selfShape, otherShape);
    const BroadcastPattern pattern =
        ClassifyBroadcastPattern(shapesEqual, *tiling, typeSize);

    // 空 tensor 仍然需要成功完成 shape/tiling 推导，但 kernel 入口会在
    // 访问 GM 或分配 UB 之前直接返回。
    if (totalLength == 0) {
        tiling->blockLength = 0;
        tiling->tileLength = 0;
        context->SetTilingKey(GetTilingKey(pattern, false));
        context->SetBlockDim(FALLBACK_BLOCK_DIM);
        size_t *workspaceSizes = context->GetWorkspaceSizes(1);
        workspaceSizes[0] = 0;
        return ge::GRAPH_SUCCESS;
    }

    const uint32_t vectorElements = VECTOR_BYTES / typeSize;
    const uint32_t maxTileElements = MAX_INPUT_TILE_BYTES / typeSize;
    // logicalTileLength 是真实需要处理的元素数；tileLength 向上补到
    // 256B 对齐。尾部补齐只存在于 UB，GM 搬运仍严格使用 validLength。
    uint64_t logicalTileLength = std::min<uint64_t>(totalLength, maxTileElements);
    // 非对齐 repeat 每轮必须在一个周期边界前结束，才能让下一轮重新从
    // 对齐的 UB 起点搬入。tile 不必大于周期本身，否则只会扩大无效 Vector
    // 补位和 UB 占用；周期大于 16KiB 时仍按 maxTileElements 分块。
    if (pattern == BroadcastPattern::SELF_UNALIGNED_REPEAT) {
        logicalTileLength = std::min<uint64_t>(
            logicalTileLength, tiling->selfLength);
    } else if (pattern == BroadcastPattern::OTHER_UNALIGNED_REPEAT) {
        logicalTileLength = std::min<uint64_t>(
            logicalTileLength, tiling->otherLength);
    } else if (pattern == BroadcastPattern::INNER_RUN) {
        // INNER_RUN 的一个 segment 永远不会跨越连续尾部 run。若 run 只有
        // 3000 个 FP16 元素，继续沿用 16KiB 上限会把 tileLength 补成
        // 8192，导致每一行都对 5192 个无效补位执行 Compare/Select/Cast。
        // 先限制到真实 run，再做 256B Vector 对齐：FP16
        // 3000 -> 3072，FP32 3000 -> 3008。
        logicalTileLength = std::min<uint64_t>(
            logicalTileLength, tiling->innerRunLength);
    }
    const uint32_t tileLength = static_cast<uint32_t>(
        AlignUp(logicalTileLength, vectorElements));

    tiling->tileLength = tileLength;

    if (pattern == BroadcastPattern::INNER_RUN) {
        const uint64_t segmentCount =
            CeilDiv(tiling->innerRunLength, tileLength);
        if (segmentCount > std::numeric_limits<uint32_t>::max()) {
            return ge::GRAPH_FAILED;
        }
        tiling->innerRunSegmentCount = static_cast<uint32_t>(segmentCount);
    }

    const bool inputBytesAligned =
        totalLength % (DATA_COPY_ALIGN_BYTES / typeSize) == 0;
    const bool outputBytesAligned =
        totalLength % DATA_COPY_ALIGN_BYTES == 0;
    const bool useAlignedOneTile = shapesEqual &&
        totalLength == tileLength && inputBytesAligned && outputBytesAligned;

    const uint32_t blockDim = pattern == BroadcastPattern::INNER_RUN
        ? ConfigureInnerRunMultiCoreTiling(context, *tiling)
        : ConfigureMultiCoreTiling(context, *tiling, vectorElements);
    const uint64_t tilingKey = pattern == BroadcastPattern::INNER_RUN
        ? GetInnerRunTilingKey(*tiling, selfType, blockDim)
        : GetTilingKey(pattern, useAlignedOneTile);
    context->SetTilingKey(tilingKey);
    context->SetBlockDim(blockDim);
    size_t *workspaceSizes = context->GetWorkspaceSizes(1);
    workspaceSizes[0] = 0;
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
