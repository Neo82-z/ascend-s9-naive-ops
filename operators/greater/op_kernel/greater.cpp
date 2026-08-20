#include "kernel_operator.h"
#include "../op_host/greater_tiling.h"

#ifndef ASCEND_S9_GREATER_INT32_MAX_EQ_COMPARE
#define ASCEND_S9_GREATER_INT32_MAX_EQ_COMPARE 0
#endif
#ifndef ASCEND_S9_GREATER_INT32_MULTI_ROW_VECTOR
#define ASCEND_S9_GREATER_INT32_MULTI_ROW_VECTOR 0
#endif

namespace greater_kernel {

// 普通路径保持单 buffer。Host 只把满足复用、行数和 UB 门槛的流水
// INNER_RUN 送到 key 10/11；对应 specialization 才为变化输入和输出
// 分配两个 queue slot。key 14--19 是独立的 single-buffer period mainloop。
constexpr uint32_t SINGLE_BUFFER = 1;
constexpr uint32_t DOUBLE_BUFFER = 2;
constexpr uint32_t UB_ALIGN_BYTES = 32;
constexpr uint32_t VECTOR_ALIGN_BYTES = 256;
constexpr uint32_t INNER_RUN_SCALAR = 0;
constexpr uint32_t INNER_RUN_CONTIGUOUS = 1;
constexpr bool INT32_MAX_EQ_COMPARE_ENABLED =
    ASCEND_S9_GREATER_INT32_MAX_EQ_COMPARE != 0;
constexpr bool INT32_MULTI_ROW_VECTOR_ENABLED =
    ASCEND_S9_GREATER_INT32_MULTI_ROW_VECTOR != 0;
constexpr uint32_t INT32_VECTOR_REPEAT_ELEMENTS =
    VECTOR_ALIGN_BYTES / sizeof(int32_t);
constexpr uint32_t MAX_VECTOR_REPEAT_TIMES = 255;

enum class OperandSide : uint8_t {
    SELF,
    OTHER,
};

template <OperandSide Side>
constexpr OperandSide OPPOSITE_SIDE = Side == OperandSide::SELF
    ? OperandSide::OTHER
    : OperandSide::SELF;

static_assert(
    OPPOSITE_SIDE<OperandSide::SELF> == OperandSide::OTHER &&
    OPPOSITE_SIDE<OperandSide::OTHER> == OperandSide::SELF,
    "operand-side mapping must remain symmetric");

template <OperandSide Side>
__aicore__ inline uint64_t SelectOperandValue(
    uint64_t selfValue,
    uint64_t otherValue)
{
    if constexpr (Side == OperandSide::SELF) {
        return selfValue;
    }
    return otherValue;
}

enum class KernelMetadata : uint8_t {
    BASIC,
    BROADCAST,
    INNER_RUN,
    MATERIALIZED_PERIOD,
};

enum class DenseTileLoader : uint8_t {
    CONTIGUOUS,
    MATERIALIZED_SCALAR,
    GENERAL_BROADCAST,
    FLAT_REPEAT,
    UNALIGNED_REPEAT,
};

enum class InnerRunPipeline : uint8_t {
    NONE,
    REUSED_SELF,
    REUSED_OTHER,
};

enum class MainloopKind : uint8_t {
    DENSE_TILES,
    ALIGNED_ONE_TILE,
    SCALAR_BROADCAST,
    INNER_RUN,
    MATERIALIZED_PERIOD,
    CROSS_SCALAR_PERIOD,
};

template <GreaterTilingKey Key>
struct KernelPolicy {
    static constexpr bool IS_MATERIALIZED_PERIOD =
        Key == GreaterTilingKey::MATERIALIZED_PERIOD_SELF ||
        Key == GreaterTilingKey::MATERIALIZED_PERIOD_OTHER ||
        Key == GreaterTilingKey::PADDED_MATERIALIZED_PERIOD_SELF ||
        Key == GreaterTilingKey::PADDED_MATERIALIZED_PERIOD_OTHER;
    static constexpr bool IS_PADDED_MATERIALIZED_PERIOD =
        Key == GreaterTilingKey::PADDED_MATERIALIZED_PERIOD_SELF ||
        Key == GreaterTilingKey::PADDED_MATERIALIZED_PERIOD_OTHER;
    static constexpr bool IS_CROSS_SCALAR_PERIOD =
        Key == GreaterTilingKey::CROSS_PERIOD_SELF_SCALAR ||
        Key == GreaterTilingKey::CROSS_PERIOD_OTHER_SCALAR;
    static constexpr bool IS_INNER_RUN =
        Key == GreaterTilingKey::INNER_RUN ||
        Key == GreaterTilingKey::INNER_RUN_REUSED_SELF_PIPELINE ||
        Key == GreaterTilingKey::INNER_RUN_REUSED_OTHER_PIPELINE ||
        IS_CROSS_SCALAR_PERIOD;
    static constexpr bool USE_OTHER_SIDE =
        Key == GreaterTilingKey::OTHER_SCALAR ||
        Key == GreaterTilingKey::OTHER_FLAT_REPEAT ||
        Key == GreaterTilingKey::OTHER_UNALIGNED_REPEAT ||
        Key == GreaterTilingKey::INNER_RUN_REUSED_OTHER_PIPELINE ||
        Key == GreaterTilingKey::MATERIALIZED_PERIOD_OTHER ||
        Key == GreaterTilingKey::PADDED_MATERIALIZED_PERIOD_OTHER ||
        Key == GreaterTilingKey::CROSS_PERIOD_OTHER_SCALAR;
    static constexpr KernelMetadata METADATA =
        Key == GreaterTilingKey::GENERAL_BROADCAST
        ? KernelMetadata::BROADCAST
        : (IS_INNER_RUN
            ? KernelMetadata::INNER_RUN
            : (IS_MATERIALIZED_PERIOD
                ? KernelMetadata::MATERIALIZED_PERIOD
                : KernelMetadata::BASIC));
    static constexpr MainloopKind MAINLOOP =
        Key == GreaterTilingKey::ALIGNED_ONE_TILE
        ? MainloopKind::ALIGNED_ONE_TILE
        : (Key == GreaterTilingKey::SELF_SCALAR ||
           Key == GreaterTilingKey::OTHER_SCALAR)
            ? MainloopKind::SCALAR_BROADCAST
            : (IS_CROSS_SCALAR_PERIOD
                ? MainloopKind::CROSS_SCALAR_PERIOD
                : (IS_INNER_RUN
                    ? MainloopKind::INNER_RUN
                : (IS_MATERIALIZED_PERIOD
                    ? MainloopKind::MATERIALIZED_PERIOD
                    : MainloopKind::DENSE_TILES)));
    static constexpr DenseTileLoader LOADER =
        Key == GreaterTilingKey::GENERAL_BROADCAST
        ? DenseTileLoader::GENERAL_BROADCAST
        : (Key == GreaterTilingKey::SELF_FLAT_REPEAT ||
           Key == GreaterTilingKey::OTHER_FLAT_REPEAT)
            ? DenseTileLoader::FLAT_REPEAT
            : (Key == GreaterTilingKey::SELF_UNALIGNED_REPEAT ||
               Key == GreaterTilingKey::OTHER_UNALIGNED_REPEAT)
                ? DenseTileLoader::UNALIGNED_REPEAT
                : DenseTileLoader::CONTIGUOUS;
    static constexpr OperandSide SIDE = USE_OTHER_SIDE
        ? OperandSide::OTHER : OperandSide::SELF;
    static constexpr InnerRunPipeline PIPELINE =
        Key == GreaterTilingKey::INNER_RUN_REUSED_SELF_PIPELINE
        ? InnerRunPipeline::REUSED_SELF
        : (Key == GreaterTilingKey::INNER_RUN_REUSED_OTHER_PIPELINE
            ? InnerRunPipeline::REUSED_OTHER
            : InnerRunPipeline::NONE);
};

struct BroadcastMetadata {
    __aicore__ inline void Load(const GreaterTilingData &tiling)
    {
        rank = tiling.rank;
        for (uint32_t i = 0; i < GREATER_MAX_DIMS; ++i) {
            outputShape[i] = tiling.outputShape[i];
            selfStride[i] = tiling.selfStride[i];
            otherStride[i] = tiling.otherStride[i];
        }
    }

    uint32_t rank = 0;
    uint64_t outputShape[GREATER_MAX_DIMS] = {};
    uint64_t selfStride[GREATER_MAX_DIMS] = {};
    uint64_t otherStride[GREATER_MAX_DIMS] = {};
};

struct InnerRunMetadata {
    __aicore__ inline void Load(const GreaterTilingData &tiling)
    {
        runLength = tiling.innerRunLength;
        rowCount = tiling.innerRunRowCount;
        periodRowCount = tiling.innerRunPeriodRowCount;
        selfRowStep = tiling.selfPeriodRowStep;
        otherRowStep = tiling.otherPeriodRowStep;
        periodAxis = tiling.innerRunPeriodAxis;
        segmentCount = tiling.innerRunSegmentCount;
        selfMode = tiling.selfInnerRunMode;
        otherMode = tiling.otherInnerRunMode;
        batchRowCount = tiling.innerRunBatchRowCount;
    }

    template <OperandSide Side>
    __aicore__ inline uint64_t RowStep() const
    {
        if constexpr (Side == OperandSide::SELF) {
            return selfRowStep;
        }
        return otherRowStep;
    }

    template <OperandSide Side>
    __aicore__ inline uint32_t Mode() const
    {
        if constexpr (Side == OperandSide::SELF) {
            return selfMode;
        }
        return otherMode;
    }

    uint64_t runLength = 0;
    uint64_t rowCount = 0;
    uint64_t periodRowCount = 0;
    uint64_t selfRowStep = 0;
    uint64_t otherRowStep = 0;
    uint32_t periodAxis = GREATER_MAX_DIMS;
    uint32_t segmentCount = 0;
    uint32_t selfMode = INNER_RUN_CONTIGUOUS;
    uint32_t otherMode = INNER_RUN_CONTIGUOUS;
    uint32_t batchRowCount = 1;
};

struct MaterializedPeriodMetadata {
    __aicore__ inline void Load(const GreaterTilingData &tiling)
    {
        periodLength = static_cast<uint32_t>(
            tiling.materializedPeriodLength);
        repeatLength = static_cast<uint32_t>(
            tiling.materializedRepeatLength);
        periodCount = tiling.materializedPeriodCount;
        paddedRepeatLength = tiling.materializedPaddedRepeatLength;
    }

    uint64_t periodCount = 0;
    uint32_t periodLength = 0;
    uint32_t repeatLength = 0;
    uint32_t paddedRepeatLength = 0;
};

struct InnerRunPeriodWork {
    uint64_t selfBase;
    uint64_t otherBase;
    uint64_t outputOffset;
    uint64_t rowCount;
};

struct InnerRunTileWork {
    uint64_t selfBase;
    uint64_t otherBase;
    uint64_t outputOffset;
    uint64_t rowCount;
    uint64_t segmentOffset;
    uint32_t validLength;
};

struct ScalarBatchWork {
    uint64_t scalarOffset;
    uint64_t outputOffset;
    uint64_t rowCount;
    uint64_t scalarStep;
    uint32_t computeLength;
};

struct MaterializedPeriodWork {
    uint64_t outputOffset;
    uint64_t materializedOffset;
};

struct CrossScalarPeriodWork {
    uint64_t outputOffset;
    uint64_t scalarOffset;
};

struct QueueInitPlan {
    bool initializeSelf = true;
    bool initializeOther = true;
    uint32_t selfBatchRows = 1;
    uint32_t otherBatchRows = 1;
    uint32_t outputBatchRows = 1;
};

struct DenseBroadcastAddressing {
    template <OperandSide Side>
    __aicore__ static inline uint64_t Offset(
        uint64_t outputOffset,
        const BroadcastMetadata &metadata)
    {
        uint64_t inputOffset = 0;
        for (uint32_t dimension = metadata.rank;
             dimension > 0;
             --dimension) {
            const uint32_t index = dimension - 1;
            const uint64_t coordinate =
                outputOffset % metadata.outputShape[index];
            outputOffset /= metadata.outputShape[index];
            if constexpr (Side == OperandSide::SELF) {
                inputOffset += coordinate * metadata.selfStride[index];
            } else {
                inputOffset += coordinate * metadata.otherStride[index];
            }
        }
        return inputOffset;
    }
};

// INNER_RUN 的每核广播游标。Init 同时解码两侧输入的起始地址，避免对
// 同一个 output offset 做两遍 ND 除法/取模；后续 chunk 只做线性推进。
// period 结束时不能使用单个固定 carry，因为动态 N-D 广播的高维进位是
// mixed-radix 的：某一维回绕后还可能继续向更高维进位。
struct InnerRunBroadcastCursor {
    __aicore__ inline void Init(
        uint64_t initialOutputOffset,
        const BroadcastMetadata &metadata)
    {
        outputOffset = initialOutputOffset;
        selfOffset = 0;
        otherOffset = 0;

        uint64_t remaining = initialOutputOffset;
        for (uint32_t dimension = metadata.rank;
             dimension > 0;
             --dimension) {
            const uint32_t index = dimension - 1;
            const uint64_t coordinate =
                remaining % metadata.outputShape[index];
            remaining /= metadata.outputShape[index];
            coordinates[index] = coordinate;
            selfOffset += coordinate * metadata.selfStride[index];
            otherOffset += coordinate * metadata.otherStride[index];
        }
    }

    __aicore__ inline uint64_t RowInPeriod(uint32_t periodAxis) const
    {
        return periodAxis < GREATER_MAX_DIMS
            ? coordinates[periodAxis]
            : 0;
    }

    __aicore__ inline void AdvanceRows(
        uint64_t rowCount,
        const BroadcastMetadata &broadcast,
        const InnerRunMetadata &innerRun)
    {
        outputOffset += rowCount * innerRun.runLength;
        selfOffset += rowCount * innerRun.selfRowStep;
        otherOffset += rowCount * innerRun.otherRowStep;

        // outerAxis 不存在时 runCount=1，正常调度不会请求下一 chunk。
        // 保留防御分支，避免用哨兵下标访问 coordinates。
        if (innerRun.periodAxis >= GREATER_MAX_DIMS) {
            return;
        }

        coordinates[innerRun.periodAxis] += rowCount;
        if (coordinates[innerRun.periodAxis] <
            broadcast.outputShape[innerRun.periodAxis]) {
            return;
        }

        // 当前 chunk 保证不跨 period，所以这里只会恰好走到行轴末尾。
        // 先回绕行轴，再把进位逐级传播到更高维；size-1 维会自然继续
        // 进位，stride=0 的广播维不会改变对应输入地址。
        coordinates[innerRun.periodAxis] = 0;
        selfOffset -= broadcast.outputShape[innerRun.periodAxis] *
            innerRun.selfRowStep;
        otherOffset -= broadcast.outputShape[innerRun.periodAxis] *
            innerRun.otherRowStep;
        for (uint32_t dimension = innerRun.periodAxis;
             dimension > 0;
             --dimension) {
            const uint32_t index = dimension - 1;
            const uint64_t nextCoordinate = coordinates[index] + 1;
            if (nextCoordinate < broadcast.outputShape[index]) {
                coordinates[index] = nextCoordinate;
                selfOffset += broadcast.selfStride[index];
                otherOffset += broadcast.otherStride[index];
                return;
            }

            selfOffset -= coordinates[index] * broadcast.selfStride[index];
            otherOffset -= coordinates[index] * broadcast.otherStride[index];
            coordinates[index] = 0;
        }
    }

    uint64_t outputOffset = 0;
    uint64_t selfOffset = 0;
    uint64_t otherOffset = 0;
    uint64_t coordinates[GREATER_MAX_DIMS] = {};
};

struct InnerRunWorkIterator {
    __aicore__ inline void Init(
        const BroadcastMetadata &broadcast,
        const InnerRunMetadata &innerRun)
    {
        const uint64_t blockIndex =
            static_cast<uint64_t>(AscendC::GetBlockIdx());
        const uint64_t blockCount =
            static_cast<uint64_t>(AscendC::GetBlockNum());
        const uint64_t rowsPerBlock = innerRun.rowCount / blockCount;
        const uint64_t extraRows = innerRun.rowCount % blockCount;
        nextRow = blockIndex * rowsPerBlock +
            (blockIndex < extraRows ? blockIndex : extraRows);
        endRow = nextRow + rowsPerBlock +
            static_cast<uint64_t>(blockIndex < extraRows);
        cursor.Init(nextRow * innerRun.runLength, broadcast);
    }

    __aicore__ inline bool Next(
        const BroadcastMetadata &broadcast,
        const InnerRunMetadata &innerRun,
        InnerRunPeriodWork &work)
    {
        if (nextRow >= endRow) {
            return false;
        }

        const uint64_t remainingCoreRows = endRow - nextRow;
        const uint64_t rowInPeriod =
            cursor.RowInPeriod(innerRun.periodAxis);
        const uint64_t rowsUntilPeriodEnd =
            innerRun.periodRowCount - rowInPeriod;
        const uint64_t chunkRows = remainingCoreRows < rowsUntilPeriodEnd
            ? remainingCoreRows
            : rowsUntilPeriodEnd;
        work.selfBase = cursor.selfOffset;
        work.otherBase = cursor.otherOffset;
        work.outputOffset = cursor.outputOffset;
        work.rowCount = chunkRows;

        nextRow += chunkRows;
        if (nextRow < endRow) {
            cursor.AdvanceRows(chunkRows, broadcast, innerRun);
        }
        return true;
    }

private:
    uint64_t nextRow = 0;
    uint64_t endRow = 0;
    InnerRunBroadcastCursor cursor;
};

struct MaterializedPeriodWorkIterator {
    __aicore__ inline void Init(
        const MaterializedPeriodMetadata &metadata)
    {
        const uint64_t blockIndex =
            static_cast<uint64_t>(AscendC::GetBlockIdx());
        const uint64_t blockCount =
            static_cast<uint64_t>(AscendC::GetBlockNum());
        const uint64_t periodsPerBlock = metadata.periodCount / blockCount;
        const uint64_t extraPeriods = metadata.periodCount % blockCount;
        nextPeriod = blockIndex * periodsPerBlock +
            (blockIndex < extraPeriods ? blockIndex : extraPeriods);
        endPeriod = nextPeriod + periodsPerBlock +
            static_cast<uint64_t>(blockIndex < extraPeriods);
    }

    __aicore__ inline bool Next(
        const MaterializedPeriodMetadata &metadata,
        MaterializedPeriodWork &work)
    {
        if (nextPeriod >= endPeriod) {
            return false;
        }
        work.outputOffset =
            nextPeriod * static_cast<uint64_t>(metadata.periodLength);
        work.materializedOffset =
            nextPeriod * static_cast<uint64_t>(metadata.repeatLength);
        ++nextPeriod;
        return true;
    }

private:
    uint64_t nextPeriod = 0;
    uint64_t endPeriod = 0;
};

struct CrossScalarPeriodWorkIterator {
    __aicore__ inline void Init(const InnerRunMetadata &metadata)
    {
        const uint64_t periodCount =
            metadata.rowCount / metadata.periodRowCount;
        const uint64_t blockIndex =
            static_cast<uint64_t>(AscendC::GetBlockIdx());
        const uint64_t blockCount =
            static_cast<uint64_t>(AscendC::GetBlockNum());
        const uint64_t periodsPerBlock = periodCount / blockCount;
        const uint64_t extraPeriods = periodCount % blockCount;
        nextPeriod = blockIndex * periodsPerBlock +
            (blockIndex < extraPeriods ? blockIndex : extraPeriods);
        endPeriod = nextPeriod + periodsPerBlock +
            static_cast<uint64_t>(blockIndex < extraPeriods);
    }

    __aicore__ inline bool Next(
        const InnerRunMetadata &metadata,
        CrossScalarPeriodWork &work)
    {
        if (nextPeriod >= endPeriod) {
            return false;
        }
        const uint64_t periodLength =
            metadata.periodRowCount * metadata.runLength;
        work.outputOffset = nextPeriod * periodLength;
        work.scalarOffset = nextPeriod * metadata.periodRowCount;
        ++nextPeriod;
        return true;
    }

private:
    uint64_t nextPeriod = 0;
    uint64_t endPeriod = 0;
};

template <InnerRunPipeline Pipeline>
struct QueueConfiguration {
    static constexpr uint32_t SELF_DEPTH =
        Pipeline == InnerRunPipeline::REUSED_OTHER
        ? DOUBLE_BUFFER
        : SINGLE_BUFFER;
    static constexpr uint32_t OTHER_DEPTH =
        Pipeline == InnerRunPipeline::REUSED_SELF
        ? DOUBLE_BUFFER
        : SINGLE_BUFFER;
    static constexpr uint32_t OUTPUT_DEPTH =
        Pipeline == InnerRunPipeline::NONE
        ? SINGLE_BUFFER
        : DOUBLE_BUFFER;
};

static_assert(
    QueueConfiguration<KernelPolicy<GreaterTilingKey::INNER_RUN>::PIPELINE>
        ::SELF_DEPTH == SINGLE_BUFFER &&
    QueueConfiguration<KernelPolicy<GreaterTilingKey::INNER_RUN>::PIPELINE>
        ::OTHER_DEPTH == SINGLE_BUFFER &&
    QueueConfiguration<KernelPolicy<GreaterTilingKey::INNER_RUN>::PIPELINE>
        ::OUTPUT_DEPTH == SINGLE_BUFFER,
    "key 0-9 must use single-buffer queues");
static_assert(
    QueueConfiguration<KernelPolicy<
        GreaterTilingKey::MATERIALIZED_PERIOD_SELF>::PIPELINE>
        ::SELF_DEPTH == SINGLE_BUFFER &&
    QueueConfiguration<KernelPolicy<
        GreaterTilingKey::MATERIALIZED_PERIOD_SELF>::PIPELINE>
        ::OTHER_DEPTH == SINGLE_BUFFER &&
    QueueConfiguration<KernelPolicy<
        GreaterTilingKey::MATERIALIZED_PERIOD_SELF>::PIPELINE>
        ::OUTPUT_DEPTH == SINGLE_BUFFER,
    "materialized-period policies must remain single-buffered");
static_assert(
    QueueConfiguration<KernelPolicy<
        GreaterTilingKey::PADDED_MATERIALIZED_PERIOD_SELF>::PIPELINE>
        ::SELF_DEPTH == SINGLE_BUFFER &&
    QueueConfiguration<KernelPolicy<
        GreaterTilingKey::PADDED_MATERIALIZED_PERIOD_SELF>::PIPELINE>
        ::OTHER_DEPTH == SINGLE_BUFFER &&
    QueueConfiguration<KernelPolicy<
        GreaterTilingKey::PADDED_MATERIALIZED_PERIOD_SELF>::PIPELINE>
        ::OUTPUT_DEPTH == SINGLE_BUFFER,
    "padded materialized-period policies must remain single-buffered");
static_assert(
    QueueConfiguration<KernelPolicy<
        GreaterTilingKey::INNER_RUN_REUSED_SELF_PIPELINE>::PIPELINE>
        ::SELF_DEPTH == SINGLE_BUFFER &&
    QueueConfiguration<KernelPolicy<
        GreaterTilingKey::INNER_RUN_REUSED_SELF_PIPELINE>::PIPELINE>
        ::OTHER_DEPTH == DOUBLE_BUFFER &&
    QueueConfiguration<KernelPolicy<
        GreaterTilingKey::INNER_RUN_REUSED_SELF_PIPELINE>::PIPELINE>
        ::OUTPUT_DEPTH == DOUBLE_BUFFER,
    "reused-self pipeline must double-buffer other and output");
static_assert(
    QueueConfiguration<KernelPolicy<
        GreaterTilingKey::INNER_RUN_REUSED_OTHER_PIPELINE>::PIPELINE>
        ::SELF_DEPTH == DOUBLE_BUFFER &&
    QueueConfiguration<KernelPolicy<
        GreaterTilingKey::INNER_RUN_REUSED_OTHER_PIPELINE>::PIPELINE>
        ::OTHER_DEPTH == SINGLE_BUFFER &&
    QueueConfiguration<KernelPolicy<
        GreaterTilingKey::INNER_RUN_REUSED_OTHER_PIPELINE>::PIPELINE>
        ::OUTPUT_DEPTH == DOUBLE_BUFFER,
    "reused-other pipeline must double-buffer self and output");

__aicore__ inline uint32_t AlignUp(uint32_t value, uint32_t alignment);

// MTE3 owner：唯一持有 VECOUT queue 和输出 GM。Kernel 只决定何时写出，
// 这里统一维护 DeQue -> DMA -> FreeTensor 的生命周期。
template <uint32_t QueueDepth>
class GreaterEpilogue {
public:
    __aicore__ inline void Init(
        AscendC::TPipe &pipe,
        GM_ADDR output,
        const GreaterTilingData &tiling,
        const QueueInitPlan &plan)
    {
        this->tileLength = tiling.tileLength;
        outputGm.SetGlobalBuffer(
            (__gm__ uint8_t *)output, tiling.totalLength);
        const uint32_t outputBytes =
            AlignUp(tiling.tileLength, UB_ALIGN_BYTES);
        pipe.InitBuffer(
            outputQueue,
            QueueDepth,
            outputBytes * plan.outputBatchRows);
    }

    __aicore__ inline AscendC::LocalTensor<uint8_t> Alloc()
    {
        return outputQueue.template AllocTensor<uint8_t>();
    }

    __aicore__ inline void EnQue(AscendC::LocalTensor<uint8_t> local)
    {
        outputQueue.EnQue(local);
    }

    __aicore__ inline void Copy(uint64_t offset, uint32_t validLength)
    {
        AscendC::LocalTensor<uint8_t> outputLocal =
            outputQueue.template DeQue<uint8_t>();
        AscendC::DataCopyExtParams copyParams{1, validLength, 0, 0, 0};
        AscendC::DataCopyPad(outputGm[offset], outputLocal, copyParams);
        outputQueue.FreeTensor(outputLocal);
    }

    __aicore__ inline void CopyRows(
        uint64_t offset,
        uint32_t rowCount,
        uint32_t validLength)
    {
        CopyRowsWithPitch(offset, rowCount, validLength, tileLength);
    }

    __aicore__ inline void CopyRowsWithPitch(
        uint64_t offset,
        uint32_t rowCount,
        uint32_t validLength,
        uint32_t sourceRowPitch)
    {
        CopyStridedRows(
            offset,
            rowCount,
            validLength,
            sourceRowPitch,
            validLength);
    }

    __aicore__ inline void CopyStridedRows(
        uint64_t offset,
        uint32_t rowCount,
        uint32_t validLength,
        uint32_t sourceRowPitch,
        uint64_t destinationRowPitch)
    {
        // VECOUT 中每行占 sourceRowPitch 字节。srcStride 的单位
        // 是 32B block；UB -> GM 的 dstStride 以字节计。对单 segment
        // 输出，destinationRowPitch == validLength；多 segment INNER_RUN
        // 则使用 runLength，避免把下一逻辑行的尾 segment 紧贴写出。
        AscendC::LocalTensor<uint8_t> outputLocal =
            outputQueue.template DeQue<uint8_t>();
        const uint32_t paddedRowBytes =
            AlignUp(validLength, UB_ALIGN_BYTES);
        const uint32_t sourceGapBlocks =
            (sourceRowPitch - paddedRowBytes) / UB_ALIGN_BYTES;
        const uint32_t destinationGapBytes = static_cast<uint32_t>(
            destinationRowPitch - validLength);
        AscendC::DataCopyExtParams copyParams{
            static_cast<uint16_t>(rowCount),
            validLength,
            sourceGapBlocks,
            destinationGapBytes,
            0,
        };
        AscendC::DataCopyPad(outputGm[offset], outputLocal, copyParams);
        outputQueue.FreeTensor(outputLocal);
    }

    __aicore__ inline void CopyAligned(
        uint64_t offset,
        uint32_t length)
    {
        AscendC::LocalTensor<uint8_t> outputLocal =
            outputQueue.template DeQue<uint8_t>();
        AscendC::DataCopy(outputGm[offset], outputLocal, length);
        outputQueue.FreeTensor(outputLocal);
    }

private:
    AscendC::TQue<AscendC::TPosition::VECOUT, QueueDepth> outputQueue;
    AscendC::GlobalTensor<uint8_t> outputGm;
    uint32_t tileLength = 0;
};

// 默认策略：输入类型本身可以直接执行 Vector Compare(GT)。
template <typename T>
struct ComparePolicy {
    using ComputeType = T;
    static constexpr bool NEED_CAST = false;
    static constexpr bool USE_EXACT_SCALAR = false;
    static constexpr bool USE_EXACT_INT32_VECTOR = false;
    static constexpr bool USE_SCALAR_FILL = false;
    // 当前默认策略只会实例化为 half/float；二者可直接使用
    // CompareScalar，避免把广播标量 Duplicate 成整个 LocalTensor。
    static constexpr bool USE_COMPARE_SCALAR = true;
};

template <>
struct ComparePolicy<bfloat16_t> {
    // BF16 与 FP32 指数位相同，BF16 尾数是 FP32 尾数的子集，因此
    // BF16 -> FP32 不丢失数值，Inf/NaN 的 Greater 语义也保持不变。
    using ComputeType = float;
    static constexpr bool NEED_CAST = true;
    static constexpr bool USE_EXACT_SCALAR = false;
    static constexpr bool USE_EXACT_INT32_VECTOR = false;
    static constexpr bool USE_SCALAR_FILL = false;
    static constexpr bool USE_COMPARE_SCALAR = false;
};

template <>
struct ComparePolicy<int8_t> {
    // 所有 int8 值都可以被 half 精确表示，先 Cast 再 Compare 不损失精度。
    using ComputeType = half;
    static constexpr bool NEED_CAST = true;
    static constexpr bool USE_EXACT_SCALAR = false;
    static constexpr bool USE_EXACT_INT32_VECTOR = false;
    // Atlas A2/Ascend 910B 的 Vector Duplicate 不支持 int8_t 输出。
    // 标量广播先用精确的 SetValue 填充输入 UB，后续仍 Cast 到 half 比较。
    static constexpr bool USE_SCALAR_FILL = true;
    static constexpr bool USE_COMPARE_SCALAR = false;
};

template <>
struct ComparePolicy<int32_t> {
    // CANN 8.5 将 Ascend 910B 归入 Atlas A2 系列；该系列的 Compare 对
    // int32 只支持 CMPMODE::EQ，不支持这里需要的 CMPMODE::GT。也不能
    // 简单转 FP32：大于 2^24 后，相邻 int32 可能映射为同一个 float。
    // 这里改用 ShiftRight/Sub/Compare(EQ) 拼出全范围精确的向量 GT。
    using ComputeType = int32_t;
    static constexpr bool NEED_CAST = false;
    static constexpr bool USE_EXACT_SCALAR = false;
    static constexpr bool USE_EXACT_INT32_VECTOR = true;
    static constexpr bool USE_SCALAR_FILL = false;
    static constexpr bool USE_COMPARE_SCALAR = false;
};

__aicore__ inline uint32_t AlignUp(uint32_t value, uint32_t alignment)
{
    return (value + alignment - 1U) / alignment * alignment;
}

template <typename T>
__aicore__ inline uint32_t ComputeAlignmentElements()
{
    // Compare/CompareScalar 的 count 要求输入数据总字节数按 256B 对齐。
    // Select/Cast 使用同一 count，但不能据此把 FP32 小 tile
    // 从 64 个元素扩到 128：那会超过 Host 已分配的输入 UB。
    return VECTOR_ALIGN_BYTES / sizeof(T);
}

// MTE2 owner：唯一持有两侧 VECIN queue 和输入 GM。OperandSide 把左右
// 对称路径折叠为同一个编译期实现，不在热循环增加运行时分支。
template <typename T, uint32_t SelfQueueDepth, uint32_t OtherQueueDepth>
class InputTileIterator {
    struct LocalPair {
        AscendC::LocalTensor<T> self;
        AscendC::LocalTensor<T> other;
    };

public:
    __aicore__ inline void Init(
        AscendC::TPipe &pipe,
        GM_ADDR self,
        GM_ADDR other,
        const GreaterTilingData &tiling,
        const QueueInitPlan &plan)
    {
        this->selfLength = tiling.selfLength;
        this->otherLength = tiling.otherLength;
        this->tileLength = tiling.tileLength;
        selfGm.SetGlobalBuffer((__gm__ T *)self, tiling.selfLength);
        otherGm.SetGlobalBuffer((__gm__ T *)other, tiling.otherLength);

        const uint32_t inputBytes = tiling.tileLength * sizeof(T);
        if (plan.initializeSelf) {
            pipe.InitBuffer(
                selfQueue,
                SelfQueueDepth,
                inputBytes * plan.selfBatchRows);
        }
        if (plan.initializeOther) {
            pipe.InitBuffer(
                otherQueue,
                OtherQueueDepth,
                inputBytes * plan.otherBatchRows);
        }
    }

    template <OperandSide Side>
    __aicore__ inline T Value(uint64_t offset)
    {
        return Global<Side>().GetValue(offset);
    }

    template <OperandSide Side>
    __aicore__ inline uint64_t Length() const
    {
        if constexpr (Side == OperandSide::SELF) {
            return selfLength;
        }
        return otherLength;
    }

    template <OperandSide Side>
    __aicore__ inline AscendC::LocalTensor<T> Alloc()
    {
        if constexpr (Side == OperandSide::SELF) {
            return selfQueue.template AllocTensor<T>();
        }
        return otherQueue.template AllocTensor<T>();
    }

    template <OperandSide Side>
    __aicore__ inline void EnQue(AscendC::LocalTensor<T> local)
    {
        if constexpr (Side == OperandSide::SELF) {
            selfQueue.EnQue(local);
        } else {
            otherQueue.EnQue(local);
        }
    }

    template <OperandSide Side>
    __aicore__ inline AscendC::LocalTensor<T> DeQue()
    {
        if constexpr (Side == OperandSide::SELF) {
            return selfQueue.template DeQue<T>();
        }
        return otherQueue.template DeQue<T>();
    }

    template <OperandSide Side>
    __aicore__ inline void Free(AscendC::LocalTensor<T> local)
    {
        if constexpr (Side == OperandSide::SELF) {
            selfQueue.FreeTensor(local);
        } else {
            otherQueue.FreeTensor(local);
        }
    }

    __aicore__ inline void LoadAlignedPair(
        uint64_t offset,
        uint32_t length)
    {
        LocalPair local = AllocPair();
        AscendC::DataCopy(local.self, selfGm[offset], length);
        AscendC::DataCopy(local.other, otherGm[offset], length);
        EnQuePair(local);
    }

    __aicore__ inline void LoadPair(
        uint64_t offset,
        uint32_t validLength)
    {
        LocalPair local = AllocPair();
        const AscendC::DataCopyExtParams copyParams =
            OneBlockCopyParams(validLength);
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        CopyPadded<OperandSide::SELF>(
            local.self, offset, copyParams, padParams);
        CopyPadded<OperandSide::OTHER>(
            local.other, offset, copyParams, padParams);
        EnQuePair(local);
    }

    template <OperandSide ScalarSide>
    __aicore__ inline void LoadScalarPair(
        uint64_t offset,
        uint32_t validLength)
    {
        LocalPair local = AllocPair();
        const AscendC::DataCopyExtParams copyParams =
            OneBlockCopyParams(validLength);
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        if constexpr (ScalarSide == OperandSide::SELF) {
            FillBroadcastScalar(local.self, Value<OperandSide::SELF>(0));
            CopyPadded<OperandSide::OTHER>(
                local.other, offset, copyParams, padParams);
        } else {
            CopyPadded<OperandSide::SELF>(
                local.self, offset, copyParams, padParams);
            FillBroadcastScalar(local.other, Value<OperandSide::OTHER>(0));
        }
        EnQuePair(local);
    }

    template <OperandSide RepeatSide>
    __aicore__ inline void LoadFlatRepeatPair(
        uint64_t offset,
        uint32_t validLength)
    {
        LocalPair local = AllocPair();
        const AscendC::DataCopyExtParams copyParams =
            OneBlockCopyParams(validLength);
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        if constexpr (RepeatSide == OperandSide::SELF) {
            CopyFlatRepeat(
                local.self, selfGm, offset, validLength, selfLength);
            CopyPadded<OperandSide::OTHER>(
                local.other, offset, copyParams, padParams);
        } else {
            CopyPadded<OperandSide::SELF>(
                local.self, offset, copyParams, padParams);
            CopyFlatRepeat(
                local.other, otherGm, offset, validLength, otherLength);
        }
        EnQuePair(local);
    }

    template <OperandSide RepeatSide>
    __aicore__ inline void LoadUnalignedRepeatPair(
        uint64_t outputOffset,
        uint64_t sourceOffset,
        uint32_t validLength)
    {
        LocalPair local = AllocPair();
        const AscendC::DataCopyExtParams copyParams =
            OneBlockCopyParams(validLength);
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        const uint64_t selfOffset = SelectOperandValue<RepeatSide>(
            sourceOffset, outputOffset);
        const uint64_t otherOffset = SelectOperandValue<RepeatSide>(
            outputOffset, sourceOffset);
        CopyPadded<OperandSide::SELF>(
            local.self, selfOffset, copyParams, padParams);
        CopyPadded<OperandSide::OTHER>(
            local.other, otherOffset, copyParams, padParams);
        EnQuePair(local);
    }

    __aicore__ inline void LoadGeneralBroadcastPair(
        uint64_t offset,
        uint32_t validLength,
        const BroadcastMetadata &metadata)
    {
        LocalPair local = AllocPair();
        for (uint32_t i = 0; i < tileLength; ++i) {
            if (i < validLength) {
                // GENERAL 的逐元素 ND offset 是正确性 fallback，也是当前
                // 已知 Scalar 热点；本轮只迁移所有权，不改变寻址算法。
                const uint64_t outputOffset = offset + i;
                local.self.SetValue(
                    i,
                    selfGm.GetValue(
                        DenseBroadcastAddressing::Offset<OperandSide::SELF>(
                            outputOffset, metadata)));
                local.other.SetValue(
                    i,
                    otherGm.GetValue(
                        DenseBroadcastAddressing::Offset<OperandSide::OTHER>(
                            outputOffset, metadata)));
            } else {
                local.self.SetValue(i, static_cast<T>(0));
                local.other.SetValue(i, static_cast<T>(0));
            }
        }
        EnQuePair(local);
    }

    template <OperandSide MaterializedSide>
    __aicore__ inline void LoadMaterializedPeriodPair(
        uint64_t outputOffset,
        uint64_t materializedOffset,
        uint32_t periodLength,
        uint32_t repeatLength)
    {
        LocalPair local = AllocPair();
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        const AscendC::DataCopyExtParams periodCopy =
            OneBlockCopyParams(periodLength);
        const AscendC::DataCopyExtParams repeatCopy =
            OneBlockCopyParams(repeatLength);
        if constexpr (MaterializedSide == OperandSide::SELF) {
            CopyPadded<OperandSide::SELF>(
                local.self, materializedOffset, repeatCopy, padParams);
            CopyPadded<OperandSide::OTHER>(
                local.other, outputOffset, periodCopy, padParams);
        } else {
            CopyPadded<OperandSide::SELF>(
                local.self, outputOffset, periodCopy, padParams);
            CopyPadded<OperandSide::OTHER>(
                local.other, materializedOffset, repeatCopy, padParams);
        }
        // EnQue/DeQue establishes the MTE2 -> Vector dependency before the
        // caller broadcasts the compact repeat into a disjoint LocalTensor.
        EnQuePair(local);
    }

    template <OperandSide MaterializedSide>
    __aicore__ inline void LoadPaddedMaterializedPeriodPair(
        uint64_t outputOffset,
        uint64_t materializedOffset,
        uint32_t repeatFactor,
        uint32_t repeatLength,
        uint32_t paddedRepeatLength)
    {
        // The compact side occupies only the first UB row.  Broadcast sees
        // the full padded row shape, so its source-inner span is 32B aligned;
        // values in the UB-only tail are intentionally unspecified and are
        // never copied to GM.  The continuous side is transformed from packed
        // GM rows into the same padded UB pitch by one 2D MTE2 operation.
        LocalPair local = AllocPair();
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        const AscendC::DataCopyExtParams repeatCopy =
            OneBlockCopyParams(repeatLength);
        const uint32_t blockBytes =
            repeatLength * static_cast<uint32_t>(sizeof(T));
        const uint32_t paddedBlockBytes =
            AlignUp(blockBytes, UB_ALIGN_BYTES);
        const uint32_t rowPitchBytes =
            paddedRepeatLength * static_cast<uint32_t>(sizeof(T));
        const uint32_t destinationGapBlocks =
            (rowPitchBytes - paddedBlockBytes) / UB_ALIGN_BYTES;
        const AscendC::DataCopyExtParams periodRowsCopy{
            static_cast<uint16_t>(repeatFactor),
            blockBytes,
            0,
            destinationGapBlocks,
            0,
        };
        if constexpr (MaterializedSide == OperandSide::SELF) {
            CopyPadded<OperandSide::SELF>(
                local.self, materializedOffset, repeatCopy, padParams);
            CopyPadded<OperandSide::OTHER>(
                local.other, outputOffset, periodRowsCopy, padParams);
        } else {
            CopyPadded<OperandSide::SELF>(
                local.self, outputOffset, periodRowsCopy, padParams);
            CopyPadded<OperandSide::OTHER>(
                local.other, materializedOffset, repeatCopy, padParams);
        }
        EnQuePair(local);
    }

    template <OperandSide Side>
    __aicore__ inline AscendC::LocalTensor<T> AllocInnerRun(
        uint64_t runBase,
        uint64_t segmentOffset,
        uint32_t validLength,
        uint32_t mode)
    {
        AscendC::LocalTensor<T> local = Alloc<Side>();
        const AscendC::DataCopyExtParams copyParams =
            OneBlockCopyParams(validLength);
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        if (mode == INNER_RUN_CONTIGUOUS) {
            AscendC::DataCopyPad(
                local,
                Global<Side>()[runBase + segmentOffset],
                copyParams,
                padParams);
        } else {
            // scalar inner run 保持原有整 tile 物化语义；FP16/FP32 的
            // direct CompareScalar 路径不会调用这一分支。
            FillBroadcastScalar(local, Value<Side>(runBase));
        }
        return local;
    }

    template <OperandSide Side>
    __aicore__ inline AscendC::LocalTensor<T> AllocInnerRunRows(
        uint64_t runBase,
        uint64_t segmentOffset,
        uint32_t rowCount,
        uint64_t rowStep,
        uint32_t validLength)
    {
        // key 10/11 的 Host gate 保证连续变化行不重叠，并且 GM byte gap
        // 可由 uint32_t srcStride 表达。每个 GM block 只搬 validLength，
        // DataCopyPad 将其补到 32B；dstStride 再跳到下一个 tileLength
        // 对齐的 UB row slot，因此尾部不会读过 GM 的逻辑行边界。
        AscendC::LocalTensor<T> local = Alloc<Side>();
        const uint32_t blockBytes =
            validLength * static_cast<uint32_t>(sizeof(T));
        const uint32_t paddedBlockBytes =
            AlignUp(blockBytes, UB_ALIGN_BYTES);
        const uint32_t rowPitchBytes =
            tileLength * static_cast<uint32_t>(sizeof(T));
        const uint32_t sourceGapBytes = static_cast<uint32_t>(
            (rowStep - validLength) * static_cast<uint64_t>(sizeof(T)));
        const uint32_t destinationGapBlocks =
            (rowPitchBytes - paddedBlockBytes) / UB_ALIGN_BYTES;
        AscendC::DataCopyExtParams copyParams{
            static_cast<uint16_t>(rowCount),
            blockBytes,
            sourceGapBytes,
            destinationGapBlocks,
            0,
        };
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        AscendC::DataCopyPad(
            local,
            Global<Side>()[runBase + segmentOffset],
            copyParams,
            padParams);
        return local;
    }

    template <OperandSide DenseSide>
    __aicore__ inline void LoadCrossPeriodDenseRows(
        uint32_t rowCount,
        uint32_t validLength)
    {
        // The strict Host contract proves that the dense operand consists of
        // exactly one packed [rowCount, validLength] period and is broadcast
        // over all outer periods.  Load it once into row-pitched UB and retain
        // the dequeued tensor for every period assigned to this core.
        AscendC::LocalTensor<T> local = Alloc<DenseSide>();
        const uint32_t validBytes =
            validLength * static_cast<uint32_t>(sizeof(T));
        const uint32_t paddedRowBytes = AlignUp(validBytes, UB_ALIGN_BYTES);
        const uint32_t rowPitchBytes =
            tileLength * static_cast<uint32_t>(sizeof(T));
        const uint32_t destinationGapBlocks =
            (rowPitchBytes - paddedRowBytes) / UB_ALIGN_BYTES;
        const AscendC::DataCopyExtParams copyParams{
            static_cast<uint16_t>(rowCount),
            validBytes,
            0,
            destinationGapBlocks,
            0,
        };
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        AscendC::DataCopyPad(
            local, Global<DenseSide>()[0], copyParams, padParams);
        EnQue<DenseSide>(local);
    }

    template <OperandSide ScalarSide>
    __aicore__ inline void LoadCrossPeriodScalarStrip(
        uint64_t scalarOffset,
        uint32_t rowCount)
    {
        // Scalars are physically packed for one outer period.  One MTE2 call
        // replaces rowCount scalar GM GetValue operations; only the first
        // rowCount elements of the deliberately larger queue slot are used.
        AscendC::LocalTensor<T> local = Alloc<ScalarSide>();
        const AscendC::DataCopyExtParams copyParams{
            1,
            rowCount * static_cast<uint32_t>(sizeof(T)),
            0,
            0,
            0,
        };
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        AscendC::DataCopyPad(
            local,
            Global<ScalarSide>()[scalarOffset],
            copyParams,
            padParams);
        EnQue<ScalarSide>(local);
    }

private:
    __aicore__ inline LocalPair AllocPair()
    {
        return {
            Alloc<OperandSide::SELF>(),
            Alloc<OperandSide::OTHER>(),
        };
    }

    __aicore__ inline void EnQuePair(LocalPair local)
    {
        EnQue<OperandSide::SELF>(local.self);
        EnQue<OperandSide::OTHER>(local.other);
    }

    __aicore__ inline AscendC::DataCopyExtParams OneBlockCopyParams(
        uint32_t validLength)
    {
        // blockLen 以字节计；offset/validLength 仍以元素计。
        return {
            1,
            validLength * static_cast<uint32_t>(sizeof(T)),
            0,
            0,
            0,
        };
    }
    template <OperandSide Side>
    __aicore__ inline void CopyPadded(
        AscendC::LocalTensor<T> destination,
        uint64_t offset,
        const AscendC::DataCopyExtParams &copyParams,
        const AscendC::DataCopyPadExtParams<T> &padParams)
    {
        AscendC::DataCopyPad(
            destination, Global<Side>()[offset], copyParams, padParams);
    }

    template <OperandSide Side>
    __aicore__ inline AscendC::GlobalTensor<T> &Global()
    {
        if constexpr (Side == OperandSide::SELF) {
            return selfGm;
        }
        return otherGm;
    }

    __aicore__ inline void FillBroadcastScalar(
        AscendC::LocalTensor<T> destination,
        T value)
    {
        using Policy = ComparePolicy<T>;
        if constexpr (Policy::USE_SCALAR_FILL) {
            for (uint32_t i = 0; i < tileLength; ++i) {
                destination.SetValue(i, value);
            }
        } else {
            AscendC::Duplicate(destination, value, tileLength);
        }
    }

    __aicore__ inline void CopyFlatRepeat(
        AscendC::LocalTensor<T> destination,
        AscendC::GlobalTensor<T> source,
        uint64_t outputOffset,
        uint32_t validLength,
        uint64_t period)
    {
        // tile 可能从 repeat period 中间开始；每次只搬到当前 period
        // 末尾，再从 source[0] 继续，保持原有非越界语义。
        uint32_t localOffset = 0;
        while (localOffset < validLength) {
            const uint64_t sourceOffset =
                (outputOffset + localOffset) % period;
            const uint64_t remainingInPeriod = period - sourceOffset;
            const uint32_t remaining = validLength - localOffset;
            const uint32_t copyLength = remainingInPeriod < remaining
                ? static_cast<uint32_t>(remainingInPeriod)
                : remaining;
            const AscendC::DataCopyExtParams copyParams =
                OneBlockCopyParams(copyLength);
            AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
            AscendC::DataCopyPad(
                destination[localOffset],
                source[sourceOffset],
                copyParams,
                padParams);
            localOffset += copyLength;
        }
    }

    AscendC::TQue<AscendC::TPosition::VECIN, SelfQueueDepth> selfQueue;
    AscendC::TQue<AscendC::TPosition::VECIN, OtherQueueDepth> otherQueue;
    AscendC::GlobalTensor<T> selfGm;
    AscendC::GlobalTensor<T> otherGm;
    uint64_t selfLength = 0;
    uint64_t otherLength = 0;
    uint32_t tileLength = 0;
};

// Vector owner：管理 Compare/Cast/Select 的全部 TBuf，并封装五 dtype 的
// 数值语义。它不做 GM 寻址，也不拥有输入或输出 queue。
template <typename T>
class GreaterCompute {
    using Policy = ComparePolicy<T>;
    using ComputeType = typename Policy::ComputeType;

public:
    __aicore__ inline void Init(
        AscendC::TPipe &pipe,
        uint32_t tileLength,
        uint32_t batchRows)
    {
        if constexpr (Policy::USE_EXACT_INT32_VECTOR) {
            const uint32_t inputRowStrideBlocks =
                tileLength * sizeof(int32_t) / UB_ALIGN_BYTES;
            int32MultiRowVector =
                INT32_MULTI_ROW_VECTOR_ENABLED &&
                INT32_MAX_EQ_COMPARE_ENABLED &&
                batchRows > 1 &&
                tileLength % INT32_VECTOR_REPEAT_ELEMENTS == 0 &&
                inputRowStrideBlocks <= MAX_VECTOR_REPEAT_TIMES;
            int32BatchRows = int32MultiRowVector ? batchRows : 1;
        }

        if constexpr (!Policy::USE_EXACT_SCALAR) {
            // Vector Compare 产生 packed bit mask；Select 展开为 half 0/1，
            // 最后 Cast 成 uint8/bool。三块临时区仍与重构前完全相同。
            const uint32_t maskBytes = int32MultiRowVector
                ? int32BatchRows * UB_ALIGN_BYTES
                : AlignUp((tileLength + 7U) / 8U, UB_ALIGN_BYTES);
            const uint32_t selectBytes = int32MultiRowVector
                ? int32BatchRows * INT32_VECTOR_REPEAT_ELEMENTS *
                    sizeof(half)
                : tileLength * sizeof(half);
            pipe.InitBuffer(maskBuffer, maskBytes);
            pipe.InitBuffer(
                onesBuffer, tileLength * static_cast<uint32_t>(sizeof(half)));
            pipe.InitBuffer(selectBuffer, selectBytes);
            AscendC::Duplicate(
                onesBuffer.Get<half>(),
                static_cast<half>(1),
                tileLength);
        }

        if constexpr (Policy::NEED_CAST) {
            // BF16/INT8 继续使用两块 ComputeType 转换区；这里只移动了
            // buffer 的所有权，没有改变类型、大小或 InitBuffer 顺序。
            const uint32_t computeBytes = tileLength * sizeof(ComputeType);
            pipe.InitBuffer(selfComputeBuffer, computeBytes);
            pipe.InitBuffer(otherComputeBuffer, computeBytes);
        }

        if constexpr (Policy::USE_EXACT_INT32_VECTOR) {
            const uint32_t maskBytes = int32MultiRowVector
                ? int32BatchRows * UB_ALIGN_BYTES
                : AlignUp((tileLength + 7U) / 8U, UB_ALIGN_BYTES);
            const uint32_t int32Bytes = int32MultiRowVector
                ? int32BatchRows * INT32_VECTOR_REPEAT_ELEMENTS *
                    sizeof(int32_t)
                : tileLength * sizeof(int32_t);
            const uint32_t halfBytes = tileLength * sizeof(half);
            if constexpr (INT32_MAX_EQ_COMPARE_ENABLED) {
                pipe.InitBuffer(int32ZeroDiffMaskBuffer, maskBytes);
                pipe.InitBuffer(int32Scratch0Buffer, int32Bytes);
                pipe.InitBuffer(int32ZeroHalfBuffer, halfBytes);
                pipe.InitBuffer(
                    int32FinalResultBuffer,
                    int32MultiRowVector
                        ? int32BatchRows * INT32_VECTOR_REPEAT_ELEMENTS *
                            static_cast<uint32_t>(sizeof(half))
                        : halfBytes);
                if (int32MultiRowVector) {
                    pipe.InitBuffer(
                        int32EqualResultBuffer,
                        int32BatchRows * INT32_VECTOR_REPEAT_ELEMENTS *
                            static_cast<uint32_t>(sizeof(half)));
                }
            } else {
                // Legacy exact comparison needs sign masks and three int32
                // scratch rows.  Keep it compiled as the default fallback
                // in its original allocation order so OFF remains a clean
                // comparison against the current champion.
                pipe.InitBuffer(int32NonNegativeAMaskBuffer, maskBytes);
                pipe.InitBuffer(int32ZeroDiffMaskBuffer, maskBytes);
                pipe.InitBuffer(int32NonNegativeDiffMaskBuffer, maskBytes);
                pipe.InitBuffer(int32Scratch0Buffer, int32Bytes);
                pipe.InitBuffer(int32Scratch1Buffer, int32Bytes);
                pipe.InitBuffer(int32Scratch2Buffer, int32Bytes);
                pipe.InitBuffer(int32ZeroHalfBuffer, halfBytes);
                pipe.InitBuffer(int32SameSignResultBuffer, halfBytes);
                pipe.InitBuffer(int32FinalResultBuffer, halfBytes);
            }
            AscendC::Duplicate(
                int32ZeroHalfBuffer.Get<half>(),
                static_cast<half>(0),
                tileLength);
        }
    }

    __aicore__ inline bool CanCompareInt32Rows() const
    {
        return int32MultiRowVector;
    }

    __aicore__ inline void CompareInputs(
        AscendC::LocalTensor<T> selfLocal,
        AscendC::LocalTensor<T> otherLocal,
        AscendC::LocalTensor<uint8_t> outputLocal,
        uint32_t computeLength)
    {
        if constexpr (Policy::USE_EXACT_INT32_VECTOR) {
            ComputeExactInt32Vector(
                selfLocal, otherLocal, outputLocal, computeLength);
        } else if constexpr (Policy::USE_EXACT_SCALAR) {
            for (uint32_t i = 0; i < computeLength; ++i) {
                outputLocal.SetValue(
                    i,
                    static_cast<uint8_t>(
                        selfLocal.GetValue(i) > otherLocal.GetValue(i)));
            }
        } else {
            AscendC::LocalTensor<uint8_t> maskLocal =
                maskBuffer.Get<uint8_t>();
            if constexpr (Policy::NEED_CAST) {
                AscendC::LocalTensor<ComputeType> selfCompute =
                    selfComputeBuffer.Get<ComputeType>();
                AscendC::LocalTensor<ComputeType> otherCompute =
                    otherComputeBuffer.Get<ComputeType>();
                AscendC::Cast(
                    selfCompute,
                    selfLocal,
                    AscendC::RoundMode::CAST_NONE,
                    computeLength);
                AscendC::Cast(
                    otherCompute,
                    otherLocal,
                    AscendC::RoundMode::CAST_NONE,
                    computeLength);
                AscendC::Compare(
                    maskLocal,
                    selfCompute,
                    otherCompute,
                    AscendC::CMPMODE::GT,
                    computeLength);
            } else {
                AscendC::Compare(
                    maskLocal,
                    selfLocal,
                    otherLocal,
                    AscendC::CMPMODE::GT,
                    computeLength);
            }
            MaterializeMask(maskLocal, outputLocal, computeLength);
        }
    }

    template <OperandSide ReusedSide>
    __aicore__ inline void CompareInt32MaxEqRows(
        AscendC::LocalTensor<int32_t> reusedLocal,
        AscendC::LocalTensor<int32_t> changingLocal,
        AscendC::LocalTensor<uint8_t> outputLocal,
        uint32_t rowCount,
        uint32_t rowPitch,
        uint32_t computeLength)
    {
        if constexpr (ReusedSide == OperandSide::SELF) {
            ComputeExactInt32MaxEqRows<true>(
                reusedLocal,
                changingLocal,
                outputLocal,
                rowCount,
                rowPitch,
                computeLength);
        } else {
            ComputeExactInt32MaxEqRows<false>(
                changingLocal,
                reusedLocal,
                outputLocal,
                rowCount,
                rowPitch,
                computeLength);
        }
    }

    template <OperandSide ScalarSide>
    __aicore__ inline void CompareScalar(
        AscendC::LocalTensor<T> contiguousLocal,
        T scalar,
        AscendC::LocalTensor<uint8_t> outputLocal,
        uint32_t computeLength)
    {
        AscendC::LocalTensor<uint8_t> maskLocal =
            maskBuffer.Get<uint8_t>();
        if constexpr (ScalarSide == OperandSide::SELF) {
            AscendC::CompareScalar(
                maskLocal,
                contiguousLocal,
                scalar,
                AscendC::CMPMODE::LT,
                computeLength);
        } else {
            AscendC::CompareScalar(
                maskLocal,
                contiguousLocal,
                scalar,
                AscendC::CMPMODE::GT,
                computeLength);
        }
        MaterializeMask(maskLocal, outputLocal, computeLength);
    }

private:
    template <bool SelfReused>
    __aicore__ inline void ComputeExactInt32MaxEqRows(
        AscendC::LocalTensor<int32_t> selfLocal,
        AscendC::LocalTensor<int32_t> otherLocal,
        AscendC::LocalTensor<uint8_t> outputLocal,
        uint32_t rowCount,
        uint32_t rowPitch,
        uint32_t computeLength)
    {
        // A single affine repeat stride cannot express a reused 128-element
        // row as [0..63], [64..127], [0..63], ... .  Traverse one 64-element
        // INT32 strip at a time instead: within a strip the reused operand has
        // repeat stride zero and every changing/scratch/output operand has a
        // fixed row stride.  The same two mask buffers are safely reused only
        // after the complete seven-stage chain for the previous strip.
        constexpr uint64_t activeMask = INT32_VECTOR_REPEAT_ELEMENTS;
        constexpr uint8_t int32StripBlocks =
            INT32_VECTOR_REPEAT_ELEMENTS * sizeof(int32_t) /
            UB_ALIGN_BYTES;
        constexpr uint8_t halfStripBlocks =
            INT32_VECTOR_REPEAT_ELEMENTS * sizeof(half) /
            UB_ALIGN_BYTES;
        constexpr uint8_t maskRowBlocks = 1;
        // Compare stores every repeat in one 32B-aligned packed-mask row.
        // VSEL mode 1 interprets its mask operand through src1 and expresses
        // that repeat stride in 4B mask words, not in half data blocks.  The
        // FP16 micro-probe's value 8 was therefore a mask-row pitch, not an
        // accidental consequence of processing 128 half elements.
        constexpr uint8_t vselMaskRowWords =
            UB_ALIGN_BYTES / sizeof(uint32_t);
        const uint8_t repeats = static_cast<uint8_t>(rowCount);
        const uint8_t inputRowBlocks = static_cast<uint8_t>(
            rowPitch * sizeof(int32_t) / UB_ALIGN_BYTES);
        const uint8_t outputRowBlocks = static_cast<uint8_t>(
            rowPitch * sizeof(uint8_t) / UB_ALIGN_BYTES);
        const uint8_t selfRowBlocks = SelfReused ? 0 : inputRowBlocks;
        const uint8_t otherRowBlocks = SelfReused ? inputRowBlocks : 0;

        AscendC::LocalTensor<int32_t> maximum =
            int32Scratch0Buffer.Get<int32_t>();
        AscendC::LocalTensor<uint8_t> selfIsMaximumMask =
            maskBuffer.Get<uint8_t>();
        AscendC::LocalTensor<uint8_t> equalMask =
            int32ZeroDiffMaskBuffer.Get<uint8_t>();
        AscendC::LocalTensor<half> onesLocal = onesBuffer.Get<half>();
        AscendC::LocalTensor<half> temporary = selectBuffer.Get<half>();
        AscendC::LocalTensor<half> equalResult =
            int32EqualResultBuffer.Get<half>();
        AscendC::LocalTensor<half> finalResult =
            int32FinalResultBuffer.Get<half>();

        for (uint32_t stripOffset = 0;
             stripOffset < computeLength;
             stripOffset += INT32_VECTOR_REPEAT_ELEMENTS) {
            const AscendC::BinaryRepeatParams maxParams{
                1,
                1,
                1,
                int32StripBlocks,
                selfRowBlocks,
                otherRowBlocks};
            AscendC::Max(
                maximum,
                selfLocal[stripOffset],
                otherLocal[stripOffset],
                activeMask,
                repeats,
                maxParams);

            const AscendC::BinaryRepeatParams selfMaximumParams{
                1,
                1,
                1,
                maskRowBlocks,
                int32StripBlocks,
                selfRowBlocks};
            AscendC::Compare(
                selfIsMaximumMask,
                maximum,
                selfLocal[stripOffset],
                AscendC::CMPMODE::EQ,
                activeMask,
                repeats,
                selfMaximumParams);

            const AscendC::BinaryRepeatParams equalParams{
                1,
                1,
                1,
                maskRowBlocks,
                selfRowBlocks,
                otherRowBlocks};
            AscendC::Compare(
                equalMask,
                selfLocal[stripOffset],
                otherLocal[stripOffset],
                AscendC::CMPMODE::EQ,
                activeMask,
                repeats,
                equalParams);

            const AscendC::BinaryRepeatParams selectScalarParams{
                1,
                1,
                1,
                halfStripBlocks,
                0,
                vselMaskRowWords};
            AscendC::Select(
                temporary,
                selfIsMaximumMask,
                onesLocal[stripOffset],
                static_cast<half>(0),
                AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
                activeMask,
                repeats,
                selectScalarParams);

            // Materialize the second packed mask with the same explicit
            // VSEL mode-1 pitch.  VSEL mode 2 advances its mask implicitly;
            // that is not compatible with Compare<int32>'s 32B-pitched mask
            // rows when the selected tensor is half.  Since equality implies
            // selfIsMaximum, (selfIsMaximum ? 1 : 0) - (equal ? 1 : 0)
            // is exactly signed Greater and avoids that mixed-width mode.
            AscendC::Select(
                equalResult,
                equalMask,
                onesLocal[stripOffset],
                static_cast<half>(0),
                AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
                activeMask,
                repeats,
                selectScalarParams);

            const AscendC::BinaryRepeatParams subtractParams{
                1,
                1,
                1,
                halfStripBlocks,
                halfStripBlocks,
                halfStripBlocks};
            AscendC::Sub(
                finalResult,
                temporary,
                equalResult,
                activeMask,
                repeats,
                subtractParams);

            const AscendC::UnaryRepeatParams castParams{
                1,
                1,
                outputRowBlocks,
                halfStripBlocks};
            AscendC::Cast(
                outputLocal[stripOffset],
                finalResult,
                AscendC::RoundMode::CAST_NONE,
                activeMask,
                repeats,
                castParams);
        }
    }

    __aicore__ inline void MaterializeMask(
        AscendC::LocalTensor<uint8_t> maskLocal,
        AscendC::LocalTensor<uint8_t> outputLocal,
        uint32_t computeLength)
    {
        AscendC::LocalTensor<half> onesLocal = onesBuffer.Get<half>();
        AscendC::LocalTensor<half> selectLocal = selectBuffer.Get<half>();
        AscendC::Select(
            selectLocal,
            maskLocal,
            onesLocal,
            static_cast<half>(0),
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
            computeLength);
        AscendC::Cast(
            outputLocal,
            selectLocal,
            AscendC::RoundMode::CAST_NONE,
            computeLength);
    }

    __aicore__ inline void ComputeExactInt32Vector(
        AscendC::LocalTensor<int32_t> selfLocal,
        AscendC::LocalTensor<int32_t> otherLocal,
        AscendC::LocalTensor<uint8_t> outputLocal,
        uint32_t computeLength)
    {
        if constexpr (INT32_MAX_EQ_COMPARE_ENABLED) {
            ComputeExactInt32MaxEq(
                selfLocal, otherLocal, outputLocal, computeLength);
        } else {
            ComputeExactInt32SignDiff(
                selfLocal, otherLocal, outputLocal, computeLength);
        }
    }

    // Signed max is exact over the full INT32 domain.  Therefore
    // a > b iff max(a, b) == a and a != b.  Compare(EQ) is supported for
    // int32 on 910B, so this avoids overflow-prone subtraction and reduces
    // the hot vector chain from roughly fourteen API calls to six.
    __aicore__ inline void ComputeExactInt32MaxEq(
        AscendC::LocalTensor<int32_t> selfLocal,
        AscendC::LocalTensor<int32_t> otherLocal,
        AscendC::LocalTensor<uint8_t> outputLocal,
        uint32_t computeLength)
    {
        AscendC::LocalTensor<int32_t> maximum =
            int32Scratch0Buffer.Get<int32_t>();
        AscendC::LocalTensor<uint8_t> selfIsMaximumMask =
            maskBuffer.Get<uint8_t>();
        AscendC::LocalTensor<uint8_t> equalMask =
            int32ZeroDiffMaskBuffer.Get<uint8_t>();

        AscendC::Max(maximum, selfLocal, otherLocal, computeLength);
        AscendC::Compare(
            selfIsMaximumMask,
            maximum,
            selfLocal,
            AscendC::CMPMODE::EQ,
            computeLength);
        AscendC::Compare(
            equalMask,
            selfLocal,
            otherLocal,
            AscendC::CMPMODE::EQ,
            computeLength);

        AscendC::LocalTensor<half> onesLocal = onesBuffer.Get<half>();
        AscendC::LocalTensor<half> zeroHalf =
            int32ZeroHalfBuffer.Get<half>();
        AscendC::LocalTensor<half> temporary = selectBuffer.Get<half>();
        AscendC::LocalTensor<half> finalResult =
            int32FinalResultBuffer.Get<half>();
        AscendC::Select(
            temporary,
            selfIsMaximumMask,
            onesLocal,
            static_cast<half>(0),
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
            computeLength);
        AscendC::Select(
            finalResult,
            equalMask,
            zeroHalf,
            temporary,
            AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE,
            computeLength);
        AscendC::Cast(
            outputLocal,
            finalResult,
            AscendC::RoundMode::CAST_NONE,
            computeLength);
    }

    __aicore__ inline void ComputeExactInt32SignDiff(
        AscendC::LocalTensor<int32_t> selfLocal,
        AscendC::LocalTensor<int32_t> otherLocal,
        AscendC::LocalTensor<uint8_t> outputLocal,
        uint32_t computeLength)
    {
        AscendC::LocalTensor<int32_t> scratch0 =
            int32Scratch0Buffer.Get<int32_t>();
        AscendC::LocalTensor<int32_t> scratch1 =
            int32Scratch1Buffer.Get<int32_t>();
        AscendC::LocalTensor<int32_t> zeroInt =
            int32Scratch2Buffer.Get<int32_t>();
        AscendC::LocalTensor<uint8_t> sameSignMask =
            maskBuffer.Get<uint8_t>();
        AscendC::LocalTensor<uint8_t> nonNegativeAMask =
            int32NonNegativeAMaskBuffer.Get<uint8_t>();
        AscendC::LocalTensor<uint8_t> zeroDiffMask =
            int32ZeroDiffMaskBuffer.Get<uint8_t>();
        AscendC::LocalTensor<uint8_t> nonNegativeDiffMask =
            int32NonNegativeDiffMaskBuffer.Get<uint8_t>();

        AscendC::ShiftRight(
            scratch0, selfLocal, static_cast<int32_t>(31), computeLength);
        AscendC::ShiftRight(
            scratch1, otherLocal, static_cast<int32_t>(31), computeLength);
        AscendC::Duplicate(zeroInt, static_cast<int32_t>(0), computeLength);
        AscendC::Compare(
            sameSignMask,
            scratch0,
            scratch1,
            AscendC::CMPMODE::EQ,
            computeLength);
        AscendC::Compare(
            nonNegativeAMask,
            scratch0,
            zeroInt,
            AscendC::CMPMODE::EQ,
            computeLength);
        AscendC::Sub(scratch0, selfLocal, otherLocal, computeLength);
        AscendC::ShiftRight(
            scratch1, scratch0, static_cast<int32_t>(31), computeLength);
        AscendC::Compare(
            zeroDiffMask,
            scratch0,
            zeroInt,
            AscendC::CMPMODE::EQ,
            computeLength);
        AscendC::Compare(
            nonNegativeDiffMask,
            scratch1,
            zeroInt,
            AscendC::CMPMODE::EQ,
            computeLength);

        AscendC::LocalTensor<half> onesLocal = onesBuffer.Get<half>();
        AscendC::LocalTensor<half> zeroHalf =
            int32ZeroHalfBuffer.Get<half>();
        AscendC::LocalTensor<half> temporary = selectBuffer.Get<half>();
        AscendC::LocalTensor<half> sameSignResult =
            int32SameSignResultBuffer.Get<half>();
        AscendC::LocalTensor<half> finalResult =
            int32FinalResultBuffer.Get<half>();
        AscendC::Select(
            temporary,
            nonNegativeDiffMask,
            onesLocal,
            static_cast<half>(0),
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
            computeLength);
        AscendC::Select(
            sameSignResult,
            zeroDiffMask,
            zeroHalf,
            temporary,
            AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE,
            computeLength);
        AscendC::Select(
            temporary,
            nonNegativeAMask,
            onesLocal,
            static_cast<half>(0),
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
            computeLength);
        AscendC::Select(
            finalResult,
            sameSignMask,
            sameSignResult,
            temporary,
            AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE,
            computeLength);
        AscendC::Cast(
            outputLocal,
            finalResult,
            AscendC::RoundMode::CAST_NONE,
            computeLength);
    }

    AscendC::TBuf<AscendC::TPosition::VECCALC> maskBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> onesBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> selectBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> selfComputeBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> otherComputeBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> int32NonNegativeAMaskBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> int32ZeroDiffMaskBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> int32NonNegativeDiffMaskBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> int32Scratch0Buffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> int32Scratch1Buffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> int32Scratch2Buffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> int32ZeroHalfBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> int32SameSignResultBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> int32FinalResultBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> int32EqualResultBuffer;
    bool int32MultiRowVector = false;
    uint32_t int32BatchRows = 1;
};

template <typename T, typename Policy>
__aicore__ inline QueueInitPlan BuildQueueInitPlan(
    const GreaterTilingData &tiling)
{
    QueueInitPlan plan;
    uint32_t batchRows = 1;
    if constexpr (Policy::METADATA == KernelMetadata::INNER_RUN) {
        if constexpr (Policy::PIPELINE != InnerRunPipeline::NONE ||
                      ComparePolicy<T>::USE_COMPARE_SCALAR ||
                      ComparePolicy<T>::USE_EXACT_INT32_VECTOR) {
            batchRows = tiling.innerRunBatchRowCount;
        }
    }

    if constexpr (Policy::IS_CROSS_SCALAR_PERIOD) {
        // Both operands and the output occupy one complete row-pitched period.
        // The scalar side uses only a compact prefix but shares the common
        // queue allocation contract.  Do not apply the generic key9 rule that
        // disables the scalar-side input queue.
        plan.selfBatchRows = batchRows;
        plan.otherBatchRows = batchRows;
        plan.outputBatchRows = batchRows;
        return plan;
    }

    if constexpr (ComparePolicy<T>::USE_COMPARE_SCALAR) {
        if constexpr (Policy::MAINLOOP == MainloopKind::SCALAR_BROADCAST) {
            if constexpr (Policy::SIDE == OperandSide::SELF) {
                plan.initializeSelf = false;
            } else {
                plan.initializeOther = false;
            }
        } else if constexpr (
            Policy::METADATA == KernelMetadata::INNER_RUN &&
            Policy::PIPELINE == InnerRunPipeline::NONE) {
            if (tiling.selfInnerRunMode == INNER_RUN_SCALAR &&
                tiling.otherInnerRunMode == INNER_RUN_CONTIGUOUS) {
                plan.initializeSelf = false;
            } else if (
                tiling.selfInnerRunMode == INNER_RUN_CONTIGUOUS &&
                tiling.otherInnerRunMode == INNER_RUN_SCALAR) {
                plan.initializeOther = false;
            }
        }
    }

    if constexpr (Policy::PIPELINE == InnerRunPipeline::REUSED_SELF) {
        plan.otherBatchRows = batchRows;
    } else if constexpr (
        Policy::PIPELINE == InnerRunPipeline::REUSED_OTHER) {
        plan.selfBatchRows = batchRows;
    }
    if constexpr (
        Policy::METADATA == KernelMetadata::INNER_RUN &&
        Policy::PIPELINE == InnerRunPipeline::NONE &&
        ComparePolicy<T>::USE_EXACT_INT32_VECTOR) {
        // key 9 keeps queue depth one. Host marks only the strict
        // contiguous/reused INT32 layout and derives batchRows from the
        // platform UB, period and core range; enlarge only the changing-input
        // slot while the reused side remains one row.
        if (batchRows > 1 &&
            tiling.selfPeriodRowStep == 0 &&
            tiling.otherPeriodRowStep != 0) {
            plan.otherBatchRows = batchRows;
        } else if (
            batchRows > 1 &&
            tiling.otherPeriodRowStep == 0 &&
            tiling.selfPeriodRowStep != 0) {
            plan.selfBatchRows = batchRows;
        }
    }
    plan.outputBatchRows = batchRows;
    return plan;
}

// CUTLASS-style single-file composition required by the submission format:
// KernelPolicy -> InputTileIterator/InnerRunWorkIterator -> Run mainloop ->
// GreaterEpilogue. KernelGreater owns the resources but does not own key
// classification or raw metadata decoding rules.
template <typename T,
          typename Policy = KernelPolicy<GreaterTilingKey::CONTIGUOUS>>
class KernelGreater {
    using Queues = QueueConfiguration<Policy::PIPELINE>;

public:
    __aicore__ inline void Init(
        GM_ADDR self,
        GM_ADDR other,
        GM_ADDR output,
        const GreaterTilingData &tiling)
    {
        this->tileLength = tiling.tileLength;
        const QueueInitPlan queuePlan =
            BuildQueueInitPlan<T, Policy>(tiling);

        // 所有 AIV 执行同一份 kernel，通过 block_idx 取得各自负责的扁平
        // 输出区间。最后一个核只处理剩余元素，不会越过 totalLength。
        const uint64_t blockIndex =
            static_cast<uint64_t>(AscendC::GetBlockIdx());
        this->blockOffset = blockIndex * tiling.blockLength;
        if (this->blockOffset < tiling.totalLength) {
            const uint64_t blockRemaining =
                tiling.totalLength - this->blockOffset;
            this->coreLength = blockRemaining < tiling.blockLength
                ? blockRemaining
                : tiling.blockLength;
        }

        // QueueInitPlan 是 policy 和 tiling 的唯一交界；资源类只
        // 执行计划，不再识别 tiling key。InitBuffer 顺序保持
        // self -> other -> output -> Vector scratch。
        inputTransport.Init(
            pipe,
            self,
            other,
            tiling,
            queuePlan);
        outputTransport.Init(
            pipe,
            output,
            tiling,
            queuePlan);

        // Vector 临时区由不依赖 pipeline queue depth 的组件统一管理；
        // InitBuffer 调用顺序仍在三条 queue 之后。
        compute.Init(
            pipe, tiling.tileLength, queuePlan.outputBatchRows);
        if constexpr (Policy::IS_MATERIALIZED_PERIOD) {
            // Broadcast 不允许 src/dst 地址重叠。两侧 VECIN queue 中的
            // materialized-side tensor 只保存 compact repeat；独立 TBuf
            // 保存展开后的完整 period，并直接交给 Compare。
            pipe.InitBuffer(
                materializedPeriodBuffer,
                tiling.tileLength * static_cast<uint32_t>(sizeof(T)));
        }

        if constexpr (Policy::METADATA == KernelMetadata::BROADCAST ||
                      Policy::METADATA == KernelMetadata::INNER_RUN) {
            broadcastMetadata.Load(tiling);
        }
        if constexpr (Policy::METADATA == KernelMetadata::INNER_RUN) {
            innerRunMetadata.Load(tiling);
            innerRunMetadata.batchRowCount = queuePlan.outputBatchRows;
        }
        if constexpr (
            Policy::METADATA == KernelMetadata::MATERIALIZED_PERIOD) {
            materializedPeriodMetadata.Load(tiling);
        }
    }

    __aicore__ inline void Run()
    {
        // Policy 是 key 到执行结构的唯一映射。这里等价于 CUTLASS 的
        // kernel mainloop 选择：所有分支均在编译期消除，device 稳态循环
        // 不再识别 tiling key。
        if constexpr (Policy::MAINLOOP == MainloopKind::DENSE_TILES) {
            this->template ProcessDenseTiles<
                Policy::LOADER, Policy::SIDE>();
        } else if constexpr (
            Policy::MAINLOOP == MainloopKind::ALIGNED_ONE_TILE) {
            ProcessAlignedOneTile();
        } else if constexpr (
            Policy::MAINLOOP == MainloopKind::SCALAR_BROADCAST) {
            this->template ProcessScalarBroadcast<Policy::SIDE>();
        } else if constexpr (
            Policy::MAINLOOP == MainloopKind::INNER_RUN) {
            ProcessInnerRunBroadcast();
        } else if constexpr (
            Policy::MAINLOOP == MainloopKind::CROSS_SCALAR_PERIOD) {
            this->template ProcessCrossScalarPeriods<Policy::SIDE>();
        } else {
            this->template ProcessMaterializedPeriods<
                Policy::SIDE,
                Policy::IS_PADDED_MATERIALIZED_PERIOD>();
        }
    }

    template <OperandSide ScalarSide>
    __aicore__ inline void ProcessCrossScalarPeriods()
    {
        constexpr OperandSide DenseSide = OPPOSITE_SIDE<ScalarSide>;
        const uint32_t periodRows = static_cast<uint32_t>(
            innerRunMetadata.periodRowCount);
        const uint32_t validLength = static_cast<uint32_t>(
            innerRunMetadata.runLength);

        // The dense period is identical for every outer period by Host
        // contract.  Retaining it for the complete core range is the material
        // difference from the rejected 4/8-row batch implementation.
        inputTransport.template LoadCrossPeriodDenseRows<DenseSide>(
            periodRows, validLength);
        AscendC::LocalTensor<T> denseLocal =
            inputTransport.template DeQue<DenseSide>();

        CrossScalarPeriodWorkIterator workIterator;
        workIterator.Init(innerRunMetadata);
        CrossScalarPeriodWork work{};
        while (workIterator.Next(innerRunMetadata, work)) {
            inputTransport.template LoadCrossPeriodScalarStrip<ScalarSide>(
                work.scalarOffset, periodRows);
            AscendC::LocalTensor<T> scalarLocal =
                inputTransport.template DeQue<ScalarSide>();
            AscendC::LocalTensor<uint8_t> outputLocal =
                outputTransport.Alloc();
            for (uint32_t row = 0; row < periodRows; ++row) {
                compute.template CompareScalar<ScalarSide>(
                    denseLocal[row * tileLength],
                    scalarLocal.GetValue(row),
                    outputLocal[row * tileLength],
                    tileLength);
            }
            inputTransport.template Free<ScalarSide>(scalarLocal);
            outputTransport.EnQue(outputLocal);
            outputTransport.CopyRows(
                work.outputOffset, periodRows, validLength);
        }
        inputTransport.template Free<DenseSide>(denseLocal);
    }

    template <OperandSide MaterializedSide, bool PaddedRows>
    __aicore__ inline void ProcessMaterializedPeriods()
    {
        MaterializedPeriodWorkIterator workIterator;
        workIterator.Init(materializedPeriodMetadata);
        MaterializedPeriodWork work{};
        while (workIterator.Next(materializedPeriodMetadata, work)) {
            const uint32_t repeatFactor =
                materializedPeriodMetadata.periodLength /
                materializedPeriodMetadata.repeatLength;
            if constexpr (PaddedRows) {
                inputTransport.template LoadPaddedMaterializedPeriodPair<
                    MaterializedSide>(
                        work.outputOffset,
                        work.materializedOffset,
                        repeatFactor,
                        materializedPeriodMetadata.repeatLength,
                        materializedPeriodMetadata.paddedRepeatLength);
            } else {
                inputTransport.template LoadMaterializedPeriodPair<
                    MaterializedSide>(
                        work.outputOffset,
                        work.materializedOffset,
                        materializedPeriodMetadata.periodLength,
                        materializedPeriodMetadata.repeatLength);
            }
            AscendC::LocalTensor<T> selfLocal =
                inputTransport.template DeQue<OperandSide::SELF>();
            AscendC::LocalTensor<T> otherLocal =
                inputTransport.template DeQue<OperandSide::OTHER>();
            AscendC::LocalTensor<T> materializedLocal =
                materializedPeriodBuffer.template Get<T>();
            const uint32_t broadcastRepeatLength = PaddedRows
                ? materializedPeriodMetadata.paddedRepeatLength
                : materializedPeriodMetadata.repeatLength;
            const uint32_t destinationShape[2] = {
                repeatFactor,
                broadcastRepeatLength,
            };
            const uint32_t sourceShape[2] = {
                1,
                broadcastRepeatLength,
            };
            if constexpr (MaterializedSide == OperandSide::SELF) {
                AscendC::Broadcast<T, 2, 0>(
                    materializedLocal,
                    selfLocal,
                    destinationShape,
                    sourceShape);
                ComputeLoadedInputs(
                    materializedLocal, otherLocal, tileLength);
            } else {
                AscendC::Broadcast<T, 2, 0>(
                    materializedLocal,
                    otherLocal,
                    destinationShape,
                    sourceShape);
                ComputeLoadedInputs(
                    selfLocal, materializedLocal, tileLength);
            }
            inputTransport.template Free<OperandSide::SELF>(selfLocal);
            inputTransport.template Free<OperandSide::OTHER>(otherLocal);
            if constexpr (PaddedRows) {
                outputTransport.CopyRowsWithPitch(
                    work.outputOffset,
                    repeatFactor,
                    materializedPeriodMetadata.repeatLength,
                    materializedPeriodMetadata.paddedRepeatLength);
            } else {
                outputTransport.Copy(
                    work.outputOffset,
                    materializedPeriodMetadata.periodLength);
            }
        }
    }

    template <DenseTileLoader Loader,
              OperandSide PatternSide = OperandSide::SELF>
    __aicore__ inline void ProcessDenseTiles()
    {
        // 连续、物化 scalar、GENERAL 和 repeat 共用一个 tile
        // mainloop。Loader/PatternSide 是编译期 policy，不会在稳态
        // 循环增加运行时路由。
        uint64_t offset = blockOffset;
        const uint64_t blockEnd = blockOffset + coreLength;
        while (offset < blockEnd) {
            const uint64_t remaining = blockEnd - offset;
            uint32_t validLength = remaining < tileLength
                ? static_cast<uint32_t>(remaining)
                : tileLength;
            uint64_t sourceOffset = 0;
            if constexpr (Loader == DenseTileLoader::UNALIGNED_REPEAT) {
                const uint64_t period =
                    inputTransport.template Length<PatternSide>();
                sourceOffset = offset % period;
                const uint64_t remainingInPeriod = period - sourceOffset;
                if (remainingInPeriod < validLength) {
                    validLength = static_cast<uint32_t>(remainingInPeriod);
                }
            }

            if constexpr (Loader == DenseTileLoader::CONTIGUOUS) {
                inputTransport.LoadPair(offset, validLength);
            } else if constexpr (
                Loader == DenseTileLoader::MATERIALIZED_SCALAR) {
                inputTransport.template LoadScalarPair<PatternSide>(
                    offset, validLength);
            } else if constexpr (
                Loader == DenseTileLoader::GENERAL_BROADCAST) {
                inputTransport.LoadGeneralBroadcastPair(
                    offset,
                    validLength,
                    broadcastMetadata);
            } else if constexpr (Loader == DenseTileLoader::FLAT_REPEAT) {
                inputTransport.template LoadFlatRepeatPair<PatternSide>(
                    offset, validLength);
            } else {
                inputTransport.template LoadUnalignedRepeatPair<PatternSide>(
                    offset, sourceOffset, validLength);
            }
            Compute();
            outputTransport.Copy(offset, validLength);
            offset += validLength;
        }
    }

    __aicore__ inline void ProcessAlignedOneTile()
    {
        // 输入、输出均满足对齐且只需一个 tile 时，直接使用 DataCopy，
        // 省去 DataCopyPad 的扩展参数和循环控制开销。
        inputTransport.LoadAlignedPair(blockOffset, tileLength);
        Compute();
        outputTransport.CopyAligned(blockOffset, tileLength);
    }

    template <OperandSide ScalarSide>
    __aicore__ inline void ProcessScalarBroadcast()
    {
        constexpr OperandSide ContiguousSide = OPPOSITE_SIDE<ScalarSide>;
        using ComputePolicy = ComparePolicy<T>;
        if constexpr (ComputePolicy::USE_COMPARE_SCALAR) {
            // FP16/FP32：标量只读一次，另一侧连续搬入；CompareScalar
            // 直接消费标量，不初始化标量侧 queue。
            const T scalar =
                inputTransport.template Value<ScalarSide>(0);
            uint64_t offset = blockOffset;
            const uint64_t blockEnd = blockOffset + coreLength;
            while (offset < blockEnd) {
                const uint64_t remaining = blockEnd - offset;
                const uint32_t validLength = remaining < tileLength
                    ? static_cast<uint32_t>(remaining)
                    : tileLength;
                const uint32_t computeLength = AlignUp(
                    validLength, ComputeAlignmentElements<T>());

                AscendC::LocalTensor<T> contiguousProduced =
                    inputTransport.template AllocInnerRun<ContiguousSide>(
                        offset,
                        0,
                        validLength,
                        INNER_RUN_CONTIGUOUS);
                inputTransport.template EnQue<ContiguousSide>(
                    contiguousProduced);
                AscendC::LocalTensor<T> contiguousLocal =
                    inputTransport.template DeQue<ContiguousSide>();
                ComputeLoadedScalar<ScalarSide>(
                    contiguousLocal, scalar, computeLength);
                outputTransport.Copy(offset, validLength);
                inputTransport.template Free<ContiguousSide>(
                    contiguousLocal);
                offset += validLength;
            }
            return;
        }

        // BF16/INT8/INT32：每个 tile 在 UB 展开标量，另一侧连续搬入。
        ProcessDenseTiles<
            DenseTileLoader::MATERIALIZED_SCALAR, ScalarSide>();
    }

    __aicore__ inline void ProcessInnerRunBroadcast()
    {
        // Scheduler 独占分核、period 边界和 mixed-radix 游标；
        // mainloop 只消费完整 period work。
        InnerRunWorkIterator workIterator;
        workIterator.Init(broadcastMetadata, innerRunMetadata);
        InnerRunPeriodWork work{};
        while (workIterator.Next(
            broadcastMetadata, innerRunMetadata, work)) {
            ProcessInnerRunPeriodChunk(work);
        }
    }

    __aicore__ inline void ProcessInnerRunPeriodChunk(
        const InnerRunPeriodWork &work)
    {
        // chunk 左上角不再反解 ND 地址；调用方已用 N-D 游标维护好。
        for (uint32_t segmentIndex = 0;
             segmentIndex < innerRunMetadata.segmentCount;
             ++segmentIndex) {
            ProcessInnerRunSegment(work, segmentIndex);
        }
    }

    __aicore__ inline void ProcessInnerRunSegment(
        const InnerRunPeriodWork &period,
        uint32_t segmentIndex)
    {
        InnerRunTileWork tile{};
        tile.selfBase = period.selfBase;
        tile.otherBase = period.otherBase;
        tile.rowCount = period.rowCount;
        tile.segmentOffset =
            static_cast<uint64_t>(segmentIndex) * tileLength;
        const uint64_t remainingInRun =
            innerRunMetadata.runLength - tile.segmentOffset;
        tile.validLength = remainingInRun < tileLength
            ? static_cast<uint32_t>(remainingInRun)
            : tileLength;
        tile.outputOffset = period.outputOffset + tile.segmentOffset;

        // key 10/11 的 Host 契约已经把 pipeline side 固定为唯一复用侧。
        // 编译期直接进入对应 executor，避免为两个特化实例化无关 fallback。
        if constexpr (Policy::PIPELINE != InnerRunPipeline::NONE) {
            constexpr OperandSide ReusedSide =
                Policy::PIPELINE == InnerRunPipeline::REUSED_SELF
                ? OperandSide::SELF
                : OperandSide::OTHER;
            ProcessPipelinedReusedInnerRunTiles<ReusedSide>(tile);
        } else {
            // CompareScalar 只对支持它的 dtype 实例化。仅在运行时保证
            // BF16/INT8/INT32 不会选择 scalar strategy 还不够：C++ 仍会
            // 实例化 switch 的所有叶子，并让 Bisheng 看到非法的
            // CompareScalar<T>。因此 dtype gate 必须位于调用点外层。
            using ComputePolicy = ComparePolicy<T>;
            if constexpr (ComputePolicy::USE_COMPARE_SCALAR) {
                if (innerRunMetadata.selfMode == INNER_RUN_SCALAR &&
                    innerRunMetadata.otherMode == INNER_RUN_CONTIGUOUS) {
                    ProcessScalarInnerRunSegment<OperandSide::SELF>(
                        tile);
                    return;
                }
                if (innerRunMetadata.selfMode == INNER_RUN_CONTIGUOUS &&
                    innerRunMetadata.otherMode == INNER_RUN_SCALAR) {
                    ProcessScalarInnerRunSegment<OperandSide::OTHER>(
                        tile);
                    return;
                }
            }
            if (innerRunMetadata.selfRowStep == 0 && tile.rowCount > 1) {
                ProcessReusedInnerRunSegmentByPolicy<OperandSide::SELF>(
                    tile);
                return;
            }
            if (innerRunMetadata.otherRowStep == 0 && tile.rowCount > 1) {
                ProcessReusedInnerRunSegmentByPolicy<OperandSide::OTHER>(
                    tile);
                return;
            }
            ProcessPerRowInnerRunSegment(tile);
        }
    }

    template <OperandSide ReusedSide>
    __aicore__ inline void ProcessReusedInnerRunSegmentByPolicy(
        const InnerRunTileWork &tile)
    {
        if constexpr (ComparePolicy<T>::USE_EXACT_INT32_VECTOR) {
            if (innerRunMetadata.batchRowCount > 1) {
                ProcessSingleBufferedReusedInnerRunRows<ReusedSide>(tile);
                return;
            }
        }
        ProcessReusedInnerRunSegment<ReusedSide>(tile);
    }

    template <OperandSide ReusedSide>
    __aicore__ inline void ProcessReusedInnerRunSegment(
        const InnerRunTileWork &tile)
    {
        constexpr OperandSide ChangingSide = OPPOSITE_SIDE<ReusedSide>;
        const uint64_t reusedBase = SelectOperandValue<ReusedSide>(
            tile.selfBase, tile.otherBase);
        uint64_t changingBase = SelectOperandValue<ChangingSide>(
            tile.selfBase, tile.otherBase);

        AscendC::LocalTensor<T> reusedProduced =
            inputTransport.template AllocInnerRun<ReusedSide>(
                reusedBase,
                tile.segmentOffset,
                tile.validLength,
                innerRunMetadata.template Mode<ReusedSide>());
        inputTransport.template EnQue<ReusedSide>(reusedProduced);
        AscendC::LocalTensor<T> reusedLocal =
            inputTransport.template DeQue<ReusedSide>();
        uint64_t rowOutputOffset = tile.outputOffset;
        for (uint64_t row = 0; row < tile.rowCount; ++row) {
            AscendC::LocalTensor<T> changingProduced =
                inputTransport.template AllocInnerRun<ChangingSide>(
                    changingBase,
                    tile.segmentOffset,
                    tile.validLength,
                    innerRunMetadata.template Mode<ChangingSide>());
            inputTransport.template EnQue<ChangingSide>(changingProduced);
            AscendC::LocalTensor<T> changingLocal =
                inputTransport.template DeQue<ChangingSide>();
            ComputeInnerRunRowOrdered<ReusedSide>(
                reusedLocal,
                changingLocal,
                rowOutputOffset,
                tile.validLength);
            inputTransport.template Free<ChangingSide>(changingLocal);
            changingBase += innerRunMetadata.template RowStep<ChangingSide>();
            rowOutputOffset += innerRunMetadata.runLength;
        }
        inputTransport.template Free<ReusedSide>(reusedLocal);
    }

    template <OperandSide ReusedSide>
    __aicore__ inline void ProcessSingleBufferedReusedInnerRunRows(
        const InnerRunTileWork &tile)
    {
        // INT32 key 9 keeps queue depth one.  One queue slot contains the
        // Host-selected number of logical rows: the reused operand is loaded
        // once, changing rows use one 2D MTE2, and one 2D MTE3 writes the
        // batch.  The optional strip-major compute changes only the Vector
        // issue shape; no prefetch or overlap is introduced.
        constexpr OperandSide ChangingSide = OPPOSITE_SIDE<ReusedSide>;
        const uint64_t reusedBase = SelectOperandValue<ReusedSide>(
            tile.selfBase, tile.otherBase);
        uint64_t changingBase = SelectOperandValue<ChangingSide>(
            tile.selfBase, tile.otherBase);
        const uint64_t changingRowStep =
            innerRunMetadata.template RowStep<ChangingSide>();

        AscendC::LocalTensor<T> reusedProduced =
            inputTransport.template AllocInnerRun<ReusedSide>(
                reusedBase,
                tile.segmentOffset,
                tile.validLength,
                innerRunMetadata.template Mode<ReusedSide>());
        inputTransport.template EnQue<ReusedSide>(reusedProduced);
        AscendC::LocalTensor<T> reusedLocal =
            inputTransport.template DeQue<ReusedSide>();

        const uint32_t computeLength = AlignUp(
            tile.validLength, ComputeAlignmentElements<T>());
        uint64_t completedRows = 0;
        while (completedRows < tile.rowCount) {
            const uint64_t remainingRows =
                tile.rowCount - completedRows;
            const uint32_t currentRows = static_cast<uint32_t>(
                remainingRows < innerRunMetadata.batchRowCount
                    ? remainingRows
                    : innerRunMetadata.batchRowCount);

            AscendC::LocalTensor<T> changingProduced =
                inputTransport.template AllocInnerRunRows<ChangingSide>(
                    changingBase,
                    tile.segmentOffset,
                    currentRows,
                    changingRowStep,
                    tile.validLength);
            inputTransport.template EnQue<ChangingSide>(
                changingProduced);
            AscendC::LocalTensor<T> changingLocal =
                inputTransport.template DeQue<ChangingSide>();
            AscendC::LocalTensor<uint8_t> outputLocal =
                outputTransport.Alloc();
            if constexpr (
                INT32_MULTI_ROW_VECTOR_ENABLED &&
                INT32_MAX_EQ_COMPARE_ENABLED) {
                if (compute.CanCompareInt32Rows()) {
                    compute.template CompareInt32MaxEqRows<ReusedSide>(
                        reusedLocal,
                        changingLocal,
                        outputLocal,
                        currentRows,
                        tileLength,
                        computeLength);
                } else {
                    for (uint32_t row = 0; row < currentRows; ++row) {
                        ComputeLoadedInputsOrderedTo<ReusedSide>(
                            reusedLocal,
                            changingLocal[row * tileLength],
                            outputLocal[row * tileLength],
                            computeLength);
                    }
                }
            } else {
                for (uint32_t row = 0; row < currentRows; ++row) {
                    ComputeLoadedInputsOrderedTo<ReusedSide>(
                        reusedLocal,
                        changingLocal[row * tileLength],
                        outputLocal[row * tileLength],
                        computeLength);
                }
            }
            inputTransport.template Free<ChangingSide>(changingLocal);
            outputTransport.EnQue(outputLocal);
            outputTransport.CopyStridedRows(
                tile.outputOffset +
                    completedRows * innerRunMetadata.runLength,
                currentRows,
                tile.validLength,
                tileLength,
                innerRunMetadata.runLength);

            changingBase +=
                static_cast<uint64_t>(currentRows) * changingRowStep;
            completedRows += currentRows;
        }
        inputTransport.template Free<ReusedSide>(reusedLocal);
    }

    template <OperandSide ReusedSide>
    __aicore__ inline void ProcessPipelinedReusedInnerRunTiles(
        const InnerRunTileWork &tile)
    {
        // 这是 key 10/11 唯一的 INNER_RUN executor。一个 tile 包含
        // 当前 period chunk 内最多 batchRowCount 个
        // logical row。变化输入由一条二维 MTE2 搬进带 tileLength pitch
        // 的 UB slot；多行 Vector 结果写入同一个 VECOUT slot，再由一条
        // 二维 MTE3 紧凑写回 GM。调用方已经切开 core/period 边界，因而
        // executor 只需做加法推进，绝不会让 tile 跨到下一 period。
        // batchRowCount=1 和不整除尾部也走同一生命周期，不再保留
        // 另一套 row executor。
        constexpr OperandSide ChangingSide = OPPOSITE_SIDE<ReusedSide>;
        const uint64_t reusedBase = SelectOperandValue<ReusedSide>(
            tile.selfBase, tile.otherBase);
        uint64_t changingBase = SelectOperandValue<ChangingSide>(
            tile.selfBase, tile.otherBase);
        const uint64_t changingRowStep =
            innerRunMetadata.template RowStep<ChangingSide>();

        AscendC::LocalTensor<T> reusedProduced =
            inputTransport.template AllocInnerRun<ReusedSide>(
                reusedBase,
                tile.segmentOffset,
                tile.validLength,
                innerRunMetadata.template Mode<ReusedSide>());
        inputTransport.template EnQue<ReusedSide>(reusedProduced);
        AscendC::LocalTensor<T> reusedLocal =
            inputTransport.template DeQue<ReusedSide>();

        uint64_t completedRows = 0;
        uint32_t currentRows = static_cast<uint32_t>(
            tile.rowCount < innerRunMetadata.batchRowCount
                ? tile.rowCount
                : innerRunMetadata.batchRowCount);
        AscendC::LocalTensor<T> firstChangingProduced =
            inputTransport.template AllocInnerRunRows<ChangingSide>(
                changingBase,
                tile.segmentOffset,
                currentRows,
                changingRowStep,
                tile.validLength);
        inputTransport.template EnQue<ChangingSide>(
            firstChangingProduced);
        changingBase +=
            static_cast<uint64_t>(currentRows) * changingRowStep;

        const uint32_t computeLength = AlignUp(
            tile.validLength, ComputeAlignmentElements<T>());
        while (completedRows < tile.rowCount) {
            const uint64_t rowsAfterCurrent =
                tile.rowCount - completedRows - currentRows;
            uint32_t nextRows = 0;
            if (rowsAfterCurrent > 0) {
                nextRows = static_cast<uint32_t>(
                    rowsAfterCurrent < innerRunMetadata.batchRowCount
                        ? rowsAfterCurrent
                        : innerRunMetadata.batchRowCount);
                AscendC::LocalTensor<T> nextChangingProduced =
                    inputTransport.template AllocInnerRunRows<ChangingSide>(
                        changingBase,
                        tile.segmentOffset,
                        nextRows,
                        changingRowStep,
                        tile.validLength);
                inputTransport.template EnQue<ChangingSide>(
                    nextChangingProduced);
                changingBase +=
                    static_cast<uint64_t>(nextRows) * changingRowStep;
            }

            AscendC::LocalTensor<T> changingLocal =
                inputTransport.template DeQue<ChangingSide>();
            AscendC::LocalTensor<uint8_t> outputLocal =
                outputTransport.Alloc();
            for (uint32_t row = 0; row < currentRows; ++row) {
                ComputeLoadedInputsOrderedTo<ReusedSide>(
                    reusedLocal,
                    changingLocal[row * tileLength],
                    outputLocal[row * tileLength],
                    computeLength);
            }
            inputTransport.template Free<ChangingSide>(changingLocal);
            outputTransport.EnQue(outputLocal);
            outputTransport.CopyRows(
                tile.outputOffset +
                    completedRows * innerRunMetadata.runLength,
                currentRows,
                tile.validLength);

            completedRows += currentRows;
            currentRows = nextRows;
        }
        inputTransport.template Free<ReusedSide>(reusedLocal);
    }

    __aicore__ inline void ProcessPerRowInnerRunSegment(
        const InnerRunTileWork &tile)
    {
        uint64_t selfRunBase = tile.selfBase;
        uint64_t otherRunBase = tile.otherBase;
        uint64_t rowOutputOffset = tile.outputOffset;
        for (uint64_t row = 0; row < tile.rowCount; ++row) {
            AscendC::LocalTensor<T> selfProduced =
                inputTransport.template AllocInnerRun<OperandSide::SELF>(
                    selfRunBase,
                    tile.segmentOffset,
                    tile.validLength,
                    innerRunMetadata.selfMode);
            AscendC::LocalTensor<T> otherProduced =
                inputTransport.template AllocInnerRun<OperandSide::OTHER>(
                    otherRunBase,
                    tile.segmentOffset,
                    tile.validLength,
                    innerRunMetadata.otherMode);
            inputTransport.template EnQue<OperandSide::SELF>(selfProduced);
            inputTransport.template EnQue<OperandSide::OTHER>(otherProduced);
            AscendC::LocalTensor<T> selfLocal =
                inputTransport.template DeQue<OperandSide::SELF>();
            AscendC::LocalTensor<T> otherLocal =
                inputTransport.template DeQue<OperandSide::OTHER>();
            ComputeInnerRunRowOrdered<OperandSide::SELF>(
                selfLocal,
                otherLocal,
                rowOutputOffset,
                tile.validLength);
            inputTransport.template Free<OperandSide::SELF>(selfLocal);
            inputTransport.template Free<OperandSide::OTHER>(otherLocal);
            selfRunBase += innerRunMetadata.selfRowStep;
            otherRunBase += innerRunMetadata.otherRowStep;
            rowOutputOffset += innerRunMetadata.runLength;
        }
    }

private:
    template <OperandSide FirstSide>
    __aicore__ inline void ComputeLoadedInputsOrderedTo(
        AscendC::LocalTensor<T> firstLocal,
        AscendC::LocalTensor<T> secondLocal,
        AscendC::LocalTensor<uint8_t> outputLocal,
        uint32_t computeLength)
    {
        if constexpr (FirstSide == OperandSide::SELF) {
            compute.CompareInputs(
                firstLocal, secondLocal, outputLocal, computeLength);
        } else {
            compute.CompareInputs(
                secondLocal, firstLocal, outputLocal, computeLength);
        }
    }

    template <OperandSide FirstSide>
    __aicore__ inline void ComputeInnerRunRowOrdered(
        AscendC::LocalTensor<T> firstLocal,
        AscendC::LocalTensor<T> secondLocal,
        uint64_t outputOffset,
        uint32_t validLength)
    {
        // 尾 segment 只向上补到 Vector 的 256B count 约束，
        // 不扩展到整个 UB tile。
        const uint32_t computeLength = AlignUp(
            validLength, ComputeAlignmentElements<T>());
        AscendC::LocalTensor<uint8_t> outputLocal =
            outputTransport.Alloc();
        ComputeLoadedInputsOrderedTo<FirstSide>(
            firstLocal, secondLocal, outputLocal, computeLength);
        outputTransport.EnQue(outputLocal);
        outputTransport.Copy(outputOffset, validLength);
    }

    template <OperandSide ScalarSide>
    __aicore__ inline void ProcessScalarInnerRunSegment(
        const InnerRunTileWork &tile)
    {
        constexpr OperandSide ContiguousSide = OPPOSITE_SIDE<ScalarSide>;
        uint64_t scalarBase = SelectOperandValue<ScalarSide>(
            tile.selfBase, tile.otherBase);
        uint64_t contiguousBase = SelectOperandValue<ContiguousSide>(
            tile.selfBase, tile.otherBase);
        const uint64_t scalarStep =
            innerRunMetadata.template RowStep<ScalarSide>();
        const uint64_t contiguousStep =
            innerRunMetadata.template RowStep<ContiguousSide>();
        const uint32_t computeLength = AlignUp(
            tile.validLength, ComputeAlignmentElements<T>());

        // 连续侧在外层行轴广播时，一个 LocalTensor 可供整个 chunk 复用；
        // 否则每行只更新地址并重新搬入连续输入。
        if (contiguousStep == 0 && tile.rowCount > 1) {
            AscendC::LocalTensor<T> contiguousProduced =
                inputTransport.template AllocInnerRun<ContiguousSide>(
                    contiguousBase,
                    tile.segmentOffset,
                    tile.validLength,
                    INNER_RUN_CONTIGUOUS);
            inputTransport.template EnQue<ContiguousSide>(
                contiguousProduced);
            AscendC::LocalTensor<T> contiguousLocal =
                inputTransport.template DeQue<ContiguousSide>();
            if (CanUseBatchedMte3FastPath(tile.validLength)) {
                ScalarBatchWork batch{
                    scalarBase,
                    tile.outputOffset,
                    tile.rowCount,
                    scalarStep,
                    computeLength};
                ProcessBatchedMte3ScalarRows<ScalarSide>(
                    contiguousLocal, batch);
                inputTransport.template Free<ContiguousSide>(
                    contiguousLocal);
                return;
            }
            uint64_t outputOffset = tile.outputOffset;
            for (uint64_t row = 0; row < tile.rowCount; ++row) {
                const T scalar =
                    inputTransport.template Value<ScalarSide>(scalarBase);
                ComputeLoadedScalar<ScalarSide>(
                    contiguousLocal,
                    scalar,
                    computeLength);
                outputTransport.Copy(outputOffset, tile.validLength);
                scalarBase += scalarStep;
                outputOffset += innerRunMetadata.runLength;
            }
            inputTransport.template Free<ContiguousSide>(contiguousLocal);
            return;
        }

        uint64_t outputOffset = tile.outputOffset;
        for (uint64_t row = 0; row < tile.rowCount; ++row) {
            AscendC::LocalTensor<T> contiguousProduced =
                inputTransport.template AllocInnerRun<ContiguousSide>(
                    contiguousBase,
                    tile.segmentOffset,
                    tile.validLength,
                    INNER_RUN_CONTIGUOUS);
            inputTransport.template EnQue<ContiguousSide>(
                contiguousProduced);
            AscendC::LocalTensor<T> contiguousLocal =
                inputTransport.template DeQue<ContiguousSide>();
            const T scalar =
                inputTransport.template Value<ScalarSide>(scalarBase);
            ComputeLoadedScalar<ScalarSide>(
                contiguousLocal,
                scalar,
                computeLength);
            outputTransport.Copy(outputOffset, tile.validLength);
            inputTransport.template Free<ContiguousSide>(contiguousLocal);
            scalarBase += scalarStep;
            contiguousBase += contiguousStep;
            outputOffset += innerRunMetadata.runLength;
        }
    }

    __aicore__ inline void Compute()
    {
        AscendC::LocalTensor<T> selfLocal =
            inputTransport.template DeQue<OperandSide::SELF>();
        AscendC::LocalTensor<T> otherLocal =
            inputTransport.template DeQue<OperandSide::OTHER>();
        ComputeLoadedInputs(selfLocal, otherLocal, tileLength);
        // 输入 LocalTensor 已消费完毕，必须与 AllocTensor 成对释放，才能
        // 让下一 tile 重新使用队列对应的 UB 槽位。
        inputTransport.template Free<OperandSide::SELF>(selfLocal);
        inputTransport.template Free<OperandSide::OTHER>(otherLocal);
    }

    __aicore__ inline void ComputeLoadedInputs(
        AscendC::LocalTensor<T> selfLocal,
        AscendC::LocalTensor<T> otherLocal,
        uint32_t computeLength)
    {
        AscendC::LocalTensor<uint8_t> outputLocal =
            outputTransport.Alloc();
        compute.CompareInputs(
            selfLocal, otherLocal, outputLocal, computeLength);
        outputTransport.EnQue(outputLocal);
    }

    template <OperandSide ScalarSide>
    __aicore__ inline void ComputeLoadedScalar(
        AscendC::LocalTensor<T> contiguousLocal,
        T scalar,
        uint32_t computeLength)
    {
        AscendC::LocalTensor<uint8_t> outputLocal =
            outputTransport.Alloc();
        compute.template CompareScalar<ScalarSide>(
            contiguousLocal, scalar, outputLocal, computeLength);
        outputTransport.EnQue(outputLocal);
    }

    __aicore__ inline bool CanUseBatchedMte3FastPath(
        uint32_t validLength)
    {
        // Host 只会为 FP16/FP32、单 segment、可跨行复用连续输入的
        // scalar-contiguous pattern 设置 batchRowCount > 1。Device 再次
        // 检查 segment/长度边界；失败时调用方继续执行逐行 MTE3。
        return innerRunMetadata.batchRowCount > 1 &&
            innerRunMetadata.segmentCount == 1 &&
            validLength == innerRunMetadata.runLength;
    }


    template <OperandSide ScalarSide>
    __aicore__ inline void ProcessBatchedMte3ScalarRows(
        AscendC::LocalTensor<T> contiguousLocal,
        ScalarBatchWork work)
    {
        // 将多行结果写入同一个 VECOUT tensor 的对齐 row slot，最后由
        // 一条二维 DataCopyPad 搬回连续 GM。对于 N=3000，UB row pitch
        // 是 3072B。DataCopyPad 会把 3000B 的 block 自动读到 3008B，
        // MTE3 再用 srcStride 跳过 UB 行距中剩余的 64B。
        uint64_t completedRows = 0;
        while (completedRows < work.rowCount) {
            const uint64_t remainingRows = work.rowCount - completedRows;
            const uint32_t batchRows = static_cast<uint32_t>(
                remainingRows < innerRunMetadata.batchRowCount
                    ? remainingRows
                    : innerRunMetadata.batchRowCount);
            AscendC::LocalTensor<uint8_t> outputLocal =
                outputTransport.Alloc();
            for (uint32_t row = 0; row < batchRows; ++row) {
                const T scalar =
                    inputTransport.template Value<ScalarSide>(
                        work.scalarOffset);
                compute.template CompareScalar<ScalarSide>(
                    contiguousLocal,
                    scalar,
                    outputLocal[row * tileLength],
                    work.computeLength);
                work.scalarOffset += work.scalarStep;
            }
            outputTransport.EnQue(outputLocal);
            outputTransport.CopyRows(
                work.outputOffset,
                batchRows,
                static_cast<uint32_t>(innerRunMetadata.runLength));
            work.outputOffset +=
                static_cast<uint64_t>(batchRows) *
                innerRunMetadata.runLength;
            completedRows += batchRows;
        }
    }

private:
    // KernelGreater 只保留 metadata 与执行编排；MTE2、Vector、MTE3
    // 分别由三个拥有自身资源的组件管理。
    AscendC::TPipe pipe;
    InputTileIterator<T, Queues::SELF_DEPTH, Queues::OTHER_DEPTH>
        inputTransport;
    GreaterCompute<T> compute;
    GreaterEpilogue<Queues::OUTPUT_DEPTH> outputTransport;
    AscendC::TBuf<AscendC::TPosition::VECCALC>
        materializedPeriodBuffer;
    uint64_t blockOffset = 0;
    uint64_t coreLength = 0;
    uint32_t tileLength = 0;
    BroadcastMetadata broadcastMetadata;
    InnerRunMetadata innerRunMetadata;
    MaterializedPeriodMetadata materializedPeriodMetadata;
};

template <GreaterTilingKey Key, typename T>
__aicore__ inline void RunGreaterKey(
    GM_ADDR self,
    GM_ADDR other,
    GM_ADDR output,
    const GreaterTilingData &tilingData)
{
    using Policy = KernelPolicy<Key>;
    // key 10/11 与 14--19 只对拥有原生 FP16/FP32 Compare 路径的 dtype
    // 生成。Host 也使用相同 gate；编译期条件避免 Bisheng 为其他 dtype
    // 实例化不支持的 pipeline/Broadcast 叶子。
    if constexpr (
        (!Policy::IS_MATERIALIZED_PERIOD &&
         !Policy::IS_CROSS_SCALAR_PERIOD &&
         Policy::PIPELINE == InnerRunPipeline::NONE) ||
        ComparePolicy<T>::USE_COMPARE_SCALAR) {
        KernelGreater<T, Policy> op;
        op.Init(self, other, output, tilingData);
        op.Run();
    }
}

}  // namespace greater_kernel

#if !defined(ASCEND_S9_GREATER_COMPILE_PROBE)
extern "C" __global__ __aicore__ void greater(
    GM_ADDR self,
    GM_ADDR other,
    GM_ADDR output,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    // Host 写入 GreaterTilingData 和 tiling key；device 入口读取后分发到
    // 对应的 shape/broadcast 专用路径。workspace 当前未使用。
    REGISTER_TILING_DEFAULT(GreaterTilingData);
    GET_TILING_DATA(tilingData, tiling);

    if (tilingData.totalLength == 0) {
        // 空 tensor 没有 GM 数据可访问，也不需要初始化任何 UB 队列。
        return;
    }

#define GREATER_DISPATCH(KEY_VALUE, KEY_NAME)                             \
    if (TILING_KEY_IS(KEY_VALUE)) {                                      \
        greater_kernel::RunGreaterKey<GreaterTilingKey::KEY_NAME,        \
            DTYPE_SELF>(self, other, output, tilingData);                \
        return;                                                          \
    }

    // TILING_KEY_IS 需要编译期字面量；handler 模板集中维护 key 的初始化、
    // queue 配置和执行函数，入口只保留 CANN 所需的字面量选择点。
    GREATER_DISPATCH(0, CONTIGUOUS)
    GREATER_DISPATCH(1, ALIGNED_ONE_TILE)
    GREATER_DISPATCH(2, SELF_SCALAR)
    GREATER_DISPATCH(3, OTHER_SCALAR)
    GREATER_DISPATCH(4, GENERAL_BROADCAST)
    GREATER_DISPATCH(5, SELF_FLAT_REPEAT)
    GREATER_DISPATCH(6, OTHER_FLAT_REPEAT)
    GREATER_DISPATCH(7, SELF_UNALIGNED_REPEAT)
    GREATER_DISPATCH(8, OTHER_UNALIGNED_REPEAT)
    GREATER_DISPATCH(9, INNER_RUN)
    GREATER_DISPATCH(10, INNER_RUN_REUSED_SELF_PIPELINE)
    GREATER_DISPATCH(11, INNER_RUN_REUSED_OTHER_PIPELINE)
    GREATER_DISPATCH(14, MATERIALIZED_PERIOD_SELF)
    GREATER_DISPATCH(15, MATERIALIZED_PERIOD_OTHER)
    GREATER_DISPATCH(16, PADDED_MATERIALIZED_PERIOD_SELF)
    GREATER_DISPATCH(17, PADDED_MATERIALIZED_PERIOD_OTHER)
    GREATER_DISPATCH(18, CROSS_PERIOD_SELF_SCALAR)
    GREATER_DISPATCH(19, CROSS_PERIOD_OTHER_SCALAR)

#undef GREATER_DISPATCH
}
#endif
