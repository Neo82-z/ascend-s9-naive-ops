#include "kernel_operator.h"
#include "../op_host/greater_tiling.h"

namespace greater_kernel {

// 普通路径保持单 buffer。Host 只把满足复用、行数和 UB 门槛的
// materialized INNER_RUN 送到 key 10/11；对应 kernel specialization 才会
// 为变化输入和输出各分配两个 queue slot。
constexpr uint32_t SINGLE_BUFFER = 1;
constexpr uint32_t DOUBLE_BUFFER = 2;
constexpr uint32_t UB_ALIGN_BYTES = 32;
constexpr uint32_t VECTOR_ALIGN_BYTES = 256;
constexpr uint32_t INNER_RUN_SCALAR = 0;
constexpr uint32_t INNER_RUN_CONTIGUOUS = 1;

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
};

enum class InnerRunPipeline : uint8_t {
    NONE,
    REUSED_SELF,
    REUSED_OTHER,
};

struct RowRange {
    uint64_t begin;
    uint64_t end;
};

struct DenseBroadcastAddressing {
    __aicore__ static inline uint64_t Offset(
        uint64_t outputOffset,
        uint32_t rank,
        const uint64_t *outputShape,
        const uint64_t *inputStride)
    {
        uint64_t inputOffset = 0;
        for (uint32_t dimension = rank; dimension > 0; --dimension) {
            const uint32_t index = dimension - 1;
            const uint64_t coordinate = outputOffset % outputShape[index];
            outputOffset /= outputShape[index];
            inputOffset += coordinate * inputStride[index];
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
        uint32_t rank,
        const uint64_t *outputShape,
        const uint64_t *selfStride,
        const uint64_t *otherStride)
    {
        outputOffset = initialOutputOffset;
        selfOffset = 0;
        otherOffset = 0;

        uint64_t remaining = initialOutputOffset;
        for (uint32_t dimension = rank; dimension > 0; --dimension) {
            const uint32_t index = dimension - 1;
            const uint64_t coordinate = remaining % outputShape[index];
            remaining /= outputShape[index];
            coordinates[index] = coordinate;
            selfOffset += coordinate * selfStride[index];
            otherOffset += coordinate * otherStride[index];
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
        uint64_t runLength,
        uint32_t periodAxis,
        const uint64_t *outputShape,
        const uint64_t *selfStride,
        const uint64_t *otherStride,
        uint64_t selfRowStep,
        uint64_t otherRowStep)
    {
        outputOffset += rowCount * runLength;
        selfOffset += rowCount * selfRowStep;
        otherOffset += rowCount * otherRowStep;

        // outerAxis 不存在时 runCount=1，正常调度不会请求下一 chunk。
        // 保留防御分支，避免用哨兵下标访问 coordinates。
        if (periodAxis >= GREATER_MAX_DIMS) {
            return;
        }

        coordinates[periodAxis] += rowCount;
        if (coordinates[periodAxis] < outputShape[periodAxis]) {
            return;
        }

        // 当前 chunk 保证不跨 period，所以这里只会恰好走到行轴末尾。
        // 先回绕行轴，再把进位逐级传播到更高维；size-1 维会自然继续
        // 进位，stride=0 的广播维不会改变对应输入地址。
        coordinates[periodAxis] = 0;
        selfOffset -= outputShape[periodAxis] * selfRowStep;
        otherOffset -= outputShape[periodAxis] * otherRowStep;
        for (uint32_t dimension = periodAxis; dimension > 0; --dimension) {
            const uint32_t index = dimension - 1;
            const uint64_t nextCoordinate = coordinates[index] + 1;
            if (nextCoordinate < outputShape[index]) {
                coordinates[index] = nextCoordinate;
                selfOffset += selfStride[index];
                otherOffset += otherStride[index];
                return;
            }

            selfOffset -= coordinates[index] * selfStride[index];
            otherOffset -= coordinates[index] * otherStride[index];
            coordinates[index] = 0;
        }
    }

    uint64_t outputOffset = 0;
    uint64_t selfOffset = 0;
    uint64_t otherOffset = 0;
    uint64_t coordinates[GREATER_MAX_DIMS] = {};
};

struct InnerRunScheduler {
    __aicore__ static inline RowRange CoreRows(uint64_t rowCount)
    {
        const uint64_t blockIndex =
            static_cast<uint64_t>(AscendC::GetBlockIdx());
        const uint64_t blockCount =
            static_cast<uint64_t>(AscendC::GetBlockNum());
        const uint64_t rowsPerBlock = rowCount / blockCount;
        const uint64_t extraRows = rowCount % blockCount;
        const uint64_t begin =
            blockIndex * rowsPerBlock +
            (blockIndex < extraRows ? blockIndex : extraRows);
        const uint64_t rows =
            rowsPerBlock + static_cast<uint64_t>(blockIndex < extraRows);
        return {begin, begin + rows};
    }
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
    QueueConfiguration<InnerRunPipeline::NONE>::SELF_DEPTH == SINGLE_BUFFER &&
    QueueConfiguration<InnerRunPipeline::NONE>::OTHER_DEPTH == SINGLE_BUFFER &&
    QueueConfiguration<InnerRunPipeline::NONE>::OUTPUT_DEPTH == SINGLE_BUFFER,
    "key 0-9 must use single-buffer queues");
static_assert(
    QueueConfiguration<InnerRunPipeline::REUSED_SELF>::SELF_DEPTH ==
        SINGLE_BUFFER &&
    QueueConfiguration<InnerRunPipeline::REUSED_SELF>::OTHER_DEPTH ==
        DOUBLE_BUFFER &&
    QueueConfiguration<InnerRunPipeline::REUSED_SELF>::OUTPUT_DEPTH ==
        DOUBLE_BUFFER,
    "reused-self pipeline must double-buffer other and output");
static_assert(
    QueueConfiguration<InnerRunPipeline::REUSED_OTHER>::SELF_DEPTH ==
        DOUBLE_BUFFER &&
    QueueConfiguration<InnerRunPipeline::REUSED_OTHER>::OTHER_DEPTH ==
        SINGLE_BUFFER &&
    QueueConfiguration<InnerRunPipeline::REUSED_OTHER>::OUTPUT_DEPTH ==
        DOUBLE_BUFFER,
    "reused-other pipeline must double-buffer self and output");

__aicore__ inline uint32_t AlignUp(uint32_t value, uint32_t alignment);

// MTE3 owner：唯一持有 VECOUT queue 和输出 GM。Kernel 只决定何时写出，
// 这里统一维护 DeQue -> DMA -> FreeTensor 的生命周期。
template <uint32_t QueueDepth>
class OutputTransport {
public:
    __aicore__ inline void Init(
        AscendC::TPipe &pipe,
        GM_ADDR output,
        uint64_t totalLength,
        uint32_t tileLength,
        uint32_t batchRows)
    {
        this->tileLength = tileLength;
        outputGm.SetGlobalBuffer(
            (__gm__ uint8_t *)output, totalLength);
        const uint32_t outputBytes =
            AlignUp(tileLength, UB_ALIGN_BYTES);
        pipe.InitBuffer(
            outputQueue,
            QueueDepth,
            outputBytes * batchRows);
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
        // VECOUT 中每行占 tileLength 字节；GM 中 bool 行紧密排列。
        // srcStride 的单位是 32B block，blockLen 仍是实际输出字节数。
        AscendC::LocalTensor<uint8_t> outputLocal =
            outputQueue.template DeQue<uint8_t>();
        const uint32_t paddedRowBytes =
            AlignUp(validLength, UB_ALIGN_BYTES);
        const uint32_t sourceGapBlocks =
            (tileLength - paddedRowBytes) / UB_ALIGN_BYTES;
        AscendC::DataCopyExtParams copyParams{
            static_cast<uint16_t>(rowCount),
            validLength,
            sourceGapBlocks,
            0,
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
class InputTransport {
public:
    __aicore__ inline void Init(
        AscendC::TPipe &pipe,
        GM_ADDR self,
        GM_ADDR other,
        uint64_t selfLength,
        uint64_t otherLength,
        uint32_t tileLength,
        uint32_t selfBatchRows,
        uint32_t otherBatchRows,
        bool initializeSelfQueue,
        bool initializeOtherQueue)
    {
        this->selfLength = selfLength;
        this->otherLength = otherLength;
        this->tileLength = tileLength;
        selfGm.SetGlobalBuffer((__gm__ T *)self, selfLength);
        otherGm.SetGlobalBuffer((__gm__ T *)other, otherLength);

        const uint32_t inputBytes = tileLength * sizeof(T);
        if (initializeSelfQueue) {
            pipe.InitBuffer(
                selfQueue,
                SelfQueueDepth,
                inputBytes * selfBatchRows);
        }
        if (initializeOtherQueue) {
            pipe.InitBuffer(
                otherQueue,
                OtherQueueDepth,
                inputBytes * otherBatchRows);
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
        AscendC::LocalTensor<T> selfLocal = Alloc<OperandSide::SELF>();
        AscendC::LocalTensor<T> otherLocal = Alloc<OperandSide::OTHER>();
        AscendC::DataCopy(selfLocal, selfGm[offset], length);
        AscendC::DataCopy(otherLocal, otherGm[offset], length);
        EnQue<OperandSide::SELF>(selfLocal);
        EnQue<OperandSide::OTHER>(otherLocal);
    }

    __aicore__ inline void LoadPair(
        uint64_t offset,
        uint32_t validLength)
    {
        AscendC::LocalTensor<T> selfLocal = Alloc<OperandSide::SELF>();
        AscendC::LocalTensor<T> otherLocal = Alloc<OperandSide::OTHER>();
        AscendC::DataCopyExtParams copyParams{
            1,
            // blockLen 以字节计；offset/validLength 仍以元素计。
            validLength * static_cast<uint32_t>(sizeof(T)),
            0,
            0,
            0,
        };
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        AscendC::DataCopyPad(selfLocal, selfGm[offset], copyParams, padParams);
        AscendC::DataCopyPad(otherLocal, otherGm[offset], copyParams, padParams);
        EnQue<OperandSide::SELF>(selfLocal);
        EnQue<OperandSide::OTHER>(otherLocal);
    }

    template <OperandSide ScalarSide>
    __aicore__ inline void LoadScalarPair(
        uint64_t offset,
        uint32_t validLength)
    {
        AscendC::LocalTensor<T> selfLocal = Alloc<OperandSide::SELF>();
        AscendC::LocalTensor<T> otherLocal = Alloc<OperandSide::OTHER>();
        AscendC::DataCopyExtParams copyParams{
            1,
            validLength * static_cast<uint32_t>(sizeof(T)),
            0,
            0,
            0,
        };
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        if constexpr (ScalarSide == OperandSide::SELF) {
            FillBroadcastScalar(selfLocal, Value<OperandSide::SELF>(0));
            AscendC::DataCopyPad(
                otherLocal, otherGm[offset], copyParams, padParams);
        } else {
            AscendC::DataCopyPad(
                selfLocal, selfGm[offset], copyParams, padParams);
            FillBroadcastScalar(otherLocal, Value<OperandSide::OTHER>(0));
        }
        EnQue<OperandSide::SELF>(selfLocal);
        EnQue<OperandSide::OTHER>(otherLocal);
    }

    template <OperandSide RepeatSide>
    __aicore__ inline void LoadFlatRepeatPair(
        uint64_t offset,
        uint32_t validLength)
    {
        AscendC::LocalTensor<T> selfLocal = Alloc<OperandSide::SELF>();
        AscendC::LocalTensor<T> otherLocal = Alloc<OperandSide::OTHER>();
        AscendC::DataCopyExtParams copyParams{
            1,
            validLength * static_cast<uint32_t>(sizeof(T)),
            0,
            0,
            0,
        };
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        if constexpr (RepeatSide == OperandSide::SELF) {
            CopyFlatRepeat(
                selfLocal, selfGm, offset, validLength, selfLength);
            AscendC::DataCopyPad(
                otherLocal, otherGm[offset], copyParams, padParams);
        } else {
            AscendC::DataCopyPad(
                selfLocal, selfGm[offset], copyParams, padParams);
            CopyFlatRepeat(
                otherLocal, otherGm, offset, validLength, otherLength);
        }
        EnQue<OperandSide::SELF>(selfLocal);
        EnQue<OperandSide::OTHER>(otherLocal);
    }

    template <OperandSide RepeatSide>
    __aicore__ inline void LoadUnalignedRepeatPair(
        uint64_t outputOffset,
        uint64_t sourceOffset,
        uint32_t validLength)
    {
        AscendC::LocalTensor<T> selfLocal = Alloc<OperandSide::SELF>();
        AscendC::LocalTensor<T> otherLocal = Alloc<OperandSide::OTHER>();
        AscendC::DataCopyExtParams copyParams{
            1,
            validLength * static_cast<uint32_t>(sizeof(T)),
            0,
            0,
            0,
        };
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        if constexpr (RepeatSide == OperandSide::SELF) {
            AscendC::DataCopyPad(
                selfLocal, selfGm[sourceOffset], copyParams, padParams);
            AscendC::DataCopyPad(
                otherLocal, otherGm[outputOffset], copyParams, padParams);
        } else {
            AscendC::DataCopyPad(
                selfLocal, selfGm[outputOffset], copyParams, padParams);
            AscendC::DataCopyPad(
                otherLocal, otherGm[sourceOffset], copyParams, padParams);
        }
        EnQue<OperandSide::SELF>(selfLocal);
        EnQue<OperandSide::OTHER>(otherLocal);
    }

    __aicore__ inline void LoadGeneralBroadcastPair(
        uint64_t offset,
        uint32_t validLength,
        uint32_t rank,
        const uint64_t *outputShape,
        const uint64_t *selfStride,
        const uint64_t *otherStride)
    {
        AscendC::LocalTensor<T> selfLocal = Alloc<OperandSide::SELF>();
        AscendC::LocalTensor<T> otherLocal = Alloc<OperandSide::OTHER>();
        for (uint32_t i = 0; i < tileLength; ++i) {
            if (i < validLength) {
                // GENERAL 的逐元素 ND offset 是正确性 fallback，也是当前
                // 已知 Scalar 热点；本轮只迁移所有权，不改变寻址算法。
                const uint64_t outputOffset = offset + i;
                selfLocal.SetValue(
                    i,
                    selfGm.GetValue(DenseBroadcastAddressing::Offset(
                        outputOffset, rank, outputShape, selfStride)));
                otherLocal.SetValue(
                    i,
                    otherGm.GetValue(DenseBroadcastAddressing::Offset(
                        outputOffset, rank, outputShape, otherStride)));
            } else {
                selfLocal.SetValue(i, static_cast<T>(0));
                otherLocal.SetValue(i, static_cast<T>(0));
            }
        }
        EnQue<OperandSide::SELF>(selfLocal);
        EnQue<OperandSide::OTHER>(otherLocal);
    }

    template <OperandSide Side>
    __aicore__ inline AscendC::LocalTensor<T> AllocInnerRun(
        uint64_t runBase,
        uint64_t segmentOffset,
        uint32_t validLength,
        uint32_t mode)
    {
        AscendC::LocalTensor<T> local = Alloc<Side>();
        AscendC::DataCopyExtParams copyParams{
            1,
            validLength * static_cast<uint32_t>(sizeof(T)),
            0,
            0,
            0,
        };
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

private:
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
            AscendC::DataCopyExtParams copyParams{
                1,
                copyLength * static_cast<uint32_t>(sizeof(T)),
                0,
                0,
                0,
            };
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
        uint32_t tileLength)
    {
        if constexpr (!Policy::USE_EXACT_SCALAR) {
            // Vector Compare 产生 packed bit mask；Select 展开为 half 0/1，
            // 最后 Cast 成 uint8/bool。三块临时区仍与重构前完全相同。
            const uint32_t maskBytes =
                AlignUp((tileLength + 7U) / 8U, UB_ALIGN_BYTES);
            const uint32_t selectBytes = tileLength * sizeof(half);
            pipe.InitBuffer(maskBuffer, maskBytes);
            pipe.InitBuffer(onesBuffer, selectBytes);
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
            // tileLength=4096 时，该精确 INT32 路径连同 queues/common
            // 临时区约占 126KiB；三个 scratch 仍按阶段复用。
            const uint32_t maskBytes =
                AlignUp((tileLength + 7U) / 8U, UB_ALIGN_BYTES);
            const uint32_t int32Bytes = tileLength * sizeof(int32_t);
            const uint32_t halfBytes = tileLength * sizeof(half);
            pipe.InitBuffer(int32NonNegativeAMaskBuffer, maskBytes);
            pipe.InitBuffer(int32ZeroDiffMaskBuffer, maskBytes);
            pipe.InitBuffer(int32NonNegativeDiffMaskBuffer, maskBytes);
            pipe.InitBuffer(int32Scratch0Buffer, int32Bytes);
            pipe.InitBuffer(int32Scratch1Buffer, int32Bytes);
            pipe.InitBuffer(int32Scratch2Buffer, int32Bytes);
            pipe.InitBuffer(int32ZeroHalfBuffer, halfBytes);
            pipe.InitBuffer(int32SameSignResultBuffer, halfBytes);
            pipe.InitBuffer(int32FinalResultBuffer, halfBytes);
            AscendC::Duplicate(
                int32ZeroHalfBuffer.Get<half>(),
                static_cast<half>(0),
                tileLength);
        }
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
};

template <typename T, InnerRunPipeline Pipeline = InnerRunPipeline::NONE>
class KernelGreater {
    using Queues = QueueConfiguration<Pipeline>;

public:
    template <KernelMetadata Metadata>
    __aicore__ inline void Init(
        GM_ADDR self,
        GM_ADDR other,
        GM_ADDR output,
        const GreaterTilingData &tiling)
    {
        // Policy 决定三类计算路径：原类型直接 Compare、先 Cast 后 Compare，
        // 或 int32 的精确 Vector 比较。Host 仍然使用同一个 kernel 入口。
        using Policy = ComparePolicy<T>;

        this->tileLength = tiling.tileLength;
        this->innerRunBatchRowCount = 1;
        if constexpr (Metadata == KernelMetadata::INNER_RUN) {
            if constexpr (Pipeline != InnerRunPipeline::NONE) {
                this->innerRunBatchRowCount = tiling.innerRunBatchRowCount;
            } else if constexpr (Policy::USE_COMPARE_SCALAR) {
                if (TILING_KEY_IS(9)) {
                    this->innerRunBatchRowCount =
                        tiling.innerRunBatchRowCount;
                }
            }
        }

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

        // 输入 tile 按 T 的字节数占用 UB；bool 输出在 GM/UB 中按 uint8_t
        // 存放，所以每个输出元素占 1 字节，并向上补齐到 32B。
        // Host 分别计算 scalar batch 和 pipeline period tile 的 UB 上限；
        // 后者包含一个复用输入 row、两个变化输入 batch、两个输出 batch
        // 及单份 Vector 临时区。目标编译器的 UB 报告仍是最终依据。
        bool initializeSelfQueue = true;
        bool initializeOtherQueue = true;
        if constexpr (Policy::USE_COMPARE_SCALAR) {
            if (TILING_KEY_IS(2) ||
                (TILING_KEY_IS(9) &&
                tiling.selfInnerRunMode == INNER_RUN_SCALAR &&
                tiling.otherInnerRunMode == INNER_RUN_CONTIGUOUS)) {
                initializeSelfQueue = false;
            } else if (TILING_KEY_IS(3) ||
                       (TILING_KEY_IS(9) &&
                       tiling.selfInnerRunMode == INNER_RUN_CONTIGUOUS &&
                       tiling.otherInnerRunMode == INNER_RUN_SCALAR)) {
                initializeOtherQueue = false;
            }
        }
        uint32_t selfBatchRows = 1;
        uint32_t otherBatchRows = 1;
        if constexpr (Pipeline == InnerRunPipeline::REUSED_SELF) {
            otherBatchRows = this->innerRunBatchRowCount;
        } else if constexpr (
            Pipeline == InnerRunPipeline::REUSED_OTHER) {
            selfBatchRows = this->innerRunBatchRowCount;
        }
        inputTransport.Init(
            pipe,
            self,
            other,
            tiling.selfLength,
            tiling.otherLength,
            tiling.tileLength,
            selfBatchRows,
            otherBatchRows,
            initializeSelfQueue,
            initializeOtherQueue);
        outputTransport.Init(
            pipe,
            output,
            tiling.totalLength,
            tiling.tileLength,
            this->innerRunBatchRowCount);

        // Vector 临时区由不依赖 pipeline queue depth 的组件统一管理；
        // InitBuffer 调用顺序仍在三条 queue 之后。
        compute.Init(pipe, tiling.tileLength);

        if constexpr (Metadata == KernelMetadata::BROADCAST ||
                      Metadata == KernelMetadata::INNER_RUN) {
            LoadBroadcastMetadata(tiling);
        }
        if constexpr (Metadata == KernelMetadata::INNER_RUN) {
            LoadInnerRunMetadata(tiling);
        }
    }

    __aicore__ inline void Process()
    {
        // 同 shape 的通用多 tile 路径。validLength 是本轮真实元素数，
        // tileLength 是 UB/Vector 对齐长度；最后一轮通常二者不同。
        uint64_t offset = blockOffset;
        const uint64_t blockEnd = blockOffset + coreLength;
        while (offset < blockEnd) {
            const uint64_t remaining = blockEnd - offset;
            const uint32_t validLength = remaining < tileLength
                ? static_cast<uint32_t>(remaining)
                : tileLength;

            inputTransport.LoadPair(offset, validLength);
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
        using Policy = ComparePolicy<T>;
        if constexpr (Policy::USE_COMPARE_SCALAR) {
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
        uint64_t offset = blockOffset;
        const uint64_t blockEnd = blockOffset + coreLength;
        while (offset < blockEnd) {
            const uint64_t remaining = blockEnd - offset;
            const uint32_t validLength = remaining < tileLength
                ? static_cast<uint32_t>(remaining)
                : tileLength;

            inputTransport.template LoadScalarPair<ScalarSide>(
                offset, validLength);
            Compute();
            outputTransport.Copy(offset, validLength);
            offset += validLength;
        }
    }

    __aicore__ inline void ProcessGeneralBroadcast()
    {
        // 任意合法广播的正确性保底路径。当前地址生成在 Scalar 上逐元素
        // 进行，功能通用但开销较高，后续应继续拆分行/列等连续 pattern。
        uint64_t offset = blockOffset;
        const uint64_t blockEnd = blockOffset + coreLength;
        while (offset < blockEnd) {
            const uint64_t remaining = blockEnd - offset;
            const uint32_t validLength = remaining < tileLength
                ? static_cast<uint32_t>(remaining)
                : tileLength;

            inputTransport.LoadGeneralBroadcastPair(
                offset,
                validLength,
                rank,
                outputShape,
                selfStride,
                otherStride);
            Compute();
            outputTransport.Copy(offset, validLength);
            offset += validLength;
        }
    }

    __aicore__ inline void ProcessInnerRunBroadcast()
    {
        // 第一层只做 quotient/remainder 分核；第二层只保护 period 边界。
        // segment 策略由 ProcessInnerRunSegment 的单一路由点决定。
        RowRange coreRows = InnerRunScheduler::CoreRows(innerRunRowCount);

        // 每核起点做一次联合 ND 坐标解码；稳态 chunk 循环不再做除法或
        // 取模。这里的“稳态无除法”不包含上面的 CoreRows 分工和这次
        // 坐标初始化。
        InnerRunBroadcastCursor cursor;
        cursor.Init(
            coreRows.begin * innerRunLength,
            rank,
            outputShape,
            selfStride,
            otherStride);

        while (coreRows.begin < coreRows.end) {
            const uint64_t remainingCoreRows = coreRows.end - coreRows.begin;
            const uint64_t rowInPeriod =
                cursor.RowInPeriod(innerRunPeriodAxis);
            const uint64_t rowsUntilPeriodEnd =
                innerRunPeriodRowCount - rowInPeriod;
            const uint64_t periodChunkRowCount =
                remainingCoreRows < rowsUntilPeriodEnd
                ? remainingCoreRows
                : rowsUntilPeriodEnd;

            ProcessInnerRunPeriodChunk(
                cursor.selfOffset, cursor.otherOffset, cursor.outputOffset,
                periodChunkRowCount);

            coreRows.begin += periodChunkRowCount;
            if (coreRows.begin < coreRows.end) {
                cursor.AdvanceRows(
                    periodChunkRowCount,
                    innerRunLength,
                    innerRunPeriodAxis,
                    outputShape,
                    selfStride,
                    otherStride,
                    selfPeriodRowStep,
                    otherPeriodRowStep);
            }
        }
    }

    __aicore__ inline void ProcessInnerRunPeriodChunk(
        uint64_t selfBase,
        uint64_t otherBase,
        uint64_t outputOffset,
        uint64_t periodChunkRowCount)
    {
        // chunk 左上角不再反解 ND 地址；调用方已用 N-D 游标维护好。
        // 这里直接使用 selfBase/otherBase 作为 GM 基址。

        for (uint32_t segmentIndex = 0;
             segmentIndex < innerRunSegmentCount;
             ++segmentIndex) {
            ProcessInnerRunSegment(
                selfBase,
                otherBase,
                outputOffset,
                periodChunkRowCount,
                segmentIndex);
        }
    }

    __aicore__ inline void ProcessInnerRunSegment(
        uint64_t groupSelfBase,
        uint64_t groupOtherBase,
        uint64_t groupOutputOffset,
        uint64_t rowCount,
        uint32_t segmentIndex)
    {
        const uint64_t segmentOffset =
            static_cast<uint64_t>(segmentIndex) * tileLength;
        const uint64_t remainingInRun = innerRunLength - segmentOffset;
        const uint32_t validLength = remainingInRun < tileLength
            ? static_cast<uint32_t>(remainingInRun)
            : tileLength;
        const uint64_t segmentOutputOffset =
            groupOutputOffset + segmentOffset;

        // key 10/11 的 Host 契约已经把 pipeline side 固定为唯一复用侧。
        // 编译期直接进入对应 executor，避免为两个特化实例化无关 fallback。
        if constexpr (Pipeline == InnerRunPipeline::REUSED_SELF) {
            if (rowCount > 1) {
                ProcessPipelinedReusedInnerRunSegment<OperandSide::SELF>(
                    groupSelfBase,
                    groupOtherBase,
                    segmentOutputOffset,
                    rowCount,
                    segmentOffset,
                    validLength);
            } else {
                ProcessPerRowInnerRunSegment(
                    groupSelfBase,
                    groupOtherBase,
                    segmentOutputOffset,
                    rowCount,
                    segmentOffset,
                    validLength);
            }
        } else if constexpr (
            Pipeline == InnerRunPipeline::REUSED_OTHER) {
            if (rowCount > 1) {
                ProcessPipelinedReusedInnerRunSegment<OperandSide::OTHER>(
                    groupSelfBase,
                    groupOtherBase,
                    segmentOutputOffset,
                    rowCount,
                    segmentOffset,
                    validLength);
            } else {
                ProcessPerRowInnerRunSegment(
                    groupSelfBase,
                    groupOtherBase,
                    segmentOutputOffset,
                    rowCount,
                    segmentOffset,
                    validLength);
            }
        } else {
            // CompareScalar 只对支持它的 dtype 实例化。仅在运行时保证
            // BF16/INT8/INT32 不会选择 scalar strategy 还不够：C++ 仍会
            // 实例化 switch 的所有叶子，并让 Bisheng 看到非法的
            // CompareScalar<T>。因此 dtype gate 必须位于调用点外层。
            using Policy = ComparePolicy<T>;
            if constexpr (Policy::USE_COMPARE_SCALAR) {
                if (selfInnerRunMode == INNER_RUN_SCALAR &&
                    otherInnerRunMode == INNER_RUN_CONTIGUOUS) {
                    ProcessScalarInnerRunSegment<OperandSide::SELF>(
                        groupSelfBase,
                        groupOtherBase,
                        segmentOutputOffset,
                        rowCount,
                        segmentOffset,
                        validLength);
                    return;
                }
                if (selfInnerRunMode == INNER_RUN_CONTIGUOUS &&
                    otherInnerRunMode == INNER_RUN_SCALAR) {
                    ProcessScalarInnerRunSegment<OperandSide::OTHER>(
                        groupSelfBase,
                        groupOtherBase,
                        segmentOutputOffset,
                        rowCount,
                        segmentOffset,
                        validLength);
                    return;
                }
            }
            ProcessMaterializedInnerRunSegment(
                groupSelfBase,
                groupOtherBase,
                segmentOutputOffset,
                rowCount,
                segmentOffset,
                validLength);
        }
    }

    __aicore__ inline void ProcessMaterializedInnerRunSegment(
        uint64_t selfRunBase,
        uint64_t otherRunBase,
        uint64_t segmentOutputOffset,
        uint64_t rowCount,
        uint64_t segmentOffset,
        uint32_t validLength)
    {
        if (selfPeriodRowStep == 0 && rowCount > 1) {
            ProcessReusedInnerRunSegment<OperandSide::SELF>(
                selfRunBase,
                otherRunBase,
                segmentOutputOffset,
                rowCount,
                segmentOffset,
                validLength);
            return;
        }
        if (otherPeriodRowStep == 0 && rowCount > 1) {
            ProcessReusedInnerRunSegment<OperandSide::OTHER>(
                selfRunBase,
                otherRunBase,
                segmentOutputOffset,
                rowCount,
                segmentOffset,
                validLength);
            return;
        }
        ProcessPerRowInnerRunSegment(
            selfRunBase,
            otherRunBase,
            segmentOutputOffset,
            rowCount,
            segmentOffset,
            validLength);
    }

    template <OperandSide ReusedSide>
    __aicore__ inline void ProcessReusedInnerRunSegment(
        uint64_t selfRunBase,
        uint64_t otherRunBase,
        uint64_t segmentOutputOffset,
        uint64_t rowCount,
        uint64_t segmentOffset,
        uint32_t validLength)
    {
        constexpr OperandSide ChangingSide = OPPOSITE_SIDE<ReusedSide>;
        const uint64_t reusedBase = SelectOperandValue<ReusedSide>(
            selfRunBase, otherRunBase);
        uint64_t changingBase = SelectOperandValue<ChangingSide>(
            selfRunBase, otherRunBase);

        AscendC::LocalTensor<T> reusedProduced =
            inputTransport.template AllocInnerRun<ReusedSide>(
                reusedBase,
                segmentOffset,
                validLength,
                InputInnerRunMode<ReusedSide>());
        inputTransport.template EnQue<ReusedSide>(reusedProduced);
        AscendC::LocalTensor<T> reusedLocal =
            inputTransport.template DeQue<ReusedSide>();
        uint64_t rowOutputOffset = segmentOutputOffset;
        for (uint64_t row = 0; row < rowCount; ++row) {
            AscendC::LocalTensor<T> changingProduced =
                inputTransport.template AllocInnerRun<ChangingSide>(
                    changingBase,
                    segmentOffset,
                    validLength,
                    InputInnerRunMode<ChangingSide>());
            inputTransport.template EnQue<ChangingSide>(changingProduced);
            AscendC::LocalTensor<T> changingLocal =
                inputTransport.template DeQue<ChangingSide>();
            ComputeInnerRunRowOrdered<ReusedSide>(
                reusedLocal,
                changingLocal,
                rowOutputOffset,
                validLength);
            inputTransport.template Free<ChangingSide>(changingLocal);
            changingBase += InputPeriodRowStep<ChangingSide>();
            rowOutputOffset += innerRunLength;
        }
        inputTransport.template Free<ReusedSide>(reusedLocal);
    }

    template <OperandSide ReusedSide>
    __aicore__ inline void ProcessPipelinedReusedInnerRunSegment(
        uint64_t selfRunBase,
        uint64_t otherRunBase,
        uint64_t segmentOutputOffset,
        uint64_t rowCount,
        uint64_t segmentOffset,
        uint32_t validLength)
    {
        if (innerRunBatchRowCount > 1) {
            ProcessPipelinedReusedInnerRunPeriodTiles<ReusedSide>(
                selfRunBase,
                otherRunBase,
                segmentOutputOffset,
                rowCount,
                segmentOffset,
                validLength);
            return;
        }
        ProcessPipelinedReusedInnerRunRows<ReusedSide>(
            selfRunBase,
            otherRunBase,
            segmentOutputOffset,
            rowCount,
            segmentOffset,
            validLength);
    }

    template <OperandSide ReusedSide>
    __aicore__ inline void ProcessPipelinedReusedInnerRunRows(
        uint64_t selfRunBase,
        uint64_t otherRunBase,
        uint64_t segmentOutputOffset,
        uint64_t rowCount,
        uint64_t segmentOffset,
        uint32_t validLength)
    {
        // key 10/11 共用这一实现：复用侧常驻单 slot，变化侧和 output
        // 使用 ping-pong slot。先预取 row 0，再在计算当前行前发出下一行
        // MTE2。batchRows=1 的 A/B 基线保留这条原始 row executor。
        constexpr OperandSide ChangingSide = OPPOSITE_SIDE<ReusedSide>;
        const uint64_t reusedBase = SelectOperandValue<ReusedSide>(
            selfRunBase, otherRunBase);
        uint64_t changingBase = SelectOperandValue<ChangingSide>(
            selfRunBase, otherRunBase);

        AscendC::LocalTensor<T> reusedProduced =
            inputTransport.template AllocInnerRun<ReusedSide>(
                reusedBase,
                segmentOffset,
                validLength,
                InputInnerRunMode<ReusedSide>());
        inputTransport.template EnQue<ReusedSide>(reusedProduced);
        AscendC::LocalTensor<T> reusedLocal =
            inputTransport.template DeQue<ReusedSide>();

        AscendC::LocalTensor<T> firstChangingProduced =
            inputTransport.template AllocInnerRun<ChangingSide>(
                changingBase,
                segmentOffset,
                validLength,
                InputInnerRunMode<ChangingSide>());
        inputTransport.template EnQue<ChangingSide>(
            firstChangingProduced);
        changingBase += InputPeriodRowStep<ChangingSide>();

        const uint32_t computeLength = AlignUp(
            validLength, ComputeAlignmentElements<T>());
        uint64_t outputOffset = segmentOutputOffset;
        for (uint64_t row = 0; row < rowCount; ++row) {
            if (row + 1 < rowCount) {
                AscendC::LocalTensor<T> nextChangingProduced =
                    inputTransport.template AllocInnerRun<ChangingSide>(
                        changingBase,
                        segmentOffset,
                        validLength,
                        InputInnerRunMode<ChangingSide>());
                inputTransport.template EnQue<ChangingSide>(
                    nextChangingProduced);
                changingBase += InputPeriodRowStep<ChangingSide>();
            }

            AscendC::LocalTensor<T> changingLocal =
                inputTransport.template DeQue<ChangingSide>();
            ComputeLoadedInputsOrdered<ReusedSide>(
                reusedLocal, changingLocal, computeLength);
            inputTransport.template Free<ChangingSide>(changingLocal);
            outputTransport.Copy(outputOffset, validLength);
            outputOffset += innerRunLength;
        }
        inputTransport.template Free<ReusedSide>(reusedLocal);
    }

    template <OperandSide ReusedSide>
    __aicore__ inline void ProcessPipelinedReusedInnerRunPeriodTiles(
        uint64_t selfRunBase,
        uint64_t otherRunBase,
        uint64_t segmentOutputOffset,
        uint64_t rowCount,
        uint64_t segmentOffset,
        uint32_t validLength)
    {
        // 一个 period tile 是当前 period chunk 内最多 batchRowCount 个
        // logical row。变化输入由一条二维 MTE2 搬进带 tileLength pitch
        // 的 UB slot；多行 Vector 结果写入同一个 VECOUT slot，再由一条
        // 二维 MTE3 紧凑写回 GM。调用方已经切开 core/period 边界，因而
        // executor 只需做加法推进，绝不会让 tile 跨到下一 period。
        constexpr OperandSide ChangingSide = OPPOSITE_SIDE<ReusedSide>;
        const uint64_t reusedBase = SelectOperandValue<ReusedSide>(
            selfRunBase, otherRunBase);
        uint64_t changingBase = SelectOperandValue<ChangingSide>(
            selfRunBase, otherRunBase);
        const uint64_t changingRowStep =
            InputPeriodRowStep<ChangingSide>();

        AscendC::LocalTensor<T> reusedProduced =
            inputTransport.template AllocInnerRun<ReusedSide>(
                reusedBase,
                segmentOffset,
                validLength,
                InputInnerRunMode<ReusedSide>());
        inputTransport.template EnQue<ReusedSide>(reusedProduced);
        AscendC::LocalTensor<T> reusedLocal =
            inputTransport.template DeQue<ReusedSide>();

        uint64_t completedRows = 0;
        uint32_t currentRows = static_cast<uint32_t>(
            rowCount < innerRunBatchRowCount
                ? rowCount
                : innerRunBatchRowCount);
        AscendC::LocalTensor<T> firstChangingProduced =
            inputTransport.template AllocInnerRunRows<ChangingSide>(
                changingBase,
                segmentOffset,
                currentRows,
                changingRowStep,
                validLength);
        inputTransport.template EnQue<ChangingSide>(
            firstChangingProduced);
        changingBase +=
            static_cast<uint64_t>(currentRows) * changingRowStep;

        const uint32_t computeLength = AlignUp(
            validLength, ComputeAlignmentElements<T>());
        while (completedRows < rowCount) {
            const uint64_t rowsAfterCurrent =
                rowCount - completedRows - currentRows;
            uint32_t nextRows = 0;
            if (rowsAfterCurrent > 0) {
                nextRows = static_cast<uint32_t>(
                    rowsAfterCurrent < innerRunBatchRowCount
                        ? rowsAfterCurrent
                        : innerRunBatchRowCount);
                AscendC::LocalTensor<T> nextChangingProduced =
                    inputTransport.template AllocInnerRunRows<ChangingSide>(
                        changingBase,
                        segmentOffset,
                        nextRows,
                        changingRowStep,
                        validLength);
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
                segmentOutputOffset + completedRows * innerRunLength,
                currentRows,
                validLength);

            completedRows += currentRows;
            currentRows = nextRows;
        }
        inputTransport.template Free<ReusedSide>(reusedLocal);
    }

    __aicore__ inline void ProcessPerRowInnerRunSegment(
        uint64_t selfRunBase,
        uint64_t otherRunBase,
        uint64_t segmentOutputOffset,
        uint64_t rowCount,
        uint64_t segmentOffset,
        uint32_t validLength)
    {
        uint64_t rowOutputOffset = segmentOutputOffset;
        for (uint64_t row = 0; row < rowCount; ++row) {
            AscendC::LocalTensor<T> selfProduced =
                inputTransport.template AllocInnerRun<OperandSide::SELF>(
                    selfRunBase,
                    segmentOffset,
                    validLength,
                    selfInnerRunMode);
            AscendC::LocalTensor<T> otherProduced =
                inputTransport.template AllocInnerRun<OperandSide::OTHER>(
                    otherRunBase,
                    segmentOffset,
                    validLength,
                    otherInnerRunMode);
            inputTransport.template EnQue<OperandSide::SELF>(selfProduced);
            inputTransport.template EnQue<OperandSide::OTHER>(otherProduced);
            AscendC::LocalTensor<T> selfLocal =
                inputTransport.template DeQue<OperandSide::SELF>();
            AscendC::LocalTensor<T> otherLocal =
                inputTransport.template DeQue<OperandSide::OTHER>();
            ComputeInnerRunRow(
                selfLocal,
                otherLocal,
                rowOutputOffset,
                validLength);
            inputTransport.template Free<OperandSide::SELF>(selfLocal);
            inputTransport.template Free<OperandSide::OTHER>(otherLocal);
            selfRunBase += selfPeriodRowStep;
            otherRunBase += otherPeriodRowStep;
            rowOutputOffset += innerRunLength;
        }
    }

    template <OperandSide RepeatSide>
    __aicore__ inline void ProcessFlatRepeat()
    {
        // RepeatSide 是可整块周期重复的连续 tensor，另一侧与输出等长。
        uint64_t offset = blockOffset;
        const uint64_t blockEnd = blockOffset + coreLength;
        while (offset < blockEnd) {
            const uint64_t remaining = blockEnd - offset;
            const uint32_t validLength = remaining < tileLength
                ? static_cast<uint32_t>(remaining)
                : tileLength;

            inputTransport.template LoadFlatRepeatPair<RepeatSide>(
                offset, validLength);
            Compute();
            outputTransport.Copy(offset, validLength);
            offset += validLength;
        }
    }

    template <OperandSide RepeatSide>
    __aicore__ inline void ProcessUnalignedRepeat()
    {
        // RepeatSide 的完整连续块会周期重复，但周期字节数不是 32B
        // 的整数倍。每轮在周期边界前停下，并从 LocalTensor[0] 搬入。
        uint64_t offset = blockOffset;
        const uint64_t blockEnd = blockOffset + coreLength;
        while (offset < blockEnd) {
            const uint64_t period =
                inputTransport.template Length<RepeatSide>();
            const uint64_t sourceOffset = offset % period;
            const uint64_t remainingInPeriod = period - sourceOffset;
            const uint64_t remainingInBlock = blockEnd - offset;
            uint64_t valid = remainingInBlock < remainingInPeriod
                ? remainingInBlock
                : remainingInPeriod;
            if (valid > tileLength) {
                valid = tileLength;
            }
            const uint32_t validLength = static_cast<uint32_t>(valid);

            inputTransport.template LoadUnalignedRepeatPair<RepeatSide>(
                offset, sourceOffset, validLength);
            Compute();
            outputTransport.Copy(offset, validLength);
            offset += validLength;
        }
    }

private:
    __aicore__ inline void LoadBroadcastMetadata(
        const GreaterTilingData &tiling)
    {
        // GENERAL 用完整 ND 元数据逐元素寻址；INNER_RUN 每核初始化一次
        // N-D 游标，并在 period 边界按坐标进位。stride=0 表示广播复用。
        rank = tiling.rank;
        for (uint32_t i = 0; i < GREATER_MAX_DIMS; ++i) {
            outputShape[i] = tiling.outputShape[i];
            selfStride[i] = tiling.selfStride[i];
            otherStride[i] = tiling.otherStride[i];
        }
    }

    __aicore__ inline void LoadInnerRunMetadata(
        const GreaterTilingData &tiling)
    {
        innerRunLength = tiling.innerRunLength;
        innerRunRowCount = tiling.innerRunRowCount;
        innerRunPeriodRowCount = tiling.innerRunPeriodRowCount;
        selfPeriodRowStep = tiling.selfPeriodRowStep;
        otherPeriodRowStep = tiling.otherPeriodRowStep;
        innerRunPeriodAxis = tiling.innerRunPeriodAxis;
        innerRunSegmentCount = tiling.innerRunSegmentCount;
        selfInnerRunMode = tiling.selfInnerRunMode;
        otherInnerRunMode = tiling.otherInnerRunMode;
    }

    template <OperandSide Side>
    __aicore__ inline uint64_t InputPeriodRowStep() const
    {
        if constexpr (Side == OperandSide::SELF) {
            return selfPeriodRowStep;
        }
        return otherPeriodRowStep;
    }

    template <OperandSide Side>
    __aicore__ inline uint32_t InputInnerRunMode() const
    {
        if constexpr (Side == OperandSide::SELF) {
            return selfInnerRunMode;
        }
        return otherInnerRunMode;
    }

    template <OperandSide FirstSide>
    __aicore__ inline void ComputeLoadedInputsOrdered(
        AscendC::LocalTensor<T> firstLocal,
        AscendC::LocalTensor<T> secondLocal,
        uint32_t computeLength)
    {
        if constexpr (FirstSide == OperandSide::SELF) {
            ComputeLoadedInputs(firstLocal, secondLocal, computeLength);
        } else {
            ComputeLoadedInputs(secondLocal, firstLocal, computeLength);
        }
    }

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
        if constexpr (FirstSide == OperandSide::SELF) {
            ComputeInnerRunRow(
                firstLocal, secondLocal, outputOffset, validLength);
        } else {
            ComputeInnerRunRow(
                secondLocal, firstLocal, outputOffset, validLength);
        }
    }

    template <OperandSide ScalarSide>
    __aicore__ inline void ProcessScalarInnerRunSegment(
        uint64_t selfRunBase,
        uint64_t otherRunBase,
        uint64_t outputOffset,
        uint64_t rowCount,
        uint64_t segmentOffset,
        uint32_t validLength)
    {
        constexpr OperandSide ContiguousSide = OPPOSITE_SIDE<ScalarSide>;
        uint64_t scalarBase = SelectOperandValue<ScalarSide>(
            selfRunBase, otherRunBase);
        uint64_t contiguousBase = SelectOperandValue<ContiguousSide>(
            selfRunBase, otherRunBase);
        const uint64_t scalarStep = InputPeriodRowStep<ScalarSide>();
        const uint64_t contiguousStep =
            InputPeriodRowStep<ContiguousSide>();
        const uint32_t computeLength = AlignUp(
            validLength, ComputeAlignmentElements<T>());

        // 连续侧在外层行轴广播时，一个 LocalTensor 可供整个 chunk 复用；
        // 否则每行只更新地址并重新搬入连续输入。
        if (contiguousStep == 0 && rowCount > 1) {
            AscendC::LocalTensor<T> contiguousProduced =
                inputTransport.template AllocInnerRun<ContiguousSide>(
                    contiguousBase,
                    segmentOffset,
                    validLength,
                    INNER_RUN_CONTIGUOUS);
            inputTransport.template EnQue<ContiguousSide>(
                contiguousProduced);
            AscendC::LocalTensor<T> contiguousLocal =
                inputTransport.template DeQue<ContiguousSide>();
            if (CanUseBatchedMte3FastPath(validLength)) {
                ProcessBatchedMte3ScalarRows<ScalarSide>(
                    contiguousLocal,
                    scalarBase,
                    outputOffset,
                    rowCount,
                    scalarStep,
                    computeLength);
                inputTransport.template Free<ContiguousSide>(
                    contiguousLocal);
                return;
            }
            for (uint64_t row = 0; row < rowCount; ++row) {
                const T scalar =
                    inputTransport.template Value<ScalarSide>(scalarBase);
                ComputeLoadedScalar<ScalarSide>(
                    contiguousLocal,
                    scalar,
                    computeLength);
                outputTransport.Copy(outputOffset, validLength);
                scalarBase += scalarStep;
                outputOffset += innerRunLength;
            }
            inputTransport.template Free<ContiguousSide>(contiguousLocal);
            return;
        }

        for (uint64_t row = 0; row < rowCount; ++row) {
            AscendC::LocalTensor<T> contiguousProduced =
                inputTransport.template AllocInnerRun<ContiguousSide>(
                    contiguousBase,
                    segmentOffset,
                    validLength,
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
            outputTransport.Copy(outputOffset, validLength);
            inputTransport.template Free<ContiguousSide>(contiguousLocal);
            scalarBase += scalarStep;
            contiguousBase += contiguousStep;
            outputOffset += innerRunLength;
        }
    }

    __aicore__ inline void ComputeInnerRunRow(
        AscendC::LocalTensor<T> selfLocal,
        AscendC::LocalTensor<T> otherLocal,
        uint64_t outputOffset,
        uint32_t validLength)
    {
        // Vector count 接口按 256B 对齐，但最后一个 segment 不必继续计算
        // 整个 UB tile。比如 FP16 的 3000 个有效元素只计算 3072 个，
        // 而不是旧路径中的 8192 个。
        const uint32_t computeLength = AlignUp(
            validLength, ComputeAlignmentElements<T>());
        ComputeLoadedInputs(selfLocal, otherLocal, computeLength);
        outputTransport.Copy(outputOffset, validLength);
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
        ComputeLoadedScalarTo<ScalarSide>(
            contiguousLocal, scalar, outputLocal, computeLength);
        outputTransport.EnQue(outputLocal);
    }

    template <OperandSide ScalarSide>
    __aicore__ inline void ComputeLoadedScalarTo(
        AscendC::LocalTensor<T> contiguousLocal,
        T scalar,
        AscendC::LocalTensor<uint8_t> outputLocal,
        uint32_t computeLength)
    {
        compute.template CompareScalar<ScalarSide>(
            contiguousLocal, scalar, outputLocal, computeLength);
    }

    __aicore__ inline bool CanUseBatchedMte3FastPath(
        uint32_t validLength)
    {
        // Host 只会为 FP16/FP32、单 segment、可跨行复用连续输入的
        // scalar-contiguous pattern 设置 batchRowCount > 1。Device 再次
        // 检查 segment/长度边界；失败时调用方继续执行逐行 MTE3。
        return innerRunBatchRowCount > 1 &&
            innerRunSegmentCount == 1 && validLength == innerRunLength;
    }


    template <OperandSide ScalarSide>
    __aicore__ inline void ProcessBatchedMte3ScalarRows(
        AscendC::LocalTensor<T> contiguousLocal,
        uint64_t scalarOffset,
        uint64_t outputOffset,
        uint64_t rowCount,
        uint64_t scalarStep,
        uint32_t computeLength)
    {
        // 将多行结果写入同一个 VECOUT tensor 的对齐 row slot，最后由
        // 一条二维 DataCopyPad 搬回连续 GM。对于 N=3000，UB row pitch
        // 是 3072B。DataCopyPad 会把 3000B 的 block 自动读到 3008B，
        // MTE3 再用 srcStride 跳过 UB 行距中剩余的 64B。
        uint64_t completedRows = 0;
        while (completedRows < rowCount) {
            const uint64_t remainingRows = rowCount - completedRows;
            const uint32_t batchRows = static_cast<uint32_t>(
                remainingRows < innerRunBatchRowCount
                    ? remainingRows
                    : innerRunBatchRowCount);
            AscendC::LocalTensor<uint8_t> outputLocal =
                outputTransport.Alloc();
            for (uint32_t row = 0; row < batchRows; ++row) {
                const T scalar =
                    inputTransport.template Value<ScalarSide>(scalarOffset);
                ComputeLoadedScalarTo<ScalarSide>(
                    contiguousLocal,
                    scalar,
                    outputLocal[row * tileLength],
                    computeLength);
                scalarOffset += scalarStep;
            }
            outputTransport.EnQue(outputLocal);
            outputTransport.CopyRows(
                outputOffset,
                batchRows,
                static_cast<uint32_t>(innerRunLength));
            outputOffset +=
                static_cast<uint64_t>(batchRows) * innerRunLength;
            completedRows += batchRows;
        }
    }

private:
    // KernelGreater 只保留 metadata 与执行编排；MTE2、Vector、MTE3
    // 分别由三个拥有自身资源的组件管理。
    AscendC::TPipe pipe;
    InputTransport<T, Queues::SELF_DEPTH, Queues::OTHER_DEPTH>
        inputTransport;
    GreaterCompute<T> compute;
    OutputTransport<Queues::OUTPUT_DEPTH> outputTransport;
    uint64_t blockOffset = 0;
    uint64_t coreLength = 0;
    uint64_t innerRunLength = 0;
    uint64_t innerRunRowCount = 0;
    uint64_t innerRunPeriodRowCount = 0;
    uint64_t selfPeriodRowStep = 0;
    uint64_t otherPeriodRowStep = 0;
    uint32_t tileLength = 0;
    uint32_t rank = 0;
    uint32_t innerRunPeriodAxis = GREATER_MAX_DIMS;
    uint32_t innerRunSegmentCount = 0;
    uint32_t selfInnerRunMode = INNER_RUN_CONTIGUOUS;
    uint32_t otherInnerRunMode = INNER_RUN_CONTIGUOUS;
    uint32_t innerRunBatchRowCount = 1;
    uint64_t outputShape[GREATER_MAX_DIMS] = {};
    uint64_t selfStride[GREATER_MAX_DIMS] = {};
    uint64_t otherStride[GREATER_MAX_DIMS] = {};
};

template <typename T, InnerRunPipeline Pipeline>
__aicore__ inline void RunInnerRun(
    GM_ADDR self,
    GM_ADDR other,
    GM_ADDR output,
    const GreaterTilingData &tilingData)
{
    KernelGreater<T, Pipeline> op;
    op.template Init<KernelMetadata::INNER_RUN>(
        self, other, output, tilingData);
    op.ProcessInnerRunBroadcast();
}

template <GreaterTilingKey Key, typename T>
__aicore__ inline void RunGreaterKey(
    GM_ADDR self,
    GM_ADDR other,
    GM_ADDR output,
    const GreaterTilingData &tilingData)
{
    if constexpr (Key ==
        GreaterTilingKey::INNER_RUN_REUSED_SELF_PIPELINE) {
        if constexpr (ComparePolicy<T>::USE_COMPARE_SCALAR) {
            RunInnerRun<T, InnerRunPipeline::REUSED_SELF>(
                self, other, output, tilingData);
        }
    } else if constexpr (Key ==
        GreaterTilingKey::INNER_RUN_REUSED_OTHER_PIPELINE) {
        if constexpr (ComparePolicy<T>::USE_COMPARE_SCALAR) {
            RunInnerRun<T, InnerRunPipeline::REUSED_OTHER>(
                self, other, output, tilingData);
        }
    } else {
        KernelGreater<T> op;
        if constexpr (Key == GreaterTilingKey::GENERAL_BROADCAST) {
            op.template Init<KernelMetadata::BROADCAST>(
                self, other, output, tilingData);
            op.ProcessGeneralBroadcast();
        } else if constexpr (Key == GreaterTilingKey::INNER_RUN) {
            op.template Init<KernelMetadata::INNER_RUN>(
                self, other, output, tilingData);
            op.ProcessInnerRunBroadcast();
        } else {
            op.template Init<KernelMetadata::BASIC>(
                self, other, output, tilingData);
            if constexpr (Key == GreaterTilingKey::CONTIGUOUS) {
                op.Process();
            } else if constexpr (Key == GreaterTilingKey::ALIGNED_ONE_TILE) {
                op.ProcessAlignedOneTile();
            } else if constexpr (Key == GreaterTilingKey::SELF_SCALAR) {
                op.template ProcessScalarBroadcast<OperandSide::SELF>();
            } else if constexpr (Key == GreaterTilingKey::OTHER_SCALAR) {
                op.template ProcessScalarBroadcast<OperandSide::OTHER>();
            } else if constexpr (Key == GreaterTilingKey::SELF_FLAT_REPEAT) {
                op.template ProcessFlatRepeat<OperandSide::SELF>();
            } else if constexpr (
                Key == GreaterTilingKey::OTHER_FLAT_REPEAT) {
                op.template ProcessFlatRepeat<OperandSide::OTHER>();
            } else if constexpr (
                Key == GreaterTilingKey::SELF_UNALIGNED_REPEAT) {
                op.template ProcessUnalignedRepeat<OperandSide::SELF>();
            } else if constexpr (
                Key == GreaterTilingKey::OTHER_UNALIGNED_REPEAT) {
                op.template ProcessUnalignedRepeat<OperandSide::OTHER>();
            }
        }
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
    // queue 配置和执行函数，入口只保留 CANN 所需的十二个选择点。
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

#undef GREATER_DISPATCH
}
#endif
