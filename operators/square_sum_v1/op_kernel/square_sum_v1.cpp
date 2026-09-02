#include "kernel_operator.h"
#include "../op_host/square_sum_v1_tiling.h"

#ifndef CONFIG_ROUTE_PROBE_MASK
#define CONFIG_ROUTE_PROBE_MASK 0
#endif

namespace device {

constexpr uint32_t QUEUE_DEPTH = 1;
constexpr uint32_t UB_ALIGN_BYTES = 32;
constexpr uint32_t INPUT_ALIGN_ELEMENTS = 16;
constexpr uint32_t ROUTE_PROBE_REPEATS = 3;

template <uint32_t Key>
__aicore__ inline uint32_t RouteRepeats()
{
    return (CONFIG_ROUTE_PROBE_MASK & (1U << Key)) != 0
        ? ROUTE_PROBE_REPEATS
        : 1U;
}

__aicore__ inline uint32_t MinU32(uint64_t lhs, uint64_t rhs)
{
    return static_cast<uint32_t>(lhs < rhs ? lhs : rhs);
}

__aicore__ inline uint32_t AlignUpU32(uint32_t value, uint32_t alignment)
{
    return (value + alignment - 1U) / alignment * alignment;
}

__aicore__ inline uint32_t MaxU32(uint32_t lhs, uint32_t rhs)
{
    return lhs > rhs ? lhs : rhs;
}

template <typename T>
class KernelSquareSumV1 {
public:
    __aicore__ inline void Init(
        GM_ADDR input,
        GM_ADDR output,
        const SquareSumV1Tiling &tiling)
    {
        tiling_ = tiling;
        inputGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ T *>(input), tiling_.inputElements);
        outputGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ T *>(output), tiling_.outputElements);

        uint64_t inputStride = 1;
        for (int32_t axis = static_cast<int32_t>(tiling_.rank) - 1;
             axis >= 0;
             --axis) {
            inputStrides_[axis] = inputStride;
            inputStride *= tiling_.inputShape[axis];
        }

        const uint32_t inputAlignElements =
            UB_ALIGN_BYTES / static_cast<uint32_t>(sizeof(T));
        const uint32_t rowTileElements =
            tiling_.tileRows * AlignUpU32(
                tiling_.tileReduceElements, inputAlignElements);
        const uint32_t inputTileElements = MaxU32(
            tiling_.tileInnerElements * tiling_.tileReduceElements,
            rowTileElements);
        const uint32_t outputTileElements = MaxU32(
            tiling_.tileInnerElements, tiling_.tileRows);
        pipe_.InitBuffer(
            inputQueue_,
            QUEUE_DEPTH,
            AlignUpU32(
                inputTileElements * static_cast<uint32_t>(sizeof(T)),
                UB_ALIGN_BYTES));
        pipe_.InitBuffer(
            outputQueue_,
            QUEUE_DEPTH,
            AlignUpU32(
                outputTileElements * static_cast<uint32_t>(sizeof(T)),
                UB_ALIGN_BYTES));
        if constexpr (!AscendC::IsSameType<T, float>::value) {
            pipe_.InitBuffer(
                fp32TileBuffer_,
                AlignUpU32(
                    inputTileElements * static_cast<uint32_t>(sizeof(float)),
                    UB_ALIGN_BYTES));
        }
        pipe_.InitBuffer(
            partialBuffer_,
            AlignUpU32(
                outputTileElements * static_cast<uint32_t>(sizeof(float)),
                UB_ALIGN_BYTES));
        pipe_.InitBuffer(
            accumulatorBuffer_,
            AlignUpU32(
                outputTileElements * static_cast<uint32_t>(sizeof(float)),
                UB_ALIGN_BYTES));
    }

    __aicore__ inline void ProcessContiguousAxes()
    {
        const uint64_t blockStart =
            static_cast<uint64_t>(AscendC::GetBlockIdx()) * tiling_.blockElements;
        const uint64_t blockEnd = MinU64(
            blockStart + tiling_.blockElements,
            tiling_.outputElements);
        uint64_t outputOffset = blockStart;

        // A core range may cross an outer row. Split only at that boundary so
        // every segment maps to one rectangular [reduce, inner] input tile.
        while (outputOffset < blockEnd) {
            const uint64_t outerIndex = outputOffset / tiling_.innerElements;
            const uint64_t innerOffset = outputOffset % tiling_.innerElements;
            const uint32_t segmentLength = MinU32(
                blockEnd - outputOffset,
                MinU64(
                    tiling_.innerElements - innerOffset,
                    tiling_.tileInnerElements));
            const uint64_t inputOffset =
                outerIndex * tiling_.reduceElements * tiling_.innerElements +
                innerOffset;
            ReduceSegment(inputOffset, outputOffset, segmentLength);
            outputOffset += segmentLength;
        }
    }

    __aicore__ inline void ProcessGeneralAxes()
    {
        const uint64_t blockStart =
            static_cast<uint64_t>(AscendC::GetBlockIdx()) * tiling_.blockElements;
        const uint64_t blockEnd = MinU64(
            blockStart + tiling_.blockElements,
            tiling_.outputElements);

        uint64_t outputOffset = blockStart;
        while (outputOffset < blockEnd) {
            const uint64_t innerOffset =
                outputOffset % tiling_.innerElements;
            const uint32_t segmentLength = MinU32(
                blockEnd - outputOffset,
                MinU64(
                    tiling_.innerElements - innerOffset,
                    tiling_.tileInnerElements));
            ReduceGroupedSegment(outputOffset, segmentLength);
            outputOffset += segmentLength;
        }
    }

    __aicore__ inline void ProcessLastAxisRows()
    {
        const uint64_t blockStart =
            static_cast<uint64_t>(AscendC::GetBlockIdx()) * tiling_.blockElements;
        const uint64_t blockEnd = MinU64(
            blockStart + tiling_.blockElements,
            tiling_.outputElements);

        // inner == 1 means each output owns one physically contiguous reduce
        // row. Batch several rows into one 2-D MTE2 descriptor and one AR
        // ReduceSum call, rather than creating a queue lifetime per output.
        for (uint64_t rowOffset = blockStart;
             rowOffset < blockEnd;
             rowOffset += tiling_.tileRows) {
            const uint32_t rowCount = MinU32(
                blockEnd - rowOffset, tiling_.tileRows);
            ReduceRows(rowOffset, rowCount);
        }
    }

private:
    __aicore__ inline uint64_t MinU64(uint64_t lhs, uint64_t rhs) const
    {
        return lhs < rhs ? lhs : rhs;
    }

    __aicore__ inline void ReduceSegment(
        uint64_t inputOffset,
        uint64_t outputOffset,
        uint32_t segmentLength)
    {
        AscendC::LocalTensor<float> accumulator =
            accumulatorBuffer_.Get<float>();
        bool hasPartial = false;

        AccumulateRun(
            inputOffset,
            segmentLength,
            accumulator,
            hasPartial,
            false);

        if (!hasPartial) {
            // Sum over an empty reduced dimension is zero.
            AscendC::Duplicate(accumulator, 0.0f, segmentLength);
        }
        CopyOut(outputOffset, accumulator, segmentLength);
    }

    __aicore__ inline void ReduceGroupedSegment(
        uint64_t outputOffset,
        uint32_t segmentLength)
    {
        AscendC::LocalTensor<float> accumulator =
            accumulatorBuffer_.Get<float>();
        bool hasPartial = false;
        uint64_t prefixCoordinates[SQUARE_SUM_V1_MAX_RANK] = {0};
        const uint64_t prefixOutputIndex =
            outputOffset / tiling_.innerElements;
        const uint64_t innerOffset =
            outputOffset % tiling_.innerElements;
        uint64_t prefixInputOffset = DecodeGroupedOutputBase(
            prefixOutputIndex);
        // With no surviving inner dimension, the complete reduction run is a
        // physically contiguous GM row. Consume it as one AR row instead of
        // reduceLength one-element RA rows, each padded to 32 bytes. RA still
        // needs its physical inner-row pitch for innerElements > 1, so that
        // regime deliberately stays on the row-pitched path.
        const bool flatReductionRun =
            innerOffset == 0 && segmentLength == 1 &&
            tiling_.innerElements == 1;

        uint64_t prefixRowStep = 0;
        if (flatReductionRun && tiling_.tileRows > 1 &&
            GetPrefixRowStep(prefixRowStep)) {
            AccumulatePrefixRows(
                prefixInputOffset,
                prefixRowStep,
                accumulator,
                hasPartial);
            if (!hasPartial) {
                AscendC::Duplicate(accumulator, 0.0f, segmentLength);
            }
            CopyOut(outputOffset, accumulator, segmentLength);
            return;
        }

        for (uint64_t prefixReduceIndex = 0;
             prefixReduceIndex < tiling_.prefixReduceElements;
             ++prefixReduceIndex) {
            AccumulateRun(
                prefixInputOffset + innerOffset,
                segmentLength,
                accumulator,
                hasPartial,
                flatReductionRun);
            AdvanceGroupedReduction(
                prefixCoordinates,
                prefixInputOffset);
        }

        if (!hasPartial) {
            AscendC::Duplicate(accumulator, 0.0f, segmentLength);
        }
        CopyOut(outputOffset, accumulator, segmentLength);
    }

    __aicore__ inline bool GetPrefixRowStep(uint64_t &rowStep) const
    {
        int32_t firstReduced = -1;
        int32_t lastReduced = -1;
        for (uint32_t axis = 0; axis < tiling_.groupedRunFirst; ++axis) {
            if ((tiling_.axisMask & (1U << axis)) != 0) {
                if (firstReduced < 0) {
                    firstReduced = static_cast<int32_t>(axis);
                }
                lastReduced = static_cast<int32_t>(axis);
            }
        }
        if (firstReduced < 0 || tiling_.prefixReduceElements <= 1) {
            return false;
        }
        for (int32_t axis = firstReduced; axis <= lastReduced; ++axis) {
            if ((tiling_.axisMask & (1U << axis)) == 0) return false;
        }
        rowStep = inputStrides_[lastReduced];
        return true;
    }

    __aicore__ inline void AccumulatePrefixRows(
        uint64_t inputOffset,
        uint64_t prefixRowStep,
        AscendC::LocalTensor<float> accumulator,
        bool &hasPartial)
    {
        const uint32_t inputAlignElements =
            UB_ALIGN_BYTES / static_cast<uint32_t>(sizeof(T));
        for (uint64_t prefixOffset = 0;
             prefixOffset < tiling_.prefixReduceElements;
             prefixOffset += tiling_.tileRows) {
            const uint32_t rowCount = MinU32(
                tiling_.prefixReduceElements - prefixOffset,
                tiling_.tileRows);
            for (uint64_t reduceOffset = 0;
                 reduceOffset < tiling_.reduceElements;
                 reduceOffset += tiling_.tileReduceElements) {
                const uint32_t reduceLength = MinU32(
                    tiling_.reduceElements - reduceOffset,
                    tiling_.tileReduceElements);
                const uint32_t rowPitch = AlignUpU32(
                    reduceLength, inputAlignElements);
                CopyInPrefixRows(
                    inputOffset + prefixOffset * prefixRowStep,
                    prefixRowStep,
                    reduceOffset,
                    rowCount,
                    reduceLength,
                    rowPitch);
                AscendC::LocalTensor<T> inputLocal =
                    inputQueue_.DeQue<T>();
                const uint32_t computeLength = rowCount * rowPitch;
                AscendC::LocalTensor<float> fp32Tile = PrepareFp32Tile(
                    inputLocal, computeLength);
                AscendC::Mul(
                    fp32Tile, fp32Tile, fp32Tile, computeLength);
                AscendC::LocalTensor<float> partial =
                    partialBuffer_.Get<float>();
                uint32_t reduceShape[2] = {1, computeLength};
                AscendC::ReduceSum<
                    float,
                    AscendC::Pattern::Reduce::AR,
                    true>(partial, fp32Tile, reduceShape, true);
                if (!hasPartial) {
                    AscendC::Adds(accumulator, partial, 0.0f, 1);
                    hasPartial = true;
                } else {
                    AscendC::Add(accumulator, accumulator, partial, 1);
                }
                inputQueue_.FreeTensor(inputLocal);
            }
        }
    }

    __aicore__ inline void AccumulateRun(
        uint64_t inputOffset,
        uint32_t segmentLength,
        AscendC::LocalTensor<float> accumulator,
        bool &hasPartial,
        bool flatReductionRun)
    {

        for (uint64_t reduceOffset = 0;
             reduceOffset < tiling_.reduceElements;
             reduceOffset += tiling_.tileReduceElements) {
            const uint32_t reduceLength = MinU32(
                tiling_.reduceElements - reduceOffset,
                tiling_.tileReduceElements);
            const uint32_t paddedInner = flatReductionRun
                ? 1U
                : AlignUpU32(segmentLength, INPUT_ALIGN_ELEMENTS);
            if (flatReductionRun) {
                CopyInFlat(
                    inputOffset,
                    reduceOffset,
                    reduceLength,
                    segmentLength);
            } else {
                CopyIn(
                    inputOffset,
                    reduceOffset,
                    reduceLength,
                    segmentLength,
                    paddedInner);
            }
            AscendC::LocalTensor<T> inputLocal = inputQueue_.DeQue<T>();
            AscendC::LocalTensor<float> fp32Tile = PrepareFp32Tile(
                inputLocal, reduceLength * paddedInner);

            AscendC::Mul(
                fp32Tile,
                fp32Tile,
                fp32Tile,
                reduceLength * paddedInner);
            AscendC::LocalTensor<float> partial = partialBuffer_.Get<float>();
            if (flatReductionRun) {
                uint32_t reduceShape[2] = {1, reduceLength};
                AscendC::ReduceSum<
                    float,
                    AscendC::Pattern::Reduce::AR,
                    true>(partial, fp32Tile, reduceShape, true);
            } else {
                uint32_t reduceShape[2] = {reduceLength, paddedInner};
                AscendC::ReduceSum<
                    float,
                    AscendC::Pattern::Reduce::RA,
                    true>(partial, fp32Tile, reduceShape, true);
            }

            if (!hasPartial) {
                AscendC::Adds(accumulator, partial, 0.0f, segmentLength);
                hasPartial = true;
            } else {
                AscendC::Add(
                    accumulator,
                    accumulator,
                    partial,
                    segmentLength);
            }
            inputQueue_.FreeTensor(inputLocal);
        }
    }

    __aicore__ inline void ReduceRows(
        uint64_t rowOffset,
        uint32_t rowCount)
    {
        AscendC::LocalTensor<float> accumulator =
            accumulatorBuffer_.Get<float>();
        bool hasPartial = false;
        const uint32_t inputAlignElements =
            UB_ALIGN_BYTES / static_cast<uint32_t>(sizeof(T));

        for (uint64_t reduceOffset = 0;
             reduceOffset < tiling_.reduceElements;
             reduceOffset += tiling_.tileReduceElements) {
            const uint32_t reduceLength = MinU32(
                tiling_.reduceElements - reduceOffset,
                tiling_.tileReduceElements);
            const uint32_t rowPitch = AlignUpU32(
                reduceLength, inputAlignElements);
            CopyInRows(
                rowOffset,
                reduceOffset,
                rowCount,
                reduceLength,
                rowPitch);
            AscendC::LocalTensor<T> inputLocal = inputQueue_.DeQue<T>();
            const uint32_t computeLength = rowCount * rowPitch;
            AscendC::LocalTensor<float> fp32Tile = PrepareFp32Tile(
                inputLocal, computeLength);

            // DataCopyPad explicitly zero-fills row tails. They are included
            // in the AR shape so FP16/BF16 and FP32 share one 32B-aligned
            // physical row pitch without contaminating the sum.
            AscendC::Mul(fp32Tile, fp32Tile, fp32Tile, computeLength);
            AscendC::LocalTensor<float> partial = partialBuffer_.Get<float>();
            uint32_t reduceShape[2] = {rowCount, rowPitch};
            AscendC::ReduceSum<
                float,
                AscendC::Pattern::Reduce::AR,
                true>(partial, fp32Tile, reduceShape, true);

            if (!hasPartial) {
                AscendC::Adds(accumulator, partial, 0.0f, rowCount);
                hasPartial = true;
            } else {
                AscendC::Add(
                    accumulator,
                    accumulator,
                    partial,
                    rowCount);
            }
            inputQueue_.FreeTensor(inputLocal);
        }

        if (!hasPartial) {
            // An empty reduced dimension has additive identity zero for every
            // surviving output row.
            AscendC::Duplicate(accumulator, 0.0f, rowCount);
        }
        CopyOut(rowOffset, accumulator, rowCount);
    }

    __aicore__ inline void CopyIn(
        uint64_t inputOffset,
        uint64_t reduceOffset,
        uint32_t reduceLength,
        uint32_t segmentLength,
        uint32_t paddedInner)
    {
        AscendC::LocalTensor<T> inputLocal = inputQueue_.AllocTensor<T>();
        const uint32_t blockBytes =
            segmentLength * static_cast<uint32_t>(sizeof(T));
        const uint32_t paddedBlockBytes =
            AlignUpU32(blockBytes, UB_ALIGN_BYTES);
        const uint32_t rowPitchBytes =
            paddedInner * static_cast<uint32_t>(sizeof(T));
        const uint64_t sourceGapBytes =
            (tiling_.innerElements - segmentLength) * sizeof(T);
        const uint32_t destinationGapBlocks =
            (rowPitchBytes - paddedBlockBytes) / UB_ALIGN_BYTES;
        const AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        const uint64_t gmOffset =
            inputOffset + reduceOffset * tiling_.innerElements;
        if (sourceGapBytes <= 0xffffffffULL) {
            const AscendC::DataCopyExtParams copyParams{
                static_cast<uint16_t>(reduceLength),
                blockBytes,
                static_cast<uint32_t>(sourceGapBytes),
                destinationGapBlocks,
                0,
            };
            AscendC::DataCopyPad(
                inputLocal, inputGm_[gmOffset], copyParams, padParams);
        } else {
            // DataCopyExtParams::srcStride is uint32 bytes. Preserve the
            // generic contract for larger logical row strides with a slow,
            // explicit row loop instead of truncating the address gap.
            const AscendC::DataCopyExtParams oneRowCopy{
                1,
                blockBytes,
                0,
                0,
                0,
            };
            for (uint32_t row = 0; row < reduceLength; ++row) {
                AscendC::DataCopyPad(
                    inputLocal[row * paddedInner],
                    inputGm_[gmOffset + static_cast<uint64_t>(row) * tiling_.innerElements],
                    oneRowCopy,
                    padParams);
            }
        }
        inputQueue_.EnQue(inputLocal);
    }

    __aicore__ inline void CopyInFlat(
        uint64_t inputOffset,
        uint64_t reduceOffset,
        uint32_t reduceLength,
        uint32_t innerLength)
    {
        AscendC::LocalTensor<T> inputLocal = inputQueue_.AllocTensor<T>();
        const uint64_t gmOffset =
            inputOffset + reduceOffset * tiling_.innerElements;
        const AscendC::DataCopyExtParams copyParams{
            1,
            reduceLength * innerLength * static_cast<uint32_t>(sizeof(T)),
            0,
            0,
            0,
        };
        const AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        AscendC::DataCopyPad(
            inputLocal,
            inputGm_[gmOffset],
            copyParams,
            padParams);
        inputQueue_.EnQue(inputLocal);
    }

    __aicore__ inline void CopyInRows(
        uint64_t rowOffset,
        uint64_t reduceOffset,
        uint32_t rowCount,
        uint32_t reduceLength,
        uint32_t rowPitch)
    {
        AscendC::LocalTensor<T> inputLocal = inputQueue_.AllocTensor<T>();
        const uint32_t typeBytes = static_cast<uint32_t>(sizeof(T));
        const uint32_t blockBytes = reduceLength * typeBytes;
        const uint64_t sourceGapBytes =
            (tiling_.reduceElements - reduceLength) * typeBytes;
        const uint8_t rightPadding = static_cast<uint8_t>(
            rowPitch - reduceLength);
        const AscendC::DataCopyPadExtParams<T> padParams{
            true,
            0,
            rightPadding,
            static_cast<T>(0),
        };
        const uint64_t gmOffset =
            rowOffset * tiling_.reduceElements + reduceOffset;

        if (sourceGapBytes <= 0xffffffffULL) {
            const AscendC::DataCopyExtParams copyParams{
                static_cast<uint16_t>(rowCount),
                blockBytes,
                static_cast<uint32_t>(sourceGapBytes),
                0,
                0,
            };
            AscendC::DataCopyPad(
                inputLocal, inputGm_[gmOffset], copyParams, padParams);
        } else {
            // The 2-D descriptor stores srcStride in uint32 bytes. Keep the
            // same semantics for exceptionally large logical rows by issuing
            // one padded row copy at a time.
            const AscendC::DataCopyExtParams oneRowCopy{
                1,
                blockBytes,
                0,
                0,
                0,
            };
            for (uint32_t row = 0; row < rowCount; ++row) {
                AscendC::DataCopyPad(
                    inputLocal[row * rowPitch],
                    inputGm_[gmOffset +
                        static_cast<uint64_t>(row) * tiling_.reduceElements],
                    oneRowCopy,
                    padParams);
            }
        }
        inputQueue_.EnQue(inputLocal);
    }

    __aicore__ inline void CopyInPrefixRows(
        uint64_t inputOffset,
        uint64_t prefixRowStep,
        uint64_t reduceOffset,
        uint32_t rowCount,
        uint32_t reduceLength,
        uint32_t rowPitch)
    {
        AscendC::LocalTensor<T> inputLocal = inputQueue_.AllocTensor<T>();
        const uint32_t typeBytes = static_cast<uint32_t>(sizeof(T));
        const uint32_t blockBytes = reduceLength * typeBytes;
        const uint64_t sourceGapBytes =
            (prefixRowStep - reduceLength) * typeBytes;
        const AscendC::DataCopyPadExtParams<T> padParams{
            true,
            0,
            static_cast<uint8_t>(rowPitch - reduceLength),
            static_cast<T>(0),
        };
        const uint64_t gmOffset = inputOffset + reduceOffset;
        if (sourceGapBytes <= 0xffffffffULL) {
            const AscendC::DataCopyExtParams copyParams{
                static_cast<uint16_t>(rowCount),
                blockBytes,
                static_cast<uint32_t>(sourceGapBytes),
                0,
                0,
            };
            AscendC::DataCopyPad(
                inputLocal, inputGm_[gmOffset], copyParams, padParams);
        } else {
            const AscendC::DataCopyExtParams oneRowCopy{
                1,
                blockBytes,
                0,
                0,
                0,
            };
            for (uint32_t row = 0; row < rowCount; ++row) {
                AscendC::DataCopyPad(
                    inputLocal[row * rowPitch],
                    inputGm_[gmOffset +
                        static_cast<uint64_t>(row) * prefixRowStep],
                    oneRowCopy,
                    padParams);
            }
        }
        inputQueue_.EnQue(inputLocal);
    }

    __aicore__ inline AscendC::LocalTensor<float> PrepareFp32Tile(
        AscendC::LocalTensor<T> inputLocal,
        uint32_t computeLength)
    {
        if constexpr (AscendC::IsSameType<T, float>::value) {
            return inputLocal;
        } else {
            AscendC::LocalTensor<float> fp32Tile =
                fp32TileBuffer_.Get<float>();
            AscendC::Cast(
                fp32Tile,
                inputLocal,
                AscendC::RoundMode::CAST_NONE,
                computeLength);
            return fp32Tile;
        }
    }

    __aicore__ inline void CopyOut(
        uint64_t outputOffset,
        AscendC::LocalTensor<float> accumulator,
        uint32_t segmentLength)
    {
        AscendC::LocalTensor<T> outputLocal = outputQueue_.AllocTensor<T>();
        if constexpr (AscendC::IsSameType<T, float>::value) {
            AscendC::Adds(outputLocal, accumulator, 0.0f, segmentLength);
        } else {
            AscendC::Cast(
                outputLocal,
                accumulator,
                AscendC::RoundMode::CAST_RINT,
                segmentLength);
        }
        outputQueue_.EnQue(outputLocal);
        outputLocal = outputQueue_.DeQue<T>();
        const AscendC::DataCopyExtParams copyParams{
            1,
            segmentLength * static_cast<uint32_t>(sizeof(T)),
            0,
            0,
            0,
        };
        AscendC::DataCopyPad(outputGm_[outputOffset], outputLocal, copyParams);
        outputQueue_.FreeTensor(outputLocal);
    }

    __aicore__ inline uint64_t DecodeGroupedOutputBase(
        uint64_t prefixOutputIndex) const
    {
        uint64_t remaining = prefixOutputIndex;
        uint64_t inputOffset = 0;
        for (int32_t axis =
                 static_cast<int32_t>(tiling_.groupedRunFirst) - 1;
             axis >= 0;
             --axis) {
            const uint64_t dim = tiling_.inputShape[axis];
            if ((tiling_.axisMask & (1U << axis)) == 0) {
                const uint64_t coordinate = dim == 0 ? 0 : remaining % dim;
                remaining = dim == 0 ? 0 : remaining / dim;
                inputOffset += coordinate * inputStrides_[axis];
            }
        }
        return inputOffset;
    }

    __aicore__ inline void AdvanceGroupedReduction(
        uint64_t *coordinates,
        uint64_t &inputOffset) const
    {
        for (int32_t axis =
                 static_cast<int32_t>(tiling_.groupedRunFirst) - 1;
             axis >= 0;
             --axis) {
            if ((tiling_.axisMask & (1U << axis)) != 0) {
                ++coordinates[axis];
                inputOffset += inputStrides_[axis];
                if (coordinates[axis] < tiling_.inputShape[axis]) {
                    return;
                }
                coordinates[axis] = 0;
                inputOffset -=
                    tiling_.inputShape[axis] * inputStrides_[axis];
            }
        }
    }

    AscendC::GlobalTensor<T> inputGm_;
    AscendC::GlobalTensor<T> outputGm_;
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::TPosition::VECIN, QUEUE_DEPTH> inputQueue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, QUEUE_DEPTH> outputQueue_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> fp32TileBuffer_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> partialBuffer_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> accumulatorBuffer_;
    uint64_t inputStrides_[SQUARE_SUM_V1_MAX_RANK] = {0};
    SquareSumV1Tiling tiling_{};
};

}  // namespace device

extern "C" __global__ __aicore__ void square_sum_v1(
    GM_ADDR input,
    GM_ADDR output,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(SquareSumV1Tiling);
    GET_TILING_DATA(tilingData, tiling);
    device::KernelSquareSumV1<DTYPE_INPUT> op;
    op.Init(input, output, tilingData);
    if (TILING_KEY_IS(0)) {
        for (uint32_t repeat = 0;
             repeat < device::RouteRepeats<0>();
             ++repeat) {
            op.ProcessContiguousAxes();
        }
    } else if (TILING_KEY_IS(1)) {
        for (uint32_t repeat = 0;
             repeat < device::RouteRepeats<1>();
             ++repeat) {
            op.ProcessGeneralAxes();
        }
    } else if (TILING_KEY_IS(2)) {
        for (uint32_t repeat = 0;
             repeat < device::RouteRepeats<2>();
             ++repeat) {
            op.ProcessLastAxisRows();
        }
    }
}
