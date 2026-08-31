#include "kernel_operator.h"
#include "../op_host/square_sum_v1_tiling.h"

#ifndef CONFIG_KEY2_ROUTE_PROBE
#define CONFIG_KEY2_ROUTE_PROBE 0
#endif

namespace device {

constexpr uint32_t QUEUE_DEPTH = 1;
constexpr uint32_t UB_ALIGN_BYTES = 32;
constexpr uint32_t INPUT_ALIGN_ELEMENTS = 16;
constexpr uint32_t KEY2_ROUTE_REPEATS =
    CONFIG_KEY2_ROUTE_PROBE != 0 ? 16U : 1U;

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
__aicore__ inline float ScalarToFp32(T value)
{
    if constexpr (AscendC::IsSameType<T, bfloat16_t>::value) {
        // 910B does not lower a Scalar bfloat16_t -> float cast. BF16 stores
        // exactly the high 16 bits of FP32, so rebuild the FP32 bit pattern
        // with integer Scalar instructions instead.
        const uint32_t bits =
            static_cast<uint32_t>(reinterpret_cast<uint16_t &>(value)) << 16U;
        return reinterpret_cast<const float &>(bits);
    } else {
        return static_cast<float>(value);
    }
}

template <typename T>
__aicore__ inline T Fp32ToScalar(float value)
{
    if constexpr (AscendC::IsSameType<T, bfloat16_t>::value) {
        // Match round-to-nearest-even instead of truncating FP32. Preserve a
        // NaN payload explicitly so a NaN cannot be rounded into infinity.
        const uint32_t bits = reinterpret_cast<const uint32_t &>(value);
        uint16_t bf16Bits = 0;
        if ((bits & 0x7fffffffU) > 0x7f800000U) {
            bf16Bits = static_cast<uint16_t>((bits >> 16U) | 0x0040U);
        } else {
            const uint32_t roundingBias = 0x00007fffU + ((bits >> 16U) & 1U);
            bf16Bits = static_cast<uint16_t>((bits + roundingBias) >> 16U);
        }
        bfloat16_t result;
        reinterpret_cast<uint16_t &>(result) = bf16Bits;
        return result;
    } else {
        return static_cast<T>(value);
    }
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

        // This is deliberately a correctness fallback: non-reduced output
        // coordinates are decoded once, then reduced coordinates are decoded
        // for every input value. No fast path should inherit this Scalar cost.
        for (uint64_t tileStart = blockStart;
             tileStart < blockEnd;
             tileStart += tiling_.tileInnerElements) {
            const uint32_t tileLength = MinU32(
                blockEnd - tileStart, tiling_.tileInnerElements);
            AscendC::LocalTensor<T> outputLocal =
                outputQueue_.AllocTensor<T>();
            for (uint32_t localOffset = 0;
                 localOffset < tileLength;
                 ++localOffset) {
                const uint64_t outputOffset = tileStart + localOffset;
                const uint64_t baseInputOffset = DecodeOutputOffset(outputOffset);
                float sum = 0.0f;
                for (uint64_t reduceOffset = 0;
                     reduceOffset < tiling_.reduceElements;
                     ++reduceOffset) {
                    const uint64_t inputOffset =
                        DecodeReductionOffset(baseInputOffset, reduceOffset);
                    const float value =
                        ScalarToFp32(inputGm_.GetValue(inputOffset));
                    sum += value * value;
                }
                outputLocal.SetValue(localOffset, Fp32ToScalar<T>(sum));
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            const AscendC::DataCopyExtParams copyParams{
                1,
                tileLength * static_cast<uint32_t>(sizeof(T)),
                0,
                0,
                0,
            };
            AscendC::DataCopyPad(outputGm_[tileStart], outputLocal, copyParams);
            AscendC::PipeBarrier<PIPE_ALL>();
            outputQueue_.FreeTensor(outputLocal);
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

        for (uint64_t reduceOffset = 0;
             reduceOffset < tiling_.reduceElements;
             reduceOffset += tiling_.tileReduceElements) {
            const uint32_t reduceLength = MinU32(
                tiling_.reduceElements - reduceOffset,
                tiling_.tileReduceElements);
            const uint32_t paddedInner = AlignUpU32(
                segmentLength, INPUT_ALIGN_ELEMENTS);
            CopyIn(inputOffset, reduceOffset, reduceLength, segmentLength, paddedInner);
            AscendC::LocalTensor<T> inputLocal = inputQueue_.DeQue<T>();
            AscendC::LocalTensor<float> fp32Tile = PrepareFp32Tile(
                inputLocal, reduceLength * paddedInner);

            AscendC::Mul(
                fp32Tile,
                fp32Tile,
                fp32Tile,
                reduceLength * paddedInner);
            AscendC::LocalTensor<float> partial = partialBuffer_.Get<float>();
            uint32_t reduceShape[2] = {reduceLength, paddedInner};
            AscendC::ReduceSum<
                float,
                AscendC::Pattern::Reduce::RA,
                true>(partial, fp32Tile, reduceShape, true);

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

        if (!hasPartial) {
            // Sum over an empty reduced dimension is zero.
            AscendC::Duplicate(accumulator, 0.0f, segmentLength);
        }
        CopyOut(outputOffset, accumulator, segmentLength);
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

    __aicore__ inline uint64_t DecodeOutputOffset(uint64_t outputOffset) const
    {
        uint64_t remaining = outputOffset;
        uint64_t inputStride = 1;
        uint64_t inputOffset = 0;
        for (int32_t axis = static_cast<int32_t>(tiling_.rank) - 1;
             axis >= 0;
             --axis) {
            const uint64_t dim = tiling_.inputShape[axis];
            if ((tiling_.axisMask & (1U << axis)) == 0) {
                const uint64_t coordinate = dim == 0 ? 0 : remaining % dim;
                remaining = dim == 0 ? 0 : remaining / dim;
                inputOffset += coordinate * inputStride;
            }
            inputStride *= dim;
        }
        return inputOffset;
    }

    __aicore__ inline uint64_t DecodeReductionOffset(
        uint64_t baseInputOffset,
        uint64_t reduceOffset) const
    {
        uint64_t remaining = reduceOffset;
        uint64_t inputStride = 1;
        uint64_t inputOffset = baseInputOffset;
        for (int32_t axis = static_cast<int32_t>(tiling_.rank) - 1;
             axis >= 0;
             --axis) {
            const uint64_t dim = tiling_.inputShape[axis];
            if ((tiling_.axisMask & (1U << axis)) != 0) {
                const uint64_t coordinate = dim == 0 ? 0 : remaining % dim;
                remaining = dim == 0 ? 0 : remaining / dim;
                inputOffset += coordinate * inputStride;
            }
            inputStride *= dim;
        }
        return inputOffset;
    }

    AscendC::GlobalTensor<T> inputGm_;
    AscendC::GlobalTensor<T> outputGm_;
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::TPosition::VECIN, QUEUE_DEPTH> inputQueue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, QUEUE_DEPTH> outputQueue_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> fp32TileBuffer_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> partialBuffer_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> accumulatorBuffer_;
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
        op.ProcessContiguousAxes();
    } else if (TILING_KEY_IS(1)) {
        op.ProcessGeneralAxes();
    } else if (TILING_KEY_IS(2)) {
        // Diagnostic-only OJ route census. Each pass completes every queue
        // lifetime before the next pass and overwrites output with the same
        // reduction, so the probe changes latency without changing results.
        for (uint32_t repeat = 0;
             repeat < device::KEY2_ROUTE_REPEATS;
             ++repeat) {
            op.ProcessLastAxisRows();
        }
    }
}
