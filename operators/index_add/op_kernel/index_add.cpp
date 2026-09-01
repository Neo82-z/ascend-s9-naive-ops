#include "kernel_operator.h"
#include "../op_host/index_add_tiling.h"

namespace device {

template <typename T>
__aicore__ inline float ToFloat(T value)
{
    if constexpr (AscendC::IsSameType<T, bfloat16_t>::value) {
        const uint32_t bits = static_cast<uint32_t>(reinterpret_cast<uint16_t &>(value)) << 16U;
        return reinterpret_cast<const float &>(bits);
    } else {
        return static_cast<float>(value);
    }
}

template <typename T>
__aicore__ inline T FromFloat(float value)
{
    if constexpr (AscendC::IsSameType<T, bfloat16_t>::value) {
        const uint32_t bits = reinterpret_cast<const uint32_t &>(value);
        uint16_t resultBits;
        if ((bits & 0x7fffffffU) > 0x7f800000U) {
            resultBits = static_cast<uint16_t>((bits >> 16U) | 0x0040U);
        } else {
            const uint32_t bias = 0x7fffU + ((bits >> 16U) & 1U);
            resultBits = static_cast<uint16_t>((bits + bias) >> 16U);
        }
        bfloat16_t result;
        reinterpret_cast<uint16_t &>(result) = resultBits;
        return result;
    } else {
        return static_cast<T>(value);
    }
}

template <typename T>
__aicore__ inline T AddValues(T lhs, T rhs)
{
    if constexpr (AscendC::IsSameType<T, int8_t>::value ||
                  AscendC::IsSameType<T, int32_t>::value) {
        return static_cast<T>(lhs + rhs);
    } else {
        return FromFloat<T>(ToFloat(lhs) + ToFloat(rhs));
    }
}

template <typename T>
class KernelIndexAddScalar {
public:
    __aicore__ inline void Init(
        GM_ADDR self,
        GM_ADDR index,
        GM_ADDR source,
        GM_ADDR output,
        const IndexAddTiling &tiling)
    {
        tiling_ = tiling;
        const uint64_t selfElements = tiling_.sliceCount * tiling_.innerElements;
        const uint64_t sourceElements =
            tiling_.outerElements * tiling_.indexElements * tiling_.innerElements;
        self_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(self), selfElements);
        index_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(index), tiling_.indexElements);
        source_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(source), sourceElements);
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(output), selfElements);
    }

    __aicore__ inline void Process()
    {
        const uint64_t block = AscendC::GetBlockIdx();
        const uint64_t outerStart = block * tiling_.blockOuterElements;
        const uint64_t outerEnd = Min(
            outerStart + tiling_.blockOuterElements, tiling_.outerElements);
        for (uint64_t outer = outerStart; outer < outerEnd; ++outer) {
            for (uint64_t axis = 0; axis < tiling_.axisElements; ++axis) {
                const uint64_t slice = outer * tiling_.axisElements + axis;
            const uint64_t destinationBase = slice * tiling_.innerElements;
            for (uint64_t inner = 0; inner < tiling_.innerElements; ++inner) {
                T accumulated = self_.GetValue(destinationBase + inner);
                for (uint64_t item = 0; item < tiling_.indexElements; ++item) {
                    const int32_t destinationAxis = index_.GetValue(item);
                    if (destinationAxis < 0 ||
                        static_cast<uint64_t>(destinationAxis) != axis) continue;
                    const uint64_t sourceOffset =
                        (outer * tiling_.indexElements + item) * tiling_.innerElements + inner;
                    accumulated = AddValues(accumulated, source_.GetValue(sourceOffset));
                }
                // Destination ownership plus a single GM write makes duplicate
                // indices deterministic and removes GM read-after-write hazards.
                output_.SetValue(destinationBase + inner, accumulated);
            }
            }
        }
    }

private:
    __aicore__ inline uint64_t Min(uint64_t lhs, uint64_t rhs) const
    {
        return lhs < rhs ? lhs : rhs;
    }

    IndexAddTiling tiling_{};
    AscendC::GlobalTensor<T> self_;
    AscendC::GlobalTensor<int32_t> index_;
    AscendC::GlobalTensor<T> source_;
    AscendC::GlobalTensor<T> output_;
};

constexpr uint32_t UB_ALIGN_BYTES = 32;

__aicore__ inline uint32_t AlignUpU32(uint32_t value, uint32_t alignment)
{
    return (value + alignment - 1U) / alignment * alignment;
}

template <typename T>
class KernelIndexAddFast {
public:
    __aicore__ inline void Init(
        GM_ADDR self,
        GM_ADDR index,
        GM_ADDR source,
        GM_ADDR output,
        const IndexAddTiling &tiling)
    {
        tiling_ = tiling;
        const uint64_t selfElements = tiling_.sliceCount * tiling_.innerElements;
        const uint64_t sourceElements =
            tiling_.outerElements * tiling_.indexElements * tiling_.innerElements;
        self_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(self), selfElements);
        index_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t *>(index), tiling_.indexElements);
        source_.SetGlobalBuffer(
            reinterpret_cast<__gm__ T *>(source), sourceElements);
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(output), selfElements);

        const uint32_t rowTileBytes =
            tiling_.tileAxisElements * tiling_.tileRowPitchElements * sizeof(T);
        const uint32_t sourceTileBytes =
            tiling_.tileRowPitchElements * sizeof(T);
        pipe_.InitBuffer(indexQueue_, 1, tiling_.indexBufferBytes);
        pipe_.InitBuffer(selfQueue_, 1, rowTileBytes);
        pipe_.InitBuffer(sourceQueue_, 1, sourceTileBytes);
        pipe_.InitBuffer(outputQueue_, 1, rowTileBytes);
        if constexpr (AscendC::IsSameType<T, int8_t>::value) {
            const uint32_t accumulatorBytes =
                tiling_.tileAxisElements * tiling_.tileRowPitchElements *
                sizeof(int32_t);
            const uint32_t widenedSourceBytes =
                tiling_.tileRowPitchElements * sizeof(int32_t);
            const uint32_t halfScratchBytes =
                tiling_.tileRowPitchElements * sizeof(half);
            pipe_.InitBuffer(
                int8WorkBuffer_,
                accumulatorBytes + widenedSourceBytes +
                    2U * halfScratchBytes);
        }
    }

    __aicore__ inline void Process()
    {
        AscendC::LocalTensor<int32_t> indexLocal;
        const bool hasIndex = tiling_.indexElements != 0;
        if (hasIndex) {
            indexLocal = LoadIndex();
            // The resident index queue is VECIN, but its consumer is Scalar
            // GetValue rather than a Vector instruction. DeQue does not
            // fully express that MTE2->Scalar dependency on 910B.
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        const uint64_t block = AscendC::GetBlockIdx();
        const uint64_t taskStart =
            tiling_.taskCount * block / tiling_.fastBlockDim;
        const uint64_t taskEnd =
            tiling_.taskCount * (block + 1U) / tiling_.fastBlockDim;
        for (uint64_t task = taskStart; task < taskEnd; ++task) {
            uint64_t row = task * tiling_.taskRows;
            const uint64_t rowEnd = MinU64(
                row + tiling_.taskRows, tiling_.sliceCount);
            while (row < rowEnd) {
                const uint64_t outer = row / tiling_.axisElements;
                const uint64_t axisStart = row % tiling_.axisElements;
                const uint32_t axisCount = MinU32(
                    tiling_.tileAxisElements,
                    MinU64(rowEnd - row, tiling_.axisElements - axisStart));
                ProcessAxisRows(
                    outer, axisStart, axisCount, indexLocal, hasIndex);
                row += axisCount;
            }
        }

        if (hasIndex) {
            AscendC::PipeBarrier<PIPE_ALL>();
            indexQueue_.FreeTensor(indexLocal);
        }
    }

private:
    __aicore__ inline uint64_t MinU64(uint64_t lhs, uint64_t rhs) const
    {
        return lhs < rhs ? lhs : rhs;
    }

    __aicore__ inline uint32_t MinU32(uint64_t lhs, uint64_t rhs) const
    {
        return static_cast<uint32_t>(lhs < rhs ? lhs : rhs);
    }

    __aicore__ inline AscendC::LocalTensor<int32_t> LoadIndex()
    {
        AscendC::LocalTensor<int32_t> local =
            indexQueue_.AllocTensor<int32_t>();
        const AscendC::DataCopyExtParams copyParams{
            1,
            static_cast<uint32_t>(tiling_.indexElements * sizeof(int32_t)),
            0,
            0,
            0,
        };
        const uint32_t paddedElements = tiling_.indexBufferBytes / sizeof(int32_t);
        const AscendC::DataCopyPadExtParams<int32_t> padParams{
            true,
            0,
            static_cast<uint8_t>(paddedElements - tiling_.indexElements),
            0,
        };
        AscendC::DataCopyPad(local, index_, copyParams, padParams);
        indexQueue_.EnQue(local);
        return indexQueue_.DeQue<int32_t>();
    }

    __aicore__ inline void ProcessAxisRows(
        uint64_t outer,
        uint64_t axisStart,
        uint32_t axisCount,
        AscendC::LocalTensor<int32_t> indexLocal,
        bool hasIndex)
    {
        for (uint64_t innerStart = 0;
             innerStart < tiling_.innerElements;
             innerStart += tiling_.tileInnerElements) {
            const uint32_t validInner = MinU32(
                tiling_.tileInnerElements,
                tiling_.innerElements - innerStart);
            ProcessInnerTile(
                outer,
                axisStart,
                axisCount,
                innerStart,
                validInner,
                indexLocal,
                hasIndex);
        }
    }

    __aicore__ inline void ProcessInnerTile(
        uint64_t outer,
        uint64_t axisStart,
        uint32_t axisCount,
        uint64_t innerStart,
        uint32_t validInner,
        AscendC::LocalTensor<int32_t> indexLocal,
        bool hasIndex)
    {
        const uint32_t alignmentElements = UB_ALIGN_BYTES / sizeof(T);
        const uint32_t rowPitch = AlignUpU32(validInner, alignmentElements);
        AscendC::LocalTensor<T> selfLocal = CopySelfIn(
            outer, axisStart, axisCount, innerStart, validInner, rowPitch);
        AscendC::LocalTensor<T> outputLocal = outputQueue_.AllocTensor<T>();
        const uint32_t tileElements = axisCount * rowPitch;

        AscendC::LocalTensor<int32_t> int8Accumulator;
        AscendC::LocalTensor<int32_t> int8Source;
        AscendC::LocalTensor<half> int8HalfScratch;
        AscendC::LocalTensor<half> int8SelectedScratch;
        if constexpr (AscendC::IsSameType<T, int8_t>::value) {
            AscendC::LocalTensor<uint8_t> work =
                int8WorkBuffer_.Get<uint8_t>();
            const uint32_t accumulatorBytes = tileElements * sizeof(int32_t);
            const uint32_t widenedSourceBytes = rowPitch * sizeof(int32_t);
            int8Accumulator = work.ReinterpretCast<int32_t>();
            int8Source = work[accumulatorBytes].ReinterpretCast<int32_t>();
            int8HalfScratch =
                work[accumulatorBytes + widenedSourceBytes]
                    .ReinterpretCast<half>();
            int8SelectedScratch =
                work[accumulatorBytes + widenedSourceBytes +
                    rowPitch * sizeof(half)]
                    .ReinterpretCast<half>();
            // 910B has no direct INT8 -> INT32 vector conversion. Widen each
            // row through FP16; every INT8 value is exactly representable.
            for (uint32_t row = 0; row < axisCount; ++row) {
                AscendC::Cast(
                    int8HalfScratch,
                    selfLocal[row * rowPitch],
                    AscendC::RoundMode::CAST_NONE,
                    rowPitch);
                AscendC::Cast(
                    int8Accumulator[row * rowPitch],
                    int8HalfScratch,
                    AscendC::RoundMode::CAST_RINT,
                    rowPitch);
            }
        } else if constexpr (AscendC::IsSameType<T, bfloat16_t>::value) {
            // 910B Vector Adds/Add has no native int8 or BF16 path. Keeping
            // the arithmetic in UB still removes the old
            // axis*inner*index GM loop and scans the index array only once
            // per destination tile. BF16 uses AddValues so each update keeps
            // the reference path's BF16 rounding point.
            for (uint32_t element = 0; element < tileElements; ++element) {
                outputLocal.SetValue(element, selfLocal.GetValue(element));
            }
        } else {
            AscendC::Adds(
                outputLocal,
                selfLocal,
                static_cast<T>(0),
                tileElements);
        }

        if (hasIndex) {
            for (uint64_t item = 0; item < tiling_.indexElements; ++item) {
                const int32_t destination = indexLocal.GetValue(item);
                if (destination < static_cast<int32_t>(axisStart) ||
                    destination >= static_cast<int32_t>(axisStart + axisCount)) {
                    continue;
                }
                AscendC::LocalTensor<T> sourceLocal = CopySourceIn(
                    outer, item, innerStart, validInner, rowPitch);
                const uint32_t localRow =
                    static_cast<uint32_t>(destination - axisStart);
                AscendC::LocalTensor<T> destinationLocal =
                    outputLocal[localRow * rowPitch];
                if constexpr (AscendC::IsSameType<T, int8_t>::value) {
                    AscendC::Cast(
                        int8HalfScratch,
                        sourceLocal,
                        AscendC::RoundMode::CAST_NONE,
                        rowPitch);
                    AscendC::Cast(
                        int8Source,
                        int8HalfScratch,
                        AscendC::RoundMode::CAST_RINT,
                        rowPitch);
                    AscendC::LocalTensor<int32_t> destinationAccumulator =
                        int8Accumulator[localRow * rowPitch];
                    AscendC::Add(
                        destinationAccumulator,
                        destinationAccumulator,
                        int8Source,
                        rowPitch);
                } else if constexpr (
                    AscendC::IsSameType<T, bfloat16_t>::value) {
                    for (uint32_t inner = 0; inner < validInner; ++inner) {
                        destinationLocal.SetValue(
                            inner,
                            AddValues(
                                destinationLocal.GetValue(inner),
                                sourceLocal.GetValue(inner)));
                    }
                } else {
                    AscendC::Add(
                        destinationLocal,
                        destinationLocal,
                        sourceLocal,
                        rowPitch);
                }
                sourceQueue_.FreeTensor(sourceLocal);
            }
        }

        if constexpr (AscendC::IsSameType<T, int8_t>::value) {
            AscendC::LocalTensor<uint8_t> outputBytes =
                outputLocal.template ReinterpretCast<uint8_t>();
            for (uint32_t row = 0; row < axisCount; ++row) {
                AscendC::LocalTensor<int32_t> accumulatorRow =
                    int8Accumulator[row * rowPitch];
                AscendC::Duplicate(int8Source, static_cast<int32_t>(255), rowPitch);
                AscendC::And(
                    accumulatorRow,
                    accumulatorRow,
                    int8Source,
                    static_cast<int32_t>(rowPitch));
                AscendC::LocalTensor<uint8_t> sourceWorkBytes =
                    int8Source.template ReinterpretCast<uint8_t>();
                AscendC::LocalTensor<int16_t> int8NarrowScratch =
                    sourceWorkBytes.ReinterpretCast<int16_t>();
                AscendC::Cast(
                    int8NarrowScratch,
                    accumulatorRow,
                    AscendC::RoundMode::CAST_NONE,
                    rowPitch);
                AscendC::Cast(
                    int8HalfScratch,
                    int8NarrowScratch,
                    AscendC::RoundMode::CAST_RINT,
                    rowPitch);
                // Convert the modulo byte [0, 255] to signed INT8 range.
                // ShiftRight is logical on this target, so use an explicit
                // half comparison and select rather than bit sign-extension.
                AscendC::LocalTensor<half> adjusted =
                    sourceWorkBytes.ReinterpretCast<half>();
                AscendC::LocalTensor<uint8_t> highByteMask =
                    sourceWorkBytes[rowPitch * sizeof(half)];
                AscendC::Adds(
                    adjusted,
                    int8HalfScratch,
                    static_cast<half>(-256),
                    rowPitch);
                AscendC::CompareScalar(
                    highByteMask,
                    int8HalfScratch,
                    static_cast<half>(127),
                    AscendC::CMPMODE::GT,
                    rowPitch);
                AscendC::Select(
                    int8SelectedScratch,
                    highByteMask,
                    adjusted,
                    int8HalfScratch,
                    AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE,
                    rowPitch);
                AscendC::Cast(
                    outputBytes[row * rowPitch],
                    int8SelectedScratch,
                    AscendC::RoundMode::CAST_RINT,
                    rowPitch);
            }
        }

        selfQueue_.FreeTensor(selfLocal);
        outputQueue_.EnQue(outputLocal);
        outputLocal = outputQueue_.DeQue<T>();
        CopyOutput(
            outer, axisStart, axisCount, innerStart,
            validInner, rowPitch, outputLocal);
        outputQueue_.FreeTensor(outputLocal);
    }

    __aicore__ inline AscendC::LocalTensor<T> CopySelfIn(
        uint64_t outer,
        uint64_t axisStart,
        uint32_t axisCount,
        uint64_t innerStart,
        uint32_t validInner,
        uint32_t rowPitch)
    {
        AscendC::LocalTensor<T> local = selfQueue_.AllocTensor<T>();
        const uint32_t typeBytes = sizeof(T);
        const uint32_t blockBytes = validInner * typeBytes;
        const uint64_t sourceGapBytes =
            (tiling_.innerElements - validInner) * typeBytes;
        const AscendC::DataCopyPadExtParams<T> padParams{
            true,
            0,
            static_cast<uint8_t>(rowPitch - validInner),
            static_cast<T>(0),
        };
        const uint64_t gmOffset =
            (outer * tiling_.axisElements + axisStart) * tiling_.innerElements +
            innerStart;
        const bool contiguousAligned =
            sourceGapBytes == 0 && rowPitch == validInner &&
            (gmOffset * typeBytes) % UB_ALIGN_BYTES == 0;
        if (contiguousAligned) {
            AscendC::DataCopy(
                local,
                self_[gmOffset],
                axisCount * validInner);
        } else if (sourceGapBytes <= 0xffffffffULL) {
            const AscendC::DataCopyExtParams copyParams{
                static_cast<uint16_t>(axisCount),
                blockBytes,
                static_cast<uint32_t>(sourceGapBytes),
                0,
                0,
            };
            AscendC::DataCopyPad(local, self_[gmOffset], copyParams, padParams);
        } else {
            const AscendC::DataCopyExtParams oneRow{1, blockBytes, 0, 0, 0};
            for (uint32_t row = 0; row < axisCount; ++row) {
                AscendC::DataCopyPad(
                    local[row * rowPitch],
                    self_[gmOffset + static_cast<uint64_t>(row) * tiling_.innerElements],
                    oneRow,
                    padParams);
            }
        }
        selfQueue_.EnQue(local);
        return selfQueue_.DeQue<T>();
    }

    __aicore__ inline AscendC::LocalTensor<T> CopySourceIn(
        uint64_t outer,
        uint64_t item,
        uint64_t innerStart,
        uint32_t validInner,
        uint32_t rowPitch)
    {
        AscendC::LocalTensor<T> local = sourceQueue_.AllocTensor<T>();
        const AscendC::DataCopyExtParams copyParams{
            1,
            validInner * static_cast<uint32_t>(sizeof(T)),
            0,
            0,
            0,
        };
        const AscendC::DataCopyPadExtParams<T> padParams{
            true,
            0,
            static_cast<uint8_t>(rowPitch - validInner),
            static_cast<T>(0),
        };
        const uint64_t gmOffset =
            (outer * tiling_.indexElements + item) * tiling_.innerElements +
            innerStart;
        if (rowPitch == validInner &&
            (gmOffset * sizeof(T)) % UB_ALIGN_BYTES == 0) {
            AscendC::DataCopy(local, source_[gmOffset], validInner);
        } else {
            AscendC::DataCopyPad(
                local, source_[gmOffset], copyParams, padParams);
        }
        sourceQueue_.EnQue(local);
        return sourceQueue_.DeQue<T>();
    }

    __aicore__ inline void CopyOutput(
        uint64_t outer,
        uint64_t axisStart,
        uint32_t axisCount,
        uint64_t innerStart,
        uint32_t validInner,
        uint32_t rowPitch,
        AscendC::LocalTensor<T> local)
    {
        const uint32_t typeBytes = sizeof(T);
        const uint32_t blockBytes = validInner * typeBytes;
        const uint32_t sourceStrideBlocks =
            (rowPitch - validInner) * typeBytes / UB_ALIGN_BYTES;
        const bool sourceGapIsBlockAligned =
            (rowPitch - validInner) * typeBytes % UB_ALIGN_BYTES == 0;
        const uint64_t destinationGapBytes =
            (tiling_.innerElements - validInner) * typeBytes;
        const uint64_t gmOffset =
            (outer * tiling_.axisElements + axisStart) * tiling_.innerElements +
            innerStart;
        const bool contiguousAligned =
            destinationGapBytes == 0 && rowPitch == validInner &&
            (gmOffset * typeBytes) % UB_ALIGN_BYTES == 0;
        if (contiguousAligned) {
            AscendC::DataCopy(
                output_[gmOffset],
                local,
                axisCount * validInner);
        } else if (sourceGapIsBlockAligned &&
            destinationGapBytes <= 0xffffffffULL) {
            const AscendC::DataCopyExtParams copyParams{
                static_cast<uint16_t>(axisCount),
                blockBytes,
                sourceStrideBlocks,
                static_cast<uint32_t>(destinationGapBytes),
                0,
            };
            AscendC::DataCopyPad(output_[gmOffset], local, copyParams);
        } else {
            const AscendC::DataCopyExtParams oneRow{1, blockBytes, 0, 0, 0};
            for (uint32_t row = 0; row < axisCount; ++row) {
                AscendC::DataCopyPad(
                    output_[gmOffset + static_cast<uint64_t>(row) * tiling_.innerElements],
                    local[row * rowPitch],
                    oneRow);
            }
        }
    }

    IndexAddTiling tiling_{};
    AscendC::GlobalTensor<T> self_;
    AscendC::GlobalTensor<int32_t> index_;
    AscendC::GlobalTensor<T> source_;
    AscendC::GlobalTensor<T> output_;
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> indexQueue_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> selfQueue_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> sourceQueue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> outputQueue_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> int8WorkBuffer_;
};

}  // namespace device

extern "C" __global__ __aicore__ void index_add(
    GM_ADDR self,
    GM_ADDR index,
    GM_ADDR source,
    GM_ADDR output,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(IndexAddTiling);
    GET_TILING_DATA(tilingData, tiling);
    if (TILING_KEY_IS(1)) {
        device::KernelIndexAddFast<DTYPE_SELF> op;
        op.Init(self, index, source, output, tilingData);
        op.Process();
    } else {
        device::KernelIndexAddScalar<DTYPE_SELF> op;
        op.Init(self, index, source, output, tilingData);
        op.Process();
    }
}
