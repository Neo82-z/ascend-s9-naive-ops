#include "kernel_operator.h"
#include "../op_host/index_add_tiling.h"
#include "../op_host/index_add_bf16_plan.h"

#ifndef CONFIG_ROUTE_PROBE_MASK
#define CONFIG_ROUTE_PROBE_MASK 0
#endif

#ifndef CONFIG_BF16_VECTOR_ACCUMULATE
#define CONFIG_BF16_VECTOR_ACCUMULATE 0
#endif

namespace device {

constexpr uint32_t ROUTE_PROBE_REPEATS = 3;

template <uint32_t Key>
__aicore__ inline uint32_t RouteRepeats()
{
    return (CONFIG_ROUTE_PROBE_MASK & (1U << Key)) != 0
        ? ROUTE_PROBE_REPEATS
        : 1U;
}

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

template <
    typename T,
    bool StreamIndex = false,
    bool VectorFilter = StreamIndex>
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
        // Source rows are consumed once by this destination-owned schedule.
        // Do not allocate the long one-way stream into B4's 96 MiB L2; keep
        // the resident index and destination/self traffic on the normal path.
        source_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(output), selfElements);

        const uint32_t rowTileBytes =
            tiling_.tileAxisElements * tiling_.tileRowPitchElements * sizeof(T);
        const uint32_t sourceTileBytes =
            tiling_.tileRowPitchElements * sizeof(T);
        pipe_.InitBuffer(indexQueue_, 1, tiling_.indexBufferBytes);
        pipe_.InitBuffer(selfQueue_, 1, rowTileBytes);
        pipe_.InitBuffer(sourceQueue_, 1, sourceTileBytes);
        if constexpr (CONFIG_BF16_VECTOR_ACCUMULATE &&
                      AscendC::IsSameType<T, bfloat16_t>::value) {
            // Independent of tile width: 2 * 256 * sizeof(float) = 2048 B.
            // Uses 2KiB of the Host's existing 8KiB reserve; tiling is unchanged.
            pipe_.InitBuffer(bf16WorkBuffer_, index_add_plan::BF16_VECTOR_WORK_BYTES);
        }
        if constexpr (VectorFilter) {
            const uint32_t indexCapacity =
                tiling_.indexBufferBytes / sizeof(int32_t);
            const uint32_t maskBytes = AlignUpU32(
                (indexCapacity + 7U) / 8U, UB_ALIGN_BYTES);
            pipe_.InitBuffer(
                indexFilterBuffer_,
                tiling_.indexBufferBytes + 2U * maskBytes);
        }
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
                accumulatorBytes + widenedSourceBytes + halfScratchBytes);
        }
    }

    __aicore__ inline void Process()
    {
        AscendC::LocalTensor<int32_t> indexLocal;
        const bool hasIndex = tiling_.indexElements != 0;
        if constexpr (!StreamIndex) {
            if (hasIndex) {
                indexLocal = LoadIndexRange(
                    0, static_cast<uint32_t>(tiling_.indexElements));
                // The resident index queue is VECIN, but its consumer is
                // Scalar GetValue rather than a Vector instruction. DeQue
                // does not fully express that dependency on 910B.
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }

        const uint64_t block = AscendC::GetBlockIdx();
        const uint64_t taskStart =
            tiling_.taskCount * block / tiling_.fastBlockDim;
        const uint64_t taskEnd =
            tiling_.taskCount * (block + 1U) / tiling_.fastBlockDim;
        // Host creates several fine ownership tasks per core to keep the
        // final partial range balanced. They are contiguous for each block,
        // so do not turn every artificial task boundary into a fresh scan of
        // the complete resident index. Coalesce the owned interval here and
        // split only at a real outer boundary or the physical UB axis tile.
        uint64_t row = taskStart * tiling_.taskRows;
        const uint64_t rowEnd = MinU64(
            taskEnd * tiling_.taskRows, tiling_.sliceCount);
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

        if constexpr (!StreamIndex) {
            if (hasIndex) {
                AscendC::PipeBarrier<PIPE_ALL>();
                indexQueue_.FreeTensor(indexLocal);
            }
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

    __aicore__ inline AscendC::LocalTensor<int32_t> LoadIndexRange(
        uint64_t indexOffset,
        uint32_t indexCount)
    {
        AscendC::LocalTensor<int32_t> local =
            indexQueue_.AllocTensor<int32_t>();
        const AscendC::DataCopyExtParams copyParams{
            1,
            indexCount * static_cast<uint32_t>(sizeof(int32_t)),
            0,
            0,
            0,
        };
        // DataCopyPad may only fill the remainder of the final 32-byte data
        // block.  The Vector-filter queue is physically reserved to a full
        // 64-element Compare repeat by the Host, but asking MTE2 to append
        // the whole repeat tail (for example 63 INT32 values for Q=1025) is
        // an illegal MTE configuration on 910B.  Copy only through the DMA
        // boundary here; Compare may read the reserved, uninitialised repeat
        // tail, whose mask bits are ignored by the itemCount guard.
        const uint32_t paddedElements = AlignUpU32(
            indexCount, UB_ALIGN_BYTES / sizeof(int32_t));
        const AscendC::DataCopyPadExtParams<int32_t> padParams{
            true,
            0,
            static_cast<uint8_t>(paddedElements - indexCount),
            0,
        };
        AscendC::DataCopyPad(
            local, index_[indexOffset], copyParams, padParams);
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
        AscendC::LocalTensor<T> outputLocal = CopySelfIn(
            outer, axisStart, axisCount, innerStart, validInner, rowPitch);
        const uint32_t tileElements = axisCount * rowPitch;

        AscendC::LocalTensor<int32_t> int8Accumulator;
        AscendC::LocalTensor<int32_t> int8Source;
        AscendC::LocalTensor<half> int8HalfScratch;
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
            // 910B has no direct INT8 -> INT32 vector conversion. Widen each
            // row through FP16; every INT8 value is exactly representable.
            for (uint32_t row = 0; row < axisCount; ++row) {
                AscendC::Cast(
                    int8HalfScratch,
                    outputLocal[row * rowPitch],
                    AscendC::RoundMode::CAST_NONE,
                    rowPitch);
                AscendC::Cast(
                    int8Accumulator[row * rowPitch],
                    int8HalfScratch,
                    AscendC::RoundMode::CAST_RINT,
                    rowPitch);
            }
        }

        if (hasIndex) {
            if constexpr (StreamIndex) {
                const uint32_t indexCapacity =
                    tiling_.indexBufferBytes / sizeof(int32_t);
                for (uint64_t itemStart = 0;
                     itemStart < tiling_.indexElements;
                     itemStart += indexCapacity) {
                    const uint32_t itemCount = MinU32(
                        indexCapacity, tiling_.indexElements - itemStart);
                    AscendC::LocalTensor<int32_t> streamedIndex =
                        LoadIndexRange(itemStart, itemCount);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AccumulateFilteredIndexRange(
                        outer, axisStart, axisCount, innerStart, validInner,
                        rowPitch, itemStart, itemCount, streamedIndex,
                        outputLocal, int8Accumulator, int8Source,
                        int8HalfScratch);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    indexQueue_.FreeTensor(streamedIndex);
                }
            } else if constexpr (VectorFilter) {
                AccumulateFilteredIndexRange(
                    outer, axisStart, axisCount, innerStart, validInner,
                    rowPitch, 0, tiling_.indexElements, indexLocal,
                    outputLocal, int8Accumulator, int8Source,
                    int8HalfScratch);
            } else {
                AccumulateIndexRange(
                    outer, axisStart, axisCount, innerStart, validInner,
                    rowPitch, 0, tiling_.indexElements, indexLocal,
                    outputLocal, int8Accumulator, int8Source,
                    int8HalfScratch);
            }
        }

        if constexpr (AscendC::IsSameType<T, int8_t>::value) {
            // The 910B vector narrowing chains tested here do not preserve
            // signed INT8 modulo semantics for negative results. Keep the
            // expensive repeated additions in Vector, then narrow each final
            // element exactly once in Scalar.
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t row = 0; row < axisCount; ++row) {
                AscendC::LocalTensor<int32_t> accumulatorRow =
                    int8Accumulator[row * rowPitch];
                AscendC::LocalTensor<int8_t> outputRow =
                    outputLocal[row * rowPitch];
                AscendC::LocalTensor<uint64_t> outputWords =
                    outputRow.ReinterpretCast<uint64_t>();
                uint32_t inner = 0;
                // Store eight exact modulo-256 results with one Scalar UB
                // transaction.  This preserves signed INT8 bit patterns and
                // leaves the unaligned tail on the typed fallback.
                for (; inner + 8U <= validInner; inner += 8U) {
                    uint64_t packed = 0;
#pragma unroll
                    for (uint32_t lane = 0; lane < 8U; ++lane) {
                        const uint8_t bits = static_cast<uint8_t>(
                            accumulatorRow.GetValue(inner + lane));
                        packed |= static_cast<uint64_t>(bits) << (lane * 8U);
                    }
                    outputWords.SetValue(inner / 8U, packed);
                }
                for (; inner < validInner; ++inner) {
                    outputRow.SetValue(
                        inner,
                        static_cast<int8_t>(accumulatorRow.GetValue(inner)));
                }
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        // selfQueue_ normally expresses MTE2 -> Vector ownership. This path
        // deliberately reuses that physical slot as the final MTE3 source;
        // explicit barriers make the changed pipe role visible before the
        // slot is returned and reused by the next axis tile.
        AscendC::PipeBarrier<PIPE_ALL>();
        CopyOutput(
            outer, axisStart, axisCount, innerStart,
            validInner, rowPitch, outputLocal);
        AscendC::PipeBarrier<PIPE_ALL>();
        selfQueue_.FreeTensor(outputLocal);
    }

    __aicore__ inline void AccumulateIndexRange(
        uint64_t outer,
        uint64_t axisStart,
        uint32_t axisCount,
        uint64_t innerStart,
        uint32_t validInner,
        uint32_t rowPitch,
        uint64_t itemStart,
        uint64_t itemCount,
        AscendC::LocalTensor<int32_t> indexLocal,
        AscendC::LocalTensor<T> outputLocal,
        AscendC::LocalTensor<int32_t> int8Accumulator,
        AscendC::LocalTensor<int32_t> int8Source,
        AscendC::LocalTensor<half> int8HalfScratch)
    {
        // Scalar is the dominant pipe for long-index key1/key3: every AIV
        // classifies the complete INT32 index array even though only a small
        // fraction belongs to its destination range.  Consume two entries per
        // UB load so the classification loop issues half as many ScalarLDSTs;
        // source order and duplicate accumulation order remain unchanged.
        AscendC::LocalTensor<uint64_t> indexWords =
            indexLocal.ReinterpretCast<uint64_t>();
        uint64_t localItem = 0;
        for (; localItem + 1U < itemCount; localItem += 2U) {
            const uint64_t packed = indexWords.GetValue(localItem / 2U);
            const int32_t destination0 = static_cast<int32_t>(
                static_cast<uint32_t>(packed));
            const int32_t destination1 = static_cast<int32_t>(
                static_cast<uint32_t>(packed >> 32U));
            AccumulateIndexItem(
                destination0, itemStart + localItem,
                outer, axisStart, axisCount, innerStart, validInner,
                rowPitch, outputLocal, int8Accumulator, int8Source,
                int8HalfScratch);
            AccumulateIndexItem(
                destination1, itemStart + localItem + 1U,
                outer, axisStart, axisCount, innerStart, validInner,
                rowPitch, outputLocal, int8Accumulator, int8Source,
                int8HalfScratch);
        }
        if (localItem < itemCount) {
            AccumulateIndexItem(
                indexLocal.GetValue(localItem), itemStart + localItem,
                outer, axisStart, axisCount, innerStart, validInner,
                rowPitch, outputLocal, int8Accumulator, int8Source,
                int8HalfScratch);
        }
    }

    __aicore__ inline void AccumulateFilteredIndexRange(
        uint64_t outer,
        uint64_t axisStart,
        uint32_t axisCount,
        uint64_t innerStart,
        uint32_t validInner,
        uint32_t rowPitch,
        uint64_t itemStart,
        uint64_t itemCount,
        AscendC::LocalTensor<int32_t> indexLocal,
        AscendC::LocalTensor<T> outputLocal,
        AscendC::LocalTensor<int32_t> int8Accumulator,
        AscendC::LocalTensor<int32_t> int8Source,
        AscendC::LocalTensor<half> int8HalfScratch)
    {
        const uint32_t indexCapacity =
            tiling_.indexBufferBytes / sizeof(int32_t);
        const uint32_t paddedCount = AlignUpU32(
            static_cast<uint32_t>(itemCount), 64U);
        const uint32_t maskCapacityBytes = AlignUpU32(
            (indexCapacity + 7U) / 8U, UB_ALIGN_BYTES);
        AscendC::LocalTensor<uint8_t> storage =
            indexFilterBuffer_.Get<uint8_t>();
        AscendC::LocalTensor<int32_t> bounded =
            storage.ReinterpretCast<int32_t>();
        AscendC::LocalTensor<uint8_t> lowerMask =
            storage[tiling_.indexBufferBytes];
        AscendC::LocalTensor<uint8_t> upperMask =
            lowerMask[maskCapacityBytes];

        // Convert the destination-range predicate to a packed vector mask.
        // The Scalar loop then visits only set bits, while ctz preserves the
        // original source order required by duplicate indices.
        AscendC::Maxs(
            bounded,
            indexLocal,
            static_cast<int32_t>(axisStart),
            static_cast<int32_t>(paddedCount));
        AscendC::Compare(
            lowerMask,
            bounded,
            indexLocal,
            AscendC::CMPMODE::EQ,
            paddedCount);
        AscendC::Mins(
            bounded,
            indexLocal,
            static_cast<int32_t>(axisStart + axisCount - 1U),
            static_cast<int32_t>(paddedCount));
        AscendC::Compare(
            upperMask,
            bounded,
            indexLocal,
            AscendC::CMPMODE::EQ,
            paddedCount);
        const uint32_t validMaskBytes = (paddedCount + 7U) / 8U;
        AscendC::And(
            lowerMask,
            lowerMask,
            upperMask,
            static_cast<int32_t>(validMaskBytes));
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::LocalTensor<uint64_t> maskWords =
            lowerMask.ReinterpretCast<uint64_t>();
        const uint32_t wordCount = (validMaskBytes + 7U) / 8U;
        for (uint32_t word = 0; word < wordCount; ++word) {
            uint64_t selected = maskWords.GetValue(word);
            while (selected != 0U) {
                const uint32_t bit =
                    static_cast<uint32_t>(__builtin_ctzll(selected));
                const uint64_t localItem =
                    static_cast<uint64_t>(word) * 64U + bit;
                if (localItem >= itemCount) break;
                AccumulateIndexItem(
                    indexLocal.GetValue(localItem),
                    itemStart + localItem,
                    outer, axisStart, axisCount, innerStart, validInner,
                    rowPitch, outputLocal, int8Accumulator, int8Source,
                    int8HalfScratch);
                selected &= selected - 1U;
            }
        }
    }

    __aicore__ inline void AccumulateIndexItem(
        int32_t destination,
        uint64_t item,
        uint64_t outer,
        uint64_t axisStart,
        uint32_t axisCount,
        uint64_t innerStart,
        uint32_t validInner,
        uint32_t rowPitch,
        AscendC::LocalTensor<T> outputLocal,
        AscendC::LocalTensor<int32_t> int8Accumulator,
        AscendC::LocalTensor<int32_t> int8Source,
        AscendC::LocalTensor<half> int8HalfScratch)
    {
        if (destination < static_cast<int32_t>(axisStart) ||
            destination >= static_cast<int32_t>(axisStart + axisCount)) {
            return;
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
        } else if constexpr (AscendC::IsSameType<T, bfloat16_t>::value) {
            if constexpr (CONFIG_BF16_VECTOR_ACCUMULATE) {
                AscendC::LocalTensor<float> lhs = bf16WorkBuffer_.Get<float>();
                constexpr uint32_t chunk = index_add_plan::BF16_VECTOR_CHUNK;
                AscendC::LocalTensor<float> rhs = lhs[chunk];
                // Keep original item order and round back to BF16 after
                // *every* source update. Accumulating multiple updates in
                // FP32 would change duplicate-index rounding semantics.
                for (uint32_t inner = 0; inner < validInner; inner += chunk) {
                    const uint32_t count = MinU32(chunk, validInner - inner);
                    AscendC::Cast(lhs, destinationLocal[inner], AscendC::RoundMode::CAST_NONE, count);
                    AscendC::Cast(rhs, sourceLocal[inner], AscendC::RoundMode::CAST_NONE, count);
                    AscendC::Add(lhs, lhs, rhs, count);
                    AscendC::Cast(destinationLocal[inner], lhs, AscendC::RoundMode::CAST_RINT, count);
                }
            } else {
                for (uint32_t inner = 0; inner < validInner; ++inner) {
                    destinationLocal.SetValue(
                        inner,
                        AddValues(
                            destinationLocal.GetValue(inner),
                            sourceLocal.GetValue(inner)));
                }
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
    AscendC::TBuf<AscendC::TPosition::VECCALC> bf16WorkBuffer_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> int8WorkBuffer_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> indexFilterBuffer_;
};

// Source-order executor without atomics.  A task exclusively owns one
// [outer, destination-axis shard, inner stripe] output rectangle.  It copies
// that rectangle from self once, scans index in source order once, and applies
// every matching source row directly to its disjoint output stripe.  Different
// AIVs can therefore update in parallel without write conflicts, while
// duplicate-index accumulation order remains identical to the reference.
template <typename T>
class KernelIndexAddInnerOwned {
public:
    __aicore__ inline void Init(
        GM_ADDR self,
        GM_ADDR index,
        GM_ADDR source,
        GM_ADDR output,
        const IndexAddTiling &tiling)
    {
        tiling_ = tiling;
        const uint64_t selfElements =
            tiling_.sliceCount * tiling_.innerElements;
        const uint64_t sourceElements =
            tiling_.outerElements * tiling_.indexElements *
            tiling_.innerElements;
        self_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(self), selfElements);
        index_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t *>(index), tiling_.indexElements);
        source_.SetGlobalBuffer(
            reinterpret_cast<__gm__ T *>(source), sourceElements);
        // Source-order ownership consumes source rows once, while destination
        // rows can be revisited by duplicate indices. Preserve the latter in
        // L2 and keep the one-way source stream from evicting them on B4.
        source_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        output_.SetGlobalBuffer(
            reinterpret_cast<__gm__ T *>(output), selfElements);

        const uint32_t rowBytes =
            tiling_.tileRowPitchElements * static_cast<uint32_t>(sizeof(T));
        const uint32_t rectangleBytes =
            tiling_.tileAxisElements * rowBytes;
        pipe_.InitBuffer(indexQueue_, 1, tiling_.indexBufferBytes);
        pipe_.InitBuffer(destinationQueue_, 1, rectangleBytes);
        pipe_.InitBuffer(
            sourceQueue_,
            1,
            tiling_.sourceBatchRows * rowBytes);
        pipe_.InitBuffer(outputQueue_, 1, rectangleBytes);
        if (tiling_.sourceBatchRows > 1U &&
            tiling_.tileRowPitchElements != tiling_.tileInnerElements) {
            const uint32_t batchElements =
                tiling_.sourceBatchRows * tiling_.tileRowPitchElements;
            pipe_.InitBuffer(
                sourceRepackBuffer_, batchElements * sizeof(T));
            pipe_.InitBuffer(
                sourceOffsetBuffer_, batchElements * sizeof(uint32_t));
        }
    }

    __aicore__ inline void Process()
    {
        const bool hasIndex = tiling_.indexElements != 0;
        AscendC::LocalTensor<int32_t> indexLocal;
        if (hasIndex) {
            indexLocal = LoadIndex();
            // The resident index is consumed by Scalar GetValue.  Express the
            // VECIN-to-Scalar dependency explicitly on 910B.
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        AscendC::LocalTensor<uint32_t> sourceRepackOffsets;
        if (tiling_.sourceBatchRows > 1U &&
            tiling_.tileRowPitchElements != tiling_.tileInnerElements) {
            sourceRepackOffsets = BuildSourceRepackOffsets();
        }

        const uint64_t innerTiles = CeilDivU64(
            tiling_.innerElements, tiling_.tileInnerElements);
        const uint64_t axisShards = CeilDivU64(
            tiling_.axisElements, tiling_.taskRows);
        const uint64_t tasksPerOuter = axisShards * innerTiles;
        const uint64_t block = AscendC::GetBlockIdx();
        const uint64_t taskStart =
            tiling_.taskCount * block / tiling_.fastBlockDim;
        const uint64_t taskEnd =
            tiling_.taskCount * (block + 1U) / tiling_.fastBlockDim;

        for (uint64_t task = taskStart; task < taskEnd; ++task) {
            const uint64_t outer = task / tasksPerOuter;
            const uint64_t withinOuter = task - outer * tasksPerOuter;
            const uint64_t axisShard = withinOuter / innerTiles;
            const uint64_t innerTile = withinOuter - axisShard * innerTiles;
            const uint64_t axisStart = axisShard * tiling_.taskRows;
            const uint32_t axisCount = static_cast<uint32_t>(MinU64(
                tiling_.taskRows, tiling_.axisElements - axisStart));
            const uint64_t innerStart =
                innerTile * tiling_.tileInnerElements;
            const uint32_t validInner = static_cast<uint32_t>(MinU64(
                tiling_.tileInnerElements,
                tiling_.innerElements - innerStart));

            InitializeOwnedRectangle(
                outer, axisStart, axisCount, innerStart, validInner);
            if (hasIndex) {
                AccumulateOwnedRectangle(
                    outer, axisStart, axisCount, innerStart, validInner,
                    indexLocal, sourceRepackOffsets);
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

    __aicore__ inline uint64_t CeilDivU64(
        uint64_t value,
        uint64_t divisor) const
    {
        return value / divisor + static_cast<uint64_t>(value % divisor != 0);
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
        const uint32_t paddedElements =
            tiling_.indexBufferBytes / sizeof(int32_t);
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

    __aicore__ inline void InitializeOwnedRectangle(
        uint64_t outer,
        uint64_t axisStart,
        uint32_t axisCount,
        uint64_t innerStart,
        uint32_t validInner)
    {
        const uint32_t rowPitch = tiling_.tileRowPitchElements;
        for (uint32_t rowStart = 0;
             rowStart < axisCount;
             rowStart += tiling_.tileAxisElements) {
            const uint32_t rows = static_cast<uint32_t>(MinU64(
                tiling_.tileAxisElements, axisCount - rowStart));
            const uint64_t gmOffset =
                ((outer * tiling_.axisElements + axisStart + rowStart) *
                 tiling_.innerElements) + innerStart;
            const uint32_t blockBytes =
                validInner * static_cast<uint32_t>(sizeof(T));
            const AscendC::DataCopyExtParams inputParams{
                static_cast<uint16_t>(rows),
                blockBytes,
                static_cast<uint32_t>(
                    (tiling_.innerElements - validInner) * sizeof(T)),
                // DataCopyPad appends padRight values to every destination
                // block. Adding the same logical gap as dstStride would count
                // the UB row padding twice and can make MTE2 write past the
                // queue slot for sub-32-byte logical rows.
                0,
                0,
            };
            const uint32_t alignmentElements = UB_ALIGN_BYTES / sizeof(T);
            const uint32_t paddedInner = AlignUpU32(
                validInner, alignmentElements);
            const AscendC::DataCopyPadExtParams<T> padParams{
                true,
                0,
                static_cast<uint8_t>(paddedInner - validInner),
                static_cast<T>(0),
            };

            AscendC::LocalTensor<T> inputLocal =
                destinationQueue_.AllocTensor<T>();
            AscendC::DataCopyPad(
                inputLocal, self_[gmOffset], inputParams, padParams);
            destinationQueue_.EnQue(inputLocal);
            inputLocal = destinationQueue_.DeQue<T>();

            AscendC::LocalTensor<T> outputLocal =
                outputQueue_.AllocTensor<T>();
            AscendC::Adds(
                outputLocal,
                inputLocal,
                static_cast<T>(0),
                rows * rowPitch);
            destinationQueue_.FreeTensor(inputLocal);
            outputQueue_.EnQue(outputLocal);
            outputLocal = outputQueue_.DeQue<T>();

            const uint32_t localGapBytes =
                (rowPitch - validInner) * static_cast<uint32_t>(sizeof(T));
            const uint32_t globalGapBytes = static_cast<uint32_t>(
                (tiling_.innerElements - validInner) * sizeof(T));
            if (localGapBytes % UB_ALIGN_BYTES == 0) {
                // On UB->GM the source stride is expressed in 32-byte data
                // blocks. Passing a byte count here walks far beyond the UB
                // slot when a padded row is narrow.
                const AscendC::DataCopyExtParams outputParams{
                    static_cast<uint16_t>(rows),
                    blockBytes,
                    localGapBytes / UB_ALIGN_BYTES,
                    globalGapBytes,
                    0,
                };
                AscendC::DataCopyPad(
                    output_[gmOffset], outputLocal, outputParams);
            } else {
                const AscendC::DataCopyExtParams oneRow{
                    1, blockBytes, 0, 0, 0};
                for (uint32_t row = 0; row < rows; ++row) {
                    AscendC::DataCopyPad(
                        output_[gmOffset +
                            static_cast<uint64_t>(row) *
                                tiling_.innerElements],
                        outputLocal[row * rowPitch],
                        oneRow);
                }
            }
            outputQueue_.FreeTensor(outputLocal);
        }
    }

    __aicore__ inline void AccumulateOwnedRectangle(
        uint64_t outer,
        uint64_t axisStart,
        uint32_t axisCount,
        uint64_t innerStart,
        uint32_t validInner,
        AscendC::LocalTensor<int32_t> indexLocal,
        AscendC::LocalTensor<uint32_t> sourceRepackOffsets)
    {
        const uint32_t rowPitch = tiling_.tileRowPitchElements;
        const bool ownsCompleteAxis =
            axisStart == 0 && axisCount == tiling_.axisElements;
        const bool ownsCompleteInner =
            innerStart == 0 && validInner == tiling_.innerElements;
        if (tiling_.sourceBatchRows > 1U &&
            ownsCompleteAxis && ownsCompleteInner) {
            AccumulatePackedSourceBatches(
                outer,
                axisStart,
                axisCount,
                innerStart,
                validInner,
                rowPitch,
                indexLocal,
                sourceRepackOffsets);
            return;
        }
        for (uint64_t item = 0; item < tiling_.indexElements; ++item) {
            const int32_t destination = indexLocal.GetValue(item);
            if (destination < static_cast<int32_t>(axisStart) ||
                destination >= static_cast<int32_t>(axisStart + axisCount)) {
                continue;
            }
            const uint64_t destinationOffset =
                ((outer * tiling_.axisElements +
                  static_cast<uint64_t>(destination)) *
                 tiling_.innerElements) + innerStart;
            const uint64_t sourceOffset =
                ((outer * tiling_.indexElements + item) *
                 tiling_.innerElements) + innerStart;
            AscendC::LocalTensor<T> destinationLocal = LoadRow(
                destinationQueue_, output_, destinationOffset,
                validInner, rowPitch);
            AscendC::LocalTensor<T> sourceLocal = LoadRow(
                sourceQueue_, source_, sourceOffset, validInner, rowPitch);
            AscendC::LocalTensor<T> outputLocal =
                outputQueue_.AllocTensor<T>();
            AscendC::Add(
                outputLocal, destinationLocal, sourceLocal, rowPitch);
            destinationQueue_.FreeTensor(destinationLocal);
            sourceQueue_.FreeTensor(sourceLocal);
            outputQueue_.EnQue(outputLocal);
            outputLocal = outputQueue_.DeQue<T>();
            StoreRow(output_, destinationOffset, validInner, outputLocal);
            outputQueue_.FreeTensor(outputLocal);
        }
    }

    __aicore__ inline void AccumulatePackedSourceBatches(
        uint64_t outer,
        uint64_t axisStart,
        uint32_t axisCount,
        uint64_t innerStart,
        uint32_t validInner,
        uint32_t rowPitch,
        AscendC::LocalTensor<int32_t> indexLocal,
        AscendC::LocalTensor<uint32_t> sourceRepackOffsets)
    {
        for (uint64_t itemStart = 0;
             itemStart < tiling_.indexElements;
             itemStart += tiling_.sourceBatchRows) {
            const uint32_t rows = static_cast<uint32_t>(MinU64(
                tiling_.sourceBatchRows,
                tiling_.indexElements - itemStart));
            AscendC::LocalTensor<T> packedSource = LoadPackedSourceRows(
                outer,
                itemStart,
                rows,
                innerStart,
                validInner,
                rowPitch);
            AscendC::LocalTensor<T> sourceLocal = packedSource;
            if (rowPitch != validInner) {
                sourceLocal = RepackSourceRows(
                    packedSource,
                    sourceRepackOffsets,
                    rows,
                    rowPitch);
            }

            for (uint32_t localItem = 0; localItem < rows; ++localItem) {
                const int32_t destination =
                    indexLocal.GetValue(itemStart + localItem);
                if (destination < static_cast<int32_t>(axisStart) ||
                    destination >=
                        static_cast<int32_t>(axisStart + axisCount)) {
                    continue;
                }
                const uint64_t destinationOffset =
                    ((outer * tiling_.axisElements +
                      static_cast<uint64_t>(destination)) *
                     tiling_.innerElements) + innerStart;
                AscendC::LocalTensor<T> destinationLocal = LoadRow(
                    destinationQueue_,
                    output_,
                    destinationOffset,
                    validInner,
                    rowPitch);
                AscendC::LocalTensor<T> outputLocal =
                    outputQueue_.AllocTensor<T>();
                AscendC::Add(
                    outputLocal,
                    destinationLocal,
                    sourceLocal[localItem * rowPitch],
                    rowPitch);
                destinationQueue_.FreeTensor(destinationLocal);
                outputQueue_.EnQue(outputLocal);
                outputLocal = outputQueue_.DeQue<T>();
                StoreRow(
                    output_, destinationOffset, validInner, outputLocal);
                outputQueue_.FreeTensor(outputLocal);
            }
            sourceQueue_.FreeTensor(packedSource);
        }
    }

    __aicore__ inline AscendC::LocalTensor<uint32_t>
    BuildSourceRepackOffsets()
    {
        const uint32_t rowPitch = tiling_.tileRowPitchElements;
        const uint32_t validInner = tiling_.tileInnerElements;
        AscendC::LocalTensor<int32_t> signedOffsets =
            sourceOffsetBuffer_.Get<int32_t>();
        for (uint32_t row = 0; row < tiling_.sourceBatchRows; ++row) {
            AscendC::CreateVecIndex(
                signedOffsets[row * rowPitch],
                static_cast<int32_t>(row * validInner),
                rowPitch);
            AscendC::Muls(
                signedOffsets[row * rowPitch],
                signedOffsets[row * rowPitch],
                static_cast<int32_t>(sizeof(T)),
                rowPitch);
        }
        return signedOffsets.ReinterpretCast<uint32_t>();
    }

    __aicore__ inline AscendC::LocalTensor<T> RepackSourceRows(
        AscendC::LocalTensor<T> packed,
        AscendC::LocalTensor<uint32_t> offsets,
        uint32_t rows,
        uint32_t rowPitch)
    {
        AscendC::LocalTensor<T> repacked = sourceRepackBuffer_.Get<T>();
        AscendC::Gather(
            repacked,
            packed,
            offsets,
            0U,
            rows * rowPitch);
        return repacked;
    }

    __aicore__ inline AscendC::LocalTensor<T> LoadPackedSourceRows(
        uint64_t outer,
        uint64_t itemStart,
        uint32_t rows,
        uint64_t innerStart,
        uint32_t validInner,
        uint32_t rowPitch)
    {
        AscendC::LocalTensor<T> local = sourceQueue_.AllocTensor<T>();
        const uint64_t gmOffset =
            ((outer * tiling_.indexElements + itemStart) *
             tiling_.innerElements) + innerStart;
        // The legality gate requires the complete inner row, hence consecutive
        // logical rows are one physical GM interval. DataCopyPad keeps a
        // potentially unaligned tail legal while presenting MTE2 with one
        // large block instead of independent short-row requests.
        const AscendC::DataCopyExtParams copyParams{
            1,
            rows * validInner * static_cast<uint32_t>(sizeof(T)),
            0,
            0,
            0,
        };
        const uint32_t paddedElements = AlignUpU32(
            rows * validInner,
            UB_ALIGN_BYTES / sizeof(T));
        const AscendC::DataCopyPadExtParams<T> padParams{
            true,
            0,
            static_cast<uint8_t>(paddedElements - rows * validInner),
            static_cast<T>(0),
        };
        AscendC::DataCopyPad(
            local, source_[gmOffset], copyParams, padParams);
        sourceQueue_.EnQue(local);
        return sourceQueue_.DeQue<T>();
    }

    __aicore__ inline AscendC::LocalTensor<T> LoadRow(
        AscendC::TQue<AscendC::TPosition::VECIN, 1> &queue,
        AscendC::GlobalTensor<T> &global,
        uint64_t offset,
        uint32_t validInner,
        uint32_t rowPitch)
    {
        AscendC::LocalTensor<T> local = queue.AllocTensor<T>();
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
        AscendC::DataCopyPad(local, global[offset], copyParams, padParams);
        queue.EnQue(local);
        return queue.DeQue<T>();
    }

    __aicore__ inline void StoreRow(
        AscendC::GlobalTensor<T> &global,
        uint64_t offset,
        uint32_t validInner,
        AscendC::LocalTensor<T> local)
    {
        const AscendC::DataCopyExtParams copyParams{
            1,
            validInner * static_cast<uint32_t>(sizeof(T)),
            0,
            0,
            0,
        };
        AscendC::DataCopyPad(global[offset], local, copyParams);
    }

    IndexAddTiling tiling_{};
    AscendC::GlobalTensor<T> self_;
    AscendC::GlobalTensor<int32_t> index_;
    AscendC::GlobalTensor<T> source_;
    AscendC::GlobalTensor<T> output_;
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> indexQueue_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> destinationQueue_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> sourceQueue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> outputQueue_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sourceRepackBuffer_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sourceOffsetBuffer_;
};

// Source-owned executor for long-index key2 shapes.  The destination-owned
// executor above is deterministic, but its work grows with
// destinationTiles * indexElements.  Here every logical source row is read
// exactly once: first all cores copy disjoint 32-byte output ownership units
// from self, then a hardware all-AIV barrier makes that initialization visible,
// and finally cores issue atomic UB-to-GM adds for disjoint source rows.
template <typename T>
class KernelIndexAddSourceOwned {
public:
    __aicore__ inline void Init(
        GM_ADDR self,
        GM_ADDR index,
        GM_ADDR source,
        GM_ADDR output,
        GM_ADDR,
        const IndexAddTiling &tiling)
    {
        tiling_ = tiling;
        selfElements_ = tiling_.sliceCount * tiling_.innerElements;
        const uint64_t sourceElements =
            tiling_.outerElements * tiling_.indexElements * tiling_.innerElements;
        self_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(self), selfElements_);
        index_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t *>(index), tiling_.indexElements);
        source_.SetGlobalBuffer(
            reinterpret_cast<__gm__ T *>(source), sourceElements);
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(output), selfElements_);
        pipe_.InitBuffer(indexQueue_, 1, tiling_.indexBufferBytes);
        pipe_.InitBuffer(
            dataBuffer_,
            tiling_.tileRowPitchElements * static_cast<uint32_t>(sizeof(T)));
    }

    __aicore__ inline void Process()
    {
        AscendC::LocalTensor<int32_t> indexLocal;
        const bool hasIndex = tiling_.indexElements != 0;
        if (hasIndex) {
            indexLocal = LoadIndex();
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        CopyOwnedSelf();
        // The atomic phase must not race any core's initialization write.
        AscendC::SyncAll<true>();

        if (hasIndex && tiling_.innerElements != 0) {
            AscendC::SetAtomicAdd<T>();
            AddOwnedSourceRows(indexLocal);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::SetAtomicNone();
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

    __aicore__ inline uint64_t CeilDivU64(uint64_t value, uint64_t divisor) const
    {
        return value / divisor + static_cast<uint64_t>(value % divisor != 0);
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

    __aicore__ inline void CopyOwnedSelf()
    {
        const uint64_t block = AscendC::GetBlockIdx();
        const uint64_t blockDim = tiling_.fastBlockDim;
        const uint32_t alignmentElements = UB_ALIGN_BYTES / sizeof(T);
        const uint64_t ownershipUnits =
            CeilDivU64(selfElements_, alignmentElements);
        const uint64_t unitStart = ownershipUnits * block / blockDim;
        const uint64_t unitEnd = ownershipUnits * (block + 1U) / blockDim;
        uint64_t element = unitStart * alignmentElements;
        const uint64_t elementEnd = MinU64(
            unitEnd * alignmentElements, selfElements_);
        const uint32_t capacity = tiling_.tileRowPitchElements;
        while (element < elementEnd) {
            const uint32_t count = static_cast<uint32_t>(MinU64(
                capacity, elementEnd - element));
            TransferChunk(self_, element, output_, element, count);
            element += count;
        }
    }

    __aicore__ inline void AddOwnedSourceRows(
        AscendC::LocalTensor<int32_t> indexLocal)
    {
        const uint64_t block = AscendC::GetBlockIdx();
        const uint64_t blockDim = tiling_.fastBlockDim;
        const uint64_t updateRows =
            tiling_.outerElements * tiling_.indexElements;
        const uint64_t updateStart = updateRows * block / blockDim;
        const uint64_t updateEnd = updateRows * (block + 1U) / blockDim;
        const uint32_t capacity = tiling_.tileRowPitchElements;

        for (uint64_t update = updateStart; update < updateEnd; ++update) {
            const uint64_t outer = update / tiling_.indexElements;
            const uint64_t item = update - outer * tiling_.indexElements;
            const int32_t destination = indexLocal.GetValue(item);
            if (destination < 0 ||
                static_cast<uint64_t>(destination) >= tiling_.axisElements) {
                continue;
            }
            const uint64_t sourceBase = update * tiling_.innerElements;
            const uint64_t outputBase =
                (outer * tiling_.axisElements +
                 static_cast<uint64_t>(destination)) * tiling_.innerElements;
            for (uint64_t inner = 0;
                 inner < tiling_.innerElements;
                 inner += capacity) {
                const uint32_t count = static_cast<uint32_t>(MinU64(
                    capacity, tiling_.innerElements - inner));
                TransferChunk(
                    source_, sourceBase + inner,
                    output_, outputBase + inner,
                    count);
            }
        }
    }

    __aicore__ inline void TransferChunk(
        AscendC::GlobalTensor<T> &source,
        uint64_t sourceOffset,
        AscendC::GlobalTensor<T> &destination,
        uint64_t destinationOffset,
        uint32_t count)
    {
        // This buffer is deliberately shared by MTE2 and MTE3. A VECIN TQue
        // only owns the GM->UB dependency and cannot legally be freed after a
        // direct UB->GM use. TBuf plus explicit PIPE_ALL barriers expresses
        // both directions without assigning conflicting queue ownership.
        AscendC::LocalTensor<T> local = dataBuffer_.Get<T>();
        const uint32_t alignmentElements = UB_ALIGN_BYTES / sizeof(T);
        const uint32_t paddedCount = AlignUpU32(count, alignmentElements);
        const AscendC::DataCopyExtParams copyParams{
            1,
            count * static_cast<uint32_t>(sizeof(T)),
            0,
            0,
            0,
        };
        const AscendC::DataCopyPadExtParams<T> padParams{
            true,
            0,
            static_cast<uint8_t>(paddedCount - count),
            static_cast<T>(0),
        };
        AscendC::DataCopyPad(local, source[sourceOffset], copyParams, padParams);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyPad(destination[destinationOffset], local, copyParams);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    IndexAddTiling tiling_{};
    uint64_t selfElements_ = 0;
    AscendC::GlobalTensor<T> self_;
    AscendC::GlobalTensor<int32_t> index_;
    AscendC::GlobalTensor<T> source_;
    AscendC::GlobalTensor<T> output_;
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> indexQueue_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> dataBuffer_;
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
    if (TILING_KEY_IS(4)) {
        // Host tiling never selects key4 for INT8/BF16.  Keep that legality
        // visible to the device compiler as well: CANN instantiates every
        // dispatch arm for every registered dtype even when a tiling key is
        // unreachable at runtime, and those dtypes do not support the vector
        // Adds/Add sequence used by this executor.
        if constexpr (
            !AscendC::IsSameType<DTYPE_SELF, int8_t>::value &&
            !AscendC::IsSameType<DTYPE_SELF, bfloat16_t>::value) {
            device::KernelIndexAddInnerOwned<DTYPE_SELF> op;
            op.Init(self, index, source, output, tilingData);
            for (uint32_t repeat = 0;
                 repeat < device::RouteRepeats<4>();
                 ++repeat) {
                op.Process();
            }
        }
    } else if (TILING_KEY_IS(2)) {
        KERNEL_TASK_TYPE(2, KERNEL_TYPE_MIX_AIV_1_0);
        device::KernelIndexAddSourceOwned<DTYPE_SELF> op;
        op.Init(self, index, source, output, workspace, tilingData);
        for (uint32_t repeat = 0;
             repeat < device::RouteRepeats<2>();
             ++repeat) {
            op.Process();
        }
    } else if (TILING_KEY_IS(3)) {
        device::KernelIndexAddFast<DTYPE_SELF, true, true> op;
        op.Init(self, index, source, output, tilingData);
        for (uint32_t repeat = 0;
             repeat < device::RouteRepeats<3>();
             ++repeat) {
            op.Process();
        }
    } else if (TILING_KEY_IS(5)) {
        device::KernelIndexAddFast<DTYPE_SELF, false, true> op;
        op.Init(self, index, source, output, tilingData);
        for (uint32_t repeat = 0;
             repeat < device::RouteRepeats<5>();
             ++repeat) {
            op.Process();
        }
    } else if (TILING_KEY_IS(1)) {
        device::KernelIndexAddFast<DTYPE_SELF, false, false> op;
        op.Init(self, index, source, output, tilingData);
        for (uint32_t repeat = 0;
             repeat < device::RouteRepeats<1>();
             ++repeat) {
            op.Process();
        }
    } else {
        device::KernelIndexAddScalar<DTYPE_SELF> op;
        op.Init(self, index, source, output, tilingData);
        for (uint32_t repeat = 0;
             repeat < device::RouteRepeats<0>();
             ++repeat) {
            op.Process();
        }
    }
}
