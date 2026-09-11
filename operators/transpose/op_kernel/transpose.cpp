#include "kernel_operator.h"

#ifndef CONFIG_KEY4_SLAB_PROBE
#define CONFIG_KEY4_SLAB_PROBE 0
#endif
#include <limits>
#include "../op_host/transpose_tiling.h"

#ifndef CONFIG_ROUTE_PROBE_MASK
#define CONFIG_ROUTE_PROBE_MASK 0
#endif
#ifndef CONFIG_KEY2_BATCHED_TAIL_STORE
#define CONFIG_KEY2_BATCHED_TAIL_STORE 0
#endif
#ifndef CONFIG_KEY4_SLAB_BATCHED_TAIL_STORE
#define CONFIG_KEY4_SLAB_BATCHED_TAIL_STORE 0
#endif
static_assert(!CONFIG_KEY4_SLAB_BATCHED_TAIL_STORE ||
    (!CONFIG_KEY4_SLAB_PROBE && CONFIG_ROUTE_PROBE_MASK == 0),
    "slab tail optimization must not include diagnostic repetition");
#ifndef CONFIG_DMA_PIPELINE
#define CONFIG_DMA_PIPELINE 0
#endif
#ifndef CONFIG_PACKED_MATRICES
#define CONFIG_PACKED_MATRICES 0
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

template <bool Bind> struct CopyQueueType;
template <> struct CopyQueueType<false> {
    using Type = AscendC::TQue<AscendC::TPosition::VECIN, 1>;
};
template <> struct CopyQueueType<true> {
    using Type = AscendC::TQueBind<AscendC::TPosition::VECIN, AscendC::TPosition::VECOUT, 2>;
};

template <typename T, bool CopyOnly = false>
class KernelTranspose {
public:
    static constexpr bool BIND_COPY = CONFIG_DMA_PIPELINE && CopyOnly;
    __aicore__ inline void Init(
        GM_ADDR input,
        GM_ADDR output,
        const TransposeTiling &tiling)
    {
        tiling_ = tiling;
        input_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(input), tiling_.totalElements);
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(output), tiling_.totalElements);
        pipe_.InitBuffer(
            queue_, BIND_COPY ? 2 : 1,
            tiling_.tileElements * static_cast<uint32_t>(sizeof(T)));
    }

    __aicore__ inline void ProcessIdentity()
    {
        const uint64_t start =
            static_cast<uint64_t>(AscendC::GetBlockIdx()) * tiling_.blockElements;
        const uint64_t end = Min(start + tiling_.blockElements, tiling_.totalElements);
        for (uint64_t offset = start; offset < end; offset += tiling_.tileElements) {
            const uint32_t length = static_cast<uint32_t>(Min(
                tiling_.tileElements, end - offset));
            Copy(input_[offset], output_[offset], length);
        }
    }

    __aicore__ inline void ProcessGeneric()
    {
        const uint64_t start = static_cast<uint64_t>(AscendC::GetBlockIdx()) * tiling_.blockElements;
        const uint64_t end = Min(start + tiling_.blockElements, tiling_.totalElements);
        for (uint64_t tileStart = start;
             tileStart < end;
             tileStart += tiling_.tileElements) {
            const uint32_t length = static_cast<uint32_t>(Min(
                tiling_.tileElements, end - tileStart));
            AscendC::LocalTensor<T> local = queue_.template AllocTensor<T>();
            uint64_t coordinates[TRANSPOSE_MAX_RANK]{};
            uint64_t resetDistances[TRANSPOSE_MAX_RANK]{};
            uint64_t inputOffset = DecodeOutputOffset(
                tileStart, coordinates, resetDistances);
            for (uint32_t localOffset = 0; localOffset < length; ++localOffset) {
                local.SetValue(localOffset, input_.GetValue(inputOffset));
                if (localOffset + 1U < length) {
                    AdvanceOutputOffset(
                        coordinates, resetDistances, inputOffset);
                }
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            const AscendC::DataCopyExtParams params{
                1, length * static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
            AscendC::DataCopyPad(output_[tileStart], local, params);
            AscendC::PipeBarrier<PIPE_ALL>();
            queue_.FreeTensor(local);
        }
    }

    __aicore__ inline void ProcessGenericRuns()
    {
        const uint64_t start =
            static_cast<uint64_t>(AscendC::GetBlockIdx()) *
            tiling_.blockElements;
        const uint64_t end = Min(
            start + tiling_.blockElements, tiling_.totalElements);
        uint64_t outputOffset = start;
        while (outputOffset < end) {
            const uint64_t positionInRun =
                outputOffset % tiling_.genericInnerRunElements;
            const uint32_t length = static_cast<uint32_t>(Min(
                tiling_.tileElements,
                Min(
                    end - outputOffset,
                    tiling_.genericInnerRunElements - positionInRun)));
            const uint64_t inputOffset = DecodeOutputOffset(outputOffset);
            Copy(input_[inputOffset], output_[outputOffset], length);
            outputOffset += length;
        }
    }

private:
    __aicore__ inline uint64_t Min(uint64_t lhs, uint64_t rhs) const
    {
        return lhs < rhs ? lhs : rhs;
    }

    __aicore__ inline uint64_t DecodeOutputOffset(uint64_t outputOffset) const
    {
        uint64_t inputOffset = 0;
        for (int32_t axis = static_cast<int32_t>(tiling_.rank) - 1;
             axis >= 0;
             --axis) {
            const uint64_t extent = tiling_.outputShape[axis];
            const uint64_t coordinate = outputOffset % extent;
            outputOffset /= extent;
            inputOffset +=
                coordinate * tiling_.inputStrideForOutputAxis[axis];
        }
        return inputOffset;
    }

    __aicore__ inline uint64_t DecodeOutputOffset(
        uint64_t outputOffset,
        uint64_t *coordinates,
        uint64_t *resetDistances) const
    {
        uint64_t inputOffset = 0;
        for (int32_t axis = static_cast<int32_t>(tiling_.rank) - 1;
             axis >= 0;
             --axis) {
            const uint64_t extent = tiling_.outputShape[axis];
            coordinates[axis] = outputOffset % extent;
            outputOffset /= extent;
            inputOffset += coordinates[axis] *
                tiling_.inputStrideForOutputAxis[axis];
            resetDistances[axis] = extent *
                tiling_.inputStrideForOutputAxis[axis];
        }
        return inputOffset;
    }

    __aicore__ inline void AdvanceOutputOffset(
        uint64_t *coordinates,
        const uint64_t *resetDistances,
        uint64_t &inputOffset) const
    {
        for (int32_t axis = static_cast<int32_t>(tiling_.rank) - 1;
             axis >= 0;
             --axis) {
            ++coordinates[axis];
            inputOffset += tiling_.inputStrideForOutputAxis[axis];
            if (coordinates[axis] < tiling_.outputShape[axis]) return;
            coordinates[axis] = 0;
            inputOffset -= resetDistances[axis];
        }
    }

    __aicore__ inline void Copy(
        AscendC::GlobalTensor<T> source,
        AscendC::GlobalTensor<T> destination,
        uint32_t elements)
    {
        AscendC::LocalTensor<T> local = queue_.template AllocTensor<T>();
        const AscendC::DataCopyExtParams params{
            1, elements * static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
        const AscendC::DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        AscendC::DataCopyPad(local, source, params, pad);
        queue_.EnQue(local);
        local = queue_.template DeQue<T>();
        if (!BIND_COPY) AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyPad(destination, local, params);
        if (!BIND_COPY) AscendC::PipeBarrier<PIPE_ALL>();
        queue_.FreeTensor(local);
    }

    TransposeTiling tiling_{};
    AscendC::GlobalTensor<T> input_;
    AscendC::GlobalTensor<T> output_;
    AscendC::TPipe pipe_;
    typename CopyQueueType<BIND_COPY>::Type queue_;
};

// Key 1 has no input-contiguous output suffix.  Its final output axis still
// follows one constant input stride, so materialize that row with one 2-D
// MTE2 descriptor, compact the 32-byte-padded blocks in UB, and write one
// contiguous output segment.  This replaces one Scalar GM read per element.
template <typename T>
class KernelTransposeStridedRows {
public:
    static constexpr uint32_t UB_ALIGN_BYTES = 32;
    static constexpr uint32_t MAX_GATHER_ELEMENTS = 4096;
    static constexpr uint32_t PADDED_INPUT_BYTES =
        MAX_GATHER_ELEMENTS * UB_ALIGN_BYTES;
    static constexpr uint32_t OUTPUT_BYTES =
        MAX_GATHER_ELEMENTS * sizeof(T);
    static constexpr uint32_t OFFSET_BYTES =
        MAX_GATHER_ELEMENTS * sizeof(uint32_t);

    __aicore__ inline void Init(
        GM_ADDR input,
        GM_ADDR output,
        const TransposeTiling &tiling)
    {
        tiling_ = tiling;
        input_.SetGlobalBuffer(
            reinterpret_cast<__gm__ T *>(input), tiling_.totalElements);
        output_.SetGlobalBuffer(
            reinterpret_cast<__gm__ T *>(output), tiling_.totalElements);
        pipe_.InitBuffer(inputQueue_, 1, PADDED_INPUT_BYTES);
        pipe_.InitBuffer(outputQueue_, 1, OUTPUT_BYTES);
        pipe_.InitBuffer(offsetBuffer_, OFFSET_BYTES);
    }

    __aicore__ inline void Process()
    {
        AscendC::LocalTensor<int32_t> signedOffsets =
            offsetBuffer_.Get<int32_t>();
        AscendC::CreateVecIndex(
            signedOffsets, static_cast<int32_t>(0), MAX_GATHER_ELEMENTS);
        AscendC::Muls(
            signedOffsets,
            signedOffsets,
            static_cast<int32_t>(UB_ALIGN_BYTES),
            MAX_GATHER_ELEMENTS);
        AscendC::LocalTensor<uint32_t> offsets =
            signedOffsets.ReinterpretCast<uint32_t>();

        const uint64_t start =
            static_cast<uint64_t>(AscendC::GetBlockIdx()) *
            tiling_.blockElements;
        const uint64_t end = MinU64(
            start + tiling_.blockElements, tiling_.totalElements);
        const uint64_t outputRowElements =
            tiling_.outputShape[tiling_.rank - 1U];
        const uint64_t inputStride =
            tiling_.inputStrideForOutputAxis[tiling_.rank - 1U];
        uint64_t outputOffset = start;
        while (outputOffset < end) {
            const uint64_t positionInRow =
                outputOffset % outputRowElements;
            const uint32_t length = static_cast<uint32_t>(MinU64(
                MAX_GATHER_ELEMENTS,
                MinU64(
                    end - outputOffset,
                    outputRowElements - positionInRow)));
            const uint64_t inputOffset = DecodeOutputOffset(outputOffset);
            GatherRow(
                inputOffset,
                inputStride,
                outputOffset,
                length,
                offsets);
            outputOffset += length;
        }
    }

private:
    __aicore__ inline uint64_t MinU64(uint64_t lhs, uint64_t rhs) const
    {
        return lhs < rhs ? lhs : rhs;
    }

    __aicore__ inline uint64_t DecodeOutputOffset(
        uint64_t outputOffset) const
    {
        uint64_t inputOffset = 0;
        for (int32_t axis = static_cast<int32_t>(tiling_.rank) - 1;
             axis >= 0;
             --axis) {
            const uint64_t extent = tiling_.outputShape[axis];
            const uint64_t coordinate = outputOffset % extent;
            outputOffset /= extent;
            inputOffset += coordinate *
                tiling_.inputStrideForOutputAxis[axis];
        }
        return inputOffset;
    }

    __aicore__ inline void GatherRow(
        uint64_t inputOffset,
        uint64_t inputStride,
        uint64_t outputOffset,
        uint32_t length,
        AscendC::LocalTensor<uint32_t> offsets)
    {
        AscendC::LocalTensor<T> padded = inputQueue_.AllocTensor<T>();
        const uint64_t sourceGapBytes =
            (inputStride - 1U) * sizeof(T);
        const AscendC::DataCopyPadExtParams<T> padParams{
            true,
            0,
            static_cast<uint8_t>(UB_ALIGN_BYTES / sizeof(T) - 1U),
            static_cast<T>(0),
        };
        if (sourceGapBytes <= 0xffffffffULL) {
            const AscendC::DataCopyExtParams copyParams{
                static_cast<uint16_t>(length),
                static_cast<uint32_t>(sizeof(T)),
                static_cast<uint32_t>(sourceGapBytes),
                0,
                0,
            };
            AscendC::DataCopyPad(
                padded, input_[inputOffset], copyParams, padParams);
        } else {
            const AscendC::DataCopyExtParams oneElement{
                1,
                static_cast<uint32_t>(sizeof(T)),
                0,
                0,
                0,
            };
            for (uint32_t element = 0; element < length; ++element) {
                AscendC::DataCopyPad(
                    padded[element * (UB_ALIGN_BYTES / sizeof(T))],
                    input_[inputOffset +
                        static_cast<uint64_t>(element) * inputStride],
                    oneElement,
                    padParams);
            }
        }
        inputQueue_.EnQue(padded);
        padded = inputQueue_.DeQue<T>();
        AscendC::LocalTensor<T> packed = outputQueue_.AllocTensor<T>();
        AscendC::Gather(packed, padded, offsets, 0U, length);
        inputQueue_.FreeTensor(padded);
        outputQueue_.EnQue(packed);
        packed = outputQueue_.DeQue<T>();
        const AscendC::DataCopyExtParams outputCopy{
            1,
            length * static_cast<uint32_t>(sizeof(T)),
            0,
            0,
            0,
        };
        AscendC::DataCopyPad(output_[outputOffset], packed, outputCopy);
        outputQueue_.FreeTensor(packed);
    }

    TransposeTiling tiling_{};
    AscendC::GlobalTensor<T> input_;
    AscendC::GlobalTensor<T> output_;
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> inputQueue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> outputQueue_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> offsetBuffer_;
};

// Key 3 exposes a contiguous input suffix, but the former executor still
// allocated, copied and released one suffix run at a time.  Consecutive runs
// within the immediately enclosing output axis have one constant GM stride.
// When a run is data-block aligned, describe all of those rows with one 2-D
// MTE2 transfer and emit their packed output with one MTE3 transfer.
template <typename T>
class KernelTransposeRunGroups {
public:
    static constexpr uint32_t UB_ALIGN_BYTES = 32;
    static constexpr uint32_t BUFFER_BYTES = (CONFIG_DMA_PIPELINE ? 92U : 191U) << 10;

    __aicore__ inline void Init(
        GM_ADDR input,
        GM_ADDR output,
        const TransposeTiling &tiling)
    {
        tiling_ = tiling;
        input_.SetGlobalBuffer(
            reinterpret_cast<__gm__ T *>(input), tiling_.totalElements);
        output_.SetGlobalBuffer(
            reinterpret_cast<__gm__ T *>(output), tiling_.totalElements);
        bufferBytes_ = tiling_.copyBufferBytes != 0 ? tiling_.copyBufferBytes : BUFFER_BYTES;
        pipe_.InitBuffer(queue_, CONFIG_DMA_PIPELINE ? 2 : 1, bufferBytes_);
    }

    __aicore__ inline void Process()
    {
        const uint64_t start =
            static_cast<uint64_t>(AscendC::GetBlockIdx()) *
            tiling_.blockElements;
        const uint64_t end = MinU64(
            start + tiling_.blockElements, tiling_.totalElements);
        const uint64_t runElements = tiling_.genericInnerRunElements;
        const uint32_t maxElements = bufferBytes_ / sizeof(T);

        uint64_t suffixElements = 1;
        uint32_t suffixStart = tiling_.rank;
        for (int32_t axis = static_cast<int32_t>(tiling_.rank) - 1;
             axis >= 0 && suffixElements < runElements;
             --axis) {
            suffixElements *= tiling_.outputShape[axis];
            suffixStart = static_cast<uint32_t>(axis);
        }
        const bool canGroup =
            suffixElements == runElements &&
            suffixStart > 0 &&
            runElements <= maxElements;
        const uint32_t outerAxis = canGroup ? suffixStart - 1U : 0U;
        const uint64_t sourceRowStep = canGroup
            ? tiling_.inputStrideForOutputAxis[outerAxis]
            : 0U;

        uint64_t outputOffset = start;
        while (outputOffset < end) {
            const uint64_t positionInRun = outputOffset % runElements;
            if (positionInRun != 0 || !canGroup ||
                sourceRowStep < runElements) {
                const uint32_t length = static_cast<uint32_t>(MinU64(
                    maxElements,
                    MinU64(
                        end - outputOffset,
                        runElements - positionInRun)));
                CopyContiguous(
                    DecodeOutputOffset(outputOffset),
                    outputOffset,
                    length);
                outputOffset += length;
                continue;
            }

            const uint64_t fullRows = (end - outputOffset) / runElements;
            if (fullRows == 0) {
                const uint32_t length = static_cast<uint32_t>(
                    end - outputOffset);
                CopyContiguous(
                    DecodeOutputOffset(outputOffset),
                    outputOffset,
                    length);
                outputOffset += length;
                continue;
            }
            const uint64_t outerExtent = tiling_.outputShape[outerAxis];
            const uint64_t outerCoordinate =
                (outputOffset / runElements) % outerExtent;
            const uint64_t rowsToBoundary =
                outerExtent - outerCoordinate;
            const uint64_t localRowBytes = AlignUpU64(
                runElements * sizeof(T), UB_ALIGN_BYTES);
            const uint64_t rowsByUb = bufferBytes_ / localRowBytes;
            const uint32_t rows = static_cast<uint32_t>(MinU64(
                fullRows, MinU64(rowsToBoundary, rowsByUb)));
            CopyRows(
                DecodeOutputOffset(outputOffset),
                sourceRowStep,
                outputOffset,
                static_cast<uint32_t>(runElements),
                rows);
            outputOffset += static_cast<uint64_t>(rows) * runElements;
        }
    }

private:
    __aicore__ inline uint64_t MinU64(uint64_t lhs, uint64_t rhs) const
    {
        return lhs < rhs ? lhs : rhs;
    }

    __aicore__ inline uint64_t AlignUpU64(
        uint64_t value,
        uint64_t alignment) const
    {
        return (value + alignment - 1U) / alignment * alignment;
    }

    __aicore__ inline uint64_t DecodeOutputOffset(
        uint64_t outputOffset) const
    {
        uint64_t inputOffset = 0;
        for (int32_t axis = static_cast<int32_t>(tiling_.rank) - 1;
             axis >= 0;
             --axis) {
            const uint64_t extent = tiling_.outputShape[axis];
            const uint64_t coordinate = outputOffset % extent;
            outputOffset /= extent;
            inputOffset += coordinate *
                tiling_.inputStrideForOutputAxis[axis];
        }
        return inputOffset;
    }

    __aicore__ inline void CopyContiguous(
        uint64_t inputOffset,
        uint64_t outputOffset,
        uint32_t elements)
    {
        AscendC::LocalTensor<T> local = queue_.AllocTensor<T>();
        const AscendC::DataCopyExtParams copyParams{
            1,
            elements * static_cast<uint32_t>(sizeof(T)),
            0,
            0,
            0,
        };
        const AscendC::DataCopyPadExtParams<T> padParams{
            false, 0, 0, static_cast<T>(0)};
        AscendC::DataCopyPad(
            local, input_[inputOffset], copyParams, padParams);
        queue_.EnQue(local);
        local = queue_.DeQue<T>();
        if (!CONFIG_DMA_PIPELINE) AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyPad(output_[outputOffset], local, copyParams);
        if (!CONFIG_DMA_PIPELINE) AscendC::PipeBarrier<PIPE_ALL>();
        queue_.FreeTensor(local);
    }

    __aicore__ inline void CopyRows(
        uint64_t inputOffset,
        uint64_t sourceRowStep,
        uint64_t outputOffset,
        uint32_t runElements,
        uint32_t rows)
    {
        AscendC::LocalTensor<T> local = queue_.AllocTensor<T>();
        const uint32_t rowBytes = runElements * sizeof(T);
        const uint64_t sourceGapBytes =
            (sourceRowStep - runElements) * sizeof(T);
        const AscendC::DataCopyPadExtParams<T> padParams{
            false, 0, 0, static_cast<T>(0)};
        if (sourceGapBytes <= 0xffffffffULL) {
            const AscendC::DataCopyExtParams inputCopy{
                static_cast<uint16_t>(rows),
                rowBytes,
                static_cast<uint32_t>(sourceGapBytes),
                0,
                0,
            };
            AscendC::DataCopyPad(
                local, input_[inputOffset], inputCopy, padParams);
        } else {
            const AscendC::DataCopyExtParams oneRow{
                1, rowBytes, 0, 0, 0};
            for (uint32_t row = 0; row < rows; ++row) {
                AscendC::DataCopyPad(
                    local[static_cast<uint64_t>(row) * AlignUpU64(rowBytes, 32) / sizeof(T)],
                    input_[inputOffset +
                        static_cast<uint64_t>(row) * sourceRowStep],
                    oneRow,
                    padParams);
            }
        }
        queue_.EnQue(local);
        local = queue_.DeQue<T>();
        if (!CONFIG_DMA_PIPELINE) AscendC::PipeBarrier<PIPE_ALL>();
        // DataCopyPad stores every non-aligned input block in one 32-byte
        // pitched UB row.  Describe those same rows to MTE3 instead of
        // pretending the UB rectangle is byte-packed: MTE3 consumes each
        // pitched source block and writes the logical row bytes contiguously
        // to GM.  Aligned rows naturally reduce to the same geometry.
        const AscendC::DataCopyExtParams outputCopy{
            static_cast<uint16_t>(rows),
            rowBytes,
            0,
            0,
            0,
        };
        AscendC::DataCopyPad(output_[outputOffset], local, outputCopy);
        if (!CONFIG_DMA_PIPELINE) AscendC::PipeBarrier<PIPE_ALL>();
        queue_.FreeTensor(local);
    }

    TransposeTiling tiling_{};
    AscendC::GlobalTensor<T> input_;
    AscendC::GlobalTensor<T> output_;
    AscendC::TPipe pipe_;
    typename CopyQueueType<(CONFIG_DMA_PIPELINE != 0)>::Type queue_;
    uint32_t bufferBytes_ = BUFFER_BYTES;
};

template <typename T, bool Rectangle = false>
class KernelTransposeMatrix {
public:
    static constexpr uint32_t UB_ALIGN_BYTES = 32;
    static constexpr uint32_t ADDRESS_BUFFER_BYTES = 1024;
    // Two single-slot tensors plus the 1 KiB address table consume 189 KiB,
    // leaving 3 KiB below the 192 KiB AIV UB ceiling.  The former 47 KiB
    // slots left half of UB idle and doubled the number of low-axis tiles for
    // common 1024-row matrices.
    static constexpr uint32_t MAX_TILE_BYTES = (Rectangle ? 80U : 94U) << 10;
    static constexpr uint32_t MAX_HIGH_TILE = 1024;

    __aicore__ inline void Init(
        GM_ADDR input,
        GM_ADDR output,
        const TransposeTiling &tiling)
    {
        tiling_ = tiling;
        input_.SetGlobalBuffer(
            reinterpret_cast<__gm__ T *>(input), tiling_.totalElements);
        output_.SetGlobalBuffer(
            reinterpret_cast<__gm__ T *>(output), tiling_.totalElements);
        pipe_.InitBuffer(inputQueue_, 1, MAX_TILE_BYTES);
        pipe_.InitBuffer(outputQueue_, 1, MAX_TILE_BYTES);
        pipe_.InitBuffer(addressBuffer_, ADDRESS_BUFFER_BYTES);
    }

    __aicore__ inline void Process()
    {
        if constexpr (Rectangle) {
            ProcessRectangles();
#if CONFIG_KEY4_SLAB_PROBE
            static_assert(CONFIG_KEY4_SLAB_PROBE == 1 && CONFIG_ROUTE_PROBE_MASK == 0,
                "slab probe must be isolated from route repetition");
            if (tiling_.rectangleSlabRows != 0) {
                // Re-enter the existing slab traversal; it reconstructs all
                // cursors and releases all local tensors on each execution.
                ProcessRectangles();
                ProcessRectangles();
            }
#endif
            return;
        }
        constexpr uint32_t dataBlockElements = UB_ALIGN_BYTES / sizeof(T);
        constexpr uint32_t rowUnit = sizeof(T) == 1 ? 32U : 16U;
        const uint32_t block = AscendC::GetBlockIdx();
        if (tiling_.matrixRowCuts == 0) {
            ProcessFlatOutputRowGroups(block, rowUnit, dataBlockElements);
            return;
        }
        const uint32_t partsPerBatch =
            tiling_.matrixRowCuts * tiling_.matrixColumnCuts;
        for (uint64_t task = block;
             task < tiling_.matrixTaskCount;
             task += tiling_.matrixBlockDim) {
            const bool serializedBatches =
                tiling_.matrixTaskCount == 1 &&
                tiling_.matrixBatches > 1;
            const uint64_t firstBatch =
                serializedBatches ? 0 : task / partsPerBatch;
            const uint64_t batchCount =
                serializedBatches ? tiling_.matrixBatches : 1;
            const uint32_t part = static_cast<uint32_t>(task % partsPerBatch);
            const uint32_t rowPart = part / tiling_.matrixColumnCuts;
            const uint32_t columnPart = part % tiling_.matrixColumnCuts;
            const uint64_t rowBlocks =
                CeilDivU64(tiling_.matrixRows, rowUnit);
            const uint64_t rowStart =
                rowBlocks * rowPart / tiling_.matrixRowCuts * rowUnit;
            const uint64_t rowEnd = MinU64(
                rowBlocks * (rowPart + 1U) /
                    tiling_.matrixRowCuts * rowUnit,
                tiling_.matrixRows);
            const uint64_t outputRowBytes =
                tiling_.matrixRows * static_cast<uint64_t>(sizeof(T));
            const uint64_t columnUnit = outputRowBytes % UB_ALIGN_BYTES == 0
                ? dataBlockElements
                : UB_ALIGN_BYTES /
                    GcdU64(UB_ALIGN_BYTES, outputRowBytes);
            const uint64_t columnBlocks =
                CeilDivU64(tiling_.matrixColumns, columnUnit);
            const uint64_t columnStart =
                columnBlocks * columnPart / tiling_.matrixColumnCuts *
                columnUnit;
            const uint64_t columnEnd = MinU64(
                columnBlocks * (columnPart + 1U) /
                    tiling_.matrixColumnCuts * columnUnit,
                tiling_.matrixColumns);

            for (uint64_t batchOffset = 0;
                 batchOffset < batchCount;
                 ++batchOffset) {
                const uint64_t batch = firstBatch + batchOffset;
                for (uint64_t highStart = rowStart;
                     highStart < rowEnd;
                     highStart += MAX_HIGH_TILE) {
                    const uint32_t highLength = static_cast<uint32_t>(MinU64(
                        MAX_HIGH_TILE, rowEnd - highStart));
                    const uint32_t roundHigh = AlignUpU32(highLength, rowUnit);
                    uint32_t maxLow =
                        (MAX_TILE_BYTES / sizeof(T)) /
                        (roundHigh * dataBlockElements) * dataBlockElements;
                    if (maxLow == 0) maxLow = dataBlockElements;
                    for (uint64_t lowStart = columnStart;
                         lowStart < columnEnd;
                         lowStart += maxLow) {
                        const uint32_t lowLength = static_cast<uint32_t>(MinU64(
                            maxLow, columnEnd - lowStart));
                        TransposeTile(
                            batch, highStart, lowStart,
                            highLength, lowLength, roundHigh);
                    }
                }
            }
        }
    }

private:
    __aicore__ inline void DecodeRectangleOuter(uint64_t outer)
    {
        inputBase_ = 0;
        outputBase_ = 0;
        uint64_t outputStride = tiling_.matrixRows;
        for (int32_t axis = static_cast<int32_t>(tiling_.rank) - 2;
             axis >= 0; --axis) {
            if (axis != static_cast<int32_t>(tiling_.rectangleAxis)) {
                const uint64_t coordinate = outer % tiling_.outputShape[axis];
                outer /= tiling_.outputShape[axis];
                inputBase_ += coordinate * tiling_.inputStrideForOutputAxis[axis];
                outputBase_ += coordinate * outputStride;
            }
            outputStride *= tiling_.outputShape[axis];
        }
    }

    __aicore__ inline void ProcessFlatRectangles()
    {
        constexpr uint32_t rowUnit = sizeof(T) == 1 ? 32U : 16U;
        const uint64_t ownershipRows = UB_ALIGN_BYTES /
            GcdU64(UB_ALIGN_BYTES, tiling_.matrixRows * sizeof(T));
        const uint64_t flatRows = tiling_.totalElements / tiling_.matrixRows;
        for (uint64_t task = AscendC::GetBlockIdx();
             task < tiling_.matrixTaskCount; task += tiling_.matrixBlockDim) {
            uint64_t flatRow = task * ownershipRows;
            const uint64_t end = MinU64(flatRow + ownershipRows, flatRows);
            while (flatRow < end) {
                const uint64_t outer = flatRow / tiling_.matrixColumns;
                const uint64_t lowStart = flatRow % tiling_.matrixColumns;
                const uint32_t lowLength = static_cast<uint32_t>(MinU64(
                    end - flatRow, tiling_.matrixColumns - lowStart));
                DecodeRectangleOuter(outer);
                for (uint64_t highStart = 0; highStart < tiling_.matrixRows;
                     highStart += tiling_.rectangleHighTile) {
                    const uint32_t highLength = static_cast<uint32_t>(MinU64(
                        tiling_.rectangleHighTile, tiling_.matrixRows - highStart));
                    TransposeTile(0, highStart, lowStart, highLength, lowLength,
                        AlignUpU32(highLength, rowUnit));
                }
                flatRow += lowLength;
            }
        }
    }

    __aicore__ inline void ProcessRectangles()
    {
        if (tiling_.rectangleSlabRows != 0) {
            ProcessSlabRectangles();
            return;
        }
        if (tiling_.matrixRowCuts == 0) {
            ProcessFlatRectangles();
            return;
        }
        constexpr uint32_t rowUnit = sizeof(T) == 1 ? 32U : 16U;
        const uint64_t parts = static_cast<uint64_t>(tiling_.matrixRowCuts) *
            tiling_.matrixColumnCuts;
        for (uint64_t task = AscendC::GetBlockIdx();
             task < tiling_.matrixTaskCount; task += tiling_.matrixBlockDim) {
            const uint64_t part = task % parts;
            DecodeRectangleOuter(task / parts);
            const uint64_t highStart = part / tiling_.matrixColumnCuts * tiling_.rectangleHighTile;
            const uint64_t lowStart = part % tiling_.matrixColumnCuts * tiling_.rectangleLowTile;
            const uint32_t highLength = static_cast<uint32_t>(MinU64(
                tiling_.rectangleHighTile, tiling_.matrixRows - highStart));
            const uint32_t lowLength = static_cast<uint32_t>(MinU64(
                tiling_.rectangleLowTile, tiling_.matrixColumns - lowStart));
            TransposeTile(0, highStart, lowStart, highLength, lowLength,
                AlignUpU32(highLength, rowUnit));
        }
    }

    __aicore__ inline void ProcessSlabRectangles()
    {
        constexpr uint32_t rowUnit = sizeof(T) == 1 ? 32U : 16U;
        const uint64_t flatRows = tiling_.totalElements / tiling_.rectangleOutputRowStride;
        for (uint64_t task = AscendC::GetBlockIdx(); task < tiling_.matrixTaskCount;
             task += tiling_.matrixBlockDim) {
            uint64_t flatRow = task * tiling_.rectangleSlabRows;
            const uint64_t end = MinU64(flatRow + tiling_.rectangleSlabRows, flatRows);
            while (flatRow < end) {
                const uint64_t prefix = flatRow / tiling_.matrixColumns;
                const uint64_t lowStart = flatRow % tiling_.matrixColumns;
                const uint32_t lowLength = static_cast<uint32_t>(MinU64(
                    tiling_.rectangleLowTile, MinU64(end - flatRow,
                        tiling_.matrixColumns - lowStart)));
                for (uint64_t middle = 0; middle < tiling_.rectangleMiddleElements; ++middle) {
                    DecodeRectangleOuter(prefix * tiling_.rectangleMiddleElements + middle);
                    for (uint64_t high = 0; high < tiling_.matrixRows; high += tiling_.rectangleHighTile) {
                        const uint32_t length = static_cast<uint32_t>(MinU64(
                            tiling_.rectangleHighTile, tiling_.matrixRows - high));
                        TransposeTile<CONFIG_KEY4_SLAB_BATCHED_TAIL_STORE>(
                            0, high, lowStart, length, lowLength, AlignUpU32(length, rowUnit));
                    }
                }
                flatRow += lowLength;
            }
        }
    }

    __aicore__ inline uint64_t MinU64(uint64_t lhs, uint64_t rhs) const
    {
        return lhs < rhs ? lhs : rhs;
    }

    __aicore__ inline uint64_t CeilDivU64(
        uint64_t value, uint64_t divisor) const
    {
        return value / divisor + static_cast<uint64_t>(value % divisor != 0);
    }

    __aicore__ inline uint64_t GcdU64(uint64_t lhs, uint64_t rhs) const
    {
        while (rhs != 0) {
            const uint64_t remainder = lhs % rhs;
            lhs = rhs;
            rhs = remainder;
        }
        return lhs;
    }

    __aicore__ inline uint32_t AlignUpU32(
        uint32_t value, uint32_t alignment) const
    {
        return (value + alignment - 1U) / alignment * alignment;
    }

    __aicore__ inline void ProcessFlatOutputRowGroups(
        uint32_t block,
        uint32_t rowUnit,
        uint32_t dataBlockElements)
    {
        const uint64_t outputRowBytes =
            tiling_.matrixRows * static_cast<uint64_t>(sizeof(T));
        const uint64_t ownershipRows = tiling_.matrixFlatGroupRows != 0
            ? tiling_.matrixFlatGroupRows
            : UB_ALIGN_BYTES / GcdU64(UB_ALIGN_BYTES, outputRowBytes);
        const uint64_t flatOutputRows =
            tiling_.matrixBatches * tiling_.matrixColumns;
        for (uint64_t task = block;
             task < tiling_.matrixTaskCount;
             task += tiling_.matrixBlockDim) {
            uint64_t flatRow = task * ownershipRows;
            const uint64_t flatRowEnd = MinU64(
                flatRow + ownershipRows, flatOutputRows);
            while (flatRow < flatRowEnd) {
                const uint64_t batch = flatRow / tiling_.matrixColumns;
                const uint64_t columnStart =
                    flatRow % tiling_.matrixColumns;
                const uint64_t columnEnd = columnStart + MinU64(
                    flatRowEnd - flatRow,
                    tiling_.matrixColumns - columnStart);
                for (uint64_t highStart = 0;
                     highStart < tiling_.matrixRows;
                     highStart += MAX_HIGH_TILE) {
                    const uint32_t highLength = static_cast<uint32_t>(MinU64(
                        MAX_HIGH_TILE,
                        tiling_.matrixRows - highStart));
                    const uint32_t roundHigh = AlignUpU32(
                        highLength, rowUnit);
                    uint32_t maxLow =
                        (MAX_TILE_BYTES / sizeof(T)) /
                        (roundHigh * dataBlockElements) *
                        dataBlockElements;
                    if (maxLow == 0) maxLow = dataBlockElements;
                    // A coalesced owner may expose wider input rows than
                    // the old minimum group. Derive the repeat-field bound
                    // from the installed CANN API, without assuming 8 or 16
                    // bits. One-repeat 5HD leaves the repeat strides at zero.
                    if (roundHigh > rowUnit) {
                        using RepeatStride = decltype(AscendC::TransDataTo5HDParams{}.srcRepStride);
                        constexpr uint32_t strideLimit =
                            std::numeric_limits<RepeatStride>::max();
                        constexpr uint32_t strideScale = sizeof(T) == 4 ? 2U : 1U;
                        const uint32_t strideLow = strideLimit / strideScale /
                            dataBlockElements * dataBlockElements;
                        maxLow = static_cast<uint32_t>(MinU64(maxLow, strideLow));
                    }
                    for (uint64_t lowStart = columnStart;
                         lowStart < columnEnd;
                         lowStart += maxLow) {
                        const uint32_t lowLength =
                            static_cast<uint32_t>(MinU64(
                                maxLow, columnEnd - lowStart));
                        TransposeTile(
                            batch,
                            highStart,
                            lowStart,
                            highLength,
                            lowLength,
                            roundHigh);
                    }
                }
                flatRow += columnEnd - columnStart;
            }
        }
    }

    template <bool SlabTailStore = false>
    __aicore__ inline void TransposeTile(
        uint64_t batch,
        uint64_t highStart,
        uint64_t lowStart,
        uint32_t highLength,
        uint32_t lowLength,
        uint32_t roundHigh)
    {
        constexpr uint32_t dataBlockElements = UB_ALIGN_BYTES / sizeof(T);
        const uint32_t roundLow = AlignUpU32(lowLength, dataBlockElements);
        AscendC::LocalTensor<T> inputLocal = CopyInput(
            batch, highStart, lowStart,
            highLength, lowLength, roundLow);
        AscendC::LocalTensor<T> outputLocal =
            outputQueue_.AllocTensor<T>();
        TransposeLocal(
            inputLocal, outputLocal, highLength, lowLength,
            roundHigh, roundLow);
        inputQueue_.FreeTensor(inputLocal);
        outputQueue_.EnQue(outputLocal);
        outputLocal = outputQueue_.DeQue<T>();
        CopyOutput<SlabTailStore>(
            batch, highStart, lowStart, highLength, lowLength,
            roundHigh, outputLocal);
        outputQueue_.FreeTensor(outputLocal);
    }

    __aicore__ inline AscendC::LocalTensor<T> CopyInput(
        uint64_t batch,
        uint64_t highStart,
        uint64_t lowStart,
        uint32_t highLength,
        uint32_t lowLength,
        uint32_t roundLow)
    {
        AscendC::LocalTensor<T> local = inputQueue_.AllocTensor<T>();
        const uint32_t blockBytes = lowLength * sizeof(T);
        const uint64_t inputRowStride = Rectangle
            ? tiling_.rectangleInputRowStride : tiling_.matrixColumns;
        const uint64_t sourceGapBytes =
            (inputRowStride - lowLength) * sizeof(T);
        const AscendC::DataCopyPadExtParams<T> padParams{
            true,
            0,
            static_cast<uint8_t>(roundLow - lowLength),
            static_cast<T>(0),
        };
        const uint64_t gmOffset =
            (Rectangle ? inputBase_ : batch * tiling_.matrixRows * tiling_.matrixColumns) +
            highStart * inputRowStride + lowStart;
        if (sourceGapBytes <= 0xffffffffULL) {
            const AscendC::DataCopyExtParams copyParams{
                static_cast<uint16_t>(highLength),
                blockBytes,
                static_cast<uint32_t>(sourceGapBytes),
                0,
                0,
            };
            AscendC::DataCopyPad(local, input_[gmOffset], copyParams, padParams);
        } else {
            const AscendC::DataCopyExtParams oneRow{1, blockBytes, 0, 0, 0};
            for (uint32_t row = 0; row < highLength; ++row) {
                AscendC::DataCopyPad(
                    local[row * roundLow],
                    input_[gmOffset +
                        static_cast<uint64_t>(row) * inputRowStride],
                    oneRow,
                    padParams);
            }
        }
        inputQueue_.EnQue(local);
        return inputQueue_.DeQue<T>();
    }

    __aicore__ inline void TransposeLocal(
        AscendC::LocalTensor<T> inputLocal,
        AscendC::LocalTensor<T> outputLocal,
        uint32_t highLength,
        uint32_t lowLength,
        uint32_t roundHigh,
        uint32_t roundLow)
    {
        (void)highLength;
        AscendC::LocalTensor<int32_t> dstList =
            addressBuffer_.Get<int32_t>();
        AscendC::LocalTensor<uint64_t> dstListU64 =
            dstList.ReinterpretCast<uint64_t>();
        AscendC::LocalTensor<int32_t> srcList = dstList[32];
        AscendC::LocalTensor<uint64_t> srcListU64 =
            srcList.ReinterpretCast<uint64_t>();
        AscendC::LocalTensor<int32_t> dstBackup = dstList[64];
        AscendC::LocalTensor<int64_t> dstBackupI64 =
            dstBackup.ReinterpretCast<int64_t>();
        AscendC::LocalTensor<int32_t> srcBackup = dstList[96];
        AscendC::LocalTensor<int64_t> srcBackupI64 =
            srcBackup.ReinterpretCast<int64_t>();
        const AscendC::CopyRepeatParams copyParams{1, 1, 8, 8};

        if constexpr (sizeof(T) == 1) {
            BuildAddressLists(
                inputLocal, outputLocal, roundHigh, roundLow,
                srcList, srcBackup, srcBackupI64,
                dstList, dstBackup, dstBackupI64, copyParams);
            AscendC::TransDataTo5HDParams params;
            if (roundHigh > 32) {
                params.repeatTimes = roundHigh / 32;
                params.dstRepStride = 1;
                params.srcRepStride = roundLow;
            }
            for (uint32_t column = 0; column < lowLength; column += 32) {
                AscendC::TransDataTo5HD<T>(dstListU64, srcListU64, params);
                // 8-bit transpose is emitted as four dependent half-select
                // instructions.  The following address-list updates must not
                // overtake the preceding TransDataTo5HD on PIPE_V.
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(
                    srcBackup, srcBackup,
                    static_cast<int32_t>(roundLow * 16 * sizeof(T)),
                    (uint64_t[]){0x55555555}, 1, {});
                AscendC::Copy(srcList, srcBackup, 32, 1, copyParams);
                AscendC::Copy(dstList, dstBackup, 32, 1, copyParams);
                params.dstHighHalf = true;
                AscendC::TransDataTo5HD<T>(dstListU64, srcListU64, params);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Copy(srcList, srcBackup, 32, 1, copyParams);
                AscendC::Adds(
                    dstBackup, dstBackup,
                    static_cast<int32_t>(roundHigh * 16 * sizeof(T)),
                    (uint64_t[]){0x55555555}, 1, {});
                AscendC::Copy(dstList, dstBackup, 32, 1, copyParams);
                params.srcHighHalf = true;
                AscendC::TransDataTo5HD<T>(dstListU64, srcListU64, params);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(
                    srcBackup, srcBackup,
                    -static_cast<int32_t>(roundLow * 16 * sizeof(T)),
                    (uint64_t[]){0x55555555}, 1, {});
                AscendC::Copy(srcList, srcBackup, 32, 1, copyParams);
                AscendC::Copy(dstList, dstBackup, 32, 1, copyParams);
                params.dstHighHalf = false;
                AscendC::TransDataTo5HD<T>(dstListU64, srcListU64, params);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(
                    srcBackup, srcBackup, 32,
                    (uint64_t[]){0x55555555}, 1, {});
                AscendC::Copy(srcList, srcBackup, 32, 1, copyParams);
                AscendC::Adds(
                    dstBackup, dstBackup,
                    static_cast<int32_t>(roundHigh * 16 * sizeof(T)),
                    (uint64_t[]){0x55555555}, 1, {});
                AscendC::Copy(dstList, dstBackup, 32, 1, copyParams);
                params.srcHighHalf = false;
            }
        } else if constexpr (sizeof(T) == 2) {
            BuildAddressLists(
                inputLocal, outputLocal, roundHigh, roundLow,
                srcList, srcBackup, srcBackupI64,
                dstList, dstBackup, dstBackupI64, copyParams);
            AscendC::TransDataTo5HDParams params;
            if (roundHigh > 16) {
                params.repeatTimes = roundHigh / 16;
                params.dstRepStride = 1;
                params.srcRepStride = roundLow;
            }
            for (uint32_t column = 0; column < lowLength; column += 16) {
                AscendC::TransDataTo5HD<T>(dstListU64, srcListU64, params);
                AscendC::Adds(
                    srcBackup, srcBackup, 32,
                    (uint64_t[]){0x55555555}, 1, {});
                AscendC::Copy(srcList, srcBackup, 32, 1, copyParams);
                AscendC::Adds(
                    dstBackup, dstBackup,
                    static_cast<int32_t>(roundHigh * 16 * sizeof(T)),
                    (uint64_t[]){0x55555555}, 1, {});
                AscendC::Copy(dstList, dstBackup, 32, 1, copyParams);
            }
        } else {
            AscendC::CreateVecIndex(dstList, 0, 16);
            AscendC::Muls(
                srcList, dstList,
                static_cast<int32_t>(roundLow * sizeof(T)), 16);
            AscendC::Adds(
                srcList, srcList,
                static_cast<int32_t>(inputLocal.GetPhyAddr()), 16);
            AscendC::Cast(
                srcBackupI64, srcList, AscendC::RoundMode::CAST_NONE, 16);
            AscendC::Copy(srcList, srcBackup, 32, 1, copyParams);
            AscendC::ShiftRight(dstList, dstList, 1, 16);
            AscendC::Muls(
                dstList, dstList,
                static_cast<int32_t>(roundHigh * sizeof(T)), 16);
            AscendC::Adds(
                dstList, dstList,
                static_cast<int32_t>(outputLocal.GetPhyAddr()), 16);
            AscendC::Adds(
                dstList, dstList, 32,
                (uint64_t[]){0xaaaa}, 1, {});
            AscendC::Cast(
                dstBackupI64, dstList, AscendC::RoundMode::CAST_NONE, 16);
            AscendC::Copy(dstList, dstBackup, 32, 1, copyParams);
            AscendC::TransDataTo5HDParams params;
            if (roundHigh > 16) {
                params.repeatTimes = roundHigh / 16;
                params.dstRepStride = 2;
                params.srcRepStride = roundLow * 2;
            }
            for (uint32_t column = 0; column < lowLength; column += 8) {
                AscendC::TransDataTo5HD<T>(dstListU64, srcListU64, params);
                AscendC::Adds(
                    srcBackup, srcBackup, 32,
                    (uint64_t[]){0x55555555}, 1, {});
                AscendC::Copy(srcList, srcBackup, 32, 1, copyParams);
                AscendC::Adds(
                    dstBackup, dstBackup,
                    static_cast<int32_t>(roundHigh * 8 * sizeof(T)),
                    (uint64_t[]){0x55555555}, 1, {});
                AscendC::Copy(dstList, dstBackup, 32, 1, copyParams);
            }
        }
    }

    __aicore__ inline void BuildAddressLists(
        AscendC::LocalTensor<T> inputLocal,
        AscendC::LocalTensor<T> outputLocal,
        uint32_t roundHigh,
        uint32_t roundLow,
        AscendC::LocalTensor<int32_t> srcList,
        AscendC::LocalTensor<int32_t> srcBackup,
        AscendC::LocalTensor<int64_t> srcBackupI64,
        AscendC::LocalTensor<int32_t> dstList,
        AscendC::LocalTensor<int32_t> dstBackup,
        AscendC::LocalTensor<int64_t> dstBackupI64,
        const AscendC::CopyRepeatParams &copyParams)
    {
        AscendC::CreateVecIndex(dstList, 0, 16);
        AscendC::Muls(
            srcList, dstList,
            static_cast<int32_t>(roundLow * sizeof(T)), 16);
        AscendC::Adds(
            srcList, srcList,
            static_cast<int32_t>(inputLocal.GetPhyAddr()), 16);
        AscendC::Cast(
            srcBackupI64, srcList, AscendC::RoundMode::CAST_NONE, 16);
        AscendC::Copy(srcList, srcBackup, 32, 1, copyParams);
        AscendC::Muls(
            dstList, dstList,
            static_cast<int32_t>(roundHigh * sizeof(T)), 16);
        AscendC::Adds(
            dstList, dstList,
            static_cast<int32_t>(outputLocal.GetPhyAddr()), 16);
        AscendC::Cast(
            dstBackupI64, dstList, AscendC::RoundMode::CAST_NONE, 16);
        AscendC::Copy(dstList, dstBackup, 32, 1, copyParams);
    }

    template <bool SlabTailStore = false>
    __aicore__ inline void CopyOutput(
        uint64_t batch,
        uint64_t highStart,
        uint64_t lowStart,
        uint32_t highLength,
        uint32_t lowLength,
        uint32_t roundHigh,
        AscendC::LocalTensor<T> local)
    {
        constexpr uint32_t dataBlockElements = UB_ALIGN_BYTES / sizeof(T);
        const uint32_t blockBytes = highLength * sizeof(T);
        // MTE3 consumes ceil(blockLen / 32) source blocks even when the
        // logical GM row is shorter. srcStride is measured *after* that
        // implicit source padding, not after highLength logical elements.
        // Slab ownership includes the complete output pitch (all middle
        // coordinates and high tiles); grouping the same logical writes does
        // not transfer ownership of a shared GM block to another AIV.
        // Only ProcessSlabRectangles opts in at compile time. Other rectangle
        // paths and key2 have no new runtime gate or allocation.
        constexpr bool batchedTail =
            (CONFIG_KEY2_BATCHED_TAIL_STORE && !Rectangle) ||
            (CONFIG_KEY4_SLAB_BATCHED_TAIL_STORE && Rectangle && SlabTailStore);
        const uint32_t consumedElements = batchedTail
            ? AlignUpU32(highLength, dataBlockElements) : highLength;
        const uint32_t sourceStrideBlocks =
            (roundHigh - consumedElements) / dataBlockElements;
        const bool sourceGapIsBlockAligned = batchedTail ||
            (roundHigh - highLength) % dataBlockElements == 0;
        const uint64_t outputRowStride = Rectangle
            ? tiling_.rectangleOutputRowStride : tiling_.matrixRows;
        const uint64_t destinationGapBytes =
            (outputRowStride - highLength) * sizeof(T);
        const uint64_t gmOffset =
            (Rectangle ? outputBase_ : batch * tiling_.matrixRows * tiling_.matrixColumns) +
            lowStart * outputRowStride + highStart;
        if (sourceGapIsBlockAligned &&
            destinationGapBytes <= 0xffffffffULL) {
            const AscendC::DataCopyExtParams copyParams{
                static_cast<uint16_t>(lowLength),
                blockBytes,
                sourceStrideBlocks,
                static_cast<uint32_t>(destinationGapBytes),
                0,
            };
            AscendC::DataCopyPad(output_[gmOffset], local, copyParams);
        } else {
            const AscendC::DataCopyExtParams oneRow{1, blockBytes, 0, 0, 0};
            for (uint32_t row = 0; row < lowLength; ++row) {
                AscendC::DataCopyPad(
                    output_[gmOffset +
                        static_cast<uint64_t>(row) * outputRowStride],
                    local[row * roundHigh],
                    oneRow);
            }
        }
    }

    TransposeTiling tiling_{};
    AscendC::GlobalTensor<T> input_;
    AscendC::GlobalTensor<T> output_;
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> inputQueue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> outputQueue_;
    AscendC::TBuf<> addressBuffer_;
    uint64_t inputBase_ = 0;
    uint64_t outputBase_ = 0;
};

// Key 5 amortizes queue and DMA setup across contiguous small matrices.
// Offsets are UB byte offsets; all output batch boundaries belong to one core
// until the next 32B-aligned packed tile. This never materializes a GM workspace.
#if CONFIG_PACKED_MATRICES
template <typename T>
class KernelTransposePackedMatrices {
public:
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR output, const TransposeTiling &tiling)
    {
        tiling_ = tiling;
        input_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(input), tiling_.totalElements);
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(output), tiling_.totalElements);
        const uint32_t n = tiling_.packedTileElements;
        pipe_.InitBuffer(inputQueue_, 1, n * sizeof(T));
        pipe_.InitBuffer(outputQueue_, 1, n * sizeof(T));
        pipe_.InitBuffer(offsetBuffer_, n * sizeof(int32_t));
        if constexpr (sizeof(T) == 1) {
            pipe_.InitBuffer(halfInput_, n * sizeof(half));
            pipe_.InitBuffer(halfOutput_, n * sizeof(half));
        }
    }

    __aicore__ inline void BuildOffsets()
    {
        constexpr uint32_t workBytes = sizeof(T) == 1 ? sizeof(half) : sizeof(T);
        auto offsets = offsetBuffer_.Get<int32_t>();
        const uint32_t matrix = static_cast<uint32_t>(tiling_.matrixRows * tiling_.matrixColumns);
        const uint32_t pattern = tiling_.packedPatternElements;
        for (uint32_t i = 0; i < pattern; ++i) {
            const uint32_t j = i % matrix;
            const uint32_t source = i / matrix * matrix +
                j % tiling_.matrixRows * tiling_.matrixColumns + j / tiling_.matrixRows;
            offsets.SetValue(i, static_cast<int32_t>(source * workBytes));
        }
        AscendC::PipeBarrier<PIPE_ALL>(); // Scalar SetValue -> Vector Adds/Gather
        for (uint32_t filled = pattern; filled < tiling_.packedTileElements;) {
            const uint32_t count = Min(filled, tiling_.packedTileElements - filled);
            AscendC::Adds(offsets[filled], offsets, static_cast<int32_t>(filled * workBytes), count);
            AscendC::PipeBarrier<PIPE_V>(); // next doubling reads the new prefix
            filled += count;
        }
    }

    __aicore__ inline void Process()
    {
        BuildOffsets();
        for (uint64_t task = AscendC::GetBlockIdx(); task < tiling_.matrixTaskCount;
             task += tiling_.matrixBlockDim) {
            const uint64_t start = task * tiling_.packedTileElements;
            const uint32_t length = static_cast<uint32_t>(Min(
                tiling_.packedTileElements, tiling_.totalElements - start));
            auto source = inputQueue_.AllocTensor<T>();
            const AscendC::DataCopyExtParams params{1, length * static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
            const AscendC::DataCopyPadExtParams<T> pad{false, 0, 0, 0};
            AscendC::DataCopyPad(source, input_[start], params, pad);
            inputQueue_.EnQue(source);
            source = inputQueue_.DeQue<T>();
            auto destination = outputQueue_.AllocTensor<T>();
            auto offsets = offsetBuffer_.Get<uint32_t>();
            if constexpr (sizeof(T) == 1) {
                auto expanded = halfInput_.Get<half>();
                auto reordered = halfOutput_.Get<half>();
                AscendC::Cast(expanded, source, AscendC::RoundMode::CAST_NONE, length);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Gather(reordered, expanded, offsets, 0U, length);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(destination, reordered, AscendC::RoundMode::CAST_RINT, length);
            } else {
                AscendC::Gather(destination, source, offsets, 0U, length);
            }
            inputQueue_.FreeTensor(source);
            outputQueue_.EnQue(destination);
            destination = outputQueue_.DeQue<T>();
            AscendC::DataCopyPad(output_[start], destination, params);
            outputQueue_.FreeTensor(destination);
        }
    }

private:
    __aicore__ inline uint64_t Min(uint64_t a, uint64_t b) const { return a < b ? a : b; }
    TransposeTiling tiling_{};
    AscendC::TPipe pipe_;
    AscendC::GlobalTensor<T> input_, output_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> inputQueue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> outputQueue_;
    AscendC::TBuf<> offsetBuffer_, halfInput_, halfOutput_;
};
#endif

}  // namespace device

extern "C" __global__ __aicore__ void transpose(
    GM_ADDR input,
    GM_ADDR output,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(TransposeTiling);
    GET_TILING_DATA(tilingData, tiling);
#if CONFIG_PACKED_MATRICES
    if (TILING_KEY_IS(5)) {
        device::KernelTransposePackedMatrices<DTYPE_INPUT> op;
        op.Init(input, output, tilingData);
        for (uint32_t repeat = 0; repeat < device::RouteRepeats<5>(); ++repeat) op.Process();
    } else
#endif
    if (TILING_KEY_IS(4)) {
        device::KernelTransposeMatrix<DTYPE_INPUT, true> op;
        op.Init(input, output, tilingData);
        for (uint32_t repeat = 0; repeat < device::RouteRepeats<4>(); ++repeat) op.Process();
    } else if (TILING_KEY_IS(2)) {
        device::KernelTransposeMatrix<DTYPE_INPUT> op;
        op.Init(input, output, tilingData);
        for (uint32_t repeat = 0;
             repeat < device::RouteRepeats<2>();
             ++repeat) {
            op.Process();
        }
    } else if (TILING_KEY_IS(1)) {
        if constexpr (sizeof(DTYPE_INPUT) == 1) {
            device::KernelTranspose<DTYPE_INPUT> op;
            op.Init(input, output, tilingData);
            for (uint32_t repeat = 0;
                 repeat < device::RouteRepeats<1>();
                 ++repeat) {
                op.ProcessGeneric();
            }
        } else {
            device::KernelTransposeStridedRows<DTYPE_INPUT> op;
            op.Init(input, output, tilingData);
            for (uint32_t repeat = 0;
                 repeat < device::RouteRepeats<1>();
                 ++repeat) {
                op.Process();
            }
        }
    } else if (TILING_KEY_IS(3)) {
        device::KernelTransposeRunGroups<DTYPE_INPUT> op;
        op.Init(input, output, tilingData);
        for (uint32_t repeat = 0;
             repeat < device::RouteRepeats<3>();
             ++repeat) {
            op.Process();
        }
    } else {
        device::KernelTranspose<DTYPE_INPUT, true> op;
        op.Init(input, output, tilingData);
        if (TILING_KEY_IS(0)) {
            for (uint32_t repeat = 0;
                 repeat < device::RouteRepeats<0>();
                 ++repeat) {
                op.ProcessIdentity();
            }
        }
    }
}
