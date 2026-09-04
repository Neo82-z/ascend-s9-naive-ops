#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "../op_host/concat_tiling.h"

namespace device {

class KernelConcat {
public:
    __aicore__ inline void Init(GM_ADDR inputs, GM_ADDR output, const ConcatTiling &tiling)
    {
        tiling_ = tiling;
        inputs_.Init(reinterpret_cast<__gm__ void *>(inputs));
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(output));
        pipe_.InitBuffer(inputQueue_, 1, tiling_.ubBytes);
    }

    template <bool InputGroups>
    __aicore__ inline void Process()
    {
        const uint64_t block = AscendC::GetBlockIdx();
        const uint64_t start = block * tiling_.blockTasks;
        const uint64_t end = Min(start + tiling_.blockTasks, tiling_.taskCount);
        if (start >= end) return;

        if constexpr (InputGroups) {
            ProcessInputGroups(start, end);
        } else {
            if (tiling_.taskKind == static_cast<uint32_t>(
                    ConcatTaskKind::ALIGNED_INPUT_SEGMENT)) {
                ProcessAlignedSegments(start, end);
            } else {
                ProcessOutputRows(start, end);
            }
        }
    }

private:
    __aicore__ inline uint64_t Min(uint64_t lhs, uint64_t rhs) const
    {
        return lhs < rhs ? lhs : rhs;
    }

    __aicore__ inline uint32_t MinU32(uint64_t lhs, uint64_t rhs) const
    {
        return static_cast<uint32_t>(lhs < rhs ? lhs : rhs);
    }

    __aicore__ inline uint32_t AlignUp32(uint32_t value) const
    {
        return (value + 31U) / 32U * 32U;
    }

    __aicore__ inline void ProcessAlignedSegments(
        uint64_t taskStart,
        uint64_t taskEnd)
    {
        for (uint64_t task = taskStart; task < taskEnd; ++task) {
            const uint64_t outerIndex = task / tiling_.inputCount;
            const uint32_t inputIndex = static_cast<uint32_t>(
                task % tiling_.inputCount);
            const uint64_t bytes = tiling_.outputPrefixBytes[inputIndex + 1] -
                tiling_.outputPrefixBytes[inputIndex];
            if (bytes == 0) continue;

            AscendC::GlobalTensor<uint8_t> input;
            input.SetGlobalBuffer(inputs_.GetDataPtr<uint8_t>(inputIndex));
            CopyRows(
                input,
                outerIndex * bytes,
                bytes,
                outerIndex * tiling_.outputRowBytes +
                    tiling_.outputPrefixBytes[inputIndex],
                tiling_.outputRowBytes,
                1,
                bytes);
        }
    }

    __aicore__ inline void ProcessOutputRows(
        uint64_t rowStart,
        uint64_t rowEnd)
    {
        const uint64_t rowCount = rowEnd - rowStart;
        for (uint32_t inputIndex = 0;
             inputIndex < tiling_.inputCount;
             ++inputIndex) {
            const uint64_t bytes = tiling_.outputPrefixBytes[inputIndex + 1] -
                tiling_.outputPrefixBytes[inputIndex];
            if (bytes == 0) continue;

            AscendC::GlobalTensor<uint8_t> input;
            input.SetGlobalBuffer(inputs_.GetDataPtr<uint8_t>(inputIndex));
            CopyRows(
                input,
                rowStart * bytes,
                bytes,
                rowStart * tiling_.outputRowBytes +
                    tiling_.outputPrefixBytes[inputIndex],
                tiling_.outputRowBytes,
                rowCount,
                bytes);
        }
    }

    __aicore__ inline void ProcessInputGroups(
        uint64_t taskStart,
        uint64_t taskEnd)
    {
        for (uint64_t task = taskStart; task < taskEnd; ++task) {
            const uint64_t outerIndex = task / tiling_.inputGroupCount;
            const uint32_t groupIndex = static_cast<uint32_t>(
                task % tiling_.inputGroupCount);
            const uint32_t inputStart =
                groupIndex * CONCAT_INPUT_GROUP_SIZE;
            const uint32_t inputEnd = static_cast<uint32_t>(Min(
                static_cast<uint64_t>(inputStart) +
                    CONCAT_INPUT_GROUP_SIZE,
                tiling_.inputCount));
            for (uint32_t inputIndex = inputStart;
                 inputIndex < inputEnd;
                 ++inputIndex) {
                const uint64_t bytes =
                    tiling_.outputPrefixBytes[inputIndex + 1] -
                    tiling_.outputPrefixBytes[inputIndex];
                if (bytes == 0) continue;

                AscendC::GlobalTensor<uint8_t> input;
                input.SetGlobalBuffer(
                    inputs_.GetDataPtr<uint8_t>(inputIndex));
                CopyRows(
                    input,
                    outerIndex * bytes,
                    bytes,
                    outerIndex * tiling_.outputRowBytes +
                        tiling_.outputPrefixBytes[inputIndex],
                    tiling_.outputRowBytes,
                    1,
                    bytes);
            }
        }
    }

    // Copy the same contiguous slice from several logical rows with one MTE2
    // descriptor and one MTE3 descriptor.  UB rows are packed at 32-byte
    // boundaries; srcStride/dstStride retain their documented byte units.
    __aicore__ inline void CopyRows(
        AscendC::GlobalTensor<uint8_t> input,
        uint64_t sourceBase,
        uint64_t sourceRowBytes,
        uint64_t destinationBase,
        uint64_t destinationRowBytes,
        uint64_t rowCount,
        uint64_t segmentBytes)
    {
        for (uint64_t segmentOffset = 0;
             segmentOffset < segmentBytes;
             segmentOffset += tiling_.copyChunkBytes) {
            const uint32_t chunkBytes = MinU32(
                segmentBytes - segmentOffset,
                tiling_.copyChunkBytes);
            const uint32_t localRowBytes = AlignUp32(chunkBytes);
            const uint32_t ubRows = tiling_.ubBytes / localRowBytes;
            const uint64_t sourceGap = sourceRowBytes - chunkBytes;
            const uint64_t destinationGap = destinationRowBytes - chunkBytes;

            for (uint64_t rowOffset = 0;
                 rowOffset < rowCount;
                 rowOffset += ubRows) {
                uint32_t batchRows = MinU32(rowCount - rowOffset, ubRows);
                // The 2-D DMA descriptor stores both GM strides in uint32.
                // A single-row descriptor does not consume either stride and
                // is the exact fallback for exceptionally large tensors.
                if (sourceGap > 0xffffffffULL ||
                    destinationGap > 0xffffffffULL) {
                    batchRows = 1;
                }

                AscendC::LocalTensor<uint8_t> local =
                    inputQueue_.AllocTensor<uint8_t>();
                const AscendC::DataCopyExtParams inputParams{
                    static_cast<uint16_t>(batchRows),
                    chunkBytes,
                    batchRows == 1 ? 0U : static_cast<uint32_t>(sourceGap),
                    0,
                    0,
                };
                const AscendC::DataCopyPadExtParams<uint8_t> pad{
                    false, 0, 0, 0};
                AscendC::DataCopyPad(
                    local,
                    input[sourceBase + rowOffset * sourceRowBytes +
                        segmentOffset],
                    inputParams,
                    pad);
                inputQueue_.EnQue(local);
                local = inputQueue_.DeQue<uint8_t>();
                // This queue is VECIN but the consumer is MTE3 directly.
                // DeQue alone does not establish the cross-pipe MTE2->MTE3
                // dependency on 910B; without the barrier the beginning of a
                // concurrently owned segment can be written before MTE2 has
                // populated it.
                AscendC::PipeBarrier<PIPE_ALL>();

                const AscendC::DataCopyExtParams outputParams{
                    static_cast<uint16_t>(batchRows),
                    chunkBytes,
                    0,
                    batchRows == 1
                        ? 0U
                        : static_cast<uint32_t>(destinationGap),
                    0,
                };
                AscendC::DataCopyPad(
                    output_[destinationBase +
                        rowOffset * destinationRowBytes + segmentOffset],
                    local,
                    outputParams);
                AscendC::PipeBarrier<PIPE_ALL>();
                inputQueue_.FreeTensor(local);
            }
        }
    }

    ConcatTiling tiling_{};
    AscendC::ListTensorDesc inputs_;
    AscendC::GlobalTensor<uint8_t> output_;
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> inputQueue_;
};

}  // namespace device

extern "C" __global__ __aicore__ void concat(
    GM_ADDR inputs,
    GM_ADDR output,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(ConcatTiling);
    GET_TILING_DATA(tilingData, tiling);
    device::KernelConcat op;
    op.Init(inputs, output, tilingData);
    if (TILING_KEY_IS(1)) {
        op.Process<true>();
    } else if (TILING_KEY_IS(0)) {
        op.Process<false>();
    }
}
