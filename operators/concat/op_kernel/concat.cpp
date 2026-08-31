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
        pipe_.InitBuffer(inputQueue_, 1, tiling_.tileBytes);
    }

    __aicore__ inline void Process()
    {
        const uint64_t block = AscendC::GetBlockIdx();
        const uint64_t start = block * tiling_.blockRows;
        const uint64_t end = Min(start + tiling_.blockRows, tiling_.taskCount);
        for (uint64_t outerIndex = start; outerIndex < end; ++outerIndex) {
            for (uint32_t inputIndex = 0; inputIndex < tiling_.inputCount; ++inputIndex) {
                const uint64_t bytes = tiling_.inputRowBytes[inputIndex];
                if (bytes == 0) continue;
                __gm__ uint8_t *inputPtr = inputs_.GetDataPtr<uint8_t>(inputIndex);
                AscendC::GlobalTensor<uint8_t> input;
                input.SetGlobalBuffer(inputPtr);
                const uint64_t inputBase = outerIndex * bytes;
                const uint64_t outputBase =
                    outerIndex * tiling_.outputRowBytes + tiling_.outputPrefixBytes[inputIndex];
                for (uint64_t offset = 0; offset < bytes; offset += tiling_.tileBytes) {
                    const uint32_t length = static_cast<uint32_t>(
                        bytes - offset < tiling_.tileBytes ? bytes - offset : tiling_.tileBytes);
                    Copy(input[inputBase + offset], output_[outputBase + offset], length);
                }
            }
        }
    }

private:
    __aicore__ inline uint64_t Min(uint64_t lhs, uint64_t rhs) const
    {
        return lhs < rhs ? lhs : rhs;
    }

    __aicore__ inline void Copy(
        AscendC::GlobalTensor<uint8_t> source,
        AscendC::GlobalTensor<uint8_t> destination,
        uint32_t length)
    {
        AscendC::LocalTensor<uint8_t> local = inputQueue_.AllocTensor<uint8_t>();
        AscendC::DataCopyExtParams params{1, length, 0, 0, 0};
        AscendC::DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
        AscendC::DataCopyPad(local, source, params, pad);
        inputQueue_.EnQue(local);
        local = inputQueue_.DeQue<uint8_t>();
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyPad(destination, local, params);
        AscendC::PipeBarrier<PIPE_ALL>();
        inputQueue_.FreeTensor(local);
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
    op.Process();
}
