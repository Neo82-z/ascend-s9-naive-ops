#include "kernel_operator.h"
#include "../op_host/transpose_tiling.h"

namespace device {

template <typename T>
class KernelTranspose {
public:
    __aicore__ inline void Init(
        GM_ADDR input,
        GM_ADDR output,
        const TransposeTiling &tiling)
    {
        tiling_ = tiling;
        input_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(input), tiling_.totalElements);
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(output), tiling_.totalElements);
        pipe_.InitBuffer(
            queue_, 1,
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
            AscendC::LocalTensor<T> local = queue_.AllocTensor<T>();
            for (uint32_t localOffset = 0; localOffset < length; ++localOffset) {
                const uint64_t outputOffset = tileStart + localOffset;
                uint64_t remaining = outputOffset;
                uint64_t inputOffset = 0;
                for (int32_t axis = static_cast<int32_t>(tiling_.rank) - 1;
                     axis >= 0;
                     --axis) {
                    const uint64_t extent = tiling_.outputShape[axis];
                    const uint64_t coordinate = extent == 0 ? 0 : remaining % extent;
                    remaining = extent == 0 ? 0 : remaining / extent;
                    inputOffset += coordinate * tiling_.inputStrideForOutputAxis[axis];
                }
                local.SetValue(localOffset, input_.GetValue(inputOffset));
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            const AscendC::DataCopyExtParams params{
                1, length * static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
            AscendC::DataCopyPad(output_[tileStart], local, params);
            AscendC::PipeBarrier<PIPE_ALL>();
            queue_.FreeTensor(local);
        }
    }

private:
    __aicore__ inline uint64_t Min(uint64_t lhs, uint64_t rhs) const
    {
        return lhs < rhs ? lhs : rhs;
    }

    __aicore__ inline void Copy(
        AscendC::GlobalTensor<T> source,
        AscendC::GlobalTensor<T> destination,
        uint32_t elements)
    {
        AscendC::LocalTensor<T> local = queue_.AllocTensor<T>();
        const AscendC::DataCopyExtParams params{
            1, elements * static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
        const AscendC::DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        AscendC::DataCopyPad(local, source, params, pad);
        queue_.EnQue(local);
        local = queue_.DeQue<T>();
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyPad(destination, local, params);
        AscendC::PipeBarrier<PIPE_ALL>();
        queue_.FreeTensor(local);
    }

    TransposeTiling tiling_{};
    AscendC::GlobalTensor<T> input_;
    AscendC::GlobalTensor<T> output_;
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> queue_;
};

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
    device::KernelTranspose<DTYPE_INPUT> op;
    op.Init(input, output, tilingData);
    if (TILING_KEY_IS(0)) {
        op.ProcessIdentity();
    } else if (TILING_KEY_IS(1)) {
        op.ProcessGeneric();
    }
}
