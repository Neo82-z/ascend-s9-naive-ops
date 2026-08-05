#include "kernel_operator.h"
#include "../op_host/greater_tiling.h"

namespace greater_kernel {

constexpr uint32_t BUFFER_NUM = 1;
constexpr uint32_t UB_ALIGN_BYTES = 32;

__aicore__ inline uint32_t AlignUp(uint32_t value, uint32_t alignment)
{
    return (value + alignment - 1U) / alignment * alignment;
}

template <typename T>
class KernelGreater {
public:
    __aicore__ inline void Init(
        GM_ADDR self,
        GM_ADDR other,
        GM_ADDR output,
        uint64_t totalLength,
        uint32_t tileLength)
    {
        this->totalLength = totalLength;
        this->tileLength = tileLength;

        selfGm.SetGlobalBuffer((__gm__ T *)self, totalLength);
        otherGm.SetGlobalBuffer((__gm__ T *)other, totalLength);
        outputGm.SetGlobalBuffer((__gm__ uint8_t *)output, totalLength);

        const uint32_t inputBytes = tileLength * sizeof(T);
        const uint32_t maskBytes = AlignUp((tileLength + 7U) / 8U, UB_ALIGN_BYTES);
        const uint32_t selectBytes = tileLength * sizeof(half);
        const uint32_t outputBytes = AlignUp(tileLength, UB_ALIGN_BYTES);

        // UB budget for one tile:
        //   2 * inputBytes + 2 * selectBytes + maskBytes + outputBytes.
        // Select materializes boolean values through half because dav-c220 has
        // no direct float-to-uint8 Cast path.
        pipe.InitBuffer(selfQueue, BUFFER_NUM, inputBytes);
        pipe.InitBuffer(otherQueue, BUFFER_NUM, inputBytes);
        pipe.InitBuffer(outputQueue, BUFFER_NUM, outputBytes);
        pipe.InitBuffer(maskBuffer, maskBytes);
        pipe.InitBuffer(onesBuffer, selectBytes);
        pipe.InitBuffer(selectBuffer, selectBytes);

        AscendC::Duplicate(
            onesBuffer.Get<half>(),
            static_cast<half>(1),
            tileLength);
    }

    __aicore__ inline void Process()
    {
        uint64_t offset = 0;
        while (offset < totalLength) {
            const uint64_t remaining = totalLength - offset;
            const uint32_t validLength = remaining < tileLength
                ? static_cast<uint32_t>(remaining)
                : tileLength;

            CopyIn(offset, validLength);
            Compute();
            CopyOut(offset, validLength);
            offset += validLength;
        }
    }

    __aicore__ inline void ProcessAlignedOneTile()
    {
        CopyInAlignedOneTile();
        Compute();
        CopyOutAlignedOneTile();
    }

private:
    __aicore__ inline void CopyInAlignedOneTile()
    {
        AscendC::LocalTensor<T> selfLocal = selfQueue.AllocTensor<T>();
        AscendC::LocalTensor<T> otherLocal = otherQueue.AllocTensor<T>();

        AscendC::DataCopy(selfLocal, selfGm, tileLength);
        AscendC::DataCopy(otherLocal, otherGm, tileLength);

        selfQueue.EnQue(selfLocal);
        otherQueue.EnQue(otherLocal);
    }

    __aicore__ inline void CopyIn(uint64_t offset, uint32_t validLength)
    {
        AscendC::LocalTensor<T> selfLocal = selfQueue.AllocTensor<T>();
        AscendC::LocalTensor<T> otherLocal = otherQueue.AllocTensor<T>();

        AscendC::DataCopyExtParams copyParams{
            1,
            validLength * static_cast<uint32_t>(sizeof(T)),
            0,
            0,
            0,
        };
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        AscendC::DataCopyPad(selfLocal, selfGm[offset], copyParams, padParams);
        AscendC::DataCopyPad(otherLocal, otherGm[offset], copyParams, padParams);

        selfQueue.EnQue(selfLocal);
        otherQueue.EnQue(otherLocal);
    }

    __aicore__ inline void Compute()
    {
        AscendC::LocalTensor<T> selfLocal = selfQueue.DeQue<T>();
        AscendC::LocalTensor<T> otherLocal = otherQueue.DeQue<T>();
        AscendC::LocalTensor<uint8_t> outputLocal = outputQueue.AllocTensor<uint8_t>();
        AscendC::LocalTensor<uint8_t> maskLocal = maskBuffer.Get<uint8_t>();
        AscendC::LocalTensor<half> onesLocal = onesBuffer.Get<half>();
        AscendC::LocalTensor<half> selectLocal = selectBuffer.Get<half>();

        // The count overload requires 256-byte-aligned input storage on 910B.
        // tileLength is aligned by the host. For the logical tail, DataCopyPad
        // touches only valid GM bytes while the Vector stage stays inside UB.
        AscendC::Compare(
            maskLocal,
            selfLocal,
            otherLocal,
            AscendC::CMPMODE::GT,
            tileLength);
        AscendC::Select(
            selectLocal,
            maskLocal,
            onesLocal,
            static_cast<half>(0),
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
            tileLength);
        AscendC::Cast(
            outputLocal,
            selectLocal,
            AscendC::RoundMode::CAST_NONE,
            tileLength);

        outputQueue.EnQue(outputLocal);
        selfQueue.FreeTensor(selfLocal);
        otherQueue.FreeTensor(otherLocal);
    }

    __aicore__ inline void CopyOut(uint64_t offset, uint32_t validLength)
    {
        AscendC::LocalTensor<uint8_t> outputLocal = outputQueue.DeQue<uint8_t>();
        AscendC::DataCopyExtParams copyParams{1, validLength, 0, 0, 0};
        AscendC::DataCopyPad(outputGm[offset], outputLocal, copyParams);
        outputQueue.FreeTensor(outputLocal);
    }

    __aicore__ inline void CopyOutAlignedOneTile()
    {
        AscendC::LocalTensor<uint8_t> outputLocal =
            outputQueue.DeQue<uint8_t>();
        AscendC::DataCopy(outputGm, outputLocal, tileLength);
        outputQueue.FreeTensor(outputLocal);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> selfQueue;
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> otherQueue;
    AscendC::TQue<AscendC::TPosition::VECOUT, BUFFER_NUM> outputQueue;
    AscendC::TBuf<AscendC::TPosition::VECCALC> maskBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> onesBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> selectBuffer;
    AscendC::GlobalTensor<T> selfGm;
    AscendC::GlobalTensor<T> otherGm;
    AscendC::GlobalTensor<uint8_t> outputGm;
    uint64_t totalLength = 0;
    uint32_t tileLength = 0;
};

}  // namespace greater_kernel

extern "C" __global__ __aicore__ void greater(
    GM_ADDR self,
    GM_ADDR other,
    GM_ADDR output,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(GreaterTilingData);
    GET_TILING_DATA(tilingData, tiling);

    greater_kernel::KernelGreater<DTYPE_SELF> op;
    op.Init(self, other, output, tilingData.totalLength, tilingData.tileLength);
    if (TILING_KEY_IS(1)) {
        op.ProcessAlignedOneTile();
    } else if (TILING_KEY_IS(0)) {
        op.Process();
    }
}
