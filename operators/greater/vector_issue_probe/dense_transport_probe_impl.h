#pragma once

#include "kernel_operator.h"

namespace greater_dense_transport_probe {

constexpr uint64_t TOTAL_ELEMENTS = 6072000;
constexpr uint32_t TILE_ELEMENTS = 4096;
constexpr uint32_t VECTOR_ELEMENTS = 64;

enum class DenseMode : uint8_t {
    TRANSPORT_ONLY,
    FP32_COUNT,
    FP32_REPEAT,
};

__aicore__ inline uint64_t CeilDiv(uint64_t value, uint64_t divisor)
{
    return (value + divisor - 1) / divisor;
}

__aicore__ inline uint64_t AlignUp(uint64_t value, uint64_t alignment)
{
    return CeilDiv(value, alignment) * alignment;
}

template <DenseMode Mode>
class DenseTransportProbe {
public:
    __aicore__ inline void Init(
        GM_ADDR self, GM_ADDR other, GM_ADDR output)
    {
        selfGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ float *>(self), TOTAL_ELEMENTS);
        otherGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ float *>(other), TOTAL_ELEMENTS);
        outputGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint8_t *>(output), TOTAL_ELEMENTS);
        pipe.InitBuffer(
            selfQueue, 1, TILE_ELEMENTS * sizeof(float));
        pipe.InitBuffer(
            otherQueue, 1, TILE_ELEMENTS * sizeof(float));
        if constexpr (Mode != DenseMode::TRANSPORT_ONLY) {
            pipe.InitBuffer(
                outputQueue, 1, TILE_ELEMENTS * sizeof(uint8_t));
            constexpr uint32_t maskBytes = TILE_ELEMENTS / 8;
            pipe.InitBuffer(maskBuffer, maskBytes);
            pipe.InitBuffer(
                onesBuffer, TILE_ELEMENTS * sizeof(half));
            pipe.InitBuffer(
                selectBuffer, TILE_ELEMENTS * sizeof(half));
            AscendC::Duplicate(
                onesBuffer.Get<half>(),
                static_cast<half>(1),
                TILE_ELEMENTS);
        }
    }

    __aicore__ inline void Process()
    {
        const uint64_t blockCount = AscendC::GetBlockNum();
        const uint64_t blockElements = AlignUp(
            CeilDiv(TOTAL_ELEMENTS, blockCount), VECTOR_ELEMENTS);
        uint64_t offset =
            static_cast<uint64_t>(AscendC::GetBlockIdx()) * blockElements;
        const uint64_t blockEnd =
            offset + blockElements < TOTAL_ELEMENTS
                ? offset + blockElements
                : TOTAL_ELEMENTS;
        while (offset < blockEnd) {
            const uint64_t remaining = blockEnd - offset;
            const uint32_t validLength = static_cast<uint32_t>(
                remaining < TILE_ELEMENTS ? remaining : TILE_ELEMENTS);
            AscendC::LocalTensor<float> selfLocal =
                selfQueue.AllocTensor<float>();
            AscendC::LocalTensor<float> otherLocal =
                otherQueue.AllocTensor<float>();
            const AscendC::DataCopyExtParams inputCopy{
                1,
                validLength * static_cast<uint32_t>(sizeof(float)),
                0,
                0,
                0,
            };
            AscendC::DataCopyPadExtParams<float> padParams{
                false, 0, 0, 0};
            AscendC::DataCopyPad(
                selfLocal, selfGm[offset], inputCopy, padParams);
            AscendC::DataCopyPad(
                otherLocal, otherGm[offset], inputCopy, padParams);
            selfQueue.EnQue(selfLocal);
            otherQueue.EnQue(otherLocal);
            selfLocal = selfQueue.DeQue<float>();
            otherLocal = otherQueue.DeQue<float>();

            if constexpr (Mode == DenseMode::TRANSPORT_ONLY) {
                // Preserve the production kernel's exact output byte volume.
                // Source it from SELF so MTE3 depends on MTE2 without Vector.
                Store(
                    selfLocal.template ReinterpretCast<uint8_t>(),
                    offset,
                    validLength);
            } else {
                ComputeAndStore(
                    selfLocal, otherLocal, offset, validLength);
            }
            selfQueue.FreeTensor(selfLocal);
            otherQueue.FreeTensor(otherLocal);
            offset += validLength;
        }
    }

private:
    __aicore__ inline void Store(
        AscendC::LocalTensor<uint8_t> local,
        uint64_t offset,
        uint32_t validLength)
    {
        const AscendC::DataCopyExtParams outputCopy{
            1,
            validLength,
            0,
            0,
            0,
        };
        AscendC::DataCopyPad(
            outputGm[offset], local, outputCopy);
    }

    __aicore__ inline void ComputeAndStore(
        AscendC::LocalTensor<float> selfLocal,
        AscendC::LocalTensor<float> otherLocal,
        uint64_t offset,
        uint32_t validLength)
    {
        AscendC::LocalTensor<uint8_t> outputLocal =
            outputQueue.AllocTensor<uint8_t>();
        AscendC::LocalTensor<uint8_t> maskLocal =
            maskBuffer.Get<uint8_t>();
        AscendC::LocalTensor<half> onesLocal =
            onesBuffer.Get<half>();
        AscendC::LocalTensor<half> selectLocal =
            selectBuffer.Get<half>();
        if constexpr (Mode == DenseMode::FP32_COUNT) {
            AscendC::Compare(
                maskLocal, selfLocal, otherLocal,
                AscendC::CMPMODE::GT, TILE_ELEMENTS);
            AscendC::Select(
                selectLocal, maskLocal, onesLocal,
                static_cast<half>(0),
                AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
                TILE_ELEMENTS);
            AscendC::Cast(
                outputLocal, selectLocal,
                AscendC::RoundMode::CAST_NONE, TILE_ELEMENTS);
        } else {
            constexpr uint64_t compareMask = VECTOR_ELEMENTS;
            constexpr uint8_t compareRepeats =
                TILE_ELEMENTS / VECTOR_ELEMENTS;
            constexpr uint64_t halfMask = 128;
            constexpr uint8_t halfRepeats =
                TILE_ELEMENTS / halfMask;
            const AscendC::BinaryRepeatParams compareParams{
                0, 1, 1, 1, 8, 8};
            const AscendC::BinaryRepeatParams selectParams{
                1, 1, 0, 8, 0, 1};
            const AscendC::UnaryRepeatParams castParams{
                1, 1, 4, 8};
            AscendC::Compare(
                maskLocal, selfLocal, otherLocal,
                AscendC::CMPMODE::GT,
                compareMask, compareRepeats, compareParams);
            AscendC::Select(
                selectLocal, maskLocal, onesLocal,
                static_cast<half>(0),
                AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
                halfMask, halfRepeats, selectParams);
            AscendC::Cast(
                outputLocal, selectLocal,
                AscendC::RoundMode::CAST_NONE,
                halfMask, halfRepeats, castParams);
        }
        outputQueue.EnQue(outputLocal);
        outputLocal = outputQueue.DeQue<uint8_t>();
        Store(outputLocal, offset, validLength);
        outputQueue.FreeTensor(outputLocal);
    }

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> selfQueue;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> otherQueue;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> outputQueue;
    AscendC::TBuf<AscendC::TPosition::VECCALC> maskBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> onesBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> selectBuffer;
    AscendC::GlobalTensor<float> selfGm;
    AscendC::GlobalTensor<float> otherGm;
    AscendC::GlobalTensor<uint8_t> outputGm;
};

template <DenseMode Mode>
__aicore__ inline void Run(
    GM_ADDR self, GM_ADDR other, GM_ADDR output)
{
    DenseTransportProbe<Mode> probe;
    probe.Init(self, other, output);
    probe.Process();
}

}  // namespace greater_dense_transport_probe
