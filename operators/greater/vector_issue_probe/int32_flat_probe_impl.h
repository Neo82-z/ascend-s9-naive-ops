#pragma once

#include "kernel_operator.h"

namespace greater_int32_flat_probe {

constexpr uint32_t ROW_COUNT = 30;
constexpr uint32_t ROW_LENGTH = 128;
constexpr uint32_t TOTAL_LENGTH = ROW_COUNT * ROW_LENGTH;
constexpr uint32_t ALIGN_BYTES = 32;
constexpr uint32_t MASK_BYTES =
    ((TOTAL_LENGTH + 7) / 8 + ALIGN_BYTES - 1) / ALIGN_BYTES * ALIGN_BYTES;

enum class IssueMode : uint8_t {
    ROW_LOOP,
    FLAT_MATERIALIZED,
    UB_BROADCAST_FLAT,
};

template <IssueMode Mode>
class Int32FlatProbe {
public:
    __aicore__ inline void Init(
        GM_ADDR reused,
        GM_ADDR changing,
        GM_ADDR output)
    {
        reusedGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(reused));
        changingGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t *>(changing));
        outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(output));

        constexpr uint32_t reusedQueueElements =
            Mode == IssueMode::UB_BROADCAST_FLAT
            ? ROW_LENGTH
            : TOTAL_LENGTH;
        pipe.InitBuffer(
            reusedQueue,
            1,
            reusedQueueElements * static_cast<uint32_t>(sizeof(int32_t)));
        pipe.InitBuffer(
            changingQueue, 1,
            TOTAL_LENGTH * static_cast<uint32_t>(sizeof(int32_t)));
        pipe.InitBuffer(outputQueue, 1, TOTAL_LENGTH * sizeof(uint8_t));
        pipe.InitBuffer(maskBuffer, MASK_BYTES);
        pipe.InitBuffer(equalMaskBuffer, MASK_BYTES);
        pipe.InitBuffer(
            maximumBuffer,
            TOTAL_LENGTH * static_cast<uint32_t>(sizeof(int32_t)));
        pipe.InitBuffer(
            onesBuffer, TOTAL_LENGTH * static_cast<uint32_t>(sizeof(half)));
        pipe.InitBuffer(
            zeroBuffer, TOTAL_LENGTH * static_cast<uint32_t>(sizeof(half)));
        pipe.InitBuffer(
            temporaryBuffer,
            TOTAL_LENGTH * static_cast<uint32_t>(sizeof(half)));
        pipe.InitBuffer(
            resultBuffer, TOTAL_LENGTH * static_cast<uint32_t>(sizeof(half)));
        if constexpr (Mode == IssueMode::UB_BROADCAST_FLAT) {
            // Broadcast requires disjoint source and destination tensors.
            // The queue retains the single GM row while this TBuf owns the
            // complete row-major rectangle consumed by the flat Max/EQ chain.
            pipe.InitBuffer(
                reusedMaterializedBuffer,
                TOTAL_LENGTH * static_cast<uint32_t>(sizeof(int32_t)));
        }

        AscendC::Duplicate(
            onesBuffer.Get<half>(), static_cast<half>(1), TOTAL_LENGTH);
        AscendC::Duplicate(
            zeroBuffer.Get<half>(), static_cast<half>(0), TOTAL_LENGTH);
    }

    __aicore__ inline void Process()
    {
        CopyIn();
        Compute();
        CopyOut();
    }

private:
    __aicore__ inline void CopyIn()
    {
        AscendC::LocalTensor<int32_t> reusedLocal =
            reusedQueue.AllocTensor<int32_t>();
        AscendC::LocalTensor<int32_t> changingLocal =
            changingQueue.AllocTensor<int32_t>();

        if constexpr (Mode == IssueMode::FLAT_MATERIALIZED) {
            for (uint32_t row = 0; row < ROW_COUNT; ++row) {
                AscendC::DataCopy(
                    reusedLocal[row * ROW_LENGTH], reusedGm, ROW_LENGTH);
            }
        } else {
            AscendC::DataCopy(reusedLocal, reusedGm, ROW_LENGTH);
        }
        AscendC::DataCopy(changingLocal, changingGm, TOTAL_LENGTH);

        reusedQueue.EnQue(reusedLocal);
        changingQueue.EnQue(changingLocal);
    }

    __aicore__ inline void ComputeExactGreater(
        AscendC::LocalTensor<int32_t> selfLocal,
        AscendC::LocalTensor<int32_t> otherLocal,
        AscendC::LocalTensor<uint8_t> outputLocal,
        uint32_t count)
    {
        AscendC::LocalTensor<int32_t> maximum =
            maximumBuffer.Get<int32_t>();
        AscendC::LocalTensor<uint8_t> selfIsMaximumMask =
            maskBuffer.Get<uint8_t>();
        AscendC::LocalTensor<uint8_t> equalMask =
            equalMaskBuffer.Get<uint8_t>();
        AscendC::LocalTensor<half> ones = onesBuffer.Get<half>();
        AscendC::LocalTensor<half> zero = zeroBuffer.Get<half>();
        AscendC::LocalTensor<half> temporary =
            temporaryBuffer.Get<half>();
        AscendC::LocalTensor<half> result = resultBuffer.Get<half>();

        AscendC::Max(maximum, selfLocal, otherLocal, count);
        AscendC::Compare(
            selfIsMaximumMask,
            maximum,
            selfLocal,
            AscendC::CMPMODE::EQ,
            count);
        AscendC::Compare(
            equalMask,
            selfLocal,
            otherLocal,
            AscendC::CMPMODE::EQ,
            count);
        AscendC::Select(
            temporary,
            selfIsMaximumMask,
            ones,
            static_cast<half>(0),
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
            count);
        AscendC::Select(
            result,
            equalMask,
            zero,
            temporary,
            AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE,
            count);
        AscendC::Cast(
            outputLocal,
            result,
            AscendC::RoundMode::CAST_NONE,
            count);
    }

    __aicore__ inline void Compute()
    {
        AscendC::LocalTensor<int32_t> reusedLocal =
            reusedQueue.DeQue<int32_t>();
        AscendC::LocalTensor<int32_t> changingLocal =
            changingQueue.DeQue<int32_t>();
        AscendC::LocalTensor<uint8_t> outputLocal =
            outputQueue.AllocTensor<uint8_t>();

        if constexpr (Mode == IssueMode::FLAT_MATERIALIZED) {
            ComputeExactGreater(
                reusedLocal, changingLocal, outputLocal, TOTAL_LENGTH);
        } else if constexpr (Mode == IssueMode::UB_BROADCAST_FLAT) {
            AscendC::LocalTensor<int32_t> materialized =
                reusedMaterializedBuffer.Get<int32_t>();
            const uint32_t destinationShape[2] = {
                ROW_COUNT,
                ROW_LENGTH,
            };
            const uint32_t sourceShape[2] = {
                1,
                ROW_LENGTH,
            };
            AscendC::Broadcast<int32_t, 2, 0>(
                materialized,
                reusedLocal,
                destinationShape,
                sourceShape);
            ComputeExactGreater(
                materialized, changingLocal, outputLocal, TOTAL_LENGTH);
        } else {
            for (uint32_t row = 0; row < ROW_COUNT; ++row) {
                const uint32_t offset = row * ROW_LENGTH;
                ComputeExactGreater(
                    reusedLocal,
                    changingLocal[offset],
                    outputLocal[offset],
                    ROW_LENGTH);
            }
        }

        outputQueue.EnQue(outputLocal);
        reusedQueue.FreeTensor(reusedLocal);
        changingQueue.FreeTensor(changingLocal);
    }

    __aicore__ inline void CopyOut()
    {
        AscendC::LocalTensor<uint8_t> outputLocal =
            outputQueue.DeQue<uint8_t>();
        AscendC::DataCopy(outputGm, outputLocal, TOTAL_LENGTH);
        outputQueue.FreeTensor(outputLocal);
    }

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> reusedQueue;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> changingQueue;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> outputQueue;
    AscendC::TBuf<AscendC::TPosition::VECCALC> maskBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> equalMaskBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> maximumBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> onesBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> zeroBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> temporaryBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> resultBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> reusedMaterializedBuffer;
    AscendC::GlobalTensor<int32_t> reusedGm;
    AscendC::GlobalTensor<int32_t> changingGm;
    AscendC::GlobalTensor<uint8_t> outputGm;
};

template <IssueMode Mode>
__aicore__ inline void Run(
    GM_ADDR reused,
    GM_ADDR changing,
    GM_ADDR output)
{
    Int32FlatProbe<Mode> probe;
    probe.Init(reused, changing, output);
    probe.Process();
}

}  // namespace greater_int32_flat_probe
