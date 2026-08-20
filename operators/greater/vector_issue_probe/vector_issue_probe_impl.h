#pragma once

#include "kernel_operator.h"

namespace greater_vector_issue_probe {

constexpr uint32_t ROW_COUNT = 8;
constexpr uint32_t ROW_LENGTH = 128;
constexpr uint32_t TOTAL_LENGTH = ROW_COUNT * ROW_LENGTH;
constexpr uint32_t FP16_BLOCKS_PER_ROW =
    ROW_LENGTH * sizeof(half) / 32;

enum class IssueMode : uint8_t {
    ROW_LOOP,
    REPEAT_STRIDE,
    FLAT_COUNT,
};

// This probe deliberately tests one binary Vector primitive instead of the
// complete Greater mask-materialization chain.  It isolates the first hard
// question: can one source row remain fixed (repeat stride zero) while the
// other source and destination advance by one 128-element FP16 row?
//
// All three variants compute the same 8x128 FP16 maximum.  They use identical
// queue allocations and output traffic.  FLAT_COUNT materializes the reused
// row with eight MTE2 copies; instruction analysis must therefore compare the
// Vector lane first, not total Task duration.
template <IssueMode Mode>
class VectorIssueProbe {
public:
    __aicore__ inline void Init(
        GM_ADDR reused,
        GM_ADDR changing,
        GM_ADDR output)
    {
        reusedGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(reused));
        changingGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(changing));
        outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(output));

        pipe.InitBuffer(reusedQueue, 1, TOTAL_LENGTH * sizeof(half));
        pipe.InitBuffer(changingQueue, 1, TOTAL_LENGTH * sizeof(half));
        pipe.InitBuffer(outputQueue, 1, TOTAL_LENGTH * sizeof(half));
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
        AscendC::LocalTensor<half> reusedLocal =
            reusedQueue.AllocTensor<half>();
        AscendC::LocalTensor<half> changingLocal =
            changingQueue.AllocTensor<half>();

        if constexpr (Mode == IssueMode::FLAT_COUNT) {
            for (uint32_t row = 0; row < ROW_COUNT; ++row) {
                AscendC::DataCopy(
                    reusedLocal[row * ROW_LENGTH],
                    reusedGm,
                    ROW_LENGTH);
            }
        } else {
            AscendC::DataCopy(reusedLocal, reusedGm, ROW_LENGTH);
        }
        AscendC::DataCopy(
            changingLocal,
            changingGm,
            TOTAL_LENGTH);

        reusedQueue.EnQue(reusedLocal);
        changingQueue.EnQue(changingLocal);
    }

    __aicore__ inline void Compute()
    {
        AscendC::LocalTensor<half> reusedLocal =
            reusedQueue.DeQue<half>();
        AscendC::LocalTensor<half> changingLocal =
            changingQueue.DeQue<half>();
        AscendC::LocalTensor<half> outputLocal =
            outputQueue.AllocTensor<half>();

        if constexpr (Mode == IssueMode::ROW_LOOP) {
            for (uint32_t row = 0; row < ROW_COUNT; ++row) {
                const uint32_t offset = row * ROW_LENGTH;
                AscendC::Max(
                    outputLocal[offset],
                    reusedLocal,
                    changingLocal[offset],
                    ROW_LENGTH);
            }
        } else if constexpr (Mode == IssueMode::REPEAT_STRIDE) {
            constexpr uint64_t mask = ROW_LENGTH;
            constexpr uint8_t repeatTimes = ROW_COUNT;
            const AscendC::BinaryRepeatParams repeatParams{
                1,
                1,
                1,
                FP16_BLOCKS_PER_ROW,
                0,
                FP16_BLOCKS_PER_ROW};
            AscendC::Max(
                outputLocal,
                reusedLocal,
                changingLocal,
                mask,
                repeatTimes,
                repeatParams);
        } else {
            AscendC::Max(
                outputLocal,
                reusedLocal,
                changingLocal,
                TOTAL_LENGTH);
        }

        outputQueue.EnQue(outputLocal);
        reusedQueue.FreeTensor(reusedLocal);
        changingQueue.FreeTensor(changingLocal);
    }

    __aicore__ inline void CopyOut()
    {
        AscendC::LocalTensor<half> outputLocal =
            outputQueue.DeQue<half>();
        AscendC::DataCopy(outputGm, outputLocal, TOTAL_LENGTH);
        outputQueue.FreeTensor(outputLocal);
    }

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> reusedQueue;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> changingQueue;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> outputQueue;
    AscendC::GlobalTensor<half> reusedGm;
    AscendC::GlobalTensor<half> changingGm;
    AscendC::GlobalTensor<half> outputGm;
};

template <IssueMode Mode>
__aicore__ inline void Run(
    GM_ADDR reused,
    GM_ADDR changing,
    GM_ADDR output)
{
    VectorIssueProbe<Mode> probe;
    probe.Init(reused, changing, output);
    probe.Process();
}

}  // namespace greater_vector_issue_probe
