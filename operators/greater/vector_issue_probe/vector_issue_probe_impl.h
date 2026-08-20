#pragma once

#include "kernel_operator.h"

namespace greater_vector_issue_probe {

constexpr uint32_t ROW_COUNT = 8;
constexpr uint32_t ROW_LENGTH = 128;
constexpr uint32_t TOTAL_LENGTH = ROW_COUNT * ROW_LENGTH;
constexpr uint32_t FP16_BLOCKS_PER_ROW =
    ROW_LENGTH * sizeof(half) / 32;
constexpr uint32_t BOOL_BLOCKS_PER_ROW = ROW_LENGTH / 32;
constexpr uint32_t ALIGNED_MASK_BYTES_PER_ROW = 32;
constexpr uint32_t MASK_BUFFER_BYTES =
    ROW_COUNT * ALIGNED_MASK_BYTES_PER_ROW;

enum class IssueMode : uint8_t {
    ROW_LOOP,
    REPEAT_STRIDE,
    FLAT_COUNT,
};

// All three variants compute the same 8x128 FP16 Greater result.  ROW_LOOP
// keeps one Compare/Select/Cast chain per logical row.  REPEAT_STRIDE issues
// one high-dimensional chain: reused sources keep repeat stride zero while
// changing inputs and outputs advance by one row.  FLAT_COUNT materializes
// the reused input before one count-based chain; its extra MTE2 work means
// instruction analysis must compare the Vector lane before Task duration.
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
        outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(output));

        pipe.InitBuffer(reusedQueue, 1, TOTAL_LENGTH * sizeof(half));
        pipe.InitBuffer(changingQueue, 1, TOTAL_LENGTH * sizeof(half));
        pipe.InitBuffer(outputQueue, 1, TOTAL_LENGTH * sizeof(uint8_t));
        pipe.InitBuffer(maskBuffer, MASK_BUFFER_BYTES);
        pipe.InitBuffer(onesBuffer, TOTAL_LENGTH * sizeof(half));
        pipe.InitBuffer(selectBuffer, TOTAL_LENGTH * sizeof(half));
        AscendC::Duplicate(
            onesBuffer.Get<half>(),
            static_cast<half>(1),
            TOTAL_LENGTH);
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
        AscendC::LocalTensor<uint8_t> outputLocal =
            outputQueue.AllocTensor<uint8_t>();
        AscendC::LocalTensor<uint8_t> maskLocal =
            maskBuffer.Get<uint8_t>();
        AscendC::LocalTensor<half> onesLocal =
            onesBuffer.Get<half>();
        AscendC::LocalTensor<half> selectLocal =
            selectBuffer.Get<half>();

        if constexpr (Mode == IssueMode::ROW_LOOP) {
            for (uint32_t row = 0; row < ROW_COUNT; ++row) {
                const uint32_t offset = row * ROW_LENGTH;
                const uint32_t maskOffset =
                    row * ALIGNED_MASK_BYTES_PER_ROW;
                AscendC::Compare(
                    maskLocal[maskOffset],
                    reusedLocal,
                    changingLocal[offset],
                    AscendC::CMPMODE::GT,
                    ROW_LENGTH);
                AscendC::Select(
                    selectLocal[offset],
                    maskLocal[maskOffset],
                    onesLocal,
                    static_cast<half>(0),
                    AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
                    ROW_LENGTH);
                AscendC::Cast(
                    outputLocal[offset],
                    selectLocal[offset],
                    AscendC::RoundMode::CAST_NONE,
                    ROW_LENGTH);
            }
        } else if constexpr (Mode == IssueMode::REPEAT_STRIDE) {
            constexpr uint64_t mask = ROW_LENGTH;
            constexpr uint8_t repeatTimes = ROW_COUNT;
            const AscendC::BinaryRepeatParams compareParams{
                1,
                1,
                1,
                1,
                0,
                FP16_BLOCKS_PER_ROW};
            AscendC::Compare(
                maskLocal,
                reusedLocal,
                changingLocal,
                AscendC::CMPMODE::GT,
                mask,
                repeatTimes,
                compareParams);

            const AscendC::BinaryRepeatParams selectParams{
                1,
                1,
                1,
                FP16_BLOCKS_PER_ROW,
                0,
                FP16_BLOCKS_PER_ROW};
            AscendC::Select(
                selectLocal,
                maskLocal,
                onesLocal,
                static_cast<half>(0),
                AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
                mask,
                repeatTimes,
                selectParams);

            const AscendC::UnaryRepeatParams castParams{
                1,
                1,
                BOOL_BLOCKS_PER_ROW,
                FP16_BLOCKS_PER_ROW};
            AscendC::Cast(
                outputLocal,
                selectLocal,
                AscendC::RoundMode::CAST_NONE,
                mask,
                repeatTimes,
                castParams);
        } else {
            AscendC::Compare(
                maskLocal,
                reusedLocal,
                changingLocal,
                AscendC::CMPMODE::GT,
                TOTAL_LENGTH);
            AscendC::Select(
                selectLocal,
                maskLocal,
                onesLocal,
                static_cast<half>(0),
                AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
                TOTAL_LENGTH);
            AscendC::Cast(
                outputLocal,
                selectLocal,
                AscendC::RoundMode::CAST_NONE,
                TOTAL_LENGTH);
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
    AscendC::TBuf<AscendC::TPosition::VECCALC> onesBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> selectBuffer;
    AscendC::GlobalTensor<half> reusedGm;
    AscendC::GlobalTensor<half> changingGm;
    AscendC::GlobalTensor<uint8_t> outputGm;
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
