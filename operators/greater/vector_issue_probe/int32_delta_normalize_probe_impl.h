#pragma once

#include "kernel_operator.h"

namespace greater_int32_delta_normalize_probe {

constexpr uint32_t ROW_COUNT = 30;
constexpr uint32_t ROW_LENGTH = 128;
constexpr uint32_t TOTAL_LENGTH = ROW_COUNT * ROW_LENGTH;
constexpr uint32_t GROUP_LENGTH = 896;
constexpr uint32_t GROUP_COUNT = 4;
constexpr uint32_t TAIL_LENGTH = TOTAL_LENGTH - GROUP_COUNT * GROUP_LENGTH;
constexpr uint32_t ALIGN_BYTES = 32;

template <bool DeltaNormalize>
class Int32DeltaNormalizeProbe {
public:
    __aicore__ inline void Init(
        GM_ADDR reused, GM_ADDR changing, GM_ADDR output)
    {
        reusedGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(reused));
        changingGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t *>(changing));
        outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(output));
        pipe.InitBuffer(reusedQueue, 1, TOTAL_LENGTH * sizeof(int32_t));
        pipe.InitBuffer(changingQueue, 1, TOTAL_LENGTH * sizeof(int32_t));
        pipe.InitBuffer(outputQueue, 1, TOTAL_LENGTH * sizeof(uint8_t));
        pipe.InitBuffer(maximumBuffer, GROUP_LENGTH * sizeof(int32_t));
        if constexpr (!DeltaNormalize) {
            constexpr uint32_t maskBytes =
                ((GROUP_LENGTH + 7U) / 8U + ALIGN_BYTES - 1U) /
                ALIGN_BYTES * ALIGN_BYTES;
            pipe.InitBuffer(maskBuffer, maskBytes);
            pipe.InitBuffer(zeroHalfBuffer, GROUP_LENGTH * sizeof(half));
            pipe.InitBuffer(selectOneBuffer, ALIGN_BYTES);
            AscendC::Duplicate(
                zeroHalfBuffer.Get<half>(), static_cast<half>(0), GROUP_LENGTH);
            AscendC::Duplicate(
                selectOneBuffer.Get<half>(), static_cast<half>(1),
                ALIGN_BYTES / sizeof(half));
        } else {
            pipe.InitBuffer(
                normalizedHalfBuffer, GROUP_LENGTH * sizeof(half));
        }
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
        AscendC::LocalTensor<int32_t> reused =
            reusedQueue.AllocTensor<int32_t>();
        AscendC::LocalTensor<int32_t> changing =
            changingQueue.AllocTensor<int32_t>();
        for (uint32_t row = 0; row < ROW_COUNT; ++row) {
            AscendC::DataCopy(
                reused[row * ROW_LENGTH], reusedGm, ROW_LENGTH);
        }
        AscendC::DataCopy(changing, changingGm, TOTAL_LENGTH);
        reusedQueue.EnQue(reused);
        changingQueue.EnQue(changing);
    }

    __aicore__ inline void MaxDirect(
        AscendC::LocalTensor<int32_t> destination,
        AscendC::LocalTensor<int32_t> self,
        AscendC::LocalTensor<int32_t> other,
        uint32_t count)
    {
        const uint8_t repeats = static_cast<uint8_t>(count / 64U);
        AscendC::BinaryRepeatParams repeatParams;
        AscendC::MaxIntrinsicsImpl(
            (__ubuf__ int32_t *)destination.GetPhyAddr(),
            (__ubuf__ int32_t *)self.GetPhyAddr(),
            (__ubuf__ int32_t *)other.GetPhyAddr(),
            repeats,
            repeatParams);
    }

    __aicore__ inline void CastHalfDirect(
        AscendC::LocalTensor<uint8_t> destination,
        AscendC::LocalTensor<half> source,
        uint32_t count)
    {
        const uint8_t repeats = static_cast<uint8_t>(count / 128U);
        const uint64_t fullMask[2] = {
            static_cast<uint64_t>(-1),
            static_cast<uint64_t>(-1),
        };
        const AscendC::UnaryRepeatParams repeatParams{1, 1, 4, 8};
        AscendC::Cast(
            destination, source, AscendC::RoundMode::CAST_NONE,
            fullMask, repeats, repeatParams);
    }

    __aicore__ inline void ComputePredicateChain(
        AscendC::LocalTensor<int32_t> self,
        AscendC::LocalTensor<int32_t> other,
        AscendC::LocalTensor<uint8_t> output,
        uint32_t count)
    {
        AscendC::LocalTensor<int32_t> maximum =
            maximumBuffer.Get<int32_t>();
        AscendC::LocalTensor<uint8_t> notGreaterMask =
            maskBuffer.Get<uint8_t>();
        MaxDirect(maximum, self, other, count);
        AscendC::Compare(
            notGreaterMask, maximum, other, AscendC::CMPMODE::EQ, count);
        set_cmpmask((__ubuf__ half *)
            selectOneBuffer.Get<half>().GetPhyAddr());
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::BinaryRepeatParams repeatParams;
        AscendC::SetMaskCount();
        AscendC::AscendCUtils::SetMask<uint8_t>(0, count);
        AscendC::SelectCal<half, uint8_t>(
            (__ubuf__ half *)maximum.GetPhyAddr(),
            (__ubuf__ uint8_t *)notGreaterMask.GetPhyAddr(),
            (__ubuf__ half *)zeroHalfBuffer.Get<half>().GetPhyAddr(),
            1,
            repeatParams);
        AscendC::ResetMask();
        AscendC::SetMaskNorm();
        CastHalfDirect(
            output, maximum.template ReinterpretCast<half>(), count);
    }

    __aicore__ inline void ComputeDeltaNormalize(
        AscendC::LocalTensor<int32_t> self,
        AscendC::LocalTensor<int32_t> other,
        AscendC::LocalTensor<uint8_t> output,
        uint32_t count)
    {
        AscendC::LocalTensor<int32_t> delta =
            maximumBuffer.Get<int32_t>();
        MaxDirect(delta, self, other, count);
        AscendC::Sub(delta, delta, other, count);
        AscendC::Abs(delta, delta, count);
        AscendC::Mins(
            delta, delta, static_cast<int32_t>(1), count);
        AscendC::LocalTensor<half> normalized =
            normalizedHalfBuffer.Get<half>();
        AscendC::Cast(
            normalized, delta, AscendC::RoundMode::CAST_NONE, count);
        CastHalfDirect(output, normalized, count);
    }

    __aicore__ inline void ComputeGroup(
        AscendC::LocalTensor<int32_t> self,
        AscendC::LocalTensor<int32_t> other,
        AscendC::LocalTensor<uint8_t> output,
        uint32_t count)
    {
        if constexpr (DeltaNormalize) {
            ComputeDeltaNormalize(self, other, output, count);
        } else {
            ComputePredicateChain(self, other, output, count);
        }
    }

    __aicore__ inline void Compute()
    {
        AscendC::LocalTensor<int32_t> reused =
            reusedQueue.DeQue<int32_t>();
        AscendC::LocalTensor<int32_t> changing =
            changingQueue.DeQue<int32_t>();
        AscendC::LocalTensor<uint8_t> output =
            outputQueue.AllocTensor<uint8_t>();
        for (uint32_t group = 0; group < GROUP_COUNT; ++group) {
            const uint32_t offset = group * GROUP_LENGTH;
            ComputeGroup(
                reused[offset], changing[offset], output[offset], GROUP_LENGTH);
        }
        constexpr uint32_t tailOffset = GROUP_COUNT * GROUP_LENGTH;
        ComputeGroup(
            reused[tailOffset], changing[tailOffset], output[tailOffset],
            TAIL_LENGTH);
        reusedQueue.FreeTensor(reused);
        changingQueue.FreeTensor(changing);
        outputQueue.EnQue(output);
    }

    __aicore__ inline void CopyOut()
    {
        AscendC::LocalTensor<uint8_t> output =
            outputQueue.DeQue<uint8_t>();
        AscendC::DataCopy(outputGm, output, TOTAL_LENGTH);
        outputQueue.FreeTensor(output);
    }

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> reusedQueue;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> changingQueue;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> outputQueue;
    AscendC::TBuf<AscendC::TPosition::VECCALC> maximumBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> maskBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> zeroHalfBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> selectOneBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> normalizedHalfBuffer;
    AscendC::GlobalTensor<int32_t> reusedGm;
    AscendC::GlobalTensor<int32_t> changingGm;
    AscendC::GlobalTensor<uint8_t> outputGm;
};

template <bool DeltaNormalize>
__aicore__ inline void Run(
    GM_ADDR reused, GM_ADDR changing, GM_ADDR output)
{
    Int32DeltaNormalizeProbe<DeltaNormalize> probe;
    probe.Init(reused, changing, output);
    probe.Process();
}

}  // namespace greater_int32_delta_normalize_probe
