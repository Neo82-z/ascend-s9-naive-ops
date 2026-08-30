#pragma once

#include "kernel_operator.h"

namespace greater_compact_run300_transport_probe {

constexpr uint32_t CORE_COUNT = 48;
constexpr uint32_t PERIOD_COUNT = 2024;
constexpr uint32_t ROW_LENGTH = 300;
constexpr uint32_t PERIOD_ROWS = 30;
constexpr uint32_t PERIOD_ELEMENTS = ROW_LENGTH * PERIOD_ROWS;
constexpr uint32_t SELF_SLOT_ELEMENTS = 320;
constexpr uint32_t CHANGING_SLOT_ELEMENTS = 320 * PERIOD_ROWS + 63;

template <bool AlignChangingTo512>
class CompactRun300Mte2Roofline {
public:
    __aicore__ inline void Init(GM_ADDR reused, GM_ADDR changing)
    {
        reusedGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(reused));
        changingGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t *>(changing));
        pipe.InitBuffer(
            reusedQueue, 1, SELF_SLOT_ELEMENTS * sizeof(int32_t));
        pipe.InitBuffer(
            changingQueue, 2,
            CHANGING_SLOT_ELEMENTS * sizeof(int32_t));
    }

    __aicore__ inline void Process()
    {
        const uint32_t core = AscendC::GetBlockIdx();
        constexpr uint32_t periodsPerCore = PERIOD_COUNT / CORE_COUNT;
        constexpr uint32_t extraPeriods = PERIOD_COUNT % CORE_COUNT;
        uint32_t current = core * periodsPerCore +
            (core < extraPeriods ? core : extraPeriods);
        const uint32_t end = current + periodsPerCore +
            static_cast<uint32_t>(core < extraPeriods);
        if (current >= end) {
            return;
        }

        LoadChanging(current);
        while (current < end) {
            LoadReused(current);
            AscendC::LocalTensor<int32_t> changing =
                changingQueue.DeQue<int32_t>();
            const uint32_t next = current + 1U;
            if (next < end) {
                LoadChanging(next);
            }
            AscendC::LocalTensor<int32_t> reused =
                reusedQueue.DeQue<int32_t>();
            changingQueue.FreeTensor(changing);
            reusedQueue.FreeTensor(reused);
            current = next;
        }
    }

private:
    __aicore__ inline void LoadReused(uint32_t period)
    {
        AscendC::LocalTensor<int32_t> local =
            reusedQueue.AllocTensor<int32_t>();
        const AscendC::DataCopyExtParams copyParams{
            1,
            ROW_LENGTH * static_cast<uint32_t>(sizeof(int32_t)),
            0,
            0,
            0,
        };
        AscendC::DataCopyPadExtParams<int32_t> padParams{false, 0, 0, 0};
        AscendC::DataCopyPad(
            local, reusedGm[period * ROW_LENGTH], copyParams, padParams);
        reusedQueue.EnQue(local);
    }

    __aicore__ inline void LoadChanging(uint32_t period)
    {
        AscendC::LocalTensor<int32_t> local =
            changingQueue.AllocTensor<int32_t>();
        const uint64_t logicalByteOffset =
            static_cast<uint64_t>(period) * PERIOD_ELEMENTS *
            sizeof(int32_t);
        const uint32_t prefixBytes = AlignChangingTo512
            ? static_cast<uint32_t>(logicalByteOffset & 511U)
            : 0U;
        const uint64_t sourceByteOffset = logicalByteOffset - prefixBytes;
        const AscendC::DataCopyExtParams copyParams{
            1,
            prefixBytes +
                PERIOD_ELEMENTS * static_cast<uint32_t>(sizeof(int32_t)),
            0,
            0,
            0,
        };
        AscendC::DataCopyPadExtParams<int32_t> padParams{false, 0, 0, 0};
        AscendC::DataCopyPad(
            local,
            changingGm[sourceByteOffset / sizeof(int32_t)],
            copyParams,
            padParams);
        changingQueue.EnQue(local);
    }

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> reusedQueue;
    AscendC::TQue<AscendC::TPosition::VECIN, 2> changingQueue;
    AscendC::GlobalTensor<int32_t> reusedGm;
    AscendC::GlobalTensor<int32_t> changingGm;
};

template <bool AlignChangingTo512 = false>
__aicore__ inline void Run(GM_ADDR reused, GM_ADDR changing)
{
    CompactRun300Mte2Roofline<AlignChangingTo512> probe;
    probe.Init(reused, changing);
    probe.Process();
}

}  // namespace greater_compact_run300_transport_probe
