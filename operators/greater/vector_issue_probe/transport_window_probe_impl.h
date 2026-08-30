#pragma once

#include "kernel_operator.h"

namespace greater_transport_window_probe {

constexpr uint32_t CORE_COUNT = 40;
constexpr uint32_t DOMAIN_COUNT = 32;
constexpr uint32_t PERIODS_PER_DOMAIN = 64;
constexpr uint32_t PERIOD_COUNT = DOMAIN_COUNT * PERIODS_PER_DOMAIN;
constexpr uint32_t ROW_LENGTH = 100;
constexpr uint32_t PERIOD_ROWS = 30;
constexpr uint32_t PERIOD_ELEMENTS = ROW_LENGTH * PERIOD_ROWS;
constexpr uint32_t REUSED_SLOT_ELEMENTS = 128;
constexpr uint32_t CHANGING_SLOT_ELEMENTS = REUSED_SLOT_ELEMENTS * PERIOD_ROWS;

enum class WindowMode : uint8_t {
    QUOTIENT_40,
    QUOTIENT_PHASED_40,
    BIDIRECTIONAL_40,
    ROUND_ROBIN_40,
    DOMAIN_SAME,
    DOMAIN_STAGGER_1,
    DOMAIN_COLOUR_2,
};

template <WindowMode Mode>
class TransportWindowProbe {
public:
    __aicore__ inline void Init(GM_ADDR reused, GM_ADDR changing)
    {
        reusedGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(reused));
        changingGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t *>(changing));
        pipe.InitBuffer(
            reusedQueue, 1, REUSED_SLOT_ELEMENTS * sizeof(int32_t));
        pipe.InitBuffer(
            changingQueue, 2, CHANGING_SLOT_ELEMENTS * sizeof(int32_t));
    }

    __aicore__ inline void Process()
    {
        const uint32_t core = AscendC::GetBlockIdx();
        if constexpr (Mode == WindowMode::QUOTIENT_40) {
            ProcessQuotientRange(core);
        } else if constexpr (Mode == WindowMode::QUOTIENT_PHASED_40) {
            ProcessPhasedQuotientRange(core);
        } else if constexpr (Mode == WindowMode::BIDIRECTIONAL_40) {
            if ((core & 1U) == 0) {
                ProcessReverseQuotientRange(core);
            } else {
                ProcessQuotientRange(core);
            }
        } else if constexpr (Mode == WindowMode::ROUND_ROBIN_40) {
            ProcessRoundRobin(core);
        } else {
            if (core < DOMAIN_COUNT) {
                ProcessCompleteDomain(core);
            }
        }
    }

private:
    __aicore__ inline AscendC::LocalTensor<int32_t> LoadReused(
        uint32_t domain)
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
            local, reusedGm[domain * ROW_LENGTH], copyParams, padParams);
        reusedQueue.EnQue(local);
        return reusedQueue.DeQue<int32_t>();
    }

    __aicore__ inline void LoadChanging(uint32_t periodWithinDomain)
    {
        AscendC::LocalTensor<int32_t> local =
            changingQueue.AllocTensor<int32_t>();
        const AscendC::DataCopyExtParams copyParams{
            1,
            PERIOD_ELEMENTS * static_cast<uint32_t>(sizeof(int32_t)),
            0,
            0,
            0,
        };
        AscendC::DataCopyPadExtParams<int32_t> padParams{false, 0, 0, 0};
        AscendC::DataCopyPad(
            local,
            changingGm[periodWithinDomain * PERIOD_ELEMENTS],
            copyParams,
            padParams);
        changingQueue.EnQue(local);
        local = changingQueue.DeQue<int32_t>();
        changingQueue.FreeTensor(local);
    }

    __aicore__ inline void ProcessCompleteDomain(uint32_t core)
    {
        AscendC::LocalTensor<int32_t> reused = LoadReused(core);
        for (uint32_t order = 0; order < PERIODS_PER_DOMAIN; ++order) {
            uint32_t period = order;
            if constexpr (Mode == WindowMode::DOMAIN_STAGGER_1) {
                period = (order + core) % PERIODS_PER_DOMAIN;
            } else if constexpr (Mode == WindowMode::DOMAIN_COLOUR_2) {
                period = (order + 2 * core) % PERIODS_PER_DOMAIN;
            }
            LoadChanging(period);
        }
        reusedQueue.FreeTensor(reused);
    }

    __aicore__ inline void ProcessQuotientRange(uint32_t core)
    {
        constexpr uint32_t periodsPerCore = PERIOD_COUNT / CORE_COUNT;
        constexpr uint32_t extraPeriods = PERIOD_COUNT % CORE_COUNT;
        uint32_t next = core * periodsPerCore +
            (core < extraPeriods ? core : extraPeriods);
        const uint32_t end = next + periodsPerCore +
            static_cast<uint32_t>(core < extraPeriods);
        while (next < end) {
            const uint32_t domain = next / PERIODS_PER_DOMAIN;
            const uint32_t segmentEnd =
                ((domain + 1) * PERIODS_PER_DOMAIN < end)
                ? (domain + 1) * PERIODS_PER_DOMAIN
                : end;
            AscendC::LocalTensor<int32_t> reused = LoadReused(domain);
            while (next < segmentEnd) {
                LoadChanging(next % PERIODS_PER_DOMAIN);
                ++next;
            }
            reusedQueue.FreeTensor(reused);
        }
    }

    __aicore__ inline void ProcessPhasedQuotientRange(uint32_t core)
    {
        // Offline search changes only request order inside each quotient
        // segment.  Every core retains the same periods, resident-row loads,
        // queue depth and forward direction; one wrap per segment separates
        // simultaneous 512-byte windows without round-robin domain reloads.
        constexpr uint8_t firstPhase[CORE_COUNT] = {
            1, 3, 8, 28, 21, 11, 3, 0, 22, 2,
            17, 6, 15, 5, 44, 45, 4, 16, 2, 1,
            6, 6, 3, 2, 45, 22, 3, 8, 1, 27,
            44, 0, 0, 0, 0, 6, 6, 20, 17, 28,
        };
        constexpr uint8_t secondPhase[CORE_COUNT] = {
            0, 35, 5, 7, 3, 0, 43, 2, 11, 0,
            0, 37, 0, 9, 2, 0, 20, 6, 13, 3,
            0, 39, 19, 8, 2, 0, 29, 0, 3, 0,
            0, 5, 22, 2, 0, 0, 15, 17, 12, 0,
        };

        constexpr uint32_t periodsPerCore = PERIOD_COUNT / CORE_COUNT;
        constexpr uint32_t extraPeriods = PERIOD_COUNT % CORE_COUNT;
        uint32_t segmentBegin = core * periodsPerCore +
            (core < extraPeriods ? core : extraPeriods);
        const uint32_t rangeEnd = segmentBegin + periodsPerCore +
            static_cast<uint32_t>(core < extraPeriods);
        uint32_t segmentOrdinal = 0;
        while (segmentBegin < rangeEnd) {
            const uint32_t domain = segmentBegin / PERIODS_PER_DOMAIN;
            const uint32_t segmentEnd =
                ((domain + 1) * PERIODS_PER_DOMAIN < rangeEnd)
                ? (domain + 1) * PERIODS_PER_DOMAIN
                : rangeEnd;
            const uint32_t segmentLength = segmentEnd - segmentBegin;
            const uint32_t phase = segmentOrdinal == 0
                ? firstPhase[core]
                : secondPhase[core];
            uint32_t next = segmentBegin + phase;
            AscendC::LocalTensor<int32_t> reused = LoadReused(domain);
            for (uint32_t order = 0; order < segmentLength; ++order) {
                LoadChanging(next % PERIODS_PER_DOMAIN);
                ++next;
                if (next == segmentEnd) {
                    next = segmentBegin;
                }
            }
            reusedQueue.FreeTensor(reused);
            segmentBegin = segmentEnd;
            ++segmentOrdinal;
        }
    }

    __aicore__ inline void ProcessReverseQuotientRange(uint32_t core)
    {
        constexpr uint32_t periodsPerCore = PERIOD_COUNT / CORE_COUNT;
        constexpr uint32_t extraPeriods = PERIOD_COUNT % CORE_COUNT;
        const uint32_t begin = core * periodsPerCore +
            (core < extraPeriods ? core : extraPeriods);
        uint32_t next = begin + periodsPerCore +
            static_cast<uint32_t>(core < extraPeriods);
        uint32_t residentDomain = DOMAIN_COUNT;
        AscendC::LocalTensor<int32_t> reused;
        while (next > begin) {
            --next;
            const uint32_t domain = next / PERIODS_PER_DOMAIN;
            if (domain != residentDomain) {
                if (residentDomain != DOMAIN_COUNT) {
                    reusedQueue.FreeTensor(reused);
                }
                reused = LoadReused(domain);
                residentDomain = domain;
            }
            LoadChanging(next % PERIODS_PER_DOMAIN);
        }
        if (residentDomain != DOMAIN_COUNT) {
            reusedQueue.FreeTensor(reused);
        }
    }

    __aicore__ inline void ProcessRoundRobin(uint32_t core)
    {
        uint32_t residentDomain = DOMAIN_COUNT;
        AscendC::LocalTensor<int32_t> reused;
        for (uint32_t period = core;
             period < PERIOD_COUNT;
             period += CORE_COUNT) {
            const uint32_t domain = period / PERIODS_PER_DOMAIN;
            if (domain != residentDomain) {
                if (residentDomain != DOMAIN_COUNT) {
                    reusedQueue.FreeTensor(reused);
                }
                reused = LoadReused(domain);
                residentDomain = domain;
            }
            LoadChanging(period % PERIODS_PER_DOMAIN);
        }
        if (residentDomain != DOMAIN_COUNT) {
            reusedQueue.FreeTensor(reused);
        }
    }

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> reusedQueue;
    AscendC::TQue<AscendC::TPosition::VECIN, 2> changingQueue;
    AscendC::GlobalTensor<int32_t> reusedGm;
    AscendC::GlobalTensor<int32_t> changingGm;
};

template <WindowMode Mode>
__aicore__ inline void Run(GM_ADDR reused, GM_ADDR changing)
{
    TransportWindowProbe<Mode> probe;
    probe.Init(reused, changing);
    probe.Process();
}

}  // namespace greater_transport_window_probe
