#pragma once

#include "kernel_operator.h"

namespace greater_key10_transport_roofline_probe {

// Match the established long key10 direct proxy:
//   self  = [1280, 1, 1024]
//   other = [1280, 30, 1024]
// One AIV owns 983,040 output elements, or 32 complete 30-row periods.
// The production UB model selects 12 rows, so every period is transported as
// 12 + 12 + 6 rows.  Keeping that boundary is important: a flat 12-row loop
// would silently merge adjacent periods and under-count production MTE calls.
constexpr uint32_t CORE_COUNT = 40;
constexpr uint64_t TOTAL_ELEMENTS = 39321600;
constexpr uint32_t ROW_ELEMENTS = 1024;
constexpr uint32_t PERIOD_ROWS = 30;
constexpr uint32_t BATCH_ROWS = 12;
constexpr uint32_t MAX_TILE_ELEMENTS = ROW_ELEMENTS * BATCH_ROWS;
constexpr uint32_t INPUT_TILE_BYTES =
    MAX_TILE_ELEMENTS * sizeof(int32_t);
constexpr uint64_t ELEMENTS_PER_CORE = TOTAL_ELEMENTS / CORE_COUNT;
static_assert(TOTAL_ELEMENTS % CORE_COUNT == 0);
static_assert(ELEMENTS_PER_CORE % (PERIOD_ROWS * ROW_ELEMENTS) == 0);

enum class RooflineMode : uint8_t {
    RECT_MTE2,
    CONTIG_MTE2,
    RECT_MTE3,
    CONTIG_MTE3,
    RECT_DUPLEX,
    CONTIG_DUPLEX,
    RECT_DUPLEX_INDEPENDENT,
    CONTIG_DUPLEX_INDEPENDENT,
    RECT_DUPLEX_INPUT_BYPASS,
    RECT_DUPLEX_OUTPUT_BYPASS,
    RECT_DUPLEX_BOTH_BYPASS,
};

template <RooflineMode Mode>
class Key10TransportRooflineProbe {
public:
    __aicore__ inline void Init(
        GM_ADDR, GM_ADDR changing, GM_ADDR output)
    {
        changingGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t *>(changing), TOTAL_ELEMENTS);
        outputGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint8_t *>(output), TOTAL_ELEMENTS);
        if constexpr (BYPASS_READ) {
            changingGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        if constexpr (BYPASS_WRITE) {
            outputGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        if constexpr (HAS_READ) {
            pipe.InitBuffer(inputQueue, 2, INPUT_TILE_BYTES);
        }
        if constexpr (!HAS_READ || INDEPENDENT_WRITE) {
            // MTE3-only uses an uninitialized local source deliberately.  The
            // output values are irrelevant; only the exact write geometry is
            // timed.  Avoiding Duplicate keeps Vector out of the ceiling.
            pipe.InitBuffer(writeSource, INPUT_TILE_BYTES);
        }
    }

    __aicore__ inline void Process()
    {
        const uint64_t begin =
            static_cast<uint64_t>(AscendC::GetBlockIdx()) *
            ELEMENTS_PER_CORE;
        const uint64_t end = begin + ELEMENTS_PER_CORE;
        if constexpr (!HAS_READ) {
            AscendC::LocalTensor<uint8_t> source =
                writeSource.Get<uint8_t>();
            for (uint64_t offset = begin; offset < end;) {
                const uint32_t rows = RowsAt(offset);
                Store(source, offset, rows);
                offset += static_cast<uint64_t>(rows) * ROW_ELEMENTS;
            }
            return;
        }

        uint64_t currentOffset = begin;
        uint32_t currentRows = RowsAt(currentOffset);
        IssueRead(currentOffset, currentRows);
        while (currentOffset < end) {
            const uint64_t nextOffset = currentOffset +
                static_cast<uint64_t>(currentRows) * ROW_ELEMENTS;
            uint32_t nextRows = 0;
            if (nextOffset < end) {
                nextRows = RowsAt(nextOffset);
                // Match key10: issue the next depth-2 MTE2 before consuming
                // and writing the current batch.
                IssueRead(nextOffset, nextRows);
            }
            AscendC::LocalTensor<int32_t> current =
                inputQueue.DeQue<int32_t>();
            if constexpr (HAS_WRITE) {
                if constexpr (INDEPENDENT_WRITE) {
                    Store(writeSource.Get<uint8_t>(), currentOffset,
                          currentRows);
                } else {
                    Store(current.template ReinterpretCast<uint8_t>(),
                          currentOffset, currentRows);
                }
            }
            inputQueue.FreeTensor(current);
            currentOffset = nextOffset;
            currentRows = nextRows;
        }
    }

private:
    static constexpr bool HAS_READ =
        Mode != RooflineMode::RECT_MTE3 &&
        Mode != RooflineMode::CONTIG_MTE3;
    static constexpr bool HAS_WRITE =
        Mode != RooflineMode::RECT_MTE2 &&
        Mode != RooflineMode::CONTIG_MTE2;
    static constexpr bool USE_RECT =
        Mode == RooflineMode::RECT_MTE2 ||
        Mode == RooflineMode::RECT_MTE3 ||
        Mode == RooflineMode::RECT_DUPLEX ||
        Mode == RooflineMode::RECT_DUPLEX_INDEPENDENT ||
        Mode == RooflineMode::RECT_DUPLEX_INPUT_BYPASS ||
        Mode == RooflineMode::RECT_DUPLEX_OUTPUT_BYPASS ||
        Mode == RooflineMode::RECT_DUPLEX_BOTH_BYPASS;
    static constexpr bool INDEPENDENT_WRITE =
        Mode == RooflineMode::RECT_DUPLEX_INDEPENDENT ||
        Mode == RooflineMode::CONTIG_DUPLEX_INDEPENDENT ||
        Mode == RooflineMode::RECT_DUPLEX_INPUT_BYPASS ||
        Mode == RooflineMode::RECT_DUPLEX_OUTPUT_BYPASS ||
        Mode == RooflineMode::RECT_DUPLEX_BOTH_BYPASS;
    static constexpr bool BYPASS_READ =
        Mode == RooflineMode::RECT_DUPLEX_INPUT_BYPASS ||
        Mode == RooflineMode::RECT_DUPLEX_BOTH_BYPASS;
    static constexpr bool BYPASS_WRITE =
        Mode == RooflineMode::RECT_DUPLEX_OUTPUT_BYPASS ||
        Mode == RooflineMode::RECT_DUPLEX_BOTH_BYPASS;

    __aicore__ inline uint32_t RowsAt(uint64_t offset) const
    {
        const uint32_t rowInPeriod = static_cast<uint32_t>(
            (offset / ROW_ELEMENTS) % PERIOD_ROWS);
        const uint32_t rowsToPeriodEnd = PERIOD_ROWS - rowInPeriod;
        return rowsToPeriodEnd < BATCH_ROWS
            ? rowsToPeriodEnd
            : BATCH_ROWS;
    }

    __aicore__ inline void IssueRead(uint64_t offset, uint32_t rows)
    {
        AscendC::LocalTensor<int32_t> local =
            inputQueue.AllocTensor<int32_t>();
        if constexpr (USE_RECT) {
            const AscendC::DataCopyExtParams copyParams{
                static_cast<uint16_t>(rows),
                ROW_ELEMENTS * static_cast<uint32_t>(sizeof(int32_t)),
                0,
                0,
                0,
            };
            const AscendC::DataCopyPadExtParams<int32_t> padParams{
                false, 0, 0, 0};
            AscendC::DataCopyPad(
                local, changingGm[offset], copyParams, padParams);
        } else {
            const AscendC::DataCopyExtParams copyParams{
                1,
                rows * ROW_ELEMENTS * static_cast<uint32_t>(sizeof(int32_t)),
                0, 0, 0};
            const AscendC::DataCopyPadExtParams<int32_t> padParams{
                false, 0, 0, 0};
            AscendC::DataCopyPad(
                local, changingGm[offset], copyParams, padParams);
        }
        inputQueue.EnQue(local);
    }

    __aicore__ inline void Store(
        AscendC::LocalTensor<uint8_t> source, uint64_t offset, uint32_t rows)
    {
        if constexpr (USE_RECT) {
            // The source retains the INT32 input-row pitch (4096 B), while
            // each logical bool output row is 1024 B and GM-packed.
            constexpr uint32_t sourceGapBlocks =
                (ROW_ELEMENTS * sizeof(int32_t) - ROW_ELEMENTS) / 32;
            const AscendC::DataCopyExtParams copyParams{
                static_cast<uint16_t>(rows),
                ROW_ELEMENTS,
                sourceGapBlocks,
                0,
                0,
            };
            AscendC::DataCopyPad(outputGm[offset], source, copyParams);
        } else {
            const AscendC::DataCopyExtParams copyParams{
                1, rows * ROW_ELEMENTS, 0, 0, 0};
            AscendC::DataCopyPad(outputGm[offset], source, copyParams);
        }
    }

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, 2> inputQueue;
    AscendC::TBuf<AscendC::TPosition::VECCALC> writeSource;
    AscendC::GlobalTensor<int32_t> changingGm;
    AscendC::GlobalTensor<uint8_t> outputGm;
};

template <RooflineMode Mode>
__aicore__ inline void Run(
    GM_ADDR reused, GM_ADDR changing, GM_ADDR output)
{
    Key10TransportRooflineProbe<Mode> probe;
    probe.Init(reused, changing, output);
    probe.Process();
}

}  // namespace greater_key10_transport_roofline_probe
