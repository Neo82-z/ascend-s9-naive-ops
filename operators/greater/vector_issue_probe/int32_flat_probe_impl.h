#pragma once

#include "kernel_operator.h"

namespace greater_int32_flat_probe {

constexpr uint32_t ROW_COUNT = 30;
constexpr uint32_t ROW_LENGTH = 128;
constexpr uint32_t TOTAL_LENGTH = ROW_COUNT * ROW_LENGTH;
constexpr uint32_t COMPACT_ROW_LENGTH = 100;
constexpr uint32_t COMPACT_LOGICAL_LENGTH =
    ROW_COUNT * COMPACT_ROW_LENGTH;
constexpr uint32_t COMPACT_REUSED_ROW_LENGTH =
    (COMPACT_ROW_LENGTH * sizeof(int32_t) + 31) / 32 * 32 /
    sizeof(int32_t);
constexpr uint32_t VECTOR_ALIGNMENT_ELEMENTS = 64;
constexpr uint32_t COMPACT_COMPUTE_LENGTH =
    (COMPACT_LOGICAL_LENGTH + VECTOR_ALIGNMENT_ELEMENTS - 1) /
    VECTOR_ALIGNMENT_ELEMENTS * VECTOR_ALIGNMENT_ELEMENTS;
constexpr uint32_t ALIGN_BYTES = 32;
constexpr uint32_t GATHER_REPEAT_ELEMENTS = 64;
constexpr uint32_t GATHER_PHASE_COUNT = 25;
constexpr uint32_t GATHER_PHASE_OFFSET_COUNT =
    GATHER_PHASE_COUNT * GATHER_REPEAT_ELEMENTS;
constexpr uint32_t GATHER_SECOND_REPEAT_COUNT =
    COMPACT_COMPUTE_LENGTH / GATHER_REPEAT_ELEMENTS - GATHER_PHASE_COUNT;
constexpr uint32_t GATHER_DESTINATION_REPEAT_STRIDE =
    GATHER_REPEAT_ELEMENTS * sizeof(int32_t) / ALIGN_BYTES;

enum class IssueMode : uint8_t {
    ROW_LOOP,
    FLAT_MATERIALIZED,
    UB_BROADCAST_FLAT,
    ROW_PADDED_BATCH,
    COMPACT_BATCH,
    GATHER_COMPACT_BATCH,
    GATHER_RECIPROCAL_COMPACT_BATCH,
    GATHER_LUT_COMPACT_BATCH,
};

template <IssueMode Mode>
class Int32FlatProbe {
public:
    __aicore__ inline void Init(
        GM_ADDR reused,
        GM_ADDR changing,
        GM_ADDR output,
        GM_ADDR gatherOffsets = nullptr)
    {
        reusedGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(reused));
        changingGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t *>(changing));
        outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(output));
        if constexpr (Mode == IssueMode::GATHER_LUT_COMPACT_BATCH) {
            gatherOffsetGm.SetGlobalBuffer(
                reinterpret_cast<__gm__ uint32_t *>(gatherOffsets));
        }

        constexpr bool compactBatch =
            Mode == IssueMode::COMPACT_BATCH ||
            Mode == IssueMode::GATHER_COMPACT_BATCH ||
            Mode == IssueMode::GATHER_RECIPROCAL_COMPACT_BATCH ||
            Mode == IssueMode::GATHER_LUT_COMPACT_BATCH;
        constexpr bool logicalBatch =
            Mode == IssueMode::ROW_PADDED_BATCH || compactBatch;
        constexpr uint32_t computeElements =
            compactBatch ? COMPACT_COMPUTE_LENGTH : TOTAL_LENGTH;
        constexpr uint32_t reusedQueueElements =
            compactBatch
            ? COMPACT_REUSED_ROW_LENGTH
            : Mode == IssueMode::UB_BROADCAST_FLAT || logicalBatch
            ? ROW_LENGTH
            : TOTAL_LENGTH;
        constexpr uint32_t maskBytes =
            ((computeElements + 7) / 8 + ALIGN_BYTES - 1) /
            ALIGN_BYTES * ALIGN_BYTES;
        pipe.InitBuffer(
            reusedQueue,
            1,
            reusedQueueElements * static_cast<uint32_t>(sizeof(int32_t)));
        pipe.InitBuffer(
            changingQueue, 1,
            computeElements * static_cast<uint32_t>(sizeof(int32_t)));
        pipe.InitBuffer(outputQueue, 1, computeElements * sizeof(uint8_t));
        pipe.InitBuffer(maskBuffer, maskBytes);
        pipe.InitBuffer(equalMaskBuffer, maskBytes);
        pipe.InitBuffer(
            maximumBuffer,
            computeElements * static_cast<uint32_t>(sizeof(int32_t)));
        pipe.InitBuffer(
            onesBuffer, computeElements * static_cast<uint32_t>(sizeof(half)));
        pipe.InitBuffer(
            zeroBuffer, computeElements * static_cast<uint32_t>(sizeof(half)));
        pipe.InitBuffer(
            temporaryBuffer,
            computeElements * static_cast<uint32_t>(sizeof(half)));
        pipe.InitBuffer(
            resultBuffer, computeElements * static_cast<uint32_t>(sizeof(half)));
        if constexpr (
            Mode == IssueMode::UB_BROADCAST_FLAT || logicalBatch) {
            // Broadcast requires disjoint source and destination tensors.
            // The queue retains the single GM row while this TBuf owns the
            // complete row-major rectangle consumed by the flat Max/EQ chain.
            pipe.InitBuffer(
                reusedMaterializedBuffer,
                computeElements * static_cast<uint32_t>(sizeof(int32_t)));
        }
        if constexpr (Mode == IssueMode::GATHER_COMPACT_BATCH) {
            // A 64-element Gather repeat advances the compact logical column
            // by 64. For a 100-element row, the starting phase cycles after
            // 100 / gcd(100, 64) = 25 repeats. Store those 25 phases once and
            // reuse the first 22 for the remaining 1408 elements.
            pipe.InitBuffer(
                gatherOffsetBuffer,
                GATHER_PHASE_OFFSET_COUNT *
                    static_cast<uint32_t>(sizeof(uint32_t)));
            AscendC::LocalTensor<uint32_t> offsets =
                gatherOffsetBuffer.Get<uint32_t>();
            for (uint32_t repeat = 0;
                 repeat < GATHER_PHASE_COUNT;
                 ++repeat) {
                for (uint32_t lane = 0;
                     lane < GATHER_REPEAT_ELEMENTS;
                     ++lane) {
                    const uint32_t flatIndex =
                        repeat * GATHER_REPEAT_ELEMENTS + lane;
                    const uint32_t sourceColumn = flatIndex % COMPACT_ROW_LENGTH;
                    offsets.SetValue(
                        flatIndex,
                        sourceColumn * static_cast<uint32_t>(sizeof(int32_t)));
                }
            }
        } else if constexpr (
            Mode == IssueMode::GATHER_RECIPROCAL_COMPACT_BATCH) {
            // Match production key21/f525694 exactly for run=100. The
            // quotient aliases the already allocated materialization TBuf;
            // after offset preparation, Gather overwrites that same region.
            constexpr int32_t reciprocalMultiplier = 1311;
            constexpr int32_t reciprocalShift = 17;
            pipe.InitBuffer(
                gatherOffsetBuffer,
                GATHER_PHASE_OFFSET_COUNT *
                    static_cast<uint32_t>(sizeof(uint32_t)));
            AscendC::LocalTensor<int32_t> offsets =
                gatherOffsetBuffer.Get<int32_t>();
            AscendC::LocalTensor<int32_t> quotient =
                reusedMaterializedBuffer.Get<int32_t>();
            AscendC::CreateVecIndex(
                offsets, static_cast<int32_t>(0),
                GATHER_PHASE_OFFSET_COUNT);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(
                quotient, offsets, reciprocalMultiplier,
                GATHER_PHASE_OFFSET_COUNT);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ShiftRight(
                quotient, quotient, reciprocalShift,
                GATHER_PHASE_OFFSET_COUNT);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(
                quotient, quotient,
                -static_cast<int32_t>(COMPACT_ROW_LENGTH),
                GATHER_PHASE_OFFSET_COUNT);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(
                offsets, offsets, quotient,
                GATHER_PHASE_OFFSET_COUNT);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(
                offsets, offsets,
                static_cast<int32_t>(sizeof(int32_t)),
                GATHER_PHASE_OFFSET_COUNT);
            AscendC::PipeBarrier<PIPE_V>();
        }
        if constexpr (Mode == IssueMode::GATHER_LUT_COMPACT_BATCH) {
            pipe.InitBuffer(
                gatherOffsetQueue,
                1,
                GATHER_PHASE_OFFSET_COUNT *
                    static_cast<uint32_t>(sizeof(uint32_t)));
        }

        AscendC::Duplicate(
            onesBuffer.Get<half>(), static_cast<half>(1), computeElements);
        AscendC::Duplicate(
            zeroBuffer.Get<half>(), static_cast<half>(0), computeElements);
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

        if constexpr (
            Mode == IssueMode::ROW_PADDED_BATCH ||
            Mode == IssueMode::COMPACT_BATCH ||
            Mode == IssueMode::GATHER_COMPACT_BATCH ||
            Mode == IssueMode::GATHER_RECIPROCAL_COMPACT_BATCH ||
            Mode == IssueMode::GATHER_LUT_COMPACT_BATCH) {
            AscendC::DataCopyPadExtParams<int32_t> padParams{
                false, 0, 0, 0};
            const AscendC::DataCopyExtParams reusedCopy{
                1,
                COMPACT_ROW_LENGTH *
                    static_cast<uint32_t>(sizeof(int32_t)),
                0,
                0,
                0,
            };
            AscendC::DataCopyPad(
                reusedLocal, reusedGm, reusedCopy, padParams);

            if constexpr (Mode == IssueMode::ROW_PADDED_BATCH) {
                constexpr uint32_t validRowBytes =
                    COMPACT_ROW_LENGTH * sizeof(int32_t);
                constexpr uint32_t paddedRowBytes =
                    (validRowBytes + ALIGN_BYTES - 1) /
                    ALIGN_BYTES * ALIGN_BYTES;
                constexpr uint32_t rowPitchBytes =
                    ROW_LENGTH * sizeof(int32_t);
                const AscendC::DataCopyExtParams changingCopy{
                    ROW_COUNT,
                    validRowBytes,
                    0,
                    (rowPitchBytes - paddedRowBytes) / ALIGN_BYTES,
                    0,
                };
                AscendC::DataCopyPad(
                    changingLocal, changingGm, changingCopy, padParams);
            } else {
                const AscendC::DataCopyExtParams changingCopy{
                    1,
                    COMPACT_LOGICAL_LENGTH *
                        static_cast<uint32_t>(sizeof(int32_t)),
                    0,
                    0,
                    0,
                };
                AscendC::DataCopyPad(
                    changingLocal, changingGm, changingCopy, padParams);
            }
        } else if constexpr (Mode == IssueMode::FLAT_MATERIALIZED) {
            for (uint32_t row = 0; row < ROW_COUNT; ++row) {
                AscendC::DataCopy(
                    reusedLocal[row * ROW_LENGTH], reusedGm, ROW_LENGTH);
            }
        } else {
            AscendC::DataCopy(reusedLocal, reusedGm, ROW_LENGTH);
        }
        if constexpr (
            Mode != IssueMode::ROW_PADDED_BATCH &&
            Mode != IssueMode::COMPACT_BATCH &&
            Mode != IssueMode::GATHER_COMPACT_BATCH &&
            Mode != IssueMode::GATHER_RECIPROCAL_COMPACT_BATCH &&
            Mode != IssueMode::GATHER_LUT_COMPACT_BATCH) {
            AscendC::DataCopy(changingLocal, changingGm, TOTAL_LENGTH);
        }

        reusedQueue.EnQue(reusedLocal);
        changingQueue.EnQue(changingLocal);
        if constexpr (Mode == IssueMode::GATHER_LUT_COMPACT_BATCH) {
            AscendC::LocalTensor<uint32_t> offsets =
                gatherOffsetQueue.AllocTensor<uint32_t>();
            AscendC::DataCopy(
                offsets,
                gatherOffsetGm,
                GATHER_PHASE_OFFSET_COUNT);
            gatherOffsetQueue.EnQue(offsets);
        }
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
        } else if constexpr (
            Mode == IssueMode::UB_BROADCAST_FLAT ||
            Mode == IssueMode::ROW_PADDED_BATCH ||
            Mode == IssueMode::COMPACT_BATCH ||
            Mode == IssueMode::GATHER_COMPACT_BATCH ||
            Mode == IssueMode::GATHER_RECIPROCAL_COMPACT_BATCH ||
            Mode == IssueMode::GATHER_LUT_COMPACT_BATCH) {
            AscendC::LocalTensor<int32_t> materialized =
                reusedMaterializedBuffer.Get<int32_t>();
            constexpr bool compactBatch =
                Mode == IssueMode::COMPACT_BATCH ||
                Mode == IssueMode::GATHER_COMPACT_BATCH ||
                Mode == IssueMode::GATHER_RECIPROCAL_COMPACT_BATCH ||
                Mode == IssueMode::GATHER_LUT_COMPACT_BATCH;
            constexpr uint32_t broadcastRowLength =
                compactBatch ? COMPACT_ROW_LENGTH : ROW_LENGTH;
            constexpr uint32_t computeLength =
                compactBatch ? COMPACT_COMPUTE_LENGTH : TOTAL_LENGTH;
            const uint32_t destinationShape[2] = {
                ROW_COUNT,
                broadcastRowLength,
            };
            const uint32_t sourceShape[2] = {
                1,
                broadcastRowLength,
            };
            if constexpr (
                Mode == IssueMode::GATHER_COMPACT_BATCH ||
                Mode == IssueMode::GATHER_RECIPROCAL_COMPACT_BATCH ||
                Mode == IssueMode::GATHER_LUT_COMPACT_BATCH) {
                AscendC::LocalTensor<uint32_t> offsets;
                if constexpr (
                    Mode == IssueMode::GATHER_COMPACT_BATCH ||
                    Mode == IssueMode::GATHER_RECIPROCAL_COMPACT_BATCH) {
                    offsets = gatherOffsetBuffer.Get<uint32_t>();
                } else {
                    offsets = gatherOffsetQueue.DeQue<uint32_t>();
                }
                AscendC::Gather(
                    materialized,
                    reusedLocal,
                    offsets,
                    0,
                    static_cast<uint64_t>(GATHER_REPEAT_ELEMENTS),
                    static_cast<uint8_t>(GATHER_PHASE_COUNT),
                    static_cast<uint16_t>(GATHER_DESTINATION_REPEAT_STRIDE));
                AscendC::Gather(
                    materialized[GATHER_PHASE_OFFSET_COUNT],
                    reusedLocal,
                    offsets,
                    0,
                    static_cast<uint64_t>(GATHER_REPEAT_ELEMENTS),
                    static_cast<uint8_t>(GATHER_SECOND_REPEAT_COUNT),
                    static_cast<uint16_t>(GATHER_DESTINATION_REPEAT_STRIDE));
                if constexpr (Mode == IssueMode::GATHER_LUT_COMPACT_BATCH) {
                    gatherOffsetQueue.FreeTensor(offsets);
                }
            } else {
                AscendC::Broadcast<int32_t, 2, 0>(
                    materialized,
                    reusedLocal,
                    destinationShape,
                    sourceShape);
            }
            ComputeExactGreater(
                materialized, changingLocal, outputLocal, computeLength);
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
        if constexpr (Mode == IssueMode::ROW_PADDED_BATCH) {
            const AscendC::DataCopyExtParams copyParams{
                ROW_COUNT,
                COMPACT_ROW_LENGTH * static_cast<uint32_t>(sizeof(uint8_t)),
                0,
                0,
                0,
            };
            AscendC::DataCopyPad(outputGm, outputLocal, copyParams);
        } else if constexpr (
            Mode == IssueMode::COMPACT_BATCH ||
            Mode == IssueMode::GATHER_COMPACT_BATCH ||
            Mode == IssueMode::GATHER_RECIPROCAL_COMPACT_BATCH ||
            Mode == IssueMode::GATHER_LUT_COMPACT_BATCH) {
            const AscendC::DataCopyExtParams copyParams{
                1,
                COMPACT_LOGICAL_LENGTH *
                    static_cast<uint32_t>(sizeof(uint8_t)),
                0,
                0,
                0,
            };
            AscendC::DataCopyPad(outputGm, outputLocal, copyParams);
        } else {
            AscendC::DataCopy(outputGm, outputLocal, TOTAL_LENGTH);
        }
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
    AscendC::TBuf<AscendC::TPosition::VECCALC> gatherOffsetBuffer;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> gatherOffsetQueue;
    AscendC::GlobalTensor<int32_t> reusedGm;
    AscendC::GlobalTensor<int32_t> changingGm;
    AscendC::GlobalTensor<uint8_t> outputGm;
    AscendC::GlobalTensor<uint32_t> gatherOffsetGm;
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

__aicore__ inline void RunWithGatherOffsets(
    GM_ADDR reused,
    GM_ADDR changing,
    GM_ADDR output,
    GM_ADDR gatherOffsets)
{
    Int32FlatProbe<IssueMode::GATHER_LUT_COMPACT_BATCH> probe;
    probe.Init(reused, changing, output, gatherOffsets);
    probe.Process();
}

}  // namespace greater_int32_flat_probe
