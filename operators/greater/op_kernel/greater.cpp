#include "kernel_operator.h"
#include "../op_host/greater_tiling.h"

namespace greater_kernel {

constexpr uint32_t BUFFER_NUM = 1;
constexpr uint32_t UB_ALIGN_BYTES = 32;

template <typename T>
struct ComparePolicy {
    using ComputeType = T;
    static constexpr bool NEED_CAST = false;
    static constexpr bool USE_EXACT_SCALAR = false;
};

template <>
struct ComparePolicy<bfloat16_t> {
    // BF16 -> FP32 is exact because BF16 has the same exponent width and a
    // strict subset of FP32's significand bits. Inf/NaN ordering semantics are
    // therefore preserved by the conversion.
    using ComputeType = float;
    static constexpr bool NEED_CAST = true;
    static constexpr bool USE_EXACT_SCALAR = false;
};

template <>
struct ComparePolicy<int8_t> {
    // Every int8 value is exactly representable as half.
    using ComputeType = half;
    static constexpr bool NEED_CAST = true;
    static constexpr bool USE_EXACT_SCALAR = false;
};

template <>
struct ComparePolicy<int32_t> {
    // Compare(GT) on Atlas A2 does not support int32. Do not cast to FP32:
    // distinct int32 values above 2^24 may collapse to the same float. This
    // correctness-first fallback is deliberately scalar and will be optimized
    // separately after the five-dtype contract is validated.
    using ComputeType = int32_t;
    static constexpr bool NEED_CAST = false;
    static constexpr bool USE_EXACT_SCALAR = true;
};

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
        uint64_t selfLength,
        uint64_t otherLength,
        uint64_t totalLength,
        uint32_t tileLength)
    {
        using Policy = ComparePolicy<T>;
        using ComputeType = typename Policy::ComputeType;

        this->selfLength = selfLength;
        this->otherLength = otherLength;
        this->totalLength = totalLength;
        this->tileLength = tileLength;

        selfGm.SetGlobalBuffer((__gm__ T *)self, selfLength);
        otherGm.SetGlobalBuffer((__gm__ T *)other, otherLength);
        outputGm.SetGlobalBuffer((__gm__ uint8_t *)output, totalLength);

        const uint32_t inputBytes = tileLength * sizeof(T);
        const uint32_t outputBytes = AlignUp(tileLength, UB_ALIGN_BYTES);

        pipe.InitBuffer(selfQueue, BUFFER_NUM, inputBytes);
        pipe.InitBuffer(otherQueue, BUFFER_NUM, inputBytes);
        pipe.InitBuffer(outputQueue, BUFFER_NUM, outputBytes);

        if constexpr (!Policy::USE_EXACT_SCALAR) {
            const uint32_t maskBytes =
                AlignUp((tileLength + 7U) / 8U, UB_ALIGN_BYTES);
            const uint32_t selectBytes = tileLength * sizeof(half);

            // Compare returns a packed bit mask. Select expands it to half
            // 0/1 values, then Cast materializes the bool/uint8 output.
            pipe.InitBuffer(maskBuffer, maskBytes);
            pipe.InitBuffer(onesBuffer, selectBytes);
            pipe.InitBuffer(selectBuffer, selectBytes);
            AscendC::Duplicate(
                onesBuffer.Get<half>(),
                static_cast<half>(1),
                tileLength);
        }

        if constexpr (Policy::NEED_CAST) {
            // Worst case is int8: 178 KiB total UB for a 16 KiB input tile,
            // including two half conversion buffers and mask/select/output.
            const uint32_t computeBytes = tileLength * sizeof(ComputeType);
            pipe.InitBuffer(selfComputeBuffer, computeBytes);
            pipe.InitBuffer(otherComputeBuffer, computeBytes);
        }
    }

    __aicore__ inline void InitBroadcastMetadata(
        uint32_t rank,
        const uint64_t *outputShape,
        const uint64_t *selfStride,
        const uint64_t *otherStride)
    {
        this->rank = rank;
        for (uint32_t i = 0; i < GREATER_MAX_DIMS; ++i) {
            this->outputShape[i] = outputShape[i];
            this->selfStride[i] = selfStride[i];
            this->otherStride[i] = otherStride[i];
        }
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

    __aicore__ inline void ProcessSelfScalarBroadcast()
    {
        uint64_t offset = 0;
        while (offset < totalLength) {
            const uint64_t remaining = totalLength - offset;
            const uint32_t validLength = remaining < tileLength
                ? static_cast<uint32_t>(remaining)
                : tileLength;

            CopyInSelfScalar(offset, validLength);
            Compute();
            CopyOut(offset, validLength);
            offset += validLength;
        }
    }

    __aicore__ inline void ProcessOtherScalarBroadcast()
    {
        uint64_t offset = 0;
        while (offset < totalLength) {
            const uint64_t remaining = totalLength - offset;
            const uint32_t validLength = remaining < tileLength
                ? static_cast<uint32_t>(remaining)
                : tileLength;

            CopyInOtherScalar(offset, validLength);
            Compute();
            CopyOut(offset, validLength);
            offset += validLength;
        }
    }

    __aicore__ inline void ProcessGeneralBroadcast()
    {
        uint64_t offset = 0;
        while (offset < totalLength) {
            const uint64_t remaining = totalLength - offset;
            const uint32_t validLength = remaining < tileLength
                ? static_cast<uint32_t>(remaining)
                : tileLength;

            CopyInGeneralBroadcast(offset, validLength);
            Compute();
            CopyOut(offset, validLength);
            offset += validLength;
        }
    }

    __aicore__ inline void ProcessSelfFlatRepeat()
    {
        uint64_t offset = 0;
        while (offset < totalLength) {
            const uint64_t remaining = totalLength - offset;
            const uint32_t validLength = remaining < tileLength
                ? static_cast<uint32_t>(remaining)
                : tileLength;

            CopyInSelfFlatRepeat(offset, validLength);
            Compute();
            CopyOut(offset, validLength);
            offset += validLength;
        }
    }

    __aicore__ inline void ProcessOtherFlatRepeat()
    {
        uint64_t offset = 0;
        while (offset < totalLength) {
            const uint64_t remaining = totalLength - offset;
            const uint32_t validLength = remaining < tileLength
                ? static_cast<uint32_t>(remaining)
                : tileLength;

            CopyInOtherFlatRepeat(offset, validLength);
            Compute();
            CopyOut(offset, validLength);
            offset += validLength;
        }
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

    __aicore__ inline void CopyInSelfScalar(
        uint64_t offset,
        uint32_t validLength)
    {
        AscendC::LocalTensor<T> selfLocal = selfQueue.AllocTensor<T>();
        AscendC::LocalTensor<T> otherLocal = otherQueue.AllocTensor<T>();

        AscendC::Duplicate(selfLocal, selfGm.GetValue(0), tileLength);
        AscendC::DataCopyExtParams copyParams{
            1,
            validLength * static_cast<uint32_t>(sizeof(T)),
            0,
            0,
            0,
        };
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        AscendC::DataCopyPad(otherLocal, otherGm[offset], copyParams, padParams);

        selfQueue.EnQue(selfLocal);
        otherQueue.EnQue(otherLocal);
    }

    __aicore__ inline void CopyInOtherScalar(
        uint64_t offset,
        uint32_t validLength)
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
        AscendC::Duplicate(otherLocal, otherGm.GetValue(0), tileLength);

        selfQueue.EnQue(selfLocal);
        otherQueue.EnQue(otherLocal);
    }

    __aicore__ inline void CopyFlatRepeat(
        AscendC::LocalTensor<T> destination,
        AscendC::GlobalTensor<T> source,
        uint64_t outputOffset,
        uint32_t validLength,
        uint64_t period)
    {
        uint32_t localOffset = 0;
        while (localOffset < validLength) {
            const uint64_t sourceOffset =
                (outputOffset + localOffset) % period;
            const uint64_t remainingInPeriod = period - sourceOffset;
            const uint32_t remaining = validLength - localOffset;
            const uint32_t copyLength = remainingInPeriod < remaining
                ? static_cast<uint32_t>(remainingInPeriod)
                : remaining;
            AscendC::DataCopyExtParams copyParams{
                1,
                copyLength * static_cast<uint32_t>(sizeof(T)),
                0,
                0,
                0,
            };
            AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
            AscendC::DataCopyPad(
                destination[localOffset],
                source[sourceOffset],
                copyParams,
                padParams);
            localOffset += copyLength;
        }
    }

    __aicore__ inline void CopyInSelfFlatRepeat(
        uint64_t offset,
        uint32_t validLength)
    {
        AscendC::LocalTensor<T> selfLocal = selfQueue.AllocTensor<T>();
        AscendC::LocalTensor<T> otherLocal = otherQueue.AllocTensor<T>();

        CopyFlatRepeat(selfLocal, selfGm, offset, validLength, selfLength);
        AscendC::DataCopyExtParams copyParams{
            1,
            validLength * static_cast<uint32_t>(sizeof(T)),
            0,
            0,
            0,
        };
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        AscendC::DataCopyPad(otherLocal, otherGm[offset], copyParams, padParams);

        selfQueue.EnQue(selfLocal);
        otherQueue.EnQue(otherLocal);
    }

    __aicore__ inline void CopyInOtherFlatRepeat(
        uint64_t offset,
        uint32_t validLength)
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
        CopyFlatRepeat(otherLocal, otherGm, offset, validLength, otherLength);

        selfQueue.EnQue(selfLocal);
        otherQueue.EnQue(otherLocal);
    }

    __aicore__ inline uint64_t GetBroadcastOffset(
        uint64_t outputOffset,
        const uint64_t *inputStride) const
    {
        uint64_t inputOffset = 0;
        for (uint32_t dimension = rank; dimension > 0; --dimension) {
            const uint32_t index = dimension - 1;
            const uint64_t coordinate = outputOffset % outputShape[index];
            outputOffset /= outputShape[index];
            inputOffset += coordinate * inputStride[index];
        }
        return inputOffset;
    }

    __aicore__ inline void CopyInGeneralBroadcast(
        uint64_t offset,
        uint32_t validLength)
    {
        AscendC::LocalTensor<T> selfLocal = selfQueue.AllocTensor<T>();
        AscendC::LocalTensor<T> otherLocal = otherQueue.AllocTensor<T>();

        for (uint32_t i = 0; i < tileLength; ++i) {
            if (i < validLength) {
                const uint64_t outputOffset = offset + i;
                selfLocal.SetValue(
                    i,
                    selfGm.GetValue(GetBroadcastOffset(outputOffset, selfStride)));
                otherLocal.SetValue(
                    i,
                    otherGm.GetValue(GetBroadcastOffset(outputOffset, otherStride)));
            } else {
                selfLocal.SetValue(i, static_cast<T>(0));
                otherLocal.SetValue(i, static_cast<T>(0));
            }
        }

        selfQueue.EnQue(selfLocal);
        otherQueue.EnQue(otherLocal);
    }

    __aicore__ inline void Compute()
    {
        using Policy = ComparePolicy<T>;
        using ComputeType = typename Policy::ComputeType;

        AscendC::LocalTensor<T> selfLocal = selfQueue.DeQue<T>();
        AscendC::LocalTensor<T> otherLocal = otherQueue.DeQue<T>();
        AscendC::LocalTensor<uint8_t> outputLocal = outputQueue.AllocTensor<uint8_t>();

        if constexpr (Policy::USE_EXACT_SCALAR) {
            for (uint32_t i = 0; i < tileLength; ++i) {
                outputLocal.SetValue(
                    i,
                    static_cast<uint8_t>(
                        selfLocal.GetValue(i) > otherLocal.GetValue(i)));
            }
        } else {
            AscendC::LocalTensor<uint8_t> maskLocal = maskBuffer.Get<uint8_t>();

            // The count overload requires 256-byte-aligned compute storage on
            // 910B. Host tiling aligns tileLength for the input type; the BF16
            // and int8 conversion widths remain multiples of 256 bytes too.
            if constexpr (Policy::NEED_CAST) {
                AscendC::LocalTensor<ComputeType> selfCompute =
                    selfComputeBuffer.Get<ComputeType>();
                AscendC::LocalTensor<ComputeType> otherCompute =
                    otherComputeBuffer.Get<ComputeType>();
                AscendC::Cast(
                    selfCompute,
                    selfLocal,
                    AscendC::RoundMode::CAST_NONE,
                    tileLength);
                AscendC::Cast(
                    otherCompute,
                    otherLocal,
                    AscendC::RoundMode::CAST_NONE,
                    tileLength);
                AscendC::Compare(
                    maskLocal,
                    selfCompute,
                    otherCompute,
                    AscendC::CMPMODE::GT,
                    tileLength);
            } else {
                AscendC::Compare(
                    maskLocal,
                    selfLocal,
                    otherLocal,
                    AscendC::CMPMODE::GT,
                    tileLength);
            }

            AscendC::LocalTensor<half> onesLocal = onesBuffer.Get<half>();
            AscendC::LocalTensor<half> selectLocal = selectBuffer.Get<half>();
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
        }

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
    AscendC::TBuf<AscendC::TPosition::VECCALC> selfComputeBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> otherComputeBuffer;
    AscendC::GlobalTensor<T> selfGm;
    AscendC::GlobalTensor<T> otherGm;
    AscendC::GlobalTensor<uint8_t> outputGm;
    uint64_t totalLength = 0;
    uint64_t selfLength = 0;
    uint64_t otherLength = 0;
    uint32_t tileLength = 0;
    uint32_t rank = 0;
    uint64_t outputShape[GREATER_MAX_DIMS] = {};
    uint64_t selfStride[GREATER_MAX_DIMS] = {};
    uint64_t otherStride[GREATER_MAX_DIMS] = {};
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

    if (tilingData.totalLength == 0) {
        return;
    }

    greater_kernel::KernelGreater<DTYPE_SELF> op;
    op.Init(
        self,
        other,
        output,
        tilingData.selfLength,
        tilingData.otherLength,
        tilingData.totalLength,
        tilingData.tileLength);
    if (TILING_KEY_IS(1)) {
        op.ProcessAlignedOneTile();
    } else if (TILING_KEY_IS(0)) {
        op.Process();
    } else if (TILING_KEY_IS(2)) {
        op.ProcessSelfScalarBroadcast();
    } else if (TILING_KEY_IS(3)) {
        op.ProcessOtherScalarBroadcast();
    } else if (TILING_KEY_IS(4)) {
        op.InitBroadcastMetadata(
            tilingData.rank,
            tilingData.outputShape,
            tilingData.selfStride,
            tilingData.otherStride);
        op.ProcessGeneralBroadcast();
    } else if (TILING_KEY_IS(5)) {
        op.ProcessSelfFlatRepeat();
    } else if (TILING_KEY_IS(6)) {
        op.ProcessOtherFlatRepeat();
    }
}
