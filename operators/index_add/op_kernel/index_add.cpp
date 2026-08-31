#include "kernel_operator.h"
#include "../op_host/index_add_tiling.h"

namespace device {

template <typename T>
__aicore__ inline float ToFloat(T value)
{
    if constexpr (AscendC::IsSameType<T, bfloat16_t>::value) {
        const uint32_t bits = static_cast<uint32_t>(reinterpret_cast<uint16_t &>(value)) << 16U;
        return reinterpret_cast<const float &>(bits);
    } else {
        return static_cast<float>(value);
    }
}

template <typename T>
__aicore__ inline T FromFloat(float value)
{
    if constexpr (AscendC::IsSameType<T, bfloat16_t>::value) {
        const uint32_t bits = reinterpret_cast<const uint32_t &>(value);
        uint16_t resultBits;
        if ((bits & 0x7fffffffU) > 0x7f800000U) {
            resultBits = static_cast<uint16_t>((bits >> 16U) | 0x0040U);
        } else {
            const uint32_t bias = 0x7fffU + ((bits >> 16U) & 1U);
            resultBits = static_cast<uint16_t>((bits + bias) >> 16U);
        }
        bfloat16_t result;
        reinterpret_cast<uint16_t &>(result) = resultBits;
        return result;
    } else {
        return static_cast<T>(value);
    }
}

template <typename T>
__aicore__ inline T AddValues(T lhs, T rhs)
{
    if constexpr (AscendC::IsSameType<T, int8_t>::value ||
                  AscendC::IsSameType<T, int32_t>::value) {
        return static_cast<T>(lhs + rhs);
    } else {
        return FromFloat<T>(ToFloat(lhs) + ToFloat(rhs));
    }
}

template <typename T>
class KernelIndexAdd {
public:
    __aicore__ inline void Init(
        GM_ADDR self,
        GM_ADDR index,
        GM_ADDR source,
        GM_ADDR output,
        const IndexAddTiling &tiling)
    {
        tiling_ = tiling;
        const uint64_t selfElements = tiling_.sliceCount * tiling_.innerElements;
        const uint64_t sourceElements =
            tiling_.outerElements * tiling_.indexElements * tiling_.innerElements;
        self_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(self), selfElements);
        index_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(index), tiling_.indexElements);
        source_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(source), sourceElements);
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(output), selfElements);
    }

    __aicore__ inline void Process()
    {
        const uint64_t block = AscendC::GetBlockIdx();
        const uint64_t outerStart = block * tiling_.blockOuterElements;
        const uint64_t outerEnd = Min(
            outerStart + tiling_.blockOuterElements, tiling_.outerElements);
        for (uint64_t outer = outerStart; outer < outerEnd; ++outer) {
            for (uint64_t axis = 0; axis < tiling_.axisElements; ++axis) {
                const uint64_t slice = outer * tiling_.axisElements + axis;
            const uint64_t destinationBase = slice * tiling_.innerElements;
            for (uint64_t inner = 0; inner < tiling_.innerElements; ++inner) {
                T accumulated = self_.GetValue(destinationBase + inner);
                for (uint64_t item = 0; item < tiling_.indexElements; ++item) {
                    const int32_t destinationAxis = index_.GetValue(item);
                    if (destinationAxis < 0 ||
                        static_cast<uint64_t>(destinationAxis) != axis) continue;
                    const uint64_t sourceOffset =
                        (outer * tiling_.indexElements + item) * tiling_.innerElements + inner;
                    accumulated = AddValues(accumulated, source_.GetValue(sourceOffset));
                }
                // Destination ownership plus a single GM write makes duplicate
                // indices deterministic and removes GM read-after-write hazards.
                output_.SetValue(destinationBase + inner, accumulated);
            }
            }
        }
    }

private:
    __aicore__ inline uint64_t Min(uint64_t lhs, uint64_t rhs) const
    {
        return lhs < rhs ? lhs : rhs;
    }

    IndexAddTiling tiling_{};
    AscendC::GlobalTensor<T> self_;
    AscendC::GlobalTensor<int32_t> index_;
    AscendC::GlobalTensor<T> source_;
    AscendC::GlobalTensor<T> output_;
};

}  // namespace device

extern "C" __global__ __aicore__ void index_add(
    GM_ADDR self,
    GM_ADDR index,
    GM_ADDR source,
    GM_ADDR output,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(IndexAddTiling);
    GET_TILING_DATA(tilingData, tiling);
    device::KernelIndexAdd<DTYPE_SELF> op;
    op.Init(self, index, source, output, tilingData);
    op.Process();
}
