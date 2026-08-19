#pragma once

// Compile-only wrapper.  Exclude Greater's framework-managed production entry
// so a standalone fatbin never tries to expand GET_TILING_DATA without the
// operator build's generated kernel-info context.
#define ASCEND_S9_GREATER_COMPILE_PROBE 1
#include "../op_kernel/greater.cpp"

template <typename T>
__aicore__ inline void RunGreaterCompileProbe(
    GM_ADDR x,
    GM_ADDR other,
    GM_ADDR out,
    uint32_t totalCount)
{
    constexpr uint32_t tileLength = 4096;
    GreaterTilingData tilingData{};
    tilingData.selfLength = totalCount;
    tilingData.otherLength = totalCount;
    tilingData.totalLength = totalCount;
    tilingData.blockLength = tileLength;
    tilingData.tileLength = tileLength;
    tilingData.selfInnerRunMode = greater_kernel::INNER_RUN_CONTIGUOUS;
    tilingData.otherInnerRunMode = greater_kernel::INNER_RUN_CONTIGUOUS;
    tilingData.innerRunBatchRowCount = 1;

    if constexpr (greater_kernel::ComparePolicy<T>::USE_COMPARE_SCALAR) {
        // Keep the experimental period policies in the CANN compile gate.
        // The branch is runtime-dependent so Bisheng must instantiate both
        // operand orientations even though the probe is never executed.
        if (totalCount == 0) {
            tilingData.materializedPeriodLength = tileLength;
            tilingData.materializedRepeatLength = 256;
            tilingData.materializedPeriodCount = 1;
            using SelfPolicy = greater_kernel::KernelPolicy<
                GreaterTilingKey::MATERIALIZED_PERIOD_SELF>;
            greater_kernel::KernelGreater<T, SelfPolicy> materializedSelf;
            materializedSelf.Init(x, other, out, tilingData);
            materializedSelf.Run();
            return;
        }
        if (totalCount == 1) {
            tilingData.materializedPeriodLength = tileLength;
            tilingData.materializedRepeatLength = 256;
            tilingData.materializedPeriodCount = 1;
            using OtherPolicy = greater_kernel::KernelPolicy<
                GreaterTilingKey::MATERIALIZED_PERIOD_OTHER>;
            greater_kernel::KernelGreater<T, OtherPolicy> materializedOther;
            materializedOther.Init(x, other, out, tilingData);
            materializedOther.Run();
            return;
        }
        if (totalCount == 2) {
            tilingData.materializedPeriodLength = 4000;
            tilingData.materializedRepeatLength = 100;
            tilingData.materializedPeriodCount = 1;
            tilingData.materializedPaddedRepeatLength = 128;
            tilingData.tileLength = 5120;
            using SelfPolicy = greater_kernel::KernelPolicy<
                GreaterTilingKey::PADDED_MATERIALIZED_PERIOD_SELF>;
            greater_kernel::KernelGreater<T, SelfPolicy> paddedSelf;
            paddedSelf.Init(x, other, out, tilingData);
            paddedSelf.Run();
            return;
        }
        if (totalCount == 3) {
            tilingData.materializedPeriodLength = 4000;
            tilingData.materializedRepeatLength = 100;
            tilingData.materializedPeriodCount = 1;
            tilingData.materializedPaddedRepeatLength = 128;
            tilingData.tileLength = 5120;
            using OtherPolicy = greater_kernel::KernelPolicy<
                GreaterTilingKey::PADDED_MATERIALIZED_PERIOD_OTHER>;
            greater_kernel::KernelGreater<T, OtherPolicy> paddedOther;
            paddedOther.Init(x, other, out, tilingData);
            paddedOther.Run();
            return;
        }
        if (totalCount == 4 || totalCount == 5) {
            const bool selfScalar = totalCount == 4;
            tilingData.selfLength = selfScalar ? 120 : 400;
            tilingData.otherLength = selfScalar ? 400 : 120;
            tilingData.totalLength = 12000;
            tilingData.tileLength = 128;
            tilingData.innerRunLength = 100;
            tilingData.innerRunRowCount = 120;
            tilingData.innerRunPeriodRowCount = 4;
            tilingData.innerRunSegmentCount = 1;
            tilingData.innerRunBatchRowCount = 4;
            using SelfScalarPolicy = greater_kernel::KernelPolicy<
                GreaterTilingKey::CROSS_PERIOD_SELF_SCALAR>;
            using OtherScalarPolicy = greater_kernel::KernelPolicy<
                GreaterTilingKey::CROSS_PERIOD_OTHER_SCALAR>;
            if (selfScalar) {
                greater_kernel::KernelGreater<T, SelfScalarPolicy> crossSelf;
                crossSelf.Init(x, other, out, tilingData);
                crossSelf.Run();
            } else {
                greater_kernel::KernelGreater<T, OtherScalarPolicy> crossOther;
                crossOther.Init(x, other, out, tilingData);
                crossOther.Run();
            }
            return;
        }
    }

    if constexpr (
        greater_kernel::ComparePolicy<T>::USE_EXACT_INT32_VECTOR) {
        // Force Bisheng to instantiate the key-9 INT32 single-buffer
        // batchRows=2 executor.  The standalone probe is compile-only, so
        // these synthetic bounds are never submitted to hardware.
        if (totalCount == 6) {
            tilingData.selfLength = 64;
            tilingData.otherLength = 256;
            tilingData.totalLength = 256;
            tilingData.blockLength = 0;
            tilingData.tileLength = 64;
            tilingData.innerRunLength = 64;
            tilingData.innerRunRowCount = 4;
            tilingData.innerRunPeriodRowCount = 4;
            tilingData.selfPeriodRowStep = 0;
            tilingData.otherPeriodRowStep = 64;
            tilingData.innerRunSegmentCount = 1;
            tilingData.innerRunBatchRowCount = 2;
            tilingData.rank = 2;
            tilingData.innerRunPeriodAxis = 0;
            tilingData.outputShape[0] = 4;
            tilingData.outputShape[1] = 64;
            tilingData.selfStride[0] = 0;
            tilingData.selfStride[1] = 1;
            tilingData.otherStride[0] = 64;
            tilingData.otherStride[1] = 1;
            using InnerRunPolicy = greater_kernel::KernelPolicy<
                GreaterTilingKey::INNER_RUN>;
            greater_kernel::KernelGreater<T, InnerRunPolicy> innerRun;
            innerRun.Init(x, other, out, tilingData);
            innerRun.Run();
            return;
        }
    }

    greater_kernel::KernelGreater<T> op;
    op.Init(x, other, out, tilingData);
    op.Run();
}
