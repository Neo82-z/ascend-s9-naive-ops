#pragma once

// Compile-only wrapper.  Exclude Greater's framework-managed production entry
// so a standalone fatbin never tries to expand GET_TILING_DATA without the
// operator build's generated kernel-info context.
#define COMPILE_PROBE_BUILD 1
#include "../op_kernel/greater.cpp"

template <typename T>
__aicore__ inline void RunCompileProbe(
    GM_ADDR x,
    GM_ADDR other,
    GM_ADDR out,
    uint32_t totalCount)
{
    constexpr uint32_t tileElements = 4096;
    BroadcastTiling tilingData{};
    tilingData.selfElements = totalCount;
    tilingData.otherElements = totalCount;
    tilingData.totalElements = totalCount;
    tilingData.blockElements = tileElements;
    tilingData.tileElements = tileElements;
    tilingData.selfMode = device::INNER_RUN_CONTIGUOUS;
    tilingData.otherMode = device::INNER_RUN_CONTIGUOUS;
    tilingData.batchRows = 1;

    if constexpr (device::ComparePolicy<T>::USE_COMPARE_SCALAR) {
        // Keep the experimental period policies in the CANN compile gate.
        // The branch is runtime-dependent so Bisheng must instantiate both
        // operand orientations even though the probe is never executed.
        if (totalCount == 0) {
            tilingData.periodElements = tileElements;
            tilingData.repeatElements = 256;
            tilingData.periodCount = 1;
            using SelfPolicy = device::KernelPolicy<
                BroadcastKey::MATERIALIZED_PERIOD_SELF>;
            device::Kernel<T, SelfPolicy> materializedSelf;
            materializedSelf.Init(x, other, out, tilingData);
            materializedSelf.Run();
            return;
        }
        if (totalCount == 1) {
            tilingData.periodElements = tileElements;
            tilingData.repeatElements = 256;
            tilingData.periodCount = 1;
            using OtherPolicy = device::KernelPolicy<
                BroadcastKey::MATERIALIZED_PERIOD_OTHER>;
            device::Kernel<T, OtherPolicy> materializedOther;
            materializedOther.Init(x, other, out, tilingData);
            materializedOther.Run();
            return;
        }
        if (totalCount == 2) {
            tilingData.periodElements = 4000;
            tilingData.repeatElements = 100;
            tilingData.periodCount = 1;
            tilingData.paddedRepeatElements = 128;
            tilingData.tileElements = 5120;
            using SelfPolicy = device::KernelPolicy<
                BroadcastKey::PADDED_MATERIALIZED_PERIOD_SELF>;
            device::Kernel<T, SelfPolicy> paddedSelf;
            paddedSelf.Init(x, other, out, tilingData);
            paddedSelf.Run();
            return;
        }
        if (totalCount == 3) {
            tilingData.periodElements = 4000;
            tilingData.repeatElements = 100;
            tilingData.periodCount = 1;
            tilingData.paddedRepeatElements = 128;
            tilingData.tileElements = 5120;
            using OtherPolicy = device::KernelPolicy<
                BroadcastKey::PADDED_MATERIALIZED_PERIOD_OTHER>;
            device::Kernel<T, OtherPolicy> paddedOther;
            paddedOther.Init(x, other, out, tilingData);
            paddedOther.Run();
            return;
        }
        if (totalCount == 4 || totalCount == 5) {
            const bool selfScalar = totalCount == 4;
            tilingData.selfElements = selfScalar ? 120 : 400;
            tilingData.otherElements = selfScalar ? 400 : 120;
            tilingData.totalElements = 12000;
            tilingData.tileElements = 128;
            tilingData.runElements = 100;
            tilingData.rowCount = 120;
            tilingData.periodRows = 4;
            tilingData.segmentCount = 1;
            tilingData.batchRows = 4;
            using SelfScalarPolicy = device::KernelPolicy<
                BroadcastKey::CROSS_PERIOD_SELF_SCALAR>;
            using OtherScalarPolicy = device::KernelPolicy<
                BroadcastKey::CROSS_PERIOD_OTHER_SCALAR>;
            if (selfScalar) {
                device::Kernel<T, SelfScalarPolicy> crossSelf;
                crossSelf.Init(x, other, out, tilingData);
                crossSelf.Run();
            } else {
                device::Kernel<T, OtherScalarPolicy> crossOther;
                crossOther.Init(x, other, out, tilingData);
                crossOther.Run();
            }
            return;
        }
    }

    if constexpr (
        device::ComparePolicy<T>::USE_EXACT_INT32_VECTOR) {
        // Force Bisheng to instantiate the key-9 INT32 single-buffer
        // batchRows=2 executor.  The standalone probe is compile-only, so
        // these synthetic bounds are never submitted to hardware.
        if (totalCount == 6) {
            tilingData.selfElements = 64;
            tilingData.otherElements = 256;
            tilingData.totalElements = 256;
            tilingData.blockElements = 0;
            tilingData.tileElements = 64;
            tilingData.runElements = 64;
            tilingData.rowCount = 4;
            tilingData.periodRows = 4;
            tilingData.selfRowStep = 0;
            tilingData.otherRowStep = 64;
            tilingData.segmentCount = 1;
            tilingData.batchRows = 2;
            tilingData.rank = 2;
            tilingData.periodAxis = 0;
            tilingData.outputShape[0] = 4;
            tilingData.outputShape[1] = 64;
            tilingData.selfStride[0] = 0;
            tilingData.selfStride[1] = 1;
            tilingData.otherStride[0] = 64;
            tilingData.otherStride[1] = 1;
            using InnerRunPolicy = device::KernelPolicy<
                BroadcastKey::INNER_RUN>;
            device::Kernel<T, InnerRunPolicy> innerRun;
            innerRun.Init(x, other, out, tilingData);
            innerRun.Run();
            return;
        }
    }

    device::Kernel<T> op;
    op.Init(x, other, out, tilingData);
    op.Run();
}
