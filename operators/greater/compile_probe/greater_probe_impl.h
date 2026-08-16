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
    tilingData.innerRunOutputBatchRowCount = 1;

    greater_kernel::KernelGreater<T> op;
    op.template Init<greater_kernel::KernelMetadata::BASIC>(
        x, other, out, tilingData);
    op.Process();
}
