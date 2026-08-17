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
    tilingData.rank = 1;
    tilingData.outputShape[0] = totalCount;
    tilingData.selfStride[0] = 1;
    tilingData.otherStride[0] = 1;
    tilingData.innerRunLength = tileLength;
    tilingData.innerRunRowCount = 1;
    tilingData.innerRunPeriodRowCount = 1;
    tilingData.innerRunPeriodAxis = GREATER_MAX_DIMS;
    tilingData.innerRunSegmentCount = 1;
    tilingData.selfInnerRunMode = greater_kernel::INNER_RUN_CONTIGUOUS;
    tilingData.otherInnerRunMode = greater_kernel::INNER_RUN_CONTIGUOUS;
    tilingData.innerRunOutputBatchRowCount = 1;

    greater_kernel::KernelGreater<T> op;
    op.template Init<greater_kernel::KernelMetadata::INNER_RUN>(
        x, other, out, tilingData);

    // This kernel is compile-only.  Exercise every single-buffer public
    // handler so template/name/address-space errors in keys 0-9 cannot hide
    // behind the ordinary contiguous path.  The production package build
    // remains the authoritative compilation gate for pipeline keys 10/11.
    op.Process();
    op.ProcessAlignedOneTile();
    op.template ProcessScalarBroadcast<greater_kernel::OperandSide::SELF>();
    op.template ProcessScalarBroadcast<greater_kernel::OperandSide::OTHER>();
    op.template ProcessFlatRepeat<greater_kernel::OperandSide::SELF>();
    op.template ProcessFlatRepeat<greater_kernel::OperandSide::OTHER>();
    op.template ProcessUnalignedRepeat<greater_kernel::OperandSide::SELF>();
    op.template ProcessUnalignedRepeat<greater_kernel::OperandSide::OTHER>();
    op.ProcessGeneralBroadcast();
    op.ProcessInnerRunBroadcast();
}
