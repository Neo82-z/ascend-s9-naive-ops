#ifndef ASCEND_S9_GREATER_TILING_H
#define ASCEND_S9_GREATER_TILING_H

#include <cstdint>

constexpr uint32_t GREATER_MAX_DIMS = 8;
constexpr uint32_t GREATER_MAX_INNER_RUN_OUTPUT_BATCH_ROWS = 8;

struct GreaterTilingData {
    uint64_t totalLength;
    uint64_t selfLength;
    uint64_t otherLength;
    uint64_t blockLength;
    // INNER_RUN 路径先把输出划分为等长的连续尾部 run，再把 run 外
    // 紧邻的一维视为周期行。Host 按全部 logical rows 均分到 AIV，
    // Device 在 period 边界处切 chunk，并在每个 chunk 内处理所有 inner
    // segments。因此 full/tail 不会跨核；chunk 左上角只做一次 ND 寻址，
    // 后续行用 step 累加，step=0 的输入可在 UB 中跨行复用。
    uint64_t innerRunLength;
    uint64_t innerRunCount;
    uint64_t innerRunWorkUnitCount;
    uint64_t innerRunPeriodRows;
    uint64_t innerRunPeriodCount;
    uint64_t innerRunRowsPerTile;
    uint64_t innerRunRowTileCount;
    uint64_t selfInnerRunStep;
    uint64_t otherInnerRunStep;
    uint32_t tileLength;
    uint32_t rank;
    uint32_t innerRunSegments;
    uint32_t selfInnerRunMode;
    uint32_t otherInnerRunMode;
    uint32_t innerRunOutputBatchRows;
    uint64_t outputShape[GREATER_MAX_DIMS];
    uint64_t selfStride[GREATER_MAX_DIMS];
    uint64_t otherStride[GREATER_MAX_DIMS];
};

#endif  // ASCEND_S9_GREATER_TILING_H
