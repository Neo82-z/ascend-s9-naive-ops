#ifndef ASCEND_S9_GREATER_TILING_H
#define ASCEND_S9_GREATER_TILING_H

#include <cstdint>

constexpr uint32_t GREATER_MAX_DIMS = 8;

struct GreaterTilingData {
    uint64_t totalLength;
    uint64_t selfLength;
    uint64_t otherLength;
    uint64_t blockLength;
    // INNER_RUN 路径先把输出划分为等长的连续尾部 run，
    // 再把 run 外紧邻的一维视为周期行。一个 work unit 处理
    // [rowsPerTile, one inner segment] 的二维 tile：左上角只做
    // 一次 ND 寻址，后续行用 step 累加；step=0 的广播输入
    // 可以在 UB 中跨多行复用。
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
    uint64_t outputShape[GREATER_MAX_DIMS];
    uint64_t selfStride[GREATER_MAX_DIMS];
    uint64_t otherStride[GREATER_MAX_DIMS];
};

#endif  // ASCEND_S9_GREATER_TILING_H
