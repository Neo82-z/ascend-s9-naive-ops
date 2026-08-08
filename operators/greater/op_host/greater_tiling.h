#ifndef ASCEND_S9_GREATER_TILING_H
#define ASCEND_S9_GREATER_TILING_H

#include <cstdint>

constexpr uint32_t GREATER_MAX_DIMS = 8;

struct GreaterTilingData {
    uint64_t totalLength;
    uint64_t selfLength;
    uint64_t otherLength;
    uint64_t blockLength;
    // INNER_RUN 路径把输出划分为等长的连续尾部 run。每个 run 内，
    // 两侧输入分别只能是连续读取或广播一个标量；复杂形态继续走 GENERAL。
    uint64_t innerRunLength;
    uint64_t innerRunCount;
    uint64_t innerRunWorkUnitCount;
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
