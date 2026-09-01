#ifndef SQUARE_SUM_V1_TILING_H
#define SQUARE_SUM_V1_TILING_H

#include <cstdint>

constexpr uint32_t SQUARE_SUM_V1_MAX_RANK = 8;

enum class SquareSumV1Key : uint64_t {
    CONTIGUOUS_AXES = 0,
    // Non-contiguous axes lowered to [prefix odometer, reduce run, inner].
    // The name is retained to keep the submitted tiling-key ABI stable.
    GENERAL_AXES = 1,
    LAST_AXIS_ROWS = 2,
};

// Minimal Host -> Device ABI. The first kernel only needs the collapsed
// [outer, reduce, inner] view. For key 1, rank/axisMask/inputShape describe
// only the mixed prefix odometer around the final contiguous reduction run;
// they are not a second planning IR.
struct SquareSumV1Tiling {
    uint64_t inputElements;
    uint64_t outputElements;
    uint64_t outerElements;
    uint64_t reduceElements;
    uint64_t innerElements;
    uint64_t prefixReduceElements;
    uint64_t blockElements;
    uint32_t tileInnerElements;
    uint32_t tileReduceElements;
    uint32_t tileRows;
    uint32_t rank;
    uint32_t axisMask;
    uint32_t keepDims;
    uint32_t groupedRunFirst;
    uint64_t inputShape[SQUARE_SUM_V1_MAX_RANK];
};

#endif  // SQUARE_SUM_V1_TILING_H
