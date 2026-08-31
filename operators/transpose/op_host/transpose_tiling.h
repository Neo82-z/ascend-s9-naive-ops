#ifndef TRANSPOSE_TILING_H
#define TRANSPOSE_TILING_H

#include <cstdint>

constexpr uint32_t TRANSPOSE_MAX_RANK = 8;

struct TransposeTiling {
    uint64_t totalElements;
    uint64_t blockElements;
    uint32_t rank;
    uint32_t tileElements;
    uint64_t outputShape[TRANSPOSE_MAX_RANK];
    uint64_t inputStrideForOutputAxis[TRANSPOSE_MAX_RANK];
};

#endif  // TRANSPOSE_TILING_H
