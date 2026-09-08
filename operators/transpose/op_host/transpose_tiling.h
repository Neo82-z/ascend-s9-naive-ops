#ifndef TRANSPOSE_TILING_H
#define TRANSPOSE_TILING_H

#include <cstdint>

constexpr uint32_t TRANSPOSE_MAX_RANK = 8;

struct TransposeTiling {
    uint64_t totalElements;
    uint64_t blockElements;
    uint32_t rank;
    uint32_t tileElements;
    // Keys 1/3: longest output suffix that is also the contiguous input
    // suffix in the same order. Key 3 copies these runs with DMA.
    uint64_t genericInnerRunElements;
    uint64_t outputShape[TRANSPOSE_MAX_RANK];
    uint64_t inputStrideForOutputAxis[TRANSPOSE_MAX_RANK];

    // Key 2: a contiguous axis-group rotation is lowered to one logical
    // [matrixRows, matrixColumns] -> [matrixColumns, matrixRows] transpose.
    uint64_t matrixRows;
    uint64_t matrixColumns;
    uint64_t matrixBatches;
    uint64_t matrixTaskCount;
    uint32_t matrixRowCuts;
    uint32_t matrixColumnCuts;
    uint32_t matrixBlockDim;
};

#endif  // TRANSPOSE_TILING_H
