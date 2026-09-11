#ifndef TRANSPOSE_TILING_H
#define TRANSPOSE_TILING_H

#include <cstdint>

constexpr uint32_t TRANSPOSE_MAX_RANK = 8;

struct TransposeTiling {
    uint64_t totalElements;
    uint64_t blockElements;
    uint32_t rank;
    uint32_t tileElements;
    uint32_t copyBufferBytes;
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

    // Key 4: arbitrary outer coordinates around the input-contiguous axis
    // and final output axis. Each output rectangle owns complete 32B blocks.
    uint32_t rectangleAxis;
    uint32_t rectangleHighTile;
    uint32_t rectangleLowTile;
    uint64_t rectangleInputRowStride;
    uint64_t rectangleOutputRowStride;
    // Nonzero: one task owns consecutive complete [middle, high] slabs.
    uint64_t rectangleSlabRows;
    uint64_t rectangleMiddleElements;
    // Key 5: contiguous groups of small matrices, one Gather offset pattern.
    uint32_t packedBatchCount;
    uint32_t packedTileElements;
    uint32_t packedPatternElements;
    // Key2 rowCuts=0: 32B-safe consecutive output rows per ownership task.
    // Coalescing changes ownership granularity; UB tiles remain capacity bound.
    uint64_t matrixFlatGroupRows;
};

#endif  // TRANSPOSE_TILING_H
