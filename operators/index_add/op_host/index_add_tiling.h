#ifndef INDEX_ADD_TILING_H
#define INDEX_ADD_TILING_H

#include <cstdint>

struct IndexAddTiling {
    uint64_t outerElements;
    uint64_t axisElements;
    uint64_t innerElements;
    uint64_t indexElements;
    uint64_t sliceCount;
    // Number of complete outer slabs owned by one core. A slab contains the
    // entire destination axis, which keeps duplicate-index accumulation and
    // scalar GM writes inside one owner.
    uint64_t blockOuterElements;

    // Fast path contract. The output is viewed as sliceCount contiguous rows
    // of innerElements values. A task owns taskRows complete rows, while the
    // kernel may process that ownership range in smaller tileAxisElements
    // batches. This separates GM write ownership from the UB tile capacity.
    uint64_t taskRows;
    uint64_t taskCount;
    uint32_t fastBlockDim;
    uint32_t tileInnerElements;
    uint32_t tileAxisElements;
    uint32_t tileRowPitchElements;
    uint32_t indexBufferBytes;
    // Number of consecutive source rows materialized by the source-order
    // executor. A value greater than one is legal only when one task owns the
    // complete destination axis and the complete source inner row, so batching
    // never duplicates source traffic across axis/inner shards.
    uint32_t sourceBatchRows;
};

#endif  // INDEX_ADD_TILING_H
