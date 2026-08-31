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
};

#endif  // INDEX_ADD_TILING_H
