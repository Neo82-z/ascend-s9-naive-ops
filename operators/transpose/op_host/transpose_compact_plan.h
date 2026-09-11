#ifndef TRANSPOSE_COMPACT_PLAN_H
#define TRANSPOSE_COMPACT_PLAN_H
#include <cstdint>
#include "transpose_tiling.h"

namespace transpose_plan {
// Inputs are validated shape extents and a normalized permutation. Singleton
// coordinates are always zero: deleting them preserves every flattened GM
// address, while public shape inference retains the original dimensions.
inline uint32_t CompactAxes(uint64_t *shape, uint32_t *permutation, uint32_t rank)
{
    uint32_t mapping[TRANSPOSE_MAX_RANK]{};
    uint64_t compactShape[TRANSPOSE_MAX_RANK]{};
    uint32_t compactPermutation[TRANSPOSE_MAX_RANK]{};
    uint32_t count = 0, output = 0;
    for (uint32_t axis = 0; axis < rank; ++axis) {
        mapping[axis] = count;
        if (shape[axis] != 1) compactShape[count++] = shape[axis];
    }
    for (uint32_t axis = 0; axis < rank; ++axis) {
        const uint32_t inputAxis = permutation[axis];
        if (shape[inputAxis] != 1) compactPermutation[output++] = mapping[inputAxis];
    }
    for (uint32_t axis = 0; axis < count; ++axis) {
        shape[axis] = compactShape[axis];
        permutation[axis] = compactPermutation[axis];
    }
    return count;
}
} // namespace transpose_plan
#endif
