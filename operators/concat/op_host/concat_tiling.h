#ifndef CONCAT_TILING_H
#define CONCAT_TILING_H

#include <cstdint>

constexpr uint32_t CONCAT_MAX_INPUTS = 64;

enum class ConcatTaskKind : uint32_t {
    OUTPUT_ROW = 0,
    ALIGNED_INPUT_SEGMENT = 1,
};

struct ConcatTiling {
    uint64_t outerElements;
    uint64_t outputRowBytes;
    uint64_t taskCount;
    uint64_t blockTasks;
    uint32_t inputCount;
    uint32_t ubBytes;
    uint32_t copyChunkBytes;
    uint32_t taskKind;
    // The TensorList runtime ABI omits data-pointer entries for zero-element
    // tensors even though Host shape metadata retains the logical input.
    // Map each logical input to its compacted non-empty pointer index.
    uint32_t inputDataIndex[CONCAT_MAX_INPUTS];
    uint64_t inputRowBytes[CONCAT_MAX_INPUTS];
    uint64_t outputPrefixBytes[CONCAT_MAX_INPUTS];
};

#endif  // CONCAT_TILING_H
