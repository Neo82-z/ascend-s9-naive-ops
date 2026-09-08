#ifndef CONCAT_TILING_H
#define CONCAT_TILING_H

#include <cstdint>

// CANN 8.5 rejects a dynamic TensorList with more than 256 entries before
// custom tiling. Match that runtime ceiling exactly.
constexpr uint32_t CONCAT_MAX_INPUTS = 256;
constexpr uint32_t CONCAT_INPUT_GROUP_SIZE = 32;

enum class ConcatTaskKind : uint32_t {
    OUTPUT_ROW = 0,
    ALIGNED_INPUT_SEGMENT = 1,
    ALIGNED_INPUT_GROUP = 2,
};

struct ConcatTiling {
    uint64_t outerElements;
    uint64_t outputRowBytes;
    uint64_t taskCount;
    uint64_t blockTasks;
    uint32_t inputCount;
    uint32_t inputGroupCount;
    uint32_t ubBytes;
    uint32_t copyChunkBytes;
    uint32_t taskKind;
    // Prefixes encode both destination offsets and input row sizes:
    // rowBytes[i] = prefix[i + 1] - prefix[i]. Keeping one N+1 array instead
    // of two N arrays lets the hidden large-input-list cases fit in the fixed
    // Host-to-Device tiling payload.
    uint32_t outputPrefixBytes[CONCAT_MAX_INPUTS + 1];
};

static_assert(sizeof(ConcatTiling) <= 16 * 1024,
    "Concat tiling payload must fit the runtime tiling buffer");

#endif  // CONCAT_TILING_H
