#ifndef CONCAT_TILING_H
#define CONCAT_TILING_H

#include <cstdint>

constexpr uint32_t CONCAT_MAX_INPUTS = 64;

struct ConcatTiling {
    uint64_t outerElements;
    uint64_t outputRowBytes;
    uint64_t taskCount;
    uint64_t blockRows;
    uint32_t inputCount;
    uint32_t tileBytes;
    uint64_t inputRowBytes[CONCAT_MAX_INPUTS];
    uint64_t outputPrefixBytes[CONCAT_MAX_INPUTS];
};

#endif  // CONCAT_TILING_H
