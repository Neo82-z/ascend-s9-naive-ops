#ifndef GREATER_KEY10_CURRENT_ZERO_PLAN_H
#define GREATER_KEY10_CURRENT_ZERO_PLAN_H

#include "greater_tiling.h"

namespace greater_current_zero {
constexpr uint64_t UB_LIMIT = 184ULL * 1024ULL;
constexpr uint64_t ZERO_BYTES = 256;
// Preserve the original Host's conservative scalar-one allowance. CURRENT
// key10 does not allocate it; keeping it prevents spending legacy headroom.
constexpr uint64_t RESERVE_BYTES = 32;

inline uint64_t ResourceBytes(uint32_t tile, uint32_t rows)
{
    const uint64_t elements = static_cast<uint64_t>(tile) * rows;
    const uint64_t mask = ((elements + 7U) / 8U + 31U) / 32U * 32U;
    // Reused input: one 4T row. Changing input: two 4BT slots.
    // One 4BT output queue aliases extrema -> half result -> uint8 output;
    // these three lifetimes must NOT be charged as independent buffers.
    return 4ULL * tile + 8ULL * elements + 4ULL * elements + mask +
        ZERO_BYTES + RESERVE_BYTES;
}

// Positive packed or strided changing rows share the same UB allocation.
// Keep all source gaps: expanding a DMA batch does not imply GM contiguity.
inline bool IsEligible(const BroadcastTiling &t, uint64_t key, bool isInt32)
{
    return isInt32 && key == static_cast<uint64_t>(
        BroadcastKey::INNER_RUN_REUSED_SELF_PIPELINE) &&
        t.totalElements != 0 && t.segmentCount == 1 &&
        t.selfMode == 1 && t.otherMode == 1 && t.selfRowStep == 0 &&
        t.runElements != 0 && t.runElements <= t.tileElements &&
        t.otherRowStep >= t.runElements &&
        t.tileElements % 64U == 0 && t.tileElements / 8U <= 255U &&
        t.batchRows >= 2 && t.batchRows < t.periodRows &&
        t.gatherIndexCount == 0;
}

inline uint32_t ChooseBatch(const BroadcastTiling &t, uint64_t key,
    bool isInt32, uint32_t blocks, uint64_t usableUbBytes)
{
    if (!IsEligible(t, key, isInt32) || blocks == 0) {
        return t.batchRows;
    }
    const uint64_t budget = usableUbBytes < UB_LIMIT ? usableUbBytes : UB_LIMIT;
    uint64_t upper = t.periodRows - 1U; // Retain the original multi-batch leaf.
    const uint64_t minRowsPerCore = t.rowCount / blocks;
    if (upper > minRowsPerCore) { upper = minRowsPerCore; }
    if (upper > 65535U) { upper = 65535U; }
    if (upper <= t.batchRows || ResourceBytes(t.tileElements, t.batchRows) > budget) {
        return t.batchRows;
    }
    uint32_t low = t.batchRows, high = static_cast<uint32_t>(upper);
    uint32_t best = t.batchRows;
    while (low <= high) {
        const uint32_t middle = low + (high - low) / 2U;
        if (ResourceBytes(t.tileElements, middle) <= budget) {
            best = middle;
            low = middle + 1U;
        } else {
            high = middle - 1U;
        }
    }
    return best;
}
} // namespace greater_current_zero
#endif
