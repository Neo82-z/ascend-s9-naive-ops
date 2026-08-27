#ifndef BINARY_BROADCAST_TILING_H
#define BINARY_BROADCAST_TILING_H

#include <cstdint>

constexpr uint32_t MAX_BROADCAST_DIMS = 8;
constexpr uint32_t MAX_PIPELINED_BATCH_ROWS = 8;

enum class BroadcastKey : uint64_t {
    CONTIGUOUS = 0,
    ALIGNED_ONE_TILE = 1,
    SELF_SCALAR = 2,
    OTHER_SCALAR = 3,
    GENERAL_BROADCAST = 4,
    SELF_FLAT_REPEAT = 5,
    OTHER_FLAT_REPEAT = 6,
    SELF_UNALIGNED_REPEAT = 7,
    OTHER_UNALIGNED_REPEAT = 8,
    INNER_RUN = 9,
    INNER_RUN_REUSED_SELF_PIPELINE = 10,
    INNER_RUN_REUSED_OTHER_PIPELINE = 11,
    // 12/13 belonged to the removed scalar-row-batch experiment. Keep those
    // values retired so archived traces cannot be mistaken for this policy.
    MATERIALIZED_PERIOD_SELF = 14,
    MATERIALIZED_PERIOD_OTHER = 15,
    PADDED_MATERIALIZED_PERIOD_SELF = 16,
    PADDED_MATERIALIZED_PERIOD_OTHER = 17,
    // 18/19 process one complete [periodRows, innerRun] cross-broadcast
    // period.  The dense side is shared by all outer periods assigned to a
    // core; the other side contributes one compact scalar per row.
    CROSS_PERIOD_SELF_SCALAR = 18,
    CROSS_PERIOD_OTHER_SCALAR = 19,
    // 20/21 keep queue depth one but place two changing rows and two output
    // rows in each slot.  Vector scratch remains one row and is reused
    // sequentially, reducing MTE issue count without growing segment count.
    INNER_RUN_REUSED_SELF_TRANSPORT_BATCH = 20,
    INNER_RUN_REUSED_OTHER_TRANSPORT_BATCH = 21,
};

struct BroadcastTiling {
    uint64_t totalElements;
    uint64_t selfElements;
    uint64_t otherElements;
    uint64_t blockElements;

    // INNER_RUN lengths and strides are measured in elements.
    // totalElements = runElements * rowCount; periodRows divides rowCount.
    // A zero row step marks an operand reusable across the current period.
    // A batch never crosses a period, segment, or core row range.
    uint64_t runElements;
    uint64_t rowCount;
    uint64_t periodRows;
    uint64_t selfRowStep;
    uint64_t otherRowStep;
    // One materialized work unit produces a complete output period.
    uint64_t periodElements;
    uint64_t repeatElements;
    uint64_t periodCount;
    // Zero means packed rows; otherwise padding exists only in UB.
    uint32_t paddedRepeatElements;
    uint32_t periodAxis;
    uint32_t tileElements;
    uint32_t rank;
    uint32_t segmentCount;
    uint32_t selfMode;
    uint32_t otherMode;
    uint32_t batchRows;
    uint64_t outputShape[MAX_BROADCAST_DIMS];
    uint64_t selfStride[MAX_BROADCAST_DIMS];
    uint64_t otherStride[MAX_BROADCAST_DIMS];
};

#endif  // BINARY_BROADCAST_TILING_H
