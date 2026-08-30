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
    // INT32 key9-compatible single-buffer executor with a compile-time
    // reused-SELF contract. Keeping it separate prevents its UB layout and
    // scalar-one VSEL lowering from perturbing unrelated key9 work.
    INNER_RUN_REUSED_SELF_SINGLE_BUFFER = 20,
    // A compact single-segment reused-SELF executor. The changing rows and
    // bool output stay packed while a once-per-kernel UB phase table drives
    // Gather expansion of the reused row.
    INNER_RUN_REUSED_SELF_COMPACT_GATHER = 21,
    // Compact-gather variant for layouts whose immediately enclosing outer
    // axis also broadcasts SELF.  The Device retains the reused row across
    // adjacent periods and reloads it only when the mixed-radix cursor changes
    // its GM base.
    INNER_RUN_REUSED_SELF_RESIDENT_GATHER = 22,
    // Aligned zero-stride variants whose enclosing outer axis keeps the
    // reused GM row unchanged.  The resident single-buffer pair preserves
    // key20/key9 queue geometry; the pipeline pair preserves key10/key11.
    INNER_RUN_REUSED_SELF_RESIDENT_SINGLE_BUFFER = 23,
    INNER_RUN_REUSED_OTHER_RESIDENT_SINGLE_BUFFER = 24,
    INNER_RUN_REUSED_SELF_RESIDENT_PIPELINE = 25,
    INNER_RUN_REUSED_OTHER_RESIDENT_PIPELINE = 26,
    // Compile-time isolated loop-interchange executors. The Host only emits
    // these keys for the measured physical transport island; keeping the
    // policy out of keys 23/24 prevents even a runtime flag branch from
    // perturbing their latency-sensitive fallback code.
    INNER_RUN_REUSED_SELF_CROSS_OUTER = 27,
    INNER_RUN_REUSED_OTHER_CROSS_OUTER = 28,
    // Operand-symmetric compact gather executors.  Keys 21/22 keep their
    // established reused-SELF code generation; these keys isolate the
    // reversed broadcast orientation so it can be measured independently.
    INNER_RUN_REUSED_OTHER_COMPACT_GATHER = 29,
    INNER_RUN_REUSED_OTHER_RESIDENT_GATHER = 30,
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
    uint32_t gatherIndexCount;
    uint64_t outputShape[MAX_BROADCAST_DIMS];
    uint64_t selfStride[MAX_BROADCAST_DIMS];
    uint64_t otherStride[MAX_BROADCAST_DIMS];
};

constexpr uint32_t COMPACT_GATHER_REPEAT_ELEMENTS = 64;

#endif  // BINARY_BROADCAST_TILING_H
