#ifndef ASCEND_S9_GREATER_TILING_H
#define ASCEND_S9_GREATER_TILING_H

#include <cstdint>

constexpr uint32_t GREATER_MAX_DIMS = 8;
constexpr uint32_t GREATER_MAX_PIPELINED_INNER_RUN_BATCH_ROWS = 8;

enum class GreaterTilingKey : uint64_t {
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
};

struct GreaterTilingData {
    uint64_t totalLength;
    uint64_t selfLength;
    uint64_t otherLength;
    uint64_t blockLength;

    // INNER_RUN Host/Device 契约（长度和 stride 均以元素为单位）：
    //
    // Host producer / field               Device 的主要调度消费点
    // （字段也可能参与 Init、UB 分配或 fast-path 循环边界）
    // BuildInnerRunMetadata:
    //   innerRunLength              ->    period/segment 输出寻址
    //   innerRunRowCount            ->    InnerRunWorkIterator::Init
    //   innerRunPeriodRowCount      ->    period chunk 边界
    //   innerRunPeriodAxis          ->    InnerRunBroadcastCursor 高维进位
    //   self/otherPeriodRowStep     ->    segment 内逐行输入基址递增
    // TilingFunc:
    //   innerRunSegmentCount        ->    ProcessInnerRunPeriodChunk
    //   innerRunBatchRowCount       ->    period tile 的最大逻辑行数；key 9
    //                                    的 scalar 路径只批量 MTE3，INT32
    //                                    reused 路径以单 buffer 同时批量变化
    //                                    输入的 MTE2 和输出的 MTE3；key
    //                                    10/11 继续使用双 buffer period tile。
    //                                    INT32 single-buffer batch 由实际 UB
    //                                    和 period 动态决定，不受 r8 流水
    //                                    实验上限约束
    //
    // 不变量：
    // 1. totalLength = innerRunLength * innerRunRowCount；
    // 2. innerRunPeriodRowCount > 0，且整除 innerRunRowCount；
    // 3. 一个 core row range 的所有 period chunk 和 segment 均由同一核完成；
    // 4. period chunk 不跨 period 边界；每核起点只做一次 ND 坐标解码；
    // 5. step=0 表示该输入可在 chunk 的多行之间复用；
    // 6. 稳态 chunk 循环通过加法推进；跨 period 时按 outputShape 和
    //    effective stride 做混合进位。每核启动时的 CoreRows 分工和坐标
    //    初始化仍分别包含 quotient/remainder 与逐维除法/取模；
    // 7. innerRunBatchRowCount >= 1，任何 period tile 都不得跨 chunk、
    //    period 或 core row range 边界。
    uint64_t innerRunLength;
    uint64_t innerRunRowCount;
    uint64_t innerRunPeriodRowCount;
    uint64_t selfPeriodRowStep;
    uint64_t otherPeriodRowStep;
    // MATERIALIZED_PERIOD 契约：一个 work unit 是完整 output period。
    // 连续侧从 outputOffset 搬 periodLength 个元素；物化侧从
    // periodIndex * repeatLength 搬一个连续 repeat，并在 UB 中展开。
    uint64_t materializedPeriodLength;
    uint64_t materializedRepeatLength;
    uint64_t materializedPeriodCount;
    // 0 表示 key14/15 的 packed period；非零表示 key16/17 在 UB 中
    // 使用的逐行 element pitch。GM 仍只搬 materializedRepeatLength 个
    // 有效元素，padding 只存在于 UB。
    uint32_t materializedPaddedRepeatLength;
    uint32_t innerRunPeriodAxis;
    uint32_t tileLength;
    uint32_t rank;
    uint32_t innerRunSegmentCount;
    uint32_t selfInnerRunMode;
    uint32_t otherInnerRunMode;
    uint32_t innerRunBatchRowCount;
    uint64_t outputShape[GREATER_MAX_DIMS];
    uint64_t selfStride[GREATER_MAX_DIMS];
    uint64_t otherStride[GREATER_MAX_DIMS];
};

#endif  // ASCEND_S9_GREATER_TILING_H
