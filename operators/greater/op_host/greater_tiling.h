#ifndef ASCEND_S9_GREATER_TILING_H
#define ASCEND_S9_GREATER_TILING_H

#include <cstdint>

constexpr uint32_t GREATER_MAX_DIMS = 8;
constexpr uint32_t GREATER_MAX_INNER_RUN_OUTPUT_BATCH_ROWS = 8;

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
    //   innerRunRowCount            ->    GetCoreRowRange
    //   innerRunPeriodRowCount      ->    GetPeriodChunkRowCount
    //   self/otherPeriodRowStep     ->    segment 内逐行输入基址递增
    // TilingFunc:
    //   innerRunSegmentCount        ->    ProcessInnerRunPeriodChunk
    //   innerRunOutputBatchRowCount ->    输出/scalar 的逻辑 batch 行数
    //   innerRunPipelineRowCount    ->    单个 queue slot 的物理行数
    //
    // 不变量：
    // 1. totalLength = innerRunLength * innerRunRowCount；
    // 2. innerRunPeriodRowCount > 0，且整除 innerRunRowCount；
    // 3. 一个 core row range 的所有 period chunk 和 segment 均由同一核完成；
    // 4. period chunk 不跨 period 边界；其左上角只做一次 ND 寻址；
    // 5. step=0 表示该输入可在 chunk 的多行之间复用。
    uint64_t innerRunLength;
    uint64_t innerRunRowCount;
    uint64_t innerRunPeriodRowCount;
    uint64_t selfPeriodRowStep;
    uint64_t otherPeriodRowStep;
    uint32_t tileLength;
    uint32_t rank;
    uint32_t innerRunSegmentCount;
    uint32_t selfInnerRunMode;
    uint32_t otherInnerRunMode;
    uint32_t innerRunOutputBatchRowCount;
    uint32_t innerRunPipelineRowCount;
    uint64_t outputShape[GREATER_MAX_DIMS];
    uint64_t selfStride[GREATER_MAX_DIMS];
    uint64_t otherStride[GREATER_MAX_DIMS];
};

#endif  // ASCEND_S9_GREATER_TILING_H
