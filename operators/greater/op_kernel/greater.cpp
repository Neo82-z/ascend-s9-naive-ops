#include "kernel_operator.h"
#include "../op_host/greater_tiling.h"

namespace greater_kernel {

// 普通路径保持单 buffer。Host 只把满足复用、行数和 UB 门槛的
// materialized INNER_RUN 送到 key 10/11；对应 kernel specialization 才会
// 为变化输入和输出各分配两个 queue slot。
constexpr uint32_t SINGLE_BUFFER = 1;
constexpr uint32_t DOUBLE_BUFFER = 2;
constexpr uint32_t UB_ALIGN_BYTES = 32;
constexpr uint32_t VECTOR_ALIGN_BYTES = 256;
constexpr uint32_t INNER_RUN_SCALAR = 0;
constexpr uint32_t INNER_RUN_CONTIGUOUS = 1;
// r4 已由原有 correctness matrix 覆盖。logical r8 的不足八行尾部不再
// 形成 r5/r6/r7 这种新的二维 DMA 高度，而是拆成 r4 + r1/r2/r3；完整
// r8 稳态仍保持不变，2 x r4 流水也只处理等高的两个 slot。
constexpr uint32_t INNER_RUN_SAFE_TAIL_BATCH_ROWS = 4;

// 默认策略：输入类型本身可以直接执行 Vector Compare(GT)。
template <typename T>
struct ComparePolicy {
    using ComputeType = T;
    static constexpr bool NEED_CAST = false;
    static constexpr bool USE_EXACT_SCALAR = false;
    static constexpr bool USE_EXACT_INT32_VECTOR = false;
    static constexpr bool USE_SCALAR_FILL = false;
    // 当前默认策略只会实例化为 half/float；二者可直接使用
    // CompareScalar，避免把广播标量 Duplicate 成整个 LocalTensor。
    static constexpr bool USE_COMPARE_SCALAR = true;
};

template <>
struct ComparePolicy<bfloat16_t> {
    // BF16 与 FP32 指数位相同，BF16 尾数是 FP32 尾数的子集，因此
    // BF16 -> FP32 不丢失数值，Inf/NaN 的 Greater 语义也保持不变。
    using ComputeType = float;
    static constexpr bool NEED_CAST = true;
    static constexpr bool USE_EXACT_SCALAR = false;
    static constexpr bool USE_EXACT_INT32_VECTOR = false;
    static constexpr bool USE_SCALAR_FILL = false;
    static constexpr bool USE_COMPARE_SCALAR = false;
};

template <>
struct ComparePolicy<int8_t> {
    // 所有 int8 值都可以被 half 精确表示，先 Cast 再 Compare 不损失精度。
    using ComputeType = half;
    static constexpr bool NEED_CAST = true;
    static constexpr bool USE_EXACT_SCALAR = false;
    static constexpr bool USE_EXACT_INT32_VECTOR = false;
    // Atlas A2/Ascend 910B 的 Vector Duplicate 不支持 int8_t 输出。
    // 标量广播先用精确的 SetValue 填充输入 UB，后续仍 Cast 到 half 比较。
    static constexpr bool USE_SCALAR_FILL = true;
    static constexpr bool USE_COMPARE_SCALAR = false;
};

template <>
struct ComparePolicy<int32_t> {
    // CANN 8.5 将 Ascend 910B 归入 Atlas A2 系列；该系列的 Compare 对
    // int32 只支持 CMPMODE::EQ，不支持这里需要的 CMPMODE::GT。也不能
    // 简单转 FP32：大于 2^24 后，相邻 int32 可能映射为同一个 float。
    // 这里改用 ShiftRight/Sub/Compare(EQ) 拼出全范围精确的向量 GT。
    using ComputeType = int32_t;
    static constexpr bool NEED_CAST = false;
    static constexpr bool USE_EXACT_SCALAR = false;
    static constexpr bool USE_EXACT_INT32_VECTOR = true;
    static constexpr bool USE_SCALAR_FILL = false;
    static constexpr bool USE_COMPARE_SCALAR = false;
};

__aicore__ inline uint32_t AlignUp(uint32_t value, uint32_t alignment)
{
    return (value + alignment - 1U) / alignment * alignment;
}

template <typename T>
__aicore__ inline uint32_t ComputeAlignmentElements()
{
    // Compare/CompareScalar 的 count 要求输入数据总字节数按 256B 对齐。
    // Select/Cast 使用同一 count，但不能据此把 FP32 小 tile
    // 从 64 个元素扩到 128：那会超过 Host 已分配的输入 UB。
    return VECTOR_ALIGN_BYTES / sizeof(T);
}

template <
    typename T,
    uint32_t SelfQueueDepth = SINGLE_BUFFER,
    uint32_t OtherQueueDepth = SINGLE_BUFFER,
    uint32_t OutputQueueDepth = SINGLE_BUFFER>
class KernelGreater {
public:
    __aicore__ inline void Init(
        GM_ADDR self,
        GM_ADDR other,
        GM_ADDR output,
        uint64_t selfLength,
        uint64_t otherLength,
        uint64_t totalLength,
        uint64_t blockLength,
        uint32_t tileLength,
        uint32_t selfInnerRunMode,
        uint32_t otherInnerRunMode,
        uint32_t innerRunOutputBatchRowCount,
        uint32_t innerRunPipelineRowCount)
    {
        // Policy 决定三类计算路径：原类型直接 Compare、先 Cast 后 Compare，
        // 或 int32 的精确 Vector 比较。Host 仍然使用同一个 kernel 入口。
        using Policy = ComparePolicy<T>;
        using ComputeType = typename Policy::ComputeType;

        this->selfLength = selfLength;
        this->otherLength = otherLength;
        this->totalLength = totalLength;
        this->tileLength = tileLength;
        this->innerRunOutputBatchRowCount = 1;
        this->innerRunPipelineRowCount = 1;
        if constexpr (Policy::USE_COMPARE_SCALAR) {
            if (TILING_KEY_IS(9) || TILING_KEY_IS(12) ||
                TILING_KEY_IS(13)) {
                this->innerRunOutputBatchRowCount =
                    innerRunOutputBatchRowCount;
                this->innerRunPipelineRowCount =
                    innerRunPipelineRowCount;
            }
        }

        // 所有 AIV 执行同一份 kernel，通过 block_idx 取得各自负责的扁平
        // 输出区间。最后一个核只处理剩余元素，不会越过 totalLength。
        const uint64_t blockIndex =
            static_cast<uint64_t>(AscendC::GetBlockIdx());
        this->blockOffset = blockIndex * blockLength;
        if (this->blockOffset < totalLength) {
            const uint64_t blockRemaining = totalLength - this->blockOffset;
            this->coreLength = blockRemaining < blockLength
                ? blockRemaining
                : blockLength;
        }

        selfGm.SetGlobalBuffer((__gm__ T *)self, selfLength);
        otherGm.SetGlobalBuffer((__gm__ T *)other, otherLength);
        outputGm.SetGlobalBuffer((__gm__ uint8_t *)output, totalLength);

        // 输入 tile 按 T 的字节数占用 UB；bool 输出在 GM/UB 中按 uint8_t
        // 存放，所以每个输出元素占 1 字节，并向上补齐到 32B。
        // FP16/FP32 CompareScalar 的最坏实验配置是 FP16 tile=8192、8 行
        // VECOUT：一侧输入 16KiB + 输出 64KiB + mask 1KiB + ones/select
        // 32KiB，共 113KiB（115,712B）。目标编译器的 UB 报告仍是
        // 最终依据，实验包在报告确认前不能形成正式提交。
        const uint32_t inputBytes = tileLength * sizeof(T);
        const uint32_t outputBytes = AlignUp(tileLength, UB_ALIGN_BYTES);
        uint32_t selfQueueBytes = inputBytes;
        uint32_t otherQueueBytes = inputBytes;
        if constexpr (Policy::USE_COMPARE_SCALAR) {
            const uint32_t scalarBatchBytes = AlignUp(
                this->innerRunOutputBatchRowCount * sizeof(T),
                UB_ALIGN_BYTES);
            const uint32_t contiguousBatchBytes =
                inputBytes * this->innerRunPipelineRowCount;
            if (TILING_KEY_IS(12)) {
                selfQueueBytes = scalarBatchBytes;
                otherQueueBytes = contiguousBatchBytes;
            } else if (TILING_KEY_IS(13)) {
                selfQueueBytes = contiguousBatchBytes;
                otherQueueBytes = scalarBatchBytes;
            }
        }

        bool initializeSelfQueue = true;
        bool initializeOtherQueue = true;
        if constexpr (Policy::USE_COMPARE_SCALAR) {
            if (TILING_KEY_IS(2) ||
                (TILING_KEY_IS(9) &&
                selfInnerRunMode == INNER_RUN_SCALAR &&
                otherInnerRunMode == INNER_RUN_CONTIGUOUS)) {
                initializeSelfQueue = false;
            } else if (TILING_KEY_IS(3) ||
                       (TILING_KEY_IS(9) &&
                       selfInnerRunMode == INNER_RUN_CONTIGUOUS &&
                       otherInnerRunMode == INNER_RUN_SCALAR)) {
                initializeOtherQueue = false;
            }
        }
        if (initializeSelfQueue) {
            pipe.InitBuffer(selfQueue, SelfQueueDepth, selfQueueBytes);
        }
        if (initializeOtherQueue) {
            pipe.InitBuffer(otherQueue, OtherQueueDepth, otherQueueBytes);
        }
        pipe.InitBuffer(
            outputQueue,
            OutputQueueDepth,
            outputBytes * this->innerRunPipelineRowCount);

        if constexpr (!Policy::USE_EXACT_SCALAR) {
            // Vector Compare 的结果是 packed bit mask：8 个逻辑结果占 1B。
            // Select 将 mask 展开成 half 0/1，Cast 再物化为 uint8/bool。
            const uint32_t maskBytes =
                AlignUp((tileLength + 7U) / 8U, UB_ALIGN_BYTES);
            const uint32_t selectBytes = tileLength * sizeof(half);

            pipe.InitBuffer(maskBuffer, maskBytes);
            pipe.InitBuffer(onesBuffer, selectBytes);
            pipe.InitBuffer(selectBuffer, selectBytes);
            AscendC::Duplicate(
                onesBuffer.Get<half>(),
                static_cast<half>(1),
                tileLength);
        }

        if constexpr (Policy::NEED_CAST) {
            // 需要 Cast 时额外分配两个计算缓冲区。最坏的 int8 路径中，
            // 16KiB 输入 tile 的总 UB 约为 178KiB（含输入队列、两个 half
            // 转换区、mask、Select 临时区和输出），仍需和目标 UB 容量核对。
            const uint32_t computeBytes = tileLength * sizeof(ComputeType);
            pipe.InitBuffer(selfComputeBuffer, computeBytes);
            pipe.InitBuffer(otherComputeBuffer, computeBytes);
        }

        if constexpr (Policy::USE_EXACT_INT32_VECTOR) {
            // INT32 精确向量路径的 UB 预算（tileLength=4096）：
            // queues 36KiB + common mask/half 16.5KiB + 3 个 int32 scratch
            // 48KiB + 3 个额外 mask 1.5KiB + zero/same/final half 24KiB，
            // 合计约 126KiB。scratch 在不同阶段复用，避免为每个逻辑量
            // 单独分配 16KiB。
            const uint32_t maskBytes =
                AlignUp((tileLength + 7U) / 8U, UB_ALIGN_BYTES);
            const uint32_t int32Bytes = tileLength * sizeof(int32_t);
            const uint32_t halfBytes = tileLength * sizeof(half);

            pipe.InitBuffer(int32NonNegativeAMaskBuffer, maskBytes);
            pipe.InitBuffer(int32ZeroDiffMaskBuffer, maskBytes);
            pipe.InitBuffer(int32NonNegativeDiffMaskBuffer, maskBytes);
            pipe.InitBuffer(int32Scratch0Buffer, int32Bytes);
            pipe.InitBuffer(int32Scratch1Buffer, int32Bytes);
            pipe.InitBuffer(int32Scratch2Buffer, int32Bytes);
            pipe.InitBuffer(int32ZeroHalfBuffer, halfBytes);
            pipe.InitBuffer(int32SameSignResultBuffer, halfBytes);
            pipe.InitBuffer(int32FinalResultBuffer, halfBytes);

            AscendC::Duplicate(
                int32ZeroHalfBuffer.Get<half>(),
                static_cast<half>(0),
                tileLength);
        }
    }

    __aicore__ inline void InitBroadcastMetadata(
        uint32_t rank,
        const uint64_t *outputShape,
        const uint64_t *selfStride,
        const uint64_t *otherStride)
    {
        // GENERAL 用完整 ND 元数据逐元素寻址；INNER_RUN 只在
        // 每个二维 tile 左上角用它求一次基址。stride=0 表示该输入
        // 在对应输出轴上复用同一个位置，不随该轴坐标前进。
        this->rank = rank;
        for (uint32_t i = 0; i < GREATER_MAX_DIMS; ++i) {
            this->outputShape[i] = outputShape[i];
            this->selfStride[i] = selfStride[i];
            this->otherStride[i] = otherStride[i];
        }
    }

    __aicore__ inline void InitInnerRunMetadata(
        uint32_t rank,
        const uint64_t *outputShape,
        const uint64_t *selfStride,
        const uint64_t *otherStride,
        uint64_t innerRunLength,
        uint64_t innerRunRowCount,
        uint64_t innerRunPeriodRowCount,
        uint64_t selfPeriodRowStep,
        uint64_t otherPeriodRowStep,
        uint32_t innerRunSegmentCount,
        uint32_t selfInnerRunMode,
        uint32_t otherInnerRunMode)
    {
        InitBroadcastMetadata(rank, outputShape, selfStride, otherStride);
        this->innerRunLength = innerRunLength;
        this->innerRunRowCount = innerRunRowCount;
        this->innerRunPeriodRowCount = innerRunPeriodRowCount;
        this->selfPeriodRowStep = selfPeriodRowStep;
        this->otherPeriodRowStep = otherPeriodRowStep;
        this->innerRunSegmentCount = innerRunSegmentCount;
        this->selfInnerRunMode = selfInnerRunMode;
        this->otherInnerRunMode = otherInnerRunMode;
    }

    __aicore__ inline void Process()
    {
        // 同 shape 的通用多 tile 路径。validLength 是本轮真实元素数，
        // tileLength 是 UB/Vector 对齐长度；最后一轮通常二者不同。
        uint64_t offset = blockOffset;
        const uint64_t blockEnd = blockOffset + coreLength;
        while (offset < blockEnd) {
            const uint64_t remaining = blockEnd - offset;
            const uint32_t validLength = remaining < tileLength
                ? static_cast<uint32_t>(remaining)
                : tileLength;

            CopyIn(offset, validLength);
            Compute();
            CopyOut(offset, validLength);
            offset += validLength;
        }
    }

    __aicore__ inline void ProcessAlignedOneTile()
    {
        // 输入、输出均满足对齐且只需一个 tile 时，直接使用 DataCopy，
        // 省去 DataCopyPad 的扩展参数和循环控制开销。
        CopyInAlignedOneTile();
        Compute();
        CopyOutAlignedOneTile();
    }

    __aicore__ inline void ProcessSelfScalarBroadcast()
    {
        using Policy = ComparePolicy<T>;
        if constexpr (Policy::USE_COMPARE_SCALAR) {
            // FP16/FP32: self 标量只读一次，other 仍连续搬入；
            // CompareScalar 直接消费标量，不初始化 selfQueue，也不做
            // Duplicate + self EnQue/DeQue/FreeTensor。
            const T selfScalar = selfGm.GetValue(0);
            uint64_t offset = blockOffset;
            const uint64_t blockEnd = blockOffset + coreLength;
            while (offset < blockEnd) {
                const uint64_t remaining = blockEnd - offset;
                const uint32_t validLength = remaining < tileLength
                    ? static_cast<uint32_t>(remaining)
                    : tileLength;
                const uint32_t computeLength = AlignUp(
                    validLength, ComputeAlignmentElements<T>());

                AscendC::LocalTensor<T> otherProduced =
                    AllocOtherInnerRunInput(
                        offset,
                        0,
                        validLength,
                        INNER_RUN_CONTIGUOUS);
                otherQueue.EnQue(otherProduced);
                AscendC::LocalTensor<T> otherLocal =
                    otherQueue.template DeQue<T>();
                ComputeLoadedScalar<true>(
                    otherLocal, selfScalar, computeLength);
                CopyOut(offset, validLength);
                otherQueue.FreeTensor(otherLocal);
                offset += validLength;
            }
            return;
        }

        // BF16/INT8/INT32 仍使用旧保底：每个 tile 在 UB 展开
        // self，other 从连续 GM 区间搬入。
        uint64_t offset = blockOffset;
        const uint64_t blockEnd = blockOffset + coreLength;
        while (offset < blockEnd) {
            const uint64_t remaining = blockEnd - offset;
            const uint32_t validLength = remaining < tileLength
                ? static_cast<uint32_t>(remaining)
                : tileLength;

            CopyInSelfScalar(offset, validLength);
            Compute();
            CopyOut(offset, validLength);
            offset += validLength;
        }
    }

    __aicore__ inline void ProcessOtherScalarBroadcast()
    {
        using Policy = ComparePolicy<T>;
        if constexpr (Policy::USE_COMPARE_SCALAR) {
            const T otherScalar = otherGm.GetValue(0);
            uint64_t offset = blockOffset;
            const uint64_t blockEnd = blockOffset + coreLength;
            while (offset < blockEnd) {
                const uint64_t remaining = blockEnd - offset;
                const uint32_t validLength = remaining < tileLength
                    ? static_cast<uint32_t>(remaining)
                    : tileLength;
                const uint32_t computeLength = AlignUp(
                    validLength, ComputeAlignmentElements<T>());

                AscendC::LocalTensor<T> selfProduced =
                    AllocSelfInnerRunInput(
                        offset,
                        0,
                        validLength,
                        INNER_RUN_CONTIGUOUS);
                selfQueue.EnQue(selfProduced);
                AscendC::LocalTensor<T> selfLocal =
                    selfQueue.template DeQue<T>();
                ComputeLoadedScalar<false>(
                    selfLocal, otherScalar, computeLength);
                CopyOut(offset, validLength);
                selfQueue.FreeTensor(selfLocal);
                offset += validLength;
            }
            return;
        }

        // BF16/INT8/INT32 保持原有 other Duplicate 路径。
        uint64_t offset = blockOffset;
        const uint64_t blockEnd = blockOffset + coreLength;
        while (offset < blockEnd) {
            const uint64_t remaining = blockEnd - offset;
            const uint32_t validLength = remaining < tileLength
                ? static_cast<uint32_t>(remaining)
                : tileLength;

            CopyInOtherScalar(offset, validLength);
            Compute();
            CopyOut(offset, validLength);
            offset += validLength;
        }
    }

    __aicore__ inline void ProcessGeneralBroadcast()
    {
        // 任意合法广播的正确性保底路径。当前地址生成在 Scalar 上逐元素
        // 进行，功能通用但开销较高，后续应继续拆分行/列等连续 pattern。
        uint64_t offset = blockOffset;
        const uint64_t blockEnd = blockOffset + coreLength;
        while (offset < blockEnd) {
            const uint64_t remaining = blockEnd - offset;
            const uint32_t validLength = remaining < tileLength
                ? static_cast<uint32_t>(remaining)
                : tileLength;

            CopyInGeneralBroadcast(offset, validLength);
            Compute();
            CopyOut(offset, validLength);
            offset += validLength;
        }
    }

    __aicore__ inline void GetCoreRowRange(
        uint64_t &coreRowBegin,
        uint64_t &coreRowEnd)
    {
        // 第一层：只负责 quotient/remainder 核间均分。一个核拿到连续
        // logical row range，且任意两核的行数最多相差一行。
        const uint64_t blockIndex =
            static_cast<uint64_t>(AscendC::GetBlockIdx());
        const uint64_t blockCount =
            static_cast<uint64_t>(AscendC::GetBlockNum());
        const uint64_t rowsPerBlock = innerRunRowCount / blockCount;
        const uint64_t extraRows = innerRunRowCount % blockCount;
        coreRowBegin =
            blockIndex * rowsPerBlock +
            (blockIndex < extraRows ? blockIndex : extraRows);
        const uint64_t coreRows =
            rowsPerBlock + static_cast<uint64_t>(blockIndex < extraRows);
        coreRowEnd = coreRowBegin + coreRows;
    }

    __aicore__ inline uint64_t GetPeriodChunkRowCount(
        uint64_t rowBegin,
        uint64_t rowEnd)
    {
        // 第二层：chunk 不能跨 period。跨界后高维坐标发生进位，必须为
        // 新 chunk 重新计算两侧 ND 基址。
        const uint64_t rowInPeriod =
            rowBegin % innerRunPeriodRowCount;
        const uint64_t rowsUntilPeriodEnd =
            innerRunPeriodRowCount - rowInPeriod;
        const uint64_t remainingCoreRows = rowEnd - rowBegin;
        return remainingCoreRows < rowsUntilPeriodEnd
            ? remainingCoreRows
            : rowsUntilPeriodEnd;
    }

    __aicore__ inline void ProcessInnerRunBroadcast()
    {
        uint64_t coreRowBegin = 0;
        uint64_t coreRowEnd = 0;
        GetCoreRowRange(coreRowBegin, coreRowEnd);

        while (coreRowBegin < coreRowEnd) {
            const uint64_t periodChunkRowCount =
                GetPeriodChunkRowCount(coreRowBegin, coreRowEnd);
            ProcessInnerRunPeriodChunk(
                coreRowBegin, periodChunkRowCount);
            coreRowBegin += periodChunkRowCount;
        }
    }

    __aicore__ inline void ProcessInnerRunPeriodChunk(
        uint64_t periodChunkRowBegin,
        uint64_t periodChunkRowCount)
    {
        // chunk 左上角只做一次 ND 寻址；segment 内后续行通过
        // self/otherPeriodRowStep 递增，step=0 时允许复用输入 UB。
        const uint64_t periodChunkOutputOffset =
            periodChunkRowBegin * innerRunLength;
        const uint64_t periodChunkSelfBase =
            GetBroadcastOffset(periodChunkOutputOffset, selfStride);
        const uint64_t periodChunkOtherBase =
            GetBroadcastOffset(periodChunkOutputOffset, otherStride);

        for (uint32_t segmentIndex = 0;
             segmentIndex < innerRunSegmentCount;
             ++segmentIndex) {
            ProcessInnerRunSegment(
                periodChunkSelfBase,
                periodChunkOtherBase,
                periodChunkOutputOffset,
                periodChunkRowCount,
                segmentIndex);
        }
    }

    __aicore__ inline void ProcessInnerRunSegment(
        uint64_t groupSelfBase,
        uint64_t groupOtherBase,
        uint64_t groupOutputOffset,
        uint64_t rowCount,
        uint32_t segmentIndex)
    {
        const uint64_t segmentOffset =
            static_cast<uint64_t>(segmentIndex) * tileLength;
        const uint64_t remainingInRun = innerRunLength - segmentOffset;
        const uint32_t validLength = remainingInRun < tileLength
            ? static_cast<uint32_t>(remainingInRun)
            : tileLength;
        uint64_t selfRunBase = groupSelfBase;
        uint64_t otherRunBase = groupOtherBase;
        const uint64_t segmentOutputOffset =
            groupOutputOffset + segmentOffset;

        using Policy = ComparePolicy<T>;
        if constexpr (Policy::USE_COMPARE_SCALAR) {
            // FP16/FP32 的 scalar-contiguous 组合不再把标量 Duplicate
            // 到输入 UB，也不再为标量侧执行队列生命周期。连续侧仍用
            // TQue 表达 MTE2 -> Vector 依赖；CompareScalar 直接消费标量。
            if (selfInnerRunMode == INNER_RUN_SCALAR &&
                otherInnerRunMode == INNER_RUN_CONTIGUOUS) {
                ProcessSelfScalarInnerRunSegment(
                    selfRunBase,
                    otherRunBase,
                    segmentOutputOffset,
                    rowCount,
                    segmentOffset,
                    validLength);
                return;
            }
            if (selfInnerRunMode == INNER_RUN_CONTIGUOUS &&
                otherInnerRunMode == INNER_RUN_SCALAR) {
                ProcessOtherScalarInnerRunSegment(
                    selfRunBase,
                    otherRunBase,
                    segmentOutputOffset,
                    rowCount,
                    segmentOffset,
                    validLength);
                return;
            }
        }

        ProcessMaterializedInnerRunSegment(
            selfRunBase,
            otherRunBase,
            segmentOutputOffset,
            rowCount,
            segmentOffset,
            validLength);
    }

    __aicore__ inline void ProcessMaterializedInnerRunSegment(
        uint64_t selfRunBase,
        uint64_t otherRunBase,
        uint64_t segmentOutputOffset,
        uint64_t rowCount,
        uint64_t segmentOffset,
        uint32_t validLength)
    {
        // 第三层：只选择 segment 的输入复用策略，不再参与核分工或
        // period 切分。两侧都不复用时退回稳定的逐行队列路径。
        if (selfPeriodRowStep == 0 && rowCount > 1) {
            ProcessReusedSelfInnerRunSegment(
                selfRunBase,
                otherRunBase,
                segmentOutputOffset,
                rowCount,
                segmentOffset,
                validLength);
            return;
        }
        if (otherPeriodRowStep == 0 && rowCount > 1) {
            ProcessReusedOtherInnerRunSegment(
                selfRunBase,
                otherRunBase,
                segmentOutputOffset,
                rowCount,
                segmentOffset,
                validLength);
            return;
        }
        ProcessPerRowInnerRunSegment(
            selfRunBase,
            otherRunBase,
            segmentOutputOffset,
            rowCount,
            segmentOffset,
            validLength);
    }

    __aicore__ inline void ProcessReusedSelfInnerRunSegment(
        uint64_t selfRunBase,
        uint64_t otherRunBase,
        uint64_t segmentOutputOffset,
        uint64_t rowCount,
        uint64_t segmentOffset,
        uint32_t validLength)
    {
        if constexpr (SelfQueueDepth == SINGLE_BUFFER &&
                      OtherQueueDepth == DOUBLE_BUFFER &&
                      OutputQueueDepth == DOUBLE_BUFFER) {
            ProcessPipelinedReusedSelfInnerRunSegment(
                selfRunBase,
                otherRunBase,
                segmentOutputOffset,
                rowCount,
                segmentOffset,
                validLength);
            return;
        }

        AscendC::LocalTensor<T> selfProduced =
            AllocSelfInnerRunInput(
                selfRunBase,
                segmentOffset,
                validLength,
                selfInnerRunMode);
        selfQueue.EnQue(selfProduced);
        AscendC::LocalTensor<T> selfLocal = selfQueue.template DeQue<T>();
        uint64_t rowOtherBase = otherRunBase;
        uint64_t rowOutputOffset = segmentOutputOffset;
        for (uint64_t row = 0; row < rowCount; ++row) {
            AscendC::LocalTensor<T> otherProduced =
                AllocOtherInnerRunInput(
                    rowOtherBase,
                    segmentOffset,
                    validLength,
                    otherInnerRunMode);
            otherQueue.EnQue(otherProduced);
            AscendC::LocalTensor<T> otherLocal =
                otherQueue.template DeQue<T>();
            ComputeInnerRunRow(
                selfLocal,
                otherLocal,
                rowOutputOffset,
                validLength);
            otherQueue.FreeTensor(otherLocal);
            rowOtherBase += otherPeriodRowStep;
            rowOutputOffset += innerRunLength;
        }
        selfQueue.FreeTensor(selfLocal);
    }

    __aicore__ inline void ProcessReusedOtherInnerRunSegment(
        uint64_t selfRunBase,
        uint64_t otherRunBase,
        uint64_t segmentOutputOffset,
        uint64_t rowCount,
        uint64_t segmentOffset,
        uint32_t validLength)
    {
        if constexpr (SelfQueueDepth == DOUBLE_BUFFER &&
                      OtherQueueDepth == SINGLE_BUFFER &&
                      OutputQueueDepth == DOUBLE_BUFFER) {
            ProcessPipelinedReusedOtherInnerRunSegment(
                selfRunBase,
                otherRunBase,
                segmentOutputOffset,
                rowCount,
                segmentOffset,
                validLength);
            return;
        }

        AscendC::LocalTensor<T> otherProduced =
            AllocOtherInnerRunInput(
                otherRunBase,
                segmentOffset,
                validLength,
                otherInnerRunMode);
        otherQueue.EnQue(otherProduced);
        AscendC::LocalTensor<T> otherLocal = otherQueue.template DeQue<T>();
        uint64_t rowSelfBase = selfRunBase;
        uint64_t rowOutputOffset = segmentOutputOffset;
        for (uint64_t row = 0; row < rowCount; ++row) {
            AscendC::LocalTensor<T> selfProduced =
                AllocSelfInnerRunInput(
                    rowSelfBase,
                    segmentOffset,
                    validLength,
                    selfInnerRunMode);
            selfQueue.EnQue(selfProduced);
            AscendC::LocalTensor<T> selfLocal =
                selfQueue.template DeQue<T>();
            ComputeInnerRunRow(
                selfLocal,
                otherLocal,
                rowOutputOffset,
                validLength);
            selfQueue.FreeTensor(selfLocal);
            rowSelfBase += selfPeriodRowStep;
            rowOutputOffset += innerRunLength;
        }
        otherQueue.FreeTensor(otherLocal);
    }

    __aicore__ inline void ProcessPipelinedReusedSelfInnerRunSegment(
        uint64_t selfRunBase,
        uint64_t otherRunBase,
        uint64_t segmentOutputOffset,
        uint64_t rowCount,
        uint64_t segmentOffset,
        uint32_t validLength)
    {
        // key 10：self 只搬一次并常驻单 slot；other/output 使用 ping-pong
        // slot。先预取 row 0，steady state 在计算当前行前发出下一行 MTE2，
        // 而上一行 MTE3 可继续消费另一个 VECOUT slot。
        AscendC::LocalTensor<T> selfProduced =
            AllocSelfInnerRunInput(
                selfRunBase,
                segmentOffset,
                validLength,
                selfInnerRunMode);
        selfQueue.EnQue(selfProduced);
        AscendC::LocalTensor<T> selfLocal = selfQueue.template DeQue<T>();

        AscendC::LocalTensor<T> firstOtherProduced =
            AllocOtherInnerRunInput(
                otherRunBase,
                segmentOffset,
                validLength,
                otherInnerRunMode);
        otherQueue.EnQue(firstOtherProduced);
        otherRunBase += otherPeriodRowStep;

        const uint32_t computeLength = AlignUp(
            validLength, ComputeAlignmentElements<T>());
        uint64_t outputOffset = segmentOutputOffset;
        for (uint64_t row = 0; row < rowCount; ++row) {
            if (row + 1 < rowCount) {
                AscendC::LocalTensor<T> nextOtherProduced =
                    AllocOtherInnerRunInput(
                        otherRunBase,
                        segmentOffset,
                        validLength,
                        otherInnerRunMode);
                otherQueue.EnQue(nextOtherProduced);
                otherRunBase += otherPeriodRowStep;
            }

            AscendC::LocalTensor<T> otherLocal = otherQueue.template DeQue<T>();
            ComputeLoadedInputs(
                selfLocal, otherLocal, computeLength);
            otherQueue.FreeTensor(otherLocal);
            CopyOut(outputOffset, validLength);
            outputOffset += innerRunLength;
        }
        selfQueue.FreeTensor(selfLocal);
    }

    __aicore__ inline void ProcessPipelinedReusedOtherInnerRunSegment(
        uint64_t selfRunBase,
        uint64_t otherRunBase,
        uint64_t segmentOutputOffset,
        uint64_t rowCount,
        uint64_t segmentOffset,
        uint32_t validLength)
    {
        // key 11：与 key 10 对称，other 常驻，self/output 双缓冲。
        AscendC::LocalTensor<T> otherProduced =
            AllocOtherInnerRunInput(
                otherRunBase,
                segmentOffset,
                validLength,
                otherInnerRunMode);
        otherQueue.EnQue(otherProduced);
        AscendC::LocalTensor<T> otherLocal = otherQueue.template DeQue<T>();

        AscendC::LocalTensor<T> firstSelfProduced =
            AllocSelfInnerRunInput(
                selfRunBase,
                segmentOffset,
                validLength,
                selfInnerRunMode);
        selfQueue.EnQue(firstSelfProduced);
        selfRunBase += selfPeriodRowStep;

        const uint32_t computeLength = AlignUp(
            validLength, ComputeAlignmentElements<T>());
        uint64_t outputOffset = segmentOutputOffset;
        for (uint64_t row = 0; row < rowCount; ++row) {
            if (row + 1 < rowCount) {
                AscendC::LocalTensor<T> nextSelfProduced =
                    AllocSelfInnerRunInput(
                        selfRunBase,
                        segmentOffset,
                        validLength,
                        selfInnerRunMode);
                selfQueue.EnQue(nextSelfProduced);
                selfRunBase += selfPeriodRowStep;
            }

            AscendC::LocalTensor<T> selfLocal = selfQueue.template DeQue<T>();
            ComputeLoadedInputs(
                selfLocal, otherLocal, computeLength);
            selfQueue.FreeTensor(selfLocal);
            CopyOut(outputOffset, validLength);
            outputOffset += innerRunLength;
        }
        otherQueue.FreeTensor(otherLocal);
    }

    __aicore__ inline void ProcessPerRowInnerRunSegment(
        uint64_t selfRunBase,
        uint64_t otherRunBase,
        uint64_t segmentOutputOffset,
        uint64_t rowCount,
        uint64_t segmentOffset,
        uint32_t validLength)
    {
        uint64_t rowOutputOffset = segmentOutputOffset;
        for (uint64_t row = 0; row < rowCount; ++row) {
            AscendC::LocalTensor<T> selfProduced =
                AllocSelfInnerRunInput(
                    selfRunBase,
                    segmentOffset,
                    validLength,
                    selfInnerRunMode);
            AscendC::LocalTensor<T> otherProduced =
                AllocOtherInnerRunInput(
                    otherRunBase,
                    segmentOffset,
                    validLength,
                    otherInnerRunMode);
            selfQueue.EnQue(selfProduced);
            otherQueue.EnQue(otherProduced);
            AscendC::LocalTensor<T> selfLocal = selfQueue.template DeQue<T>();
            AscendC::LocalTensor<T> otherLocal = otherQueue.template DeQue<T>();
            ComputeInnerRunRow(
                selfLocal,
                otherLocal,
                rowOutputOffset,
                validLength);
            selfQueue.FreeTensor(selfLocal);
            otherQueue.FreeTensor(otherLocal);
            selfRunBase += selfPeriodRowStep;
            otherRunBase += otherPeriodRowStep;
            rowOutputOffset += innerRunLength;
        }
    }

    __aicore__ inline void ProcessSelfFlatRepeat()
    {
        // self 是可整块周期重复的连续 tensor，other 与输出等长且连续。
        uint64_t offset = blockOffset;
        const uint64_t blockEnd = blockOffset + coreLength;
        while (offset < blockEnd) {
            const uint64_t remaining = blockEnd - offset;
            const uint32_t validLength = remaining < tileLength
                ? static_cast<uint32_t>(remaining)
                : tileLength;

            CopyInSelfFlatRepeat(offset, validLength);
            Compute();
            CopyOut(offset, validLength);
            offset += validLength;
        }
    }

    __aicore__ inline void ProcessOtherFlatRepeat()
    {
        // other 是可整块周期重复的连续 tensor，self 与输出等长且连续。
        uint64_t offset = blockOffset;
        const uint64_t blockEnd = blockOffset + coreLength;
        while (offset < blockEnd) {
            const uint64_t remaining = blockEnd - offset;
            const uint32_t validLength = remaining < tileLength
                ? static_cast<uint32_t>(remaining)
                : tileLength;

            CopyInOtherFlatRepeat(offset, validLength);
            Compute();
            CopyOut(offset, validLength);
            offset += validLength;
        }
    }

    __aicore__ inline void ProcessSelfUnalignedRepeat()
    {
        // self 的完整连续块会周期重复，但周期字节数不是 32B 的整数倍。
        // 每轮在周期边界前停下，并始终从 LocalTensor[0] 搬入，避免把下一
        // 段写到未对齐的 UB 地址；other 仍按输出 offset 连续搬运。
        uint64_t offset = blockOffset;
        const uint64_t blockEnd = blockOffset + coreLength;
        while (offset < blockEnd) {
            const uint64_t sourceOffset = offset % selfLength;
            const uint64_t remainingInPeriod = selfLength - sourceOffset;
            const uint64_t remainingInBlock = blockEnd - offset;
            uint64_t valid = remainingInBlock < remainingInPeriod
                ? remainingInBlock
                : remainingInPeriod;
            if (valid > tileLength) {
                valid = tileLength;
            }
            const uint32_t validLength = static_cast<uint32_t>(valid);

            CopyInSelfUnalignedRepeat(offset, sourceOffset, validLength);
            Compute();
            CopyOut(offset, validLength);
            offset += validLength;
        }
    }

    __aicore__ inline void ProcessOtherUnalignedRepeat()
    {
        // 与上一条对称：self 连续，other 按非对齐周期分段；两个输入都
        // 搬到各自队列 tensor 的对齐起点，再由 Vector 统一计算。
        uint64_t offset = blockOffset;
        const uint64_t blockEnd = blockOffset + coreLength;
        while (offset < blockEnd) {
            const uint64_t sourceOffset = offset % otherLength;
            const uint64_t remainingInPeriod = otherLength - sourceOffset;
            const uint64_t remainingInBlock = blockEnd - offset;
            uint64_t valid = remainingInBlock < remainingInPeriod
                ? remainingInBlock
                : remainingInPeriod;
            if (valid > tileLength) {
                valid = tileLength;
            }
            const uint32_t validLength = static_cast<uint32_t>(valid);

            CopyInOtherUnalignedRepeat(offset, sourceOffset, validLength);
            Compute();
            CopyOut(offset, validLength);
            offset += validLength;
        }
    }

private:
    __aicore__ inline void FillBroadcastScalar(
        AscendC::LocalTensor<T> destination,
        T value)
    {
        using Policy = ComparePolicy<T>;
        if constexpr (Policy::USE_SCALAR_FILL) {
            // int8_t 不在 Duplicate 的支持列表中。这里填满 tileLength，
            // 包括 Vector 对齐补位；CopyOut 仍只写 validLength 个结果。
            for (uint32_t i = 0; i < tileLength; ++i) {
                destination.SetValue(i, value);
            }
        } else {
            AscendC::Duplicate(destination, value, tileLength);
        }
    }

    __aicore__ inline void CopyInAlignedOneTile()
    {
        // AllocTensor 从队列池取得 UB tensor；EnQue 表示 MTE2 已生产完成，
        // 后续 Compute 通过 DeQue 消费。TQue 会表达所需的流水依赖。
        AscendC::LocalTensor<T> selfLocal = selfQueue.template AllocTensor<T>();
        AscendC::LocalTensor<T> otherLocal = otherQueue.template AllocTensor<T>();

        AscendC::DataCopy(selfLocal, selfGm[blockOffset], tileLength);
        AscendC::DataCopy(otherLocal, otherGm[blockOffset], tileLength);

        selfQueue.EnQue(selfLocal);
        otherQueue.EnQue(otherLocal);
    }

    __aicore__ inline void CopyIn(uint64_t offset, uint32_t validLength)
    {
        AscendC::LocalTensor<T> selfLocal = selfQueue.template AllocTensor<T>();
        AscendC::LocalTensor<T> otherLocal = otherQueue.template AllocTensor<T>();

        AscendC::DataCopyExtParams copyParams{
            1,
            // blockLen 的单位是字节，而 offset/validLength 的单位是元素。
            validLength * static_cast<uint32_t>(sizeof(T)),
            0,
            0,
            0,
        };
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        // 尾 tile 只读取 validLength 对应的 GM 字节，不越过逻辑 tensor；
        // UB 本身已经按 tileLength 分配并满足 Vector 对齐。
        AscendC::DataCopyPad(selfLocal, selfGm[offset], copyParams, padParams);
        AscendC::DataCopyPad(otherLocal, otherGm[offset], copyParams, padParams);

        selfQueue.EnQue(selfLocal);
        otherQueue.EnQue(otherLocal);
    }

    __aicore__ inline void CopyInSelfScalar(
        uint64_t offset,
        uint32_t validLength)
    {
        AscendC::LocalTensor<T> selfLocal = selfQueue.template AllocTensor<T>();
        AscendC::LocalTensor<T> otherLocal = otherQueue.template AllocTensor<T>();

        // Scalar 值只从 GM 读取一次。常规类型由 Vector Duplicate 展开，
        // int8_t 则由 FillBroadcastScalar 的精确保底路径填充。
        FillBroadcastScalar(selfLocal, selfGm.GetValue(0));
        AscendC::DataCopyExtParams copyParams{
            1,
            validLength * static_cast<uint32_t>(sizeof(T)),
            0,
            0,
            0,
        };
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        AscendC::DataCopyPad(otherLocal, otherGm[offset], copyParams, padParams);

        selfQueue.EnQue(selfLocal);
        otherQueue.EnQue(otherLocal);
    }

    __aicore__ inline void CopyInOtherScalar(
        uint64_t offset,
        uint32_t validLength)
    {
        AscendC::LocalTensor<T> selfLocal = selfQueue.template AllocTensor<T>();
        AscendC::LocalTensor<T> otherLocal = otherQueue.template AllocTensor<T>();

        AscendC::DataCopyExtParams copyParams{
            1,
            validLength * static_cast<uint32_t>(sizeof(T)),
            0,
            0,
            0,
        };
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        AscendC::DataCopyPad(selfLocal, selfGm[offset], copyParams, padParams);
        FillBroadcastScalar(otherLocal, otherGm.GetValue(0));

        selfQueue.EnQue(selfLocal);
        otherQueue.EnQue(otherLocal);
    }

    __aicore__ inline void CopyFlatRepeat(
        AscendC::LocalTensor<T> destination,
        AscendC::GlobalTensor<T> source,
        uint64_t outputOffset,
        uint32_t validLength,
        uint64_t period)
    {
        // outputOffset 可能从周期块中间开始，因此先用取模得到 sourceOffset，
        // 每次最多搬到当前 period 末尾，再从 source[0] 继续。
        uint32_t localOffset = 0;
        while (localOffset < validLength) {
            const uint64_t sourceOffset =
                (outputOffset + localOffset) % period;
            const uint64_t remainingInPeriod = period - sourceOffset;
            const uint32_t remaining = validLength - localOffset;
            const uint32_t copyLength = remainingInPeriod < remaining
                ? static_cast<uint32_t>(remainingInPeriod)
                : remaining;
            AscendC::DataCopyExtParams copyParams{
                1,
                copyLength * static_cast<uint32_t>(sizeof(T)),
                0,
                0,
                0,
            };
            AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
            AscendC::DataCopyPad(
                destination[localOffset],
                source[sourceOffset],
                copyParams,
                padParams);
            localOffset += copyLength;
        }
    }

    __aicore__ inline void CopyInSelfFlatRepeat(
        uint64_t offset,
        uint32_t validLength)
    {
        AscendC::LocalTensor<T> selfLocal = selfQueue.template AllocTensor<T>();
        AscendC::LocalTensor<T> otherLocal = otherQueue.template AllocTensor<T>();

        CopyFlatRepeat(selfLocal, selfGm, offset, validLength, selfLength);
        AscendC::DataCopyExtParams copyParams{
            1,
            validLength * static_cast<uint32_t>(sizeof(T)),
            0,
            0,
            0,
        };
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        AscendC::DataCopyPad(otherLocal, otherGm[offset], copyParams, padParams);

        selfQueue.EnQue(selfLocal);
        otherQueue.EnQue(otherLocal);
    }

    __aicore__ inline void CopyInOtherFlatRepeat(
        uint64_t offset,
        uint32_t validLength)
    {
        AscendC::LocalTensor<T> selfLocal = selfQueue.template AllocTensor<T>();
        AscendC::LocalTensor<T> otherLocal = otherQueue.template AllocTensor<T>();

        AscendC::DataCopyExtParams copyParams{
            1,
            validLength * static_cast<uint32_t>(sizeof(T)),
            0,
            0,
            0,
        };
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        AscendC::DataCopyPad(selfLocal, selfGm[offset], copyParams, padParams);
        CopyFlatRepeat(otherLocal, otherGm, offset, validLength, otherLength);

        selfQueue.EnQue(selfLocal);
        otherQueue.EnQue(otherLocal);
    }

    __aicore__ inline void CopyInSelfUnalignedRepeat(
        uint64_t outputOffset,
        uint64_t sourceOffset,
        uint32_t validLength)
    {
        AscendC::LocalTensor<T> selfLocal = selfQueue.template AllocTensor<T>();
        AscendC::LocalTensor<T> otherLocal = otherQueue.template AllocTensor<T>();

        AscendC::DataCopyExtParams copyParams{
            1,
            validLength * static_cast<uint32_t>(sizeof(T)),
            0,
            0,
            0,
        };
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        AscendC::DataCopyPad(
            selfLocal, selfGm[sourceOffset], copyParams, padParams);
        AscendC::DataCopyPad(
            otherLocal, otherGm[outputOffset], copyParams, padParams);

        selfQueue.EnQue(selfLocal);
        otherQueue.EnQue(otherLocal);
    }

    __aicore__ inline void CopyInOtherUnalignedRepeat(
        uint64_t outputOffset,
        uint64_t sourceOffset,
        uint32_t validLength)
    {
        AscendC::LocalTensor<T> selfLocal = selfQueue.template AllocTensor<T>();
        AscendC::LocalTensor<T> otherLocal = otherQueue.template AllocTensor<T>();

        AscendC::DataCopyExtParams copyParams{
            1,
            validLength * static_cast<uint32_t>(sizeof(T)),
            0,
            0,
            0,
        };
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        AscendC::DataCopyPad(
            selfLocal, selfGm[outputOffset], copyParams, padParams);
        AscendC::DataCopyPad(
            otherLocal, otherGm[sourceOffset], copyParams, padParams);

        selfQueue.EnQue(selfLocal);
        otherQueue.EnQue(otherLocal);
    }

    __aicore__ inline uint64_t GetBroadcastOffset(
        uint64_t outputOffset,
        const uint64_t *inputStride) const
    {
        // 将扁平输出下标反解为各维坐标，再与输入 stride 做点积。
        // 广播轴 stride=0，因此该轴坐标不会改变输入地址。
        uint64_t inputOffset = 0;
        for (uint32_t dimension = rank; dimension > 0; --dimension) {
            const uint32_t index = dimension - 1;
            const uint64_t coordinate = outputOffset % outputShape[index];
            outputOffset /= outputShape[index];
            inputOffset += coordinate * inputStride[index];
        }
        return inputOffset;
    }

    __aicore__ inline void CopyInGeneralBroadcast(
        uint64_t offset,
        uint32_t validLength)
    {
        AscendC::LocalTensor<T> selfLocal = selfQueue.template AllocTensor<T>();
        AscendC::LocalTensor<T> otherLocal = otherQueue.template AllocTensor<T>();

        for (uint32_t i = 0; i < tileLength; ++i) {
            if (i < validLength) {
                // 正确性优先实现：每个输出元素分别计算 self/other 的 GM
                // 地址。这里的多维除法、取模和 GetValue 是主要 Scalar 热点。
                const uint64_t outputOffset = offset + i;
                selfLocal.SetValue(
                    i,
                    selfGm.GetValue(GetBroadcastOffset(outputOffset, selfStride)));
                otherLocal.SetValue(
                    i,
                    otherGm.GetValue(GetBroadcastOffset(outputOffset, otherStride)));
            } else {
                // 对齐补出的 UB 尾部填 0，保证 Vector 阶段不会读取未初始化值；
                // CopyOut 只写 validLength，因此这些补位不会落入 GM 输出。
                selfLocal.SetValue(i, static_cast<T>(0));
                otherLocal.SetValue(i, static_cast<T>(0));
            }
        }

        selfQueue.EnQue(selfLocal);
        otherQueue.EnQue(otherLocal);
    }

    __aicore__ inline void LoadInnerRunInput(
        AscendC::LocalTensor<T> local,
        AscendC::GlobalTensor<T> &inputGm,
        uint64_t runBase,
        uint64_t segmentOffset,
        uint32_t validLength,
        uint32_t mode)
    {
        AscendC::DataCopyExtParams copyParams{
            1,
            validLength * static_cast<uint32_t>(sizeof(T)),
            0,
            0,
            0,
        };
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};

        if (mode == INNER_RUN_CONTIGUOUS) {
            AscendC::DataCopyPad(
                local,
                inputGm[runBase + segmentOffset],
                copyParams,
                padParams);
        } else {
            FillBroadcastScalar(local, inputGm.GetValue(runBase));
        }
    }

    __aicore__ inline AscendC::LocalTensor<T> AllocSelfInnerRunInput(
        uint64_t runBase,
        uint64_t segmentOffset,
        uint32_t validLength,
        uint32_t mode)
    {
        AscendC::LocalTensor<T> local = selfQueue.template AllocTensor<T>();
        LoadInnerRunInput(
            local, selfGm, runBase, segmentOffset, validLength, mode);
        return local;
    }

    __aicore__ inline AscendC::LocalTensor<T> AllocOtherInnerRunInput(
        uint64_t runBase,
        uint64_t segmentOffset,
        uint32_t validLength,
        uint32_t mode)
    {
        AscendC::LocalTensor<T> local = otherQueue.template AllocTensor<T>();
        LoadInnerRunInput(
            local, otherGm, runBase, segmentOffset, validLength, mode);
        return local;
    }

    __aicore__ inline void ProcessSelfScalarInnerRunSegment(
        uint64_t selfRunBase,
        uint64_t otherRunBase,
        uint64_t outputOffset,
        uint64_t rowCount,
        uint64_t segmentOffset,
        uint32_t validLength)
    {
        const uint32_t computeLength = AlignUp(
            validLength, ComputeAlignmentElements<T>());

        if (TILING_KEY_IS(12) && CanUseBatchedMte3FastPath(validLength)) {
            ProcessVaryingScalarRowBatches<true>(
                selfRunBase,
                otherRunBase,
                outputOffset,
                rowCount,
                segmentOffset,
                validLength,
                computeLength);
            return;
        }

        // other 在外层行轴也广播时，一个连续 LocalTensor 可供整个 row
        // tile 复用；否则每行只更新 other 地址并重新搬入连续输入。
        if (otherPeriodRowStep == 0 && rowCount > 1) {
            AscendC::LocalTensor<T> otherProduced =
                AllocOtherInnerRunInput(
                    otherRunBase,
                    segmentOffset,
                    validLength,
                    INNER_RUN_CONTIGUOUS);
            otherQueue.EnQue(otherProduced);
            AscendC::LocalTensor<T> otherLocal = otherQueue.template DeQue<T>();
            // 实验性二维 MTE3 是显式 fast path；任何条件不满足都立即
            // 落回下面逐行 CopyOut 的稳定路径。
            if (CanUseBatchedMte3FastPath(validLength)) {
                ProcessBatchedMte3ScalarRows<true>(
                    otherLocal,
                    selfRunBase,
                    outputOffset,
                    rowCount,
                    selfPeriodRowStep,
                    computeLength);
                otherQueue.FreeTensor(otherLocal);
                return;
            }
            for (uint64_t row = 0; row < rowCount; ++row) {
                const T selfScalar = selfGm.GetValue(selfRunBase);
                ComputeLoadedScalar<true>(
                    otherLocal,
                    selfScalar,
                    computeLength);
                CopyOut(outputOffset, validLength);
                selfRunBase += selfPeriodRowStep;
                outputOffset += innerRunLength;
            }
            otherQueue.FreeTensor(otherLocal);
            return;
        }

        for (uint64_t row = 0; row < rowCount; ++row) {
            AscendC::LocalTensor<T> otherProduced =
                AllocOtherInnerRunInput(
                    otherRunBase,
                    segmentOffset,
                    validLength,
                    INNER_RUN_CONTIGUOUS);
            otherQueue.EnQue(otherProduced);
            AscendC::LocalTensor<T> otherLocal = otherQueue.template DeQue<T>();
            const T selfScalar = selfGm.GetValue(selfRunBase);
            ComputeLoadedScalar<true>(
                otherLocal,
                selfScalar,
                computeLength);
            CopyOut(outputOffset, validLength);
            otherQueue.FreeTensor(otherLocal);
            selfRunBase += selfPeriodRowStep;
            otherRunBase += otherPeriodRowStep;
            outputOffset += innerRunLength;
        }
    }

    __aicore__ inline void ProcessOtherScalarInnerRunSegment(
        uint64_t selfRunBase,
        uint64_t otherRunBase,
        uint64_t outputOffset,
        uint64_t rowCount,
        uint64_t segmentOffset,
        uint32_t validLength)
    {
        const uint32_t computeLength = AlignUp(
            validLength, ComputeAlignmentElements<T>());

        if (TILING_KEY_IS(13) && CanUseBatchedMte3FastPath(validLength)) {
            ProcessVaryingScalarRowBatches<false>(
                selfRunBase,
                otherRunBase,
                outputOffset,
                rowCount,
                segmentOffset,
                validLength,
                computeLength);
            return;
        }

        if (selfPeriodRowStep == 0 && rowCount > 1) {
            AscendC::LocalTensor<T> selfProduced =
                AllocSelfInnerRunInput(
                    selfRunBase,
                    segmentOffset,
                    validLength,
                    INNER_RUN_CONTIGUOUS);
            selfQueue.EnQue(selfProduced);
            AscendC::LocalTensor<T> selfLocal = selfQueue.template DeQue<T>();
            if (CanUseBatchedMte3FastPath(validLength)) {
                ProcessBatchedMte3ScalarRows<false>(
                    selfLocal,
                    otherRunBase,
                    outputOffset,
                    rowCount,
                    otherPeriodRowStep,
                    computeLength);
                selfQueue.FreeTensor(selfLocal);
                return;
            }
            for (uint64_t row = 0; row < rowCount; ++row) {
                const T otherScalar = otherGm.GetValue(otherRunBase);
                ComputeLoadedScalar<false>(
                    selfLocal,
                    otherScalar,
                    computeLength);
                CopyOut(outputOffset, validLength);
                otherRunBase += otherPeriodRowStep;
                outputOffset += innerRunLength;
            }
            selfQueue.FreeTensor(selfLocal);
            return;
        }

        for (uint64_t row = 0; row < rowCount; ++row) {
            AscendC::LocalTensor<T> selfProduced =
                AllocSelfInnerRunInput(
                    selfRunBase,
                    segmentOffset,
                    validLength,
                    INNER_RUN_CONTIGUOUS);
            selfQueue.EnQue(selfProduced);
            AscendC::LocalTensor<T> selfLocal = selfQueue.template DeQue<T>();
            const T otherScalar = otherGm.GetValue(otherRunBase);
            ComputeLoadedScalar<false>(
                selfLocal,
                otherScalar,
                computeLength);
            CopyOut(outputOffset, validLength);
            selfQueue.FreeTensor(selfLocal);
            selfRunBase += selfPeriodRowStep;
            otherRunBase += otherPeriodRowStep;
            outputOffset += innerRunLength;
        }
    }

    __aicore__ inline void ComputeInnerRunRow(
        AscendC::LocalTensor<T> selfLocal,
        AscendC::LocalTensor<T> otherLocal,
        uint64_t outputOffset,
        uint32_t validLength)
    {
        // Vector count 接口按 256B 对齐，但最后一个 segment 不必继续计算
        // 整个 UB tile。比如 FP16 的 3000 个有效元素只计算 3072 个，
        // 而不是旧路径中的 8192 个。
        const uint32_t computeLength = AlignUp(
            validLength, ComputeAlignmentElements<T>());
        ComputeLoadedInputs(selfLocal, otherLocal, computeLength);
        CopyOut(outputOffset, validLength);
    }

    __aicore__ inline void Compute()
    {
        AscendC::LocalTensor<T> selfLocal = selfQueue.template DeQue<T>();
        AscendC::LocalTensor<T> otherLocal = otherQueue.template DeQue<T>();
        ComputeLoadedInputs(selfLocal, otherLocal, tileLength);
        // 输入 LocalTensor 已消费完毕，必须与 AllocTensor 成对释放，才能
        // 让下一 tile 重新使用队列对应的 UB 槽位。
        selfQueue.FreeTensor(selfLocal);
        otherQueue.FreeTensor(otherLocal);
    }

    __aicore__ inline void ComputeLoadedInputs(
        AscendC::LocalTensor<T> selfLocal,
        AscendC::LocalTensor<T> otherLocal,
        uint32_t computeLength)
    {
        using Policy = ComparePolicy<T>;
        using ComputeType = typename Policy::ComputeType;

        AscendC::LocalTensor<uint8_t> outputLocal =
            outputQueue.template AllocTensor<uint8_t>();

        if constexpr (Policy::USE_EXACT_INT32_VECTOR) {
            ComputeExactInt32Vector(
                selfLocal, otherLocal, outputLocal, computeLength);
        } else if constexpr (Policy::USE_EXACT_SCALAR) {
            // int32 精确保底：直接比较原始 int32，避免 FP32 转换造成误判。
            for (uint32_t i = 0; i < computeLength; ++i) {
                outputLocal.SetValue(
                    i,
                    static_cast<uint8_t>(
                        selfLocal.GetValue(i) > otherLocal.GetValue(i)));
            }
        } else {
            AscendC::LocalTensor<uint8_t> maskLocal = maskBuffer.Get<uint8_t>();

            // 910B 的 count 接口要求计算区满足 256B 对齐。Host 已按输入
            // 类型对齐 tileLength；BF16/INT8 转换后的计算区也保持 256B 倍数。
            if constexpr (Policy::NEED_CAST) {
                // BF16 -> FP32、INT8 -> FP16 后进入硬件支持的 GT Compare。
                AscendC::LocalTensor<ComputeType> selfCompute =
                    selfComputeBuffer.Get<ComputeType>();
                AscendC::LocalTensor<ComputeType> otherCompute =
                    otherComputeBuffer.Get<ComputeType>();
                AscendC::Cast(
                    selfCompute,
                    selfLocal,
                    AscendC::RoundMode::CAST_NONE,
                    computeLength);
                AscendC::Cast(
                    otherCompute,
                    otherLocal,
                    AscendC::RoundMode::CAST_NONE,
                    computeLength);
                AscendC::Compare(
                    maskLocal,
                    selfCompute,
                    otherCompute,
                    AscendC::CMPMODE::GT,
                    computeLength);
            } else {
                AscendC::Compare(
                    maskLocal,
                    selfLocal,
                    otherLocal,
                    AscendC::CMPMODE::GT,
                    computeLength);
            }

            MaterializeMask(maskLocal, outputLocal, computeLength);
        }

        outputQueue.EnQue(outputLocal);
    }

    template <bool ScalarIsSelf>
    __aicore__ inline void ComputeLoadedScalar(
        AscendC::LocalTensor<T> contiguousLocal,
        T scalar,
        uint32_t computeLength)
    {
        AscendC::LocalTensor<uint8_t> outputLocal =
            outputQueue.template AllocTensor<uint8_t>();
        ComputeLoadedScalarTo<ScalarIsSelf>(
            contiguousLocal, scalar, outputLocal, computeLength);
        outputQueue.EnQue(outputLocal);
    }

    template <bool ScalarIsSelf>
    __aicore__ inline void ComputeLoadedScalarTo(
        AscendC::LocalTensor<T> contiguousLocal,
        T scalar,
        AscendC::LocalTensor<uint8_t> outputLocal,
        uint32_t computeLength)
    {
        AscendC::LocalTensor<uint8_t> maskLocal = maskBuffer.Get<uint8_t>();

        if constexpr (ScalarIsSelf) {
            // selfScalar > otherTensor 等价于 otherTensor < selfScalar。
            AscendC::CompareScalar(
                maskLocal,
                contiguousLocal,
                scalar,
                AscendC::CMPMODE::LT,
                computeLength);
        } else {
            AscendC::CompareScalar(
                maskLocal,
                contiguousLocal,
                scalar,
                AscendC::CMPMODE::GT,
                computeLength);
        }
        MaterializeMask(maskLocal, outputLocal, computeLength);
    }

    __aicore__ inline bool CanUseBatchedMte3FastPath(
        uint32_t validLength)
    {
        // Host 只会为 FP16/FP32、单 segment、可跨行复用连续输入的
        // scalar-contiguous pattern 设置 batchRowCount > 1。Device 再次
        // 检查 segment/长度边界；失败时调用方继续执行逐行 MTE3。
        return innerRunOutputBatchRowCount > 1 &&
            innerRunSegmentCount == 1 && validLength == innerRunLength;
    }

    __aicore__ inline void CopyInScalarRowStrip(
        AscendC::LocalTensor<T> local,
        AscendC::GlobalTensor<T> &inputGm,
        uint64_t inputOffset,
        uint32_t rowCount)
    {
        AscendC::DataCopyExtParams copyParams{
            1,
            rowCount * static_cast<uint32_t>(sizeof(T)),
            0,
            0,
            0,
        };
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        AscendC::DataCopyPad(
            local, inputGm[inputOffset], copyParams, padParams);
    }

    __aicore__ inline void CopyInContiguousRows(
        AscendC::LocalTensor<T> local,
        AscendC::GlobalTensor<T> &inputGm,
        uint64_t inputOffset,
        uint32_t rowCount,
        uint32_t validLength)
    {
        const uint32_t validBytes =
            validLength * static_cast<uint32_t>(sizeof(T));
        const uint32_t paddedRowBytes =
            AlignUp(validBytes, UB_ALIGN_BYTES);
        const uint32_t rowPitchBytes =
            tileLength * static_cast<uint32_t>(sizeof(T));
        const uint32_t destinationGapBlocks =
            (rowPitchBytes - paddedRowBytes) / UB_ALIGN_BYTES;
        AscendC::DataCopyExtParams copyParams{
            static_cast<uint16_t>(rowCount),
            validBytes,
            0,
            destinationGapBlocks,
            0,
        };
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        AscendC::DataCopyPad(
            local, inputGm[inputOffset], copyParams, padParams);
    }

    template <bool ScalarIsSelf>
    __aicore__ inline void ComputeLoadedScalarRowBatch(
        AscendC::LocalTensor<T> scalarLocal,
        AscendC::LocalTensor<T> contiguousLocal,
        uint64_t outputOffset,
        uint32_t rowCount,
        uint32_t validLength,
        uint32_t computeLength)
    {
        AscendC::LocalTensor<uint8_t> outputLocal =
            outputQueue.template AllocTensor<uint8_t>();
        for (uint32_t row = 0; row < rowCount; ++row) {
            ComputeLoadedScalarTo<ScalarIsSelf>(
                contiguousLocal[row * tileLength],
                scalarLocal.GetValue(row),
                outputLocal[row * tileLength],
                computeLength);
        }
        outputQueue.EnQue(outputLocal);
        CopyOutRows(outputOffset, rowCount, validLength);
    }

    template <bool ScalarIsSelf>
    __aicore__ inline void CopyInAndComputeVaryingScalarRowBatch(
        uint64_t selfRunBase,
        uint64_t otherRunBase,
        uint64_t outputOffset,
        uint32_t batchRows,
        uint64_t segmentOffset,
        uint32_t validLength,
        uint32_t computeLength)
    {
        if constexpr (ScalarIsSelf) {
            AscendC::LocalTensor<T> scalarProduced =
                selfQueue.template AllocTensor<T>();
            AscendC::LocalTensor<T> contiguousProduced =
                otherQueue.template AllocTensor<T>();
            CopyInScalarRowStrip(
                scalarProduced, selfGm, selfRunBase, batchRows);
            CopyInContiguousRows(
                contiguousProduced,
                otherGm,
                otherRunBase + segmentOffset,
                batchRows,
                validLength);
            selfQueue.EnQue(scalarProduced);
            otherQueue.EnQue(contiguousProduced);

            AscendC::LocalTensor<T> scalarLocal =
                selfQueue.template DeQue<T>();
            AscendC::LocalTensor<T> contiguousLocal =
                otherQueue.template DeQue<T>();
            ComputeLoadedScalarRowBatch<true>(
                scalarLocal,
                contiguousLocal,
                outputOffset,
                batchRows,
                validLength,
                computeLength);
            selfQueue.FreeTensor(scalarLocal);
            otherQueue.FreeTensor(contiguousLocal);
        } else {
            AscendC::LocalTensor<T> contiguousProduced =
                selfQueue.template AllocTensor<T>();
            AscendC::LocalTensor<T> scalarProduced =
                otherQueue.template AllocTensor<T>();
            CopyInContiguousRows(
                contiguousProduced,
                selfGm,
                selfRunBase + segmentOffset,
                batchRows,
                validLength);
            CopyInScalarRowStrip(
                scalarProduced, otherGm, otherRunBase, batchRows);
            selfQueue.EnQue(contiguousProduced);
            otherQueue.EnQue(scalarProduced);

            AscendC::LocalTensor<T> contiguousLocal =
                selfQueue.template DeQue<T>();
            AscendC::LocalTensor<T> scalarLocal =
                otherQueue.template DeQue<T>();
            ComputeLoadedScalarRowBatch<false>(
                scalarLocal,
                contiguousLocal,
                outputOffset,
                batchRows,
                validLength,
                computeLength);
            selfQueue.FreeTensor(contiguousLocal);
            otherQueue.FreeTensor(scalarLocal);
        }
    }

    template <bool ScalarIsSelf>
    __aicore__ inline void ProcessPipelinedScalarRowChunks(
        AscendC::LocalTensor<T> scalarLocal,
        uint64_t contiguousRunBase,
        uint64_t outputOffset,
        uint32_t batchRows,
        uint64_t segmentOffset,
        uint32_t validLength,
        uint32_t computeLength)
    {
        // logical r8 仍共用一条 packed scalar strip；只有跨行变化的连续
        // 输入和 VECOUT 被拆成两个四行 slot。下一 chunk 的 MTE2 在消费
        // 当前 chunk 前发出，当前 chunk 的 MTE3 则可继续占用另一个
        // output slot。2 x r4 与原 1 x r8 的主要 UB 行数相同。
        uint32_t completedRows = 0;
        const uint64_t contiguousRowStep = ScalarIsSelf
            ? otherPeriodRowStep
            : selfPeriodRowStep;
        const uint32_t firstRows = batchRows < innerRunPipelineRowCount
            ? batchRows
            : innerRunPipelineRowCount;
        if constexpr (ScalarIsSelf) {
            AscendC::LocalTensor<T> firstContiguousProduced =
                otherQueue.template AllocTensor<T>();
            CopyInContiguousRows(
                firstContiguousProduced,
                otherGm,
                contiguousRunBase + segmentOffset,
                firstRows,
                validLength);
            otherQueue.EnQue(firstContiguousProduced);
        } else {
            AscendC::LocalTensor<T> firstContiguousProduced =
                selfQueue.template AllocTensor<T>();
            CopyInContiguousRows(
                firstContiguousProduced,
                selfGm,
                contiguousRunBase + segmentOffset,
                firstRows,
                validLength);
            selfQueue.EnQue(firstContiguousProduced);
        }

        while (completedRows < batchRows) {
            const uint32_t currentRows =
                batchRows - completedRows < innerRunPipelineRowCount
                ? batchRows - completedRows
                : innerRunPipelineRowCount;
            const uint32_t nextRow = completedRows + currentRows;
            if (nextRow < batchRows) {
                const uint32_t nextRows =
                    batchRows - nextRow < innerRunPipelineRowCount
                    ? batchRows - nextRow
                    : innerRunPipelineRowCount;
                const uint64_t nextBase = contiguousRunBase +
                    static_cast<uint64_t>(nextRow) * contiguousRowStep;
                if constexpr (ScalarIsSelf) {
                    AscendC::LocalTensor<T> nextContiguousProduced =
                        otherQueue.template AllocTensor<T>();
                    CopyInContiguousRows(
                        nextContiguousProduced,
                        otherGm,
                        nextBase + segmentOffset,
                        nextRows,
                        validLength);
                    otherQueue.EnQue(nextContiguousProduced);
                } else {
                    AscendC::LocalTensor<T> nextContiguousProduced =
                        selfQueue.template AllocTensor<T>();
                    CopyInContiguousRows(
                        nextContiguousProduced,
                        selfGm,
                        nextBase + segmentOffset,
                        nextRows,
                        validLength);
                    selfQueue.EnQue(nextContiguousProduced);
                }
            }

            if constexpr (ScalarIsSelf) {
                AscendC::LocalTensor<T> contiguousLocal =
                    otherQueue.template DeQue<T>();
                ComputeLoadedScalarRowBatch<true>(
                    scalarLocal[completedRows],
                    contiguousLocal,
                    outputOffset,
                    currentRows,
                    validLength,
                    computeLength);
                otherQueue.FreeTensor(contiguousLocal);
            } else {
                AscendC::LocalTensor<T> contiguousLocal =
                    selfQueue.template DeQue<T>();
                ComputeLoadedScalarRowBatch<false>(
                    scalarLocal[completedRows],
                    contiguousLocal,
                    outputOffset,
                    currentRows,
                    validLength,
                    computeLength);
                selfQueue.FreeTensor(contiguousLocal);
            }
            completedRows = nextRow;
            outputOffset +=
                static_cast<uint64_t>(currentRows) * innerRunLength;
        }
    }

    template <bool ScalarIsSelf>
    __aicore__ inline void CopyInAndComputePipelinedScalarRowBatch(
        uint64_t selfRunBase,
        uint64_t otherRunBase,
        uint64_t outputOffset,
        uint32_t batchRows,
        uint64_t segmentOffset,
        uint32_t validLength,
        uint32_t computeLength)
    {
        if constexpr (ScalarIsSelf) {
            AscendC::LocalTensor<T> scalarProduced =
                selfQueue.template AllocTensor<T>();
            CopyInScalarRowStrip(
                scalarProduced, selfGm, selfRunBase, batchRows);
            selfQueue.EnQue(scalarProduced);
            AscendC::LocalTensor<T> scalarLocal =
                selfQueue.template DeQue<T>();
            ProcessPipelinedScalarRowChunks<true>(
                scalarLocal,
                otherRunBase,
                outputOffset,
                batchRows,
                segmentOffset,
                validLength,
                computeLength);
            selfQueue.FreeTensor(scalarLocal);
        } else {
            AscendC::LocalTensor<T> scalarProduced =
                otherQueue.template AllocTensor<T>();
            CopyInScalarRowStrip(
                scalarProduced, otherGm, otherRunBase, batchRows);
            otherQueue.EnQue(scalarProduced);
            AscendC::LocalTensor<T> scalarLocal =
                otherQueue.template DeQue<T>();
            ProcessPipelinedScalarRowChunks<false>(
                scalarLocal,
                selfRunBase,
                outputOffset,
                batchRows,
                segmentOffset,
                validLength,
                computeLength);
            otherQueue.FreeTensor(scalarLocal);
        }
    }

    template <bool ScalarIsSelf>
    __aicore__ inline void ProcessVaryingScalarRowBatches(
        uint64_t selfRunBase,
        uint64_t otherRunBase,
        uint64_t outputOffset,
        uint64_t rowCount,
        uint64_t segmentOffset,
        uint32_t validLength,
        uint32_t computeLength)
    {
        uint64_t completedRows = 0;
        while (completedRows < rowCount) {
            const uint64_t remainingRows = rowCount - completedRows;
            uint32_t batchRows = static_cast<uint32_t>(
                remainingRows < innerRunOutputBatchRowCount
                    ? remainingRows
                    : innerRunOutputBatchRowCount);
            // 首次真机覆盖发现 logical r8 后的 r5 尾批次不正确。这里把
            // 不完整 r8 限制到已经验证过的 r4 高度；下一轮循环处理剩余
            // 1/2/3 行。这样既不扩大 UB slot，也不让 partial batch 进入
            // 2 x r4 的预取状态机。
            if (innerRunOutputBatchRowCount >
                    INNER_RUN_SAFE_TAIL_BATCH_ROWS &&
                remainingRows < innerRunOutputBatchRowCount &&
                batchRows > INNER_RUN_SAFE_TAIL_BATCH_ROWS) {
                batchRows = INNER_RUN_SAFE_TAIL_BATCH_ROWS;
            }

            if (innerRunPipelineRowCount < batchRows) {
                CopyInAndComputePipelinedScalarRowBatch<ScalarIsSelf>(
                    selfRunBase,
                    otherRunBase,
                    outputOffset,
                    batchRows,
                    segmentOffset,
                    validLength,
                    computeLength);
            } else {
                CopyInAndComputeVaryingScalarRowBatch<ScalarIsSelf>(
                    selfRunBase,
                    otherRunBase,
                    outputOffset,
                    batchRows,
                    segmentOffset,
                    validLength,
                    computeLength);
            }

            selfRunBase +=
                static_cast<uint64_t>(batchRows) * selfPeriodRowStep;
            otherRunBase +=
                static_cast<uint64_t>(batchRows) * otherPeriodRowStep;
            outputOffset +=
                static_cast<uint64_t>(batchRows) * innerRunLength;
            completedRows += batchRows;
        }
    }

    template <bool ScalarIsSelf>
    __aicore__ inline void ProcessBatchedMte3ScalarRows(
        AscendC::LocalTensor<T> contiguousLocal,
        uint64_t scalarOffset,
        uint64_t outputOffset,
        uint64_t rowCount,
        uint64_t scalarStep,
        uint32_t computeLength)
    {
        // 将多行结果写入同一个 VECOUT tensor 的对齐 row slot，最后由
        // 一条二维 DataCopyPad 搬回连续 GM。对于 N=3000，UB row pitch
        // 是 3072B。DataCopyPad 会把 3000B 的 block 自动读到 3008B，
        // MTE3 再用 srcStride 跳过 UB 行距中剩余的 64B。
        uint64_t completedRows = 0;
        while (completedRows < rowCount) {
            const uint64_t remainingRows = rowCount - completedRows;
            const uint32_t batchRows = static_cast<uint32_t>(
                remainingRows < innerRunOutputBatchRowCount
                    ? remainingRows
                    : innerRunOutputBatchRowCount);
            AscendC::LocalTensor<uint8_t> outputLocal =
                outputQueue.template AllocTensor<uint8_t>();
            for (uint32_t row = 0; row < batchRows; ++row) {
                const T scalar = ScalarIsSelf
                    ? selfGm.GetValue(scalarOffset)
                    : otherGm.GetValue(scalarOffset);
                ComputeLoadedScalarTo<ScalarIsSelf>(
                    contiguousLocal,
                    scalar,
                    outputLocal[row * tileLength],
                    computeLength);
                scalarOffset += scalarStep;
            }
            outputQueue.EnQue(outputLocal);
            CopyOutRows(
                outputOffset,
                batchRows,
                static_cast<uint32_t>(innerRunLength));
            outputOffset +=
                static_cast<uint64_t>(batchRows) * innerRunLength;
            completedRows += batchRows;
        }
    }

    __aicore__ inline void MaterializeMask(
        AscendC::LocalTensor<uint8_t> maskLocal,
        AscendC::LocalTensor<uint8_t> outputLocal,
        uint32_t computeLength)
    {
        AscendC::LocalTensor<half> onesLocal = onesBuffer.Get<half>();
        AscendC::LocalTensor<half> selectLocal = selectBuffer.Get<half>();
        // Compare/CompareScalar 生成 packed mask；Select 展开为 half 0/1；
        // Cast 再物化为 uint8_t，最终由框架按 bool tensor 解释。
        AscendC::Select(
            selectLocal,
            maskLocal,
            onesLocal,
            static_cast<half>(0),
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
            computeLength);
        AscendC::Cast(
            outputLocal,
            selectLocal,
            AscendC::RoundMode::CAST_NONE,
            computeLength);
    }

    __aicore__ inline void ComputeExactInt32Vector(
        AscendC::LocalTensor<int32_t> selfLocal,
        AscendC::LocalTensor<int32_t> otherLocal,
        AscendC::LocalTensor<uint8_t> outputLocal,
        uint32_t computeLength)
    {
        // 对任意有符号 int32：
        // 1. 两数异号时，非负的 self 一定更大；
        // 2. 两数同号时 self-other 不会溢出，差为正等价于
        //    sign(diff)==0 且 diff!=0。
        // 异号时 Sub 可能回绕，但最终 Select 只使用符号分支，不观察差值
        // 分支，因此整个 INT32 范围（含 INT_MIN/INT_MAX）仍然精确。
        AscendC::LocalTensor<int32_t> scratch0 =
            int32Scratch0Buffer.Get<int32_t>();
        AscendC::LocalTensor<int32_t> scratch1 =
            int32Scratch1Buffer.Get<int32_t>();
        AscendC::LocalTensor<int32_t> zeroInt =
            int32Scratch2Buffer.Get<int32_t>();

        AscendC::LocalTensor<uint8_t> sameSignMask =
            maskBuffer.Get<uint8_t>();
        AscendC::LocalTensor<uint8_t> nonNegativeAMask =
            int32NonNegativeAMaskBuffer.Get<uint8_t>();
        AscendC::LocalTensor<uint8_t> zeroDiffMask =
            int32ZeroDiffMaskBuffer.Get<uint8_t>();
        AscendC::LocalTensor<uint8_t> nonNegativeDiffMask =
            int32NonNegativeDiffMaskBuffer.Get<uint8_t>();

        // scratch0/scratch1 先保存 sign(a)/sign(b)，生成两个不再依赖
        // 原 sign tensor 的 mask 后，再复用为 diff/sign(diff)。
        AscendC::ShiftRight(
            scratch0,
            selfLocal,
            static_cast<int32_t>(31),
            computeLength);
        AscendC::ShiftRight(
            scratch1,
            otherLocal,
            static_cast<int32_t>(31),
            computeLength);
        AscendC::Duplicate(
            zeroInt, static_cast<int32_t>(0), computeLength);
        AscendC::Compare(
            sameSignMask,
            scratch0,
            scratch1,
            AscendC::CMPMODE::EQ,
            computeLength);
        AscendC::Compare(
            nonNegativeAMask,
            scratch0,
            zeroInt,
            AscendC::CMPMODE::EQ,
            computeLength);

        AscendC::Sub(scratch0, selfLocal, otherLocal, computeLength);
        AscendC::ShiftRight(
            scratch1,
            scratch0,
            static_cast<int32_t>(31),
            computeLength);
        AscendC::Compare(
            zeroDiffMask,
            scratch0,
            zeroInt,
            AscendC::CMPMODE::EQ,
            computeLength);
        AscendC::Compare(
            nonNegativeDiffMask,
            scratch1,
            zeroInt,
            AscendC::CMPMODE::EQ,
            computeLength);

        AscendC::LocalTensor<half> onesLocal = onesBuffer.Get<half>();
        AscendC::LocalTensor<half> zeroHalf =
            int32ZeroHalfBuffer.Get<half>();
        AscendC::LocalTensor<half> temporary = selectBuffer.Get<half>();
        AscendC::LocalTensor<half> sameSignResult =
            int32SameSignResultBuffer.Get<half>();
        AscendC::LocalTensor<half> finalResult =
            int32FinalResultBuffer.Get<half>();

        // temporary = diff >= 0。
        AscendC::Select(
            temporary,
            nonNegativeDiffMask,
            onesLocal,
            static_cast<half>(0),
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
            computeLength);
        // sameSignResult = (diff == 0) ? 0 : (diff >= 0)，即 diff > 0。
        AscendC::Select(
            sameSignResult,
            zeroDiffMask,
            zeroHalf,
            temporary,
            AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE,
            computeLength);
        // temporary 复用为异号结果：(self >= 0) ? 1 : 0。
        AscendC::Select(
            temporary,
            nonNegativeAMask,
            onesLocal,
            static_cast<half>(0),
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
            computeLength);
        // 同号取精确差值结果，异号取 self 的符号结果。
        AscendC::Select(
            finalResult,
            sameSignMask,
            sameSignResult,
            temporary,
            AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE,
            computeLength);
        AscendC::Cast(
            outputLocal,
            finalResult,
            AscendC::RoundMode::CAST_NONE,
            computeLength);
    }

    __aicore__ inline void CopyOut(uint64_t offset, uint32_t validLength)
    {
        // DeQue 等待 Vector 侧产出；DataCopyPad 由 MTE3 将真实长度写回 GM，
        // FreeTensor 与 outputQueue.AllocTensor 成对结束该输出 tile 生命周期。
        AscendC::LocalTensor<uint8_t> outputLocal =
            outputQueue.template DeQue<uint8_t>();
        AscendC::DataCopyExtParams copyParams{1, validLength, 0, 0, 0};
        AscendC::DataCopyPad(outputGm[offset], outputLocal, copyParams);
        outputQueue.FreeTensor(outputLocal);
    }

    __aicore__ inline void CopyOutRows(
        uint64_t offset,
        uint32_t rowCount,
        uint32_t validLength)
    {
        AscendC::LocalTensor<uint8_t> outputLocal =
            outputQueue.template DeQue<uint8_t>();
        const uint32_t paddedRowBytes =
            AlignUp(validLength, UB_ALIGN_BYTES);
        const uint32_t sourceGapBlocks =
            (tileLength - paddedRowBytes) / UB_ALIGN_BYTES;
        AscendC::DataCopyExtParams copyParams{
            static_cast<uint16_t>(rowCount),
            validLength,
            sourceGapBlocks,
            0,
            0,
        };
        AscendC::DataCopyPad(outputGm[offset], outputLocal, copyParams);
        outputQueue.FreeTensor(outputLocal);
    }

    __aicore__ inline void CopyOutAlignedOneTile()
    {
        AscendC::LocalTensor<uint8_t> outputLocal =
            outputQueue.template DeQue<uint8_t>();
        AscendC::DataCopy(outputGm[blockOffset], outputLocal, tileLength);
        outputQueue.FreeTensor(outputLocal);
    }

private:
    // 三条 TQue 分别连接 MTE2->Vector 和 Vector->MTE3；TBuf 是只在
    // Vector 计算阶段使用的临时区，不参与 EnQue/DeQue 生命周期。队列
    // 深度是类模板参数，因此 TQue 是依赖类型；显式成员模板调用必须写
    // queue.template AllocTensor/DeQue，才能通过 CANN Clang 的两阶段解析。
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, SelfQueueDepth> selfQueue;
    AscendC::TQue<AscendC::TPosition::VECIN, OtherQueueDepth> otherQueue;
    AscendC::TQue<AscendC::TPosition::VECOUT, OutputQueueDepth> outputQueue;
    AscendC::TBuf<AscendC::TPosition::VECCALC> maskBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> onesBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> selectBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> selfComputeBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> otherComputeBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> int32NonNegativeAMaskBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> int32ZeroDiffMaskBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> int32NonNegativeDiffMaskBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> int32Scratch0Buffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> int32Scratch1Buffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> int32Scratch2Buffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> int32ZeroHalfBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> int32SameSignResultBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> int32FinalResultBuffer;
    AscendC::GlobalTensor<T> selfGm;
    AscendC::GlobalTensor<T> otherGm;
    AscendC::GlobalTensor<uint8_t> outputGm;
    uint64_t totalLength = 0;
    uint64_t selfLength = 0;
    uint64_t otherLength = 0;
    uint64_t blockOffset = 0;
    uint64_t coreLength = 0;
    uint64_t innerRunLength = 0;
    uint64_t innerRunRowCount = 0;
    uint64_t innerRunPeriodRowCount = 0;
    uint64_t selfPeriodRowStep = 0;
    uint64_t otherPeriodRowStep = 0;
    uint32_t tileLength = 0;
    uint32_t rank = 0;
    uint32_t innerRunSegmentCount = 0;
    uint32_t selfInnerRunMode = INNER_RUN_CONTIGUOUS;
    uint32_t otherInnerRunMode = INNER_RUN_CONTIGUOUS;
    uint32_t innerRunOutputBatchRowCount = 1;
    uint32_t innerRunPipelineRowCount = 1;
    uint64_t outputShape[GREATER_MAX_DIMS] = {};
    uint64_t selfStride[GREATER_MAX_DIMS] = {};
    uint64_t otherStride[GREATER_MAX_DIMS] = {};
};

template <
    typename T,
    uint32_t SelfQueueDepth,
    uint32_t OtherQueueDepth,
    uint32_t OutputQueueDepth>
__aicore__ inline void RunInnerRun(
    GM_ADDR self,
    GM_ADDR other,
    GM_ADDR output,
    const GreaterTilingData &tilingData)
{
    KernelGreater<
        T,
        SelfQueueDepth,
        OtherQueueDepth,
        OutputQueueDepth> op;
    op.Init(
        self,
        other,
        output,
        tilingData.selfLength,
        tilingData.otherLength,
        tilingData.totalLength,
        tilingData.blockLength,
        tilingData.tileLength,
        tilingData.selfInnerRunMode,
        tilingData.otherInnerRunMode,
        tilingData.innerRunOutputBatchRowCount,
        tilingData.innerRunPipelineRowCount);
    op.InitInnerRunMetadata(
        tilingData.rank,
        tilingData.outputShape,
        tilingData.selfStride,
        tilingData.otherStride,
        tilingData.innerRunLength,
        tilingData.innerRunRowCount,
        tilingData.innerRunPeriodRowCount,
        tilingData.selfPeriodRowStep,
        tilingData.otherPeriodRowStep,
        tilingData.innerRunSegmentCount,
        tilingData.selfInnerRunMode,
        tilingData.otherInnerRunMode);
    op.ProcessInnerRunBroadcast();
}

}  // namespace greater_kernel

#if !defined(ASCEND_S9_GREATER_COMPILE_PROBE)
extern "C" __global__ __aicore__ void greater(
    GM_ADDR self,
    GM_ADDR other,
    GM_ADDR output,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    // Host 写入 GreaterTilingData 和 tiling key；device 入口读取后分发到
    // 对应的 shape/broadcast 专用路径。workspace 当前未使用。
    REGISTER_TILING_DEFAULT(GreaterTilingData);
    GET_TILING_DATA(tilingData, tiling);

    if (tilingData.totalLength == 0) {
        // 空 tensor 没有 GM 数据可访问，也不需要初始化任何 UB 队列。
        return;
    }

    if constexpr (
        greater_kernel::ComparePolicy<DTYPE_SELF>::USE_COMPARE_SCALAR) {
        // Host 只会为 FP16/FP32 选择 key 10/11 或 key 12/13 的局部流水；
        // 这里再用编译期 Policy 裁掉 BF16/INT8/INT32 的双缓冲实例，避免
        // 重临时区 dtype 无谓增加 UB 分配和编译产物复杂度。
        if (TILING_KEY_IS(10)) {
            // key 10: self 跨行复用；other 和 output 使用两个 queue slot。
            greater_kernel::RunInnerRun<
                DTYPE_SELF,
                greater_kernel::SINGLE_BUFFER,
                greater_kernel::DOUBLE_BUFFER,
                greater_kernel::DOUBLE_BUFFER>(
                    self, other, output, tilingData);
            return;
        }
        if (TILING_KEY_IS(11)) {
            // key 11: other 跨行复用；self 和 output 使用两个 queue slot。
            greater_kernel::RunInnerRun<
                DTYPE_SELF,
                greater_kernel::DOUBLE_BUFFER,
                greater_kernel::SINGLE_BUFFER,
                greater_kernel::DOUBLE_BUFFER>(
                    self, other, output, tilingData);
            return;
        }
        if (TILING_KEY_IS(12) &&
            tilingData.innerRunPipelineRowCount <
                tilingData.innerRunOutputBatchRowCount) {
            // key 12 experimental pipeline: self scalar strip remains in one
            // slot; varying other rows and output use two four-row slots.
            greater_kernel::RunInnerRun<
                DTYPE_SELF,
                greater_kernel::SINGLE_BUFFER,
                greater_kernel::DOUBLE_BUFFER,
                greater_kernel::DOUBLE_BUFFER>(
                    self, other, output, tilingData);
            return;
        }
        if (TILING_KEY_IS(13) &&
            tilingData.innerRunPipelineRowCount <
                tilingData.innerRunOutputBatchRowCount) {
            // key 13 is the symmetric varying-self/scalar-other instance.
            greater_kernel::RunInnerRun<
                DTYPE_SELF,
                greater_kernel::DOUBLE_BUFFER,
                greater_kernel::SINGLE_BUFFER,
                greater_kernel::DOUBLE_BUFFER>(
                    self, other, output, tilingData);
            return;
        }
    }

    greater_kernel::KernelGreater<DTYPE_SELF> op;
    op.Init(
        self,
        other,
        output,
        tilingData.selfLength,
        tilingData.otherLength,
        tilingData.totalLength,
        tilingData.blockLength,
        tilingData.tileLength,
        tilingData.selfInnerRunMode,
        tilingData.otherInnerRunMode,
        tilingData.innerRunOutputBatchRowCount,
        tilingData.innerRunPipelineRowCount);
    if (TILING_KEY_IS(1)) {
        // key 1: 同 shape、单 tile、输入输出均满足对齐。
        op.ProcessAlignedOneTile();
    } else if (TILING_KEY_IS(0)) {
        // key 0: 同 shape 的普通多 tile/非对齐路径。
        op.Process();
    } else if (TILING_KEY_IS(2)) {
        // key 2/3: 单元素输入广播。
        op.ProcessSelfScalarBroadcast();
    } else if (TILING_KEY_IS(3)) {
        op.ProcessOtherScalarBroadcast();
    } else if (TILING_KEY_IS(4)) {
        // key 4: 通用 ND 广播；先装载 output shape 和两侧 stride。
        op.InitBroadcastMetadata(
            tilingData.rank,
            tilingData.outputShape,
            tilingData.selfStride,
            tilingData.otherStride);
        op.ProcessGeneralBroadcast();
    } else if (TILING_KEY_IS(5)) {
        // key 5/6: 一侧为连续扁平块的周期重复路径。
        op.ProcessSelfFlatRepeat();
    } else if (TILING_KEY_IS(6)) {
        op.ProcessOtherFlatRepeat();
    } else if (TILING_KEY_IS(7)) {
        // key 7/8: 连续周期重复，但周期本身不满足 32B 对齐。
        op.ProcessSelfUnalignedRepeat();
    } else if (TILING_KEY_IS(8)) {
        op.ProcessOtherUnalignedRepeat();
    } else if (TILING_KEY_IS(9) || TILING_KEY_IS(12) ||
               TILING_KEY_IS(13)) {
        // key 9: 通用连续尾部 run + 外层周期行。key 12/13 复用完全相同
        // 的调度元数据，只把 SCALAR×CONTIGUOUS 的双方逐行变化模式按
        // 多行批量搬入/计算/搬出；任何 Host 门禁不满足仍留在 key 9。
        op.InitInnerRunMetadata(
            tilingData.rank,
            tilingData.outputShape,
            tilingData.selfStride,
            tilingData.otherStride,
            tilingData.innerRunLength,
            tilingData.innerRunRowCount,
            tilingData.innerRunPeriodRowCount,
            tilingData.selfPeriodRowStep,
            tilingData.otherPeriodRowStep,
            tilingData.innerRunSegmentCount,
            tilingData.selfInnerRunMode,
            tilingData.otherInnerRunMode);
        op.ProcessInnerRunBroadcast();
    }
}
#endif
