#include "kernel_operator.h"
#include "../op_host/greater_tiling.h"

#ifndef CONFIG_KEY10_PACKED_OWNER
#define CONFIG_KEY10_PACKED_OWNER 0
#endif
#if CONFIG_KEY10_PACKED_OWNER
#if !CONFIG_KEY10_PACKED_PANEL
#error "Packed owner requires the validated packed-panel fallback"
#endif
#define GREATER_PACKED_INLINE __aicore__ inline
#include "../op_host/key10_packed_owner_plan.h"
#undef GREATER_PACKED_INLINE
#endif

#ifndef CONFIG_KEY10_PACKED_PANEL
#define CONFIG_KEY10_PACKED_PANEL 0
#endif
#if CONFIG_KEY10_PACKED_PANEL
#define GREATER_PACKED_INLINE __aicore__ inline
#include "../op_host/key10_packed_panel_plan.h"
#undef GREATER_PACKED_INLINE
#endif

#ifndef CONFIG_KEY10_CURRENT_ZERO
#define CONFIG_KEY10_CURRENT_ZERO 0
#endif
#if CONFIG_KEY10_CURRENT_ZERO < 0 || CONFIG_KEY10_CURRENT_ZERO > 2
#error "invalid compact-zero mode"
#endif

#ifndef CONFIG_GREATER_PHYSICAL_PROBE
#define CONFIG_GREATER_PHYSICAL_PROBE 0
#endif
#ifndef CONFIG_GREATER_PHYSICAL_PROBE_MAX_VALUE
#define CONFIG_GREATER_PHYSICAL_PROBE_MAX_VALUE 512
#endif
#ifndef CONFIG_GREATER_PHYSICAL_PROBE_MIN_ELEMENTS
#define CONFIG_GREATER_PHYSICAL_PROBE_MIN_ELEMENTS 16777216
#endif

#ifndef CONFIG_INT32_MAX_EQ
#define CONFIG_INT32_MAX_EQ 0
#endif
#ifndef CONFIG_INT32_UB_BROADCAST
#define CONFIG_INT32_UB_BROADCAST 0
#endif
#ifndef CONFIG_INT32_ROUTE_PROBE_MASK
#define CONFIG_INT32_ROUTE_PROBE_MASK 0
#endif
#ifndef CONFIG_INT32_KEY10_FULL_PERIOD_PROBE
#define CONFIG_INT32_KEY10_FULL_PERIOD_PROBE 0
#endif
#ifndef CONFIG_KEY10_ARCH_VARIANT
#define CONFIG_KEY10_ARCH_VARIANT 0
#endif
#ifndef CONFIG_INT32_PIPELINE_CHANGING_L2_BYPASS
#define CONFIG_INT32_PIPELINE_CHANGING_L2_BYPASS 0
#endif
#ifndef CONFIG_INT32_PIPELINE_CONTIGUOUS_CHANGING
#define CONFIG_INT32_PIPELINE_CONTIGUOUS_CHANGING 0
#endif
#ifndef CONFIG_INT32_CROSS_OUTER_OUTPUT_GROUP
#define CONFIG_INT32_CROSS_OUTER_OUTPUT_GROUP 1
#endif
#ifndef CONFIG_FP32_DENSE_L2_BYPASS_MASK
#define CONFIG_FP32_DENSE_L2_BYPASS_MASK 0
#endif
#ifndef CONFIG_KEY10_BATCH_PHASE
#define CONFIG_KEY10_BATCH_PHASE 0
#endif
#ifndef CONFIG_FP32_DENSE_INPUT_ORDER
#define CONFIG_FP32_DENSE_INPUT_ORDER 0
#endif
namespace device {

#if CONFIG_KEY10_PACKED_PANEL
static_assert(CONFIG_INT32_MAX_EQ && CONFIG_INT32_UB_BROADCAST &&
    CONFIG_INT32_PIPELINE_CHANGING_L2_BYPASS && CONFIG_KEY10_ARCH_VARIANT == 0 &&
    !CONFIG_KEY10_CURRENT_ZERO && !CONFIG_GREATER_PHYSICAL_PROBE &&
    !CONFIG_INT32_ROUTE_PROBE_MASK && !CONFIG_INT32_KEY10_FULL_PERIOD_PROBE &&
    !CONFIG_KEY10_BATCH_PHASE && !CONFIG_FP32_DENSE_INPUT_ORDER &&
    !CONFIG_INT32_PIPELINE_CONTIGUOUS_CHANGING && CONFIG_INT32_CROSS_OUTER_OUTPUT_GROUP == 1,
    "packed panel requires isolated golden key10 cache/compute settings");
#endif

#if CONFIG_KEY10_CURRENT_ZERO
static_assert(CONFIG_INT32_MAX_EQ && CONFIG_INT32_UB_BROADCAST &&
    CONFIG_INT32_PIPELINE_CHANGING_L2_BYPASS && CONFIG_KEY10_ARCH_VARIANT == 0 &&
    !CONFIG_GREATER_PHYSICAL_PROBE && !CONFIG_INT32_ROUTE_PROBE_MASK &&
    !CONFIG_INT32_KEY10_FULL_PERIOD_PROBE && !CONFIG_KEY10_BATCH_PHASE &&
    !CONFIG_FP32_DENSE_INPUT_ORDER && !CONFIG_INT32_PIPELINE_CONTIGUOUS_CHANGING &&
    CONFIG_INT32_CROSS_OUTER_OUTPUT_GROUP == 1,
    "compact zero requires the isolated exact key10 pipeline");
#endif

#if CONFIG_GREATER_PHYSICAL_PROBE
static_assert(CONFIG_GREATER_PHYSICAL_PROBE >= 1 && CONFIG_GREATER_PHYSICAL_PROBE <= 9,
    "unknown Greater physical probe");
static_assert(CONFIG_GREATER_PHYSICAL_PROBE_MAX_VALUE > 0 &&
    CONFIG_GREATER_PHYSICAL_PROBE_MAX_VALUE <= 2147483647,
    "invalid physical probe upper bound");
static_assert(CONFIG_GREATER_PHYSICAL_PROBE_MIN_ELEMENTS > 0 &&
    CONFIG_GREATER_PHYSICAL_PROBE_MIN_ELEMENTS <= 2147483647,
    "invalid physical probe size threshold");
static_assert(CONFIG_INT32_ROUTE_PROBE_MASK == 0 &&
    !CONFIG_INT32_KEY10_FULL_PERIOD_PROBE && !CONFIG_KEY10_BATCH_PHASE &&
    !CONFIG_FP32_DENSE_INPUT_ORDER && CONFIG_KEY10_ARCH_VARIANT == 0,
    "physical probes cannot be combined with other diagnostic schedules");

template <BroadcastKey Key, typename T>
__aicore__ inline bool PhysicalProbeMatches(const BroadcastTiling &tiling)
{
    if (tiling.totalElements == 0) return false;
#if CONFIG_GREATER_PHYSICAL_PROBE == 3
    if constexpr (Key == BroadcastKey::CONTIGUOUS &&
                  AscendC::IsSameType<T, float>::value) {
        return tiling.totalElements >= CONFIG_GREATER_PHYSICAL_PROBE_MIN_ELEMENTS;
    }
#else
    if constexpr (Key == BroadcastKey::INNER_RUN_REUSED_SELF_PIPELINE &&
                  AscendC::IsSameType<T, int32_t>::value) {
#if CONFIG_GREATER_PHYSICAL_PROBE == 1
        if (tiling.batchRows == 0 || tiling.periodRows == 0) return false;
        // Nominal batches per COMPLETE period, per segment. Core-boundary
        // clipping and multiple segments can change the executed batch count.
        // Divide before adding the remainder bit to avoid uint64 overflow.
        return tiling.periodRows / tiling.batchRows +
            (tiling.periodRows % tiling.batchRows != 0) >= 5;
#elif CONFIG_GREATER_PHYSICAL_PROBE == 2
        // Actual Host-selected batch capacity, not a deduction from the
        // fraction of time attributed to an interior-compute perturbation.
        return tiling.batchRows != 0 && tiling.batchRows <= 6;
#elif CONFIG_GREATER_PHYSICAL_PROBE == 4
        // Physical UB row/tile capacity, not the original logical row width.
        // This diagnostic separates two regimes still compatible with K5+
        // and b6-. It does not retile or change any cache/core policy.
        return tiling.tileElements != 0 && tiling.tileElements <= 1024;
#elif CONFIG_GREATER_PHYSICAL_PROBE == 5
        return tiling.tileElements != 0 &&
            tiling.tileElements <= CONFIG_GREATER_PHYSICAL_PROBE_MAX_VALUE;
#elif CONFIG_GREATER_PHYSICAL_PROBE == 6
        // Nominal metadata period, not a chunk clipped by a core boundary.
        return tiling.periodRows != 0 &&
            tiling.periodRows <= CONFIG_GREATER_PHYSICAL_PROBE_MAX_VALUE;
#elif CONFIG_GREATER_PHYSICAL_PROBE == 7
        // Whole logical output element count, not input bytes or per-core N.
        // No tile/period gates: each diagnostic asks one independent question.
        return tiling.totalElements >= CONFIG_GREATER_PHYSICAL_PROBE_MIN_ELEMENTS;
#elif CONFIG_GREATER_PHYSICAL_PROBE == 8
        // Effective row width equals UB row pitch. Host key10 already proves
        // segmentCount == 1. Do not add inferred tile/period/size gates.
        return tiling.runElements != 0 &&
            tiling.runElements == tiling.tileElements;
#elif CONFIG_GREATER_PHYSICAL_PROBE == 9
        // Complement of mode 8 on valid key10 plans: 0 < run <= tile.
        // GM rows may still be contiguous; this measures padding in UB,
        // not a GM row gap or the full/tail batch split inside one launch.
        return tiling.runElements != 0 &&
            tiling.runElements < tiling.tileElements;
#endif
    }
#endif
    return false;
}
#endif

#if CONFIG_KEY10_BATCH_PHASE
// Reorder only full batches within one period. The short final batch stays
// last, and the caller retains the original core ownership and UB allocation.
struct Key10BatchPhase {
    uint64_t fullRows;
    uint64_t row;

    __aicore__ inline void Init(
        uint64_t rows, uint32_t batchRows, uint32_t core)
    {
        const uint64_t batches = rows / batchRows;
        fullRows = batches * batchRows;
        row = batches == 0 ? 0 : (core % batches) * batchRows;
    }

    __aicore__ inline void Advance(
        uint64_t completedRows, uint32_t batchRows)
    {
        if (completedRows >= fullRows) {
            row = fullRows;
        } else {
            row += batchRows;
            if (row == fullRows) {
                row = 0;
            }
        }
    }
};
#endif

static_assert(CONFIG_KEY10_BATCH_PHASE == 0 || CONFIG_KEY10_BATCH_PHASE == 1,
    "key10 batch phase must be 0 or 1");
static_assert(CONFIG_FP32_DENSE_INPUT_ORDER == 0 ||
    CONFIG_FP32_DENSE_INPUT_ORDER == 1,
    "FP32 dense input order must be 0 or 1");
static_assert(!CONFIG_KEY10_BATCH_PHASE ||
    (CONFIG_INT32_PIPELINE_CHANGING_L2_BYPASS &&
     CONFIG_INT32_MAX_EQ && CONFIG_INT32_UB_BROADCAST &&
     CONFIG_KEY10_ARCH_VARIANT == 0 &&
     CONFIG_INT32_ROUTE_PROBE_MASK == 0 &&
     !CONFIG_INT32_KEY10_FULL_PERIOD_PROBE &&
     !CONFIG_INT32_PIPELINE_CONTIGUOUS_CHANGING &&
     CONFIG_INT32_CROSS_OUTER_OUTPUT_GROUP == 1),
    "key10 batch phase requires the unmodified streaming baseline");
static_assert(!CONFIG_FP32_DENSE_INPUT_ORDER ||
    CONFIG_FP32_DENSE_L2_BYPASS_MASK == 3,
    "FP32 input order requires both input streams to bypass L2");
static_assert(!(CONFIG_KEY10_BATCH_PHASE && CONFIG_FP32_DENSE_INPUT_ORDER),
    "build the two request-order experiments separately");

// 普通路径保持单 buffer。Host 只把满足复用、行数和 UB 门槛的流水
// INNER_RUN 送到 key 10/11；对应 specialization 才为变化输入和输出
// 分配两个 queue slot。key 14--19 是独立的 single-buffer period mainloop。
constexpr uint32_t SINGLE_BUFFER = 1;
constexpr uint32_t DOUBLE_BUFFER = 2;
constexpr uint32_t UB_ALIGN_BYTES = 32;
constexpr uint32_t VECTOR_ALIGN_BYTES = 256;
constexpr uint32_t INNER_RUN_SCALAR = 0;
constexpr uint32_t INNER_RUN_CONTIGUOUS = 1;
constexpr bool USE_INT32_MAX_EQ = CONFIG_INT32_MAX_EQ != 0;
constexpr bool USE_INT32_UB_BROADCAST = CONFIG_INT32_UB_BROADCAST != 0;
constexpr uint64_t INT32_ROUTE_PROBE_MASK = CONFIG_INT32_ROUTE_PROBE_MASK;
constexpr bool PROBE_INT32_KEY10_FULL_PERIOD =
    CONFIG_INT32_KEY10_FULL_PERIOD_PROBE != 0;
constexpr uint32_t KEY10_ARCH_CURRENT = 0;
constexpr uint32_t KEY10_ARCH_FIXED_CONTROL = 1;
constexpr uint32_t KEY10_ARCH_STATIC_EVENTS = 2;
constexpr uint32_t KEY10_ARCH_VARIANT = CONFIG_KEY10_ARCH_VARIANT;
constexpr bool INT32_PIPELINE_CHANGING_L2_BYPASS =
    CONFIG_INT32_PIPELINE_CHANGING_L2_BYPASS != 0;
constexpr bool INT32_PIPELINE_CONTIGUOUS_CHANGING =
    CONFIG_INT32_PIPELINE_CONTIGUOUS_CHANGING != 0;
constexpr uint32_t INT32_CROSS_OUTER_OUTPUT_GROUP =
    CONFIG_INT32_CROSS_OUTER_OUTPUT_GROUP;
constexpr uint32_t FP32_DENSE_L2_BYPASS_MASK =
    CONFIG_FP32_DENSE_L2_BYPASS_MASK;
// B4 Mul -> Greater crossover: 655,360 FP32 elements regress with bypass,
// while 1,048,576 and every larger measured key0 stream improve sharply.
// Keep the decision in Init so the dense hot loop has no size branch.
constexpr uint64_t FP32_DENSE_L2_BYPASS_MIN_ELEMENTS = 1048576ULL;
static_assert(
    CONFIG_INT32_PIPELINE_CHANGING_L2_BYPASS == 0 ||
    CONFIG_INT32_PIPELINE_CHANGING_L2_BYPASS == 1,
    "INT32 pipeline changing-input L2 bypass must be 0 or 1");
static_assert(
    CONFIG_INT32_PIPELINE_CONTIGUOUS_CHANGING == 0 ||
    CONFIG_INT32_PIPELINE_CONTIGUOUS_CHANGING == 1,
    "INT32 pipeline contiguous changing MTE2 must be 0 or 1");
static_assert(
    !INT32_PIPELINE_CONTIGUOUS_CHANGING ||
    INT32_PIPELINE_CHANGING_L2_BYPASS,
    "contiguous changing MTE2 is defined only on the L2-bypass baseline");
static_assert(
    INT32_CROSS_OUTER_OUTPUT_GROUP == 1 ||
        INT32_CROSS_OUTER_OUTPUT_GROUP == 2 ||
        INT32_CROSS_OUTER_OUTPUT_GROUP == 4,
    "INT32 cross-outer output group must be 1, 2, or 4");
static_assert(
    FP32_DENSE_L2_BYPASS_MASK <= 3,
    "FP32 dense L2 bypass mask must be 0, 1, 2, or 3");
static_assert(
    CONFIG_INT32_KEY10_FULL_PERIOD_PROBE == 0 ||
    CONFIG_INT32_KEY10_FULL_PERIOD_PROBE == 1,
    "key10 full-period probe must be 0 or 1");
static_assert(
    KEY10_ARCH_VARIANT == KEY10_ARCH_CURRENT ||
    KEY10_ARCH_VARIANT == KEY10_ARCH_FIXED_CONTROL ||
    KEY10_ARCH_VARIANT == KEY10_ARCH_STATIC_EVENTS,
    "key10 architecture variant must be CURRENT, FIXED_CONTROL, or STATIC_EVENTS");
static_assert(
    INT32_ROUTE_PROBE_MASK == 0 ||
    INT32_ROUTE_PROBE_MASK == 1024 ||
    INT32_ROUTE_PROBE_MASK == 144704000 ||
    INT32_ROUTE_PROBE_MASK == 170917888 ||
    INT32_ROUTE_PROBE_MASK == 180355072,
    "unsupported INT32 route-probe mask");

template <BroadcastKey Key>
constexpr bool ROUTE_PROBED =
    (INT32_ROUTE_PROBE_MASK &
     (1ULL << static_cast<uint64_t>(Key))) != 0;
// dav-c220 binary repeat strides are encoded in 32-byte blocks with an
// 8-bit field. A reused SELF row can therefore feed strided multi-row Max
// directly while one padded row occupies at most 255 blocks. The following
// EQ/Select/Cast stages remain ordinary flat-count operations, avoiding the
// unsupported multi-repeat INT32 packed-mask layout.
constexpr uint32_t INT32_MAX_REPEAT_ELEMENTS =
    VECTOR_ALIGN_BYTES / sizeof(int32_t);
constexpr uint32_t MAX_BINARY_REPEAT_STRIDE_BLOCKS = 255;
constexpr uint64_t CROSS_OUTER_MIN_DMA_BYTES = 16 * 1024;
constexpr uint64_t CROSS_OUTER_SINGLE_PERIOD_MIN_DMA_BYTES = 12000;
constexpr uint32_t CROSS_OUTER_MAX_BATCHES_PER_PERIOD = 2;
// MaxInt32Aligned lowers directly only when the flat count is a whole pair of
// 64-element INT32 repeats. Missing this boundary reintroduces count-mode
// setup on every cross-outer fragment and erases the saved MTE2 window.
constexpr uint32_t INT32_DIRECT_COUNT_ELEMENTS =
    2 * INT32_MAX_REPEAT_ELEMENTS;

enum class OperandSide : uint8_t {
    SELF,
    OTHER,
};

template <OperandSide Side>
constexpr OperandSide OPPOSITE_SIDE = Side == OperandSide::SELF
    ? OperandSide::OTHER
    : OperandSide::SELF;

static_assert(
    OPPOSITE_SIDE<OperandSide::SELF> == OperandSide::OTHER &&
    OPPOSITE_SIDE<OperandSide::OTHER> == OperandSide::SELF,
    "operand-side mapping must remain symmetric");

template <OperandSide Side>
__aicore__ inline uint64_t SelectOperandValue(uint64_t selfValue, uint64_t otherValue)
{
    if constexpr (Side == OperandSide::SELF) {
        return selfValue;
    }
    return otherValue;
}

enum class MetadataKind : uint8_t {
    BASIC,
    BROADCAST,
    INNER_RUN,
    MATERIALIZED_PERIOD,
};

enum class LoaderKind : uint8_t {
    CONTIGUOUS,
    MATERIALIZED_SCALAR,
    GENERAL_BROADCAST,
    FLAT_REPEAT,
    UNALIGNED_REPEAT,
};

enum class PipelineKind : uint8_t {
    NONE,
    REUSED_SELF,
    REUSED_OTHER,
};

enum class MaterializeKind : uint8_t {
    NONE,
    REUSED_ROWS,
};

enum class MainloopKind : uint8_t {
    DENSE_TILES,
    ALIGNED_ONE_TILE,
    SCALAR_BROADCAST,
    INNER_RUN,
    MATERIALIZED_PERIOD,
    CROSS_SCALAR_PERIOD,
};

template <MetadataKind Metadata, MainloopKind Mainloop,
    LoaderKind Loader = LoaderKind::CONTIGUOUS, OperandSide Side = OperandSide::SELF,
    PipelineKind Pipeline = PipelineKind::NONE, bool PaddedRows = false,
    bool ReusedSelfSingleBuffer = false, bool CompactGather = false,
    bool ResidentReuse = false, bool CrossOuterReuse = false>
struct PolicySpec {
    static constexpr MetadataKind METADATA = Metadata;
    static constexpr MainloopKind MAINLOOP = Mainloop;
    static constexpr LoaderKind LOADER = Loader;
    static constexpr OperandSide SIDE = Side;
    static constexpr PipelineKind PIPELINE = Pipeline;
    static constexpr bool IS_MATERIALIZED_PERIOD = Mainloop == MainloopKind::MATERIALIZED_PERIOD;
    static constexpr bool IS_PADDED_MATERIALIZED_PERIOD = PaddedRows;
    static constexpr bool IS_CROSS_SCALAR_PERIOD = Mainloop == MainloopKind::CROSS_SCALAR_PERIOD;
    static constexpr bool IS_REUSED_SELF_SINGLE_BUFFER = ReusedSelfSingleBuffer;
    static constexpr bool IS_COMPACT_GATHER = CompactGather;
    static constexpr bool IS_RESIDENT_REUSE = ResidentReuse;
    static constexpr bool IS_CROSS_OUTER_REUSE = CrossOuterReuse;
};

template <BroadcastKey Key>
struct KernelPolicy;

template <> struct KernelPolicy<BroadcastKey::CONTIGUOUS>
    : PolicySpec<MetadataKind::BASIC, MainloopKind::DENSE_TILES> {};
template <> struct KernelPolicy<BroadcastKey::ALIGNED_ONE_TILE>
    : PolicySpec<MetadataKind::BASIC, MainloopKind::ALIGNED_ONE_TILE> {};
template <> struct KernelPolicy<BroadcastKey::SELF_SCALAR>
    : PolicySpec<MetadataKind::BASIC, MainloopKind::SCALAR_BROADCAST> {};
template <> struct KernelPolicy<BroadcastKey::OTHER_SCALAR>
    : PolicySpec<MetadataKind::BASIC, MainloopKind::SCALAR_BROADCAST,
        LoaderKind::CONTIGUOUS, OperandSide::OTHER> {};
template <> struct KernelPolicy<BroadcastKey::GENERAL_BROADCAST>
    : PolicySpec<MetadataKind::BROADCAST, MainloopKind::DENSE_TILES,
        LoaderKind::GENERAL_BROADCAST> {};
template <> struct KernelPolicy<BroadcastKey::SELF_FLAT_REPEAT>
    : PolicySpec<MetadataKind::BASIC, MainloopKind::DENSE_TILES, LoaderKind::FLAT_REPEAT> {};
template <> struct KernelPolicy<BroadcastKey::OTHER_FLAT_REPEAT>
    : PolicySpec<MetadataKind::BASIC, MainloopKind::DENSE_TILES,
        LoaderKind::FLAT_REPEAT, OperandSide::OTHER> {};
template <> struct KernelPolicy<BroadcastKey::SELF_UNALIGNED_REPEAT>
    : PolicySpec<MetadataKind::BASIC, MainloopKind::DENSE_TILES, LoaderKind::UNALIGNED_REPEAT> {};
template <> struct KernelPolicy<BroadcastKey::OTHER_UNALIGNED_REPEAT>
    : PolicySpec<MetadataKind::BASIC, MainloopKind::DENSE_TILES,
        LoaderKind::UNALIGNED_REPEAT, OperandSide::OTHER> {};
template <> struct KernelPolicy<BroadcastKey::INNER_RUN>
    : PolicySpec<MetadataKind::INNER_RUN, MainloopKind::INNER_RUN> {};
template <> struct KernelPolicy<BroadcastKey::INNER_RUN_REUSED_SELF_PIPELINE>
    : PolicySpec<MetadataKind::INNER_RUN, MainloopKind::INNER_RUN,
        LoaderKind::CONTIGUOUS, OperandSide::SELF, PipelineKind::REUSED_SELF> {};
template <> struct KernelPolicy<BroadcastKey::INNER_RUN_REUSED_OTHER_PIPELINE>
    : PolicySpec<MetadataKind::INNER_RUN, MainloopKind::INNER_RUN,
        LoaderKind::CONTIGUOUS, OperandSide::OTHER, PipelineKind::REUSED_OTHER> {};
template <> struct KernelPolicy<BroadcastKey::INNER_RUN_REUSED_SELF_SINGLE_BUFFER>
    : PolicySpec<MetadataKind::INNER_RUN, MainloopKind::INNER_RUN,
        LoaderKind::CONTIGUOUS, OperandSide::SELF, PipelineKind::NONE,
        false, true> {};
template <> struct KernelPolicy<BroadcastKey::INNER_RUN_REUSED_SELF_COMPACT_GATHER>
    : PolicySpec<MetadataKind::INNER_RUN, MainloopKind::INNER_RUN,
        LoaderKind::CONTIGUOUS, OperandSide::SELF, PipelineKind::REUSED_SELF,
        false, false, true> {};
template <> struct KernelPolicy<BroadcastKey::INNER_RUN_REUSED_SELF_RESIDENT_GATHER>
    : PolicySpec<MetadataKind::INNER_RUN, MainloopKind::INNER_RUN,
        LoaderKind::CONTIGUOUS, OperandSide::SELF, PipelineKind::REUSED_SELF,
        false, false, true, true> {};
template <> struct KernelPolicy<BroadcastKey::INNER_RUN_REUSED_OTHER_COMPACT_GATHER>
    : PolicySpec<MetadataKind::INNER_RUN, MainloopKind::INNER_RUN,
        LoaderKind::CONTIGUOUS, OperandSide::OTHER, PipelineKind::REUSED_OTHER,
        false, false, true> {};
template <> struct KernelPolicy<BroadcastKey::INNER_RUN_REUSED_OTHER_RESIDENT_GATHER>
    : PolicySpec<MetadataKind::INNER_RUN, MainloopKind::INNER_RUN,
        LoaderKind::CONTIGUOUS, OperandSide::OTHER, PipelineKind::REUSED_OTHER,
        false, false, true, true> {};
template <> struct KernelPolicy<BroadcastKey::INNER_RUN_REUSED_SELF_RESIDENT_SINGLE_BUFFER>
    : PolicySpec<MetadataKind::INNER_RUN, MainloopKind::INNER_RUN,
        LoaderKind::CONTIGUOUS, OperandSide::SELF, PipelineKind::NONE,
        false, true, false, true> {};
template <> struct KernelPolicy<BroadcastKey::INNER_RUN_REUSED_OTHER_RESIDENT_SINGLE_BUFFER>
    : PolicySpec<MetadataKind::INNER_RUN, MainloopKind::INNER_RUN,
        LoaderKind::CONTIGUOUS, OperandSide::OTHER, PipelineKind::NONE,
        false, false, false, true> {};
template <> struct KernelPolicy<BroadcastKey::INNER_RUN_REUSED_SELF_RESIDENT_PIPELINE>
    : PolicySpec<MetadataKind::INNER_RUN, MainloopKind::INNER_RUN,
        LoaderKind::CONTIGUOUS, OperandSide::SELF, PipelineKind::REUSED_SELF,
        false, false, false, true> {};
template <> struct KernelPolicy<BroadcastKey::INNER_RUN_REUSED_OTHER_RESIDENT_PIPELINE>
    : PolicySpec<MetadataKind::INNER_RUN, MainloopKind::INNER_RUN,
        LoaderKind::CONTIGUOUS, OperandSide::OTHER, PipelineKind::REUSED_OTHER,
        false, false, false, true> {};
template <> struct KernelPolicy<BroadcastKey::INNER_RUN_REUSED_SELF_CROSS_OUTER>
    : PolicySpec<MetadataKind::INNER_RUN, MainloopKind::INNER_RUN,
        LoaderKind::CONTIGUOUS, OperandSide::SELF, PipelineKind::NONE,
        false, true, false, true, true> {};
template <> struct KernelPolicy<BroadcastKey::INNER_RUN_REUSED_OTHER_CROSS_OUTER>
    : PolicySpec<MetadataKind::INNER_RUN, MainloopKind::INNER_RUN,
        LoaderKind::CONTIGUOUS, OperandSide::OTHER, PipelineKind::NONE,
        false, false, false, true, true> {};
template <> struct KernelPolicy<BroadcastKey::MATERIALIZED_PERIOD_SELF>
    : PolicySpec<MetadataKind::MATERIALIZED_PERIOD, MainloopKind::MATERIALIZED_PERIOD> {};
template <> struct KernelPolicy<BroadcastKey::MATERIALIZED_PERIOD_OTHER>
    : PolicySpec<MetadataKind::MATERIALIZED_PERIOD, MainloopKind::MATERIALIZED_PERIOD,
        LoaderKind::CONTIGUOUS, OperandSide::OTHER> {};
template <> struct KernelPolicy<BroadcastKey::PADDED_MATERIALIZED_PERIOD_SELF>
    : PolicySpec<MetadataKind::MATERIALIZED_PERIOD, MainloopKind::MATERIALIZED_PERIOD,
        LoaderKind::CONTIGUOUS, OperandSide::SELF, PipelineKind::NONE, true> {};
template <> struct KernelPolicy<BroadcastKey::PADDED_MATERIALIZED_PERIOD_OTHER>
    : PolicySpec<MetadataKind::MATERIALIZED_PERIOD, MainloopKind::MATERIALIZED_PERIOD,
        LoaderKind::CONTIGUOUS, OperandSide::OTHER, PipelineKind::NONE, true> {};
template <> struct KernelPolicy<BroadcastKey::CROSS_PERIOD_SELF_SCALAR>
    : PolicySpec<MetadataKind::INNER_RUN, MainloopKind::CROSS_SCALAR_PERIOD> {};
template <> struct KernelPolicy<BroadcastKey::CROSS_PERIOD_OTHER_SCALAR>
    : PolicySpec<MetadataKind::INNER_RUN, MainloopKind::CROSS_SCALAR_PERIOD,
        LoaderKind::CONTIGUOUS, OperandSide::OTHER> {};

struct BroadcastMetadata {
    __aicore__ inline void Load(const BroadcastTiling &tiling)
    {
        rank = tiling.rank;
        for (uint32_t i = 0; i < MAX_BROADCAST_DIMS; ++i) {
            outputShape[i] = tiling.outputShape[i];
            selfStride[i] = tiling.selfStride[i];
            otherStride[i] = tiling.otherStride[i];
        }
    }

    uint32_t rank = 0;
    uint64_t outputShape[MAX_BROADCAST_DIMS] = {};
    uint64_t selfStride[MAX_BROADCAST_DIMS] = {};
    uint64_t otherStride[MAX_BROADCAST_DIMS] = {};
};

struct InnerRunMetadata {
    __aicore__ inline void Load(const BroadcastTiling &tiling)
    {
        runElements = tiling.runElements;
        rowCount = tiling.rowCount;
        periodRows = tiling.periodRows;
        selfRowStep = tiling.selfRowStep;
        otherRowStep = tiling.otherRowStep;
        periodAxis = tiling.periodAxis;
        segmentCount = tiling.segmentCount;
        selfMode = tiling.selfMode;
        otherMode = tiling.otherMode;
        batchRows = tiling.batchRows;
    }

    template <OperandSide Side>
    __aicore__ inline uint64_t RowStep() const
    {
        if constexpr (Side == OperandSide::SELF) {
            return selfRowStep;
        }
        return otherRowStep;
    }

    template <OperandSide Side>
    __aicore__ inline uint32_t Mode() const
    {
        if constexpr (Side == OperandSide::SELF) {
            return selfMode;
        }
        return otherMode;
    }

    uint64_t runElements = 0;
    uint64_t rowCount = 0;
    uint64_t periodRows = 0;
    uint64_t selfRowStep = 0;
    uint64_t otherRowStep = 0;
    uint32_t periodAxis = MAX_BROADCAST_DIMS;
    uint32_t segmentCount = 0;
    uint32_t selfMode = INNER_RUN_CONTIGUOUS;
    uint32_t otherMode = INNER_RUN_CONTIGUOUS;
    uint32_t batchRows = 1;
};

struct MaterializedPeriodMetadata {
    __aicore__ inline void Load(const BroadcastTiling &tiling)
    {
        periodElements = static_cast<uint32_t>(tiling.periodElements);
        repeatElements = static_cast<uint32_t>(tiling.repeatElements);
        periodCount = tiling.periodCount;
        paddedRepeatElements = tiling.paddedRepeatElements;
    }

    uint64_t periodCount = 0;
    uint32_t periodElements = 0;
    uint32_t repeatElements = 0;
    uint32_t paddedRepeatElements = 0;
};

struct InnerRunPeriodWork {
    uint64_t selfBase;
    uint64_t otherBase;
    uint64_t outputOffset;
    uint64_t rowCount;
};

struct CompactGatherPeriodGroupWork {
    uint64_t selfBase;
    uint64_t otherBase;
    uint64_t outputOffset;
    uint32_t rowCount;
};

struct InnerRunTileWork {
    uint64_t selfBase;
    uint64_t otherBase;
    uint64_t outputOffset;
    uint64_t rowCount;
    uint64_t segmentOffset;
    uint32_t validLength;
};

struct CrossOuterReusePlan {
    uint64_t outerCount = 0;
    uint64_t uniquePeriodCount = 0;
    uint64_t reusedOuterStride = 0;
    uint64_t outerOutputStride = 0;
};

struct ScalarBatchWork {
    uint64_t scalarOffset;
    uint64_t outputOffset;
    uint64_t rowCount;
    uint64_t scalarStep;
    uint32_t computeLength;
};

struct MaterializedPeriodWork {
    uint64_t outputOffset;
    uint64_t materializedOffset;
};

struct CrossScalarPeriodWork {
    uint64_t outputOffset;
    uint64_t scalarOffset;
};

struct ResourcePlan {
    bool initializeSelf = true;
    bool initializeOther = true;
    uint32_t selfBatchRows = 1;
    uint32_t otherBatchRows = 1;
    uint32_t selfGuardElements = 0;
    uint32_t otherGuardElements = 0;
    uint32_t outputBatchRows = 1;
    uint32_t computeElements = 0;
    uint32_t materializedElements = 0;
};

// GENERAL 每个 tile 只做一次 mixed-radix 解码；后续元素通过坐标进位和
// stride 加减推进，避免为 self/other 分别执行逐元素除法和取模。
struct GeneralBroadcastCursor {
    __aicore__ inline void Init(uint64_t outputOffset, const BroadcastMetadata &metadata)
    {
        selfOffset = 0;
        otherOffset = 0;
        for (uint32_t dimension = metadata.rank; dimension > 0; --dimension) {
            const uint32_t index = dimension - 1;
            const uint64_t coordinate = outputOffset % metadata.outputShape[index];
            outputOffset /= metadata.outputShape[index];
            coordinates[index] = coordinate;
            selfOffset += coordinate * metadata.selfStride[index];
            otherOffset += coordinate * metadata.otherStride[index];
        }
    }

    template <OperandSide Side>
    __aicore__ inline uint64_t Offset() const
    {
        if constexpr (Side == OperandSide::SELF) {
            return selfOffset;
        }
        return otherOffset;
    }

    __aicore__ inline void Advance(const BroadcastMetadata &metadata)
    {
        for (uint32_t dimension = metadata.rank; dimension > 0; --dimension) {
            const uint32_t index = dimension - 1;
            const uint64_t nextCoordinate = coordinates[index] + 1;
            if (nextCoordinate < metadata.outputShape[index]) {
                coordinates[index] = nextCoordinate;
                selfOffset += metadata.selfStride[index];
                otherOffset += metadata.otherStride[index];
                return;
            }

            selfOffset -= coordinates[index] * metadata.selfStride[index];
            otherOffset -= coordinates[index] * metadata.otherStride[index];
            coordinates[index] = 0;
        }
    }

    uint64_t selfOffset = 0;
    uint64_t otherOffset = 0;
    uint64_t coordinates[MAX_BROADCAST_DIMS] = {};
};

// INNER_RUN 的每核广播游标。Init 同时解码两侧输入的起始地址，避免对
// 同一个 output offset 做两遍 ND 除法/取模；后续 chunk 只做线性推进。
// period 结束时不能使用单个固定 carry，因为动态 N-D 广播的高维进位是
// mixed-radix 的：某一维回绕后还可能继续向更高维进位。
struct InnerRunBroadcastCursor {
    __aicore__ inline void Init(uint64_t initialOutputOffset, const BroadcastMetadata &metadata)
    {
        outputOffset = initialOutputOffset;
        selfOffset = 0;
        otherOffset = 0;

        uint64_t remaining = initialOutputOffset;
        for (uint32_t dimension = metadata.rank;
             dimension > 0;
             --dimension) {
            const uint32_t index = dimension - 1;
            const uint64_t coordinate =
                remaining % metadata.outputShape[index];
            remaining /= metadata.outputShape[index];
            coordinates[index] = coordinate;
            selfOffset += coordinate * metadata.selfStride[index];
            otherOffset += coordinate * metadata.otherStride[index];
        }
    }

    __aicore__ inline uint64_t RowInPeriod(uint32_t periodAxis) const
    {
        return periodAxis < MAX_BROADCAST_DIMS
            ? coordinates[periodAxis]
            : 0;
    }

    __aicore__ inline void AdvanceRows(
        uint64_t rowCount,
        const BroadcastMetadata &broadcast,
        const InnerRunMetadata &innerRun)
    {
        outputOffset += rowCount * innerRun.runElements;
        selfOffset += rowCount * innerRun.selfRowStep;
        otherOffset += rowCount * innerRun.otherRowStep;

        // outerAxis 不存在时 runCount=1，正常调度不会请求下一 chunk。
        // 保留防御分支，避免用哨兵下标访问 coordinates。
        if (innerRun.periodAxis >= MAX_BROADCAST_DIMS) {
            return;
        }

        coordinates[innerRun.periodAxis] += rowCount;
        if (coordinates[innerRun.periodAxis] <
            broadcast.outputShape[innerRun.periodAxis]) {
            return;
        }

        // 当前 chunk 保证不跨 period，所以这里只会恰好走到行轴末尾。
        // 先回绕行轴，再把进位逐级传播到更高维；size-1 维会自然继续
        // 进位，stride=0 的广播维不会改变对应输入地址。
        coordinates[innerRun.periodAxis] = 0;
        selfOffset -= broadcast.outputShape[innerRun.periodAxis] *
            innerRun.selfRowStep;
        otherOffset -= broadcast.outputShape[innerRun.periodAxis] *
            innerRun.otherRowStep;
        for (uint32_t dimension = innerRun.periodAxis;
             dimension > 0;
             --dimension) {
            const uint32_t index = dimension - 1;
            const uint64_t nextCoordinate = coordinates[index] + 1;
            if (nextCoordinate < broadcast.outputShape[index]) {
                coordinates[index] = nextCoordinate;
                selfOffset += broadcast.selfStride[index];
                otherOffset += broadcast.otherStride[index];
                return;
            }

            selfOffset -= coordinates[index] * broadcast.selfStride[index];
            otherOffset -= coordinates[index] * broadcast.otherStride[index];
            coordinates[index] = 0;
        }
    }

    uint64_t outputOffset = 0;
    uint64_t selfOffset = 0;
    uint64_t otherOffset = 0;
    uint64_t coordinates[MAX_BROADCAST_DIMS] = {};
};

struct InnerRunWorkIterator {
    __aicore__ inline void Init(const BroadcastMetadata &broadcast, const InnerRunMetadata &innerRun)
    {
        const uint64_t blockIndex =
            static_cast<uint64_t>(AscendC::GetBlockIdx());
        const uint64_t blockCount =
            static_cast<uint64_t>(AscendC::GetBlockNum());
        const uint64_t rowsPerBlock = innerRun.rowCount / blockCount;
        const uint64_t extraRows = innerRun.rowCount % blockCount;
        nextRow = blockIndex * rowsPerBlock +
            (blockIndex < extraRows ? blockIndex : extraRows);
        endRow = nextRow + rowsPerBlock +
            static_cast<uint64_t>(blockIndex < extraRows);
        cursor.Init(nextRow * innerRun.runElements, broadcast);
    }

    __aicore__ inline bool Next(
        const BroadcastMetadata &broadcast,
        const InnerRunMetadata &innerRun,
        InnerRunPeriodWork &work)
    {
        if (nextRow >= endRow) {
            return false;
        }

        const uint64_t remainingCoreRows = endRow - nextRow;
        const uint64_t rowInPeriod =
            cursor.RowInPeriod(innerRun.periodAxis);
        const uint64_t rowsUntilPeriodEnd =
            innerRun.periodRows - rowInPeriod;
        const uint64_t chunkRows = remainingCoreRows < rowsUntilPeriodEnd
            ? remainingCoreRows
            : rowsUntilPeriodEnd;
        work.selfBase = cursor.selfOffset;
        work.otherBase = cursor.otherOffset;
        work.outputOffset = cursor.outputOffset;
        work.rowCount = chunkRows;

        nextRow += chunkRows;
        if (nextRow < endRow) {
            cursor.AdvanceRows(chunkRows, broadcast, innerRun);
        }
        return true;
    }

private:
    uint64_t nextRow = 0;
    uint64_t endRow = 0;
    InnerRunBroadcastCursor cursor;
};

struct CompactGatherPeriodWorkIterator {
    __aicore__ inline void Init(
        const BroadcastMetadata &broadcast,
        const InnerRunMetadata &innerRun)
    {
        const uint64_t periodCount =
            innerRun.rowCount / innerRun.periodRows;
        InitWithPeriodCount(broadcast, innerRun, periodCount);
    }

    __aicore__ inline void InitWithPeriodCount(
        const BroadcastMetadata &broadcast,
        const InnerRunMetadata &innerRun,
        uint64_t periodCount)
    {
        const uint64_t blockIndex =
            static_cast<uint64_t>(AscendC::GetBlockIdx());
        const uint64_t blockCount =
            static_cast<uint64_t>(AscendC::GetBlockNum());
        const uint64_t periodsPerBlock = periodCount / blockCount;
        const uint64_t extraPeriods = periodCount % blockCount;
        nextPeriod = blockIndex * periodsPerBlock +
            (blockIndex < extraPeriods ? blockIndex : extraPeriods);
        endPeriod = nextPeriod + periodsPerBlock +
            static_cast<uint64_t>(blockIndex < extraPeriods);
        cursor.Init(
            nextPeriod * innerRun.periodRows * innerRun.runElements,
            broadcast);
    }

    __aicore__ inline bool Next(
        const BroadcastMetadata &broadcast,
        const InnerRunMetadata &innerRun,
        InnerRunPeriodWork &work)
    {
        if (nextPeriod >= endPeriod) {
            return false;
        }

        work.selfBase = cursor.selfOffset;
        work.otherBase = cursor.otherOffset;
        work.outputOffset = cursor.outputOffset;
        work.rowCount = innerRun.periodRows;
        ++nextPeriod;
        if (nextPeriod < endPeriod) {
            cursor.AdvanceRows(
                innerRun.periodRows, broadcast, innerRun);
        }
        return true;
    }

private:
    uint64_t nextPeriod = 0;
    uint64_t endPeriod = 0;
    InnerRunBroadcastCursor cursor;
};

struct CompactGatherPeriodPairWorkIterator {
    __aicore__ inline void Init(
        const BroadcastMetadata &broadcast,
        const InnerRunMetadata &innerRun)
    {
        iterator.Init(broadcast, innerRun);
    }

    template <OperandSide ReusedSide>
    __aicore__ inline bool Next(
        const BroadcastMetadata &broadcast,
        const InnerRunMetadata &innerRun,
        CompactGatherPeriodGroupWork &group)
    {
        InnerRunPeriodWork first{};
        if (hasPending) {
            first = pending;
            hasPending = false;
        } else if (!iterator.Next(broadcast, innerRun, first)) {
            return false;
        }

        group.selfBase = first.selfBase;
        group.otherBase = first.otherBase;
        group.outputOffset = first.outputOffset;
        group.rowCount = static_cast<uint32_t>(first.rowCount);

        InnerRunPeriodWork second{};
        if (!iterator.Next(broadcast, innerRun, second)) {
            return true;
        }
        const uint64_t firstElements =
            first.rowCount * innerRun.runElements;
        constexpr OperandSide ChangingSide = OPPOSITE_SIDE<ReusedSide>;
        const uint64_t firstReusedBase = SelectOperandValue<ReusedSide>(
            first.selfBase, first.otherBase);
        const uint64_t secondReusedBase = SelectOperandValue<ReusedSide>(
            second.selfBase, second.otherBase);
        const uint64_t firstChangingBase = SelectOperandValue<ChangingSide>(
            first.selfBase, first.otherBase);
        const uint64_t secondChangingBase = SelectOperandValue<ChangingSide>(
            second.selfBase, second.otherBase);
        if (first.rowCount == innerRun.periodRows &&
            second.rowCount == innerRun.periodRows &&
            secondReusedBase == firstReusedBase &&
            secondChangingBase == firstChangingBase + firstElements &&
            second.outputOffset == first.outputOffset + firstElements) {
            group.rowCount += static_cast<uint32_t>(second.rowCount);
        } else {
            pending = second;
            hasPending = true;
        }
        return true;
    }

private:
    CompactGatherPeriodWorkIterator iterator;
    InnerRunPeriodWork pending{};
    bool hasPending = false;
};

struct MaterializedPeriodWorkIterator {
    __aicore__ inline void Init(const MaterializedPeriodMetadata &metadata)
    {
        const uint64_t blockIndex =
            static_cast<uint64_t>(AscendC::GetBlockIdx());
        const uint64_t blockCount =
            static_cast<uint64_t>(AscendC::GetBlockNum());
        const uint64_t periodsPerBlock = metadata.periodCount / blockCount;
        const uint64_t extraPeriods = metadata.periodCount % blockCount;
        nextPeriod = blockIndex * periodsPerBlock +
            (blockIndex < extraPeriods ? blockIndex : extraPeriods);
        endPeriod = nextPeriod + periodsPerBlock +
            static_cast<uint64_t>(blockIndex < extraPeriods);
    }

    __aicore__ inline bool Next(const MaterializedPeriodMetadata &metadata, MaterializedPeriodWork &work)
    {
        if (nextPeriod >= endPeriod) {
            return false;
        }
        work.outputOffset =
            nextPeriod * static_cast<uint64_t>(metadata.periodElements);
        work.materializedOffset =
            nextPeriod * static_cast<uint64_t>(metadata.repeatElements);
        ++nextPeriod;
        return true;
    }

private:
    uint64_t nextPeriod = 0;
    uint64_t endPeriod = 0;
};

struct CrossScalarPeriodWorkIterator {
    __aicore__ inline void Init(const InnerRunMetadata &metadata)
    {
        const uint64_t periodCount =
            metadata.rowCount / metadata.periodRows;
        const uint64_t blockIndex =
            static_cast<uint64_t>(AscendC::GetBlockIdx());
        const uint64_t blockCount =
            static_cast<uint64_t>(AscendC::GetBlockNum());
        const uint64_t periodsPerBlock = periodCount / blockCount;
        const uint64_t extraPeriods = periodCount % blockCount;
        nextPeriod = blockIndex * periodsPerBlock +
            (blockIndex < extraPeriods ? blockIndex : extraPeriods);
        endPeriod = nextPeriod + periodsPerBlock +
            static_cast<uint64_t>(blockIndex < extraPeriods);
    }

    __aicore__ inline bool Next(const InnerRunMetadata &metadata, CrossScalarPeriodWork &work)
    {
        if (nextPeriod >= endPeriod) {
            return false;
        }
        const uint64_t periodElements =
            metadata.periodRows * metadata.runElements;
        work.outputOffset = nextPeriod * periodElements;
        work.scalarOffset = nextPeriod * metadata.periodRows;
        ++nextPeriod;
        return true;
    }

private:
    uint64_t nextPeriod = 0;
    uint64_t endPeriod = 0;
};

template <PipelineKind Pipeline>
struct QueueConfiguration {
    static constexpr uint32_t SELF_DEPTH =
        Pipeline == PipelineKind::REUSED_OTHER
        ? DOUBLE_BUFFER
        : SINGLE_BUFFER;
    static constexpr uint32_t OTHER_DEPTH =
        Pipeline == PipelineKind::REUSED_SELF
        ? DOUBLE_BUFFER
        : SINGLE_BUFFER;
    static constexpr uint32_t OUTPUT_DEPTH =
        Pipeline == PipelineKind::NONE
        ? SINGLE_BUFFER
        : DOUBLE_BUFFER;
};

static_assert(
    QueueConfiguration<KernelPolicy<BroadcastKey::INNER_RUN>::PIPELINE>
        ::SELF_DEPTH == SINGLE_BUFFER &&
    QueueConfiguration<KernelPolicy<BroadcastKey::INNER_RUN>::PIPELINE>
        ::OTHER_DEPTH == SINGLE_BUFFER &&
    QueueConfiguration<KernelPolicy<BroadcastKey::INNER_RUN>::PIPELINE>
        ::OUTPUT_DEPTH == SINGLE_BUFFER,
    "key 0-9 must use single-buffer queues");
static_assert(
    QueueConfiguration<KernelPolicy<
        BroadcastKey::MATERIALIZED_PERIOD_SELF>::PIPELINE>
        ::SELF_DEPTH == SINGLE_BUFFER &&
    QueueConfiguration<KernelPolicy<
        BroadcastKey::MATERIALIZED_PERIOD_SELF>::PIPELINE>
        ::OTHER_DEPTH == SINGLE_BUFFER &&
    QueueConfiguration<KernelPolicy<
        BroadcastKey::MATERIALIZED_PERIOD_SELF>::PIPELINE>
        ::OUTPUT_DEPTH == SINGLE_BUFFER,
    "materialized-period policies must remain single-buffered");
static_assert(
    QueueConfiguration<KernelPolicy<
        BroadcastKey::PADDED_MATERIALIZED_PERIOD_SELF>::PIPELINE>
        ::SELF_DEPTH == SINGLE_BUFFER &&
    QueueConfiguration<KernelPolicy<
        BroadcastKey::PADDED_MATERIALIZED_PERIOD_SELF>::PIPELINE>
        ::OTHER_DEPTH == SINGLE_BUFFER &&
    QueueConfiguration<KernelPolicy<
        BroadcastKey::PADDED_MATERIALIZED_PERIOD_SELF>::PIPELINE>
        ::OUTPUT_DEPTH == SINGLE_BUFFER,
    "padded materialized-period policies must remain single-buffered");
static_assert(
    QueueConfiguration<KernelPolicy<
        BroadcastKey::INNER_RUN_REUSED_SELF_PIPELINE>::PIPELINE>
        ::SELF_DEPTH == SINGLE_BUFFER &&
    QueueConfiguration<KernelPolicy<
        BroadcastKey::INNER_RUN_REUSED_SELF_PIPELINE>::PIPELINE>
        ::OTHER_DEPTH == DOUBLE_BUFFER &&
    QueueConfiguration<KernelPolicy<
        BroadcastKey::INNER_RUN_REUSED_SELF_PIPELINE>::PIPELINE>
        ::OUTPUT_DEPTH == DOUBLE_BUFFER,
    "reused-self pipeline must double-buffer other and output");
static_assert(
    QueueConfiguration<KernelPolicy<
        BroadcastKey::INNER_RUN_REUSED_OTHER_PIPELINE>::PIPELINE>
        ::SELF_DEPTH == DOUBLE_BUFFER &&
    QueueConfiguration<KernelPolicy<
        BroadcastKey::INNER_RUN_REUSED_OTHER_PIPELINE>::PIPELINE>
        ::OTHER_DEPTH == SINGLE_BUFFER &&
    QueueConfiguration<KernelPolicy<
        BroadcastKey::INNER_RUN_REUSED_OTHER_PIPELINE>::PIPELINE>
        ::OUTPUT_DEPTH == DOUBLE_BUFFER,
    "reused-other pipeline must double-buffer self and output");

__aicore__ inline uint32_t AlignUp(uint32_t value, uint32_t alignment);

// MTE3 owner：唯一持有 VECOUT queue 和输出 GM。Kernel 只决定何时写出，
// 这里统一维护 DeQue -> DMA -> FreeTensor 的生命周期。
template <uint32_t QueueDepth, bool AliasInt32Scratch = false>
class OutputEpilogue {
public:
    __aicore__ inline void Init(
        AscendC::TPipe &pipe,
        GM_ADDR output,
        const BroadcastTiling &tiling,
        const ResourcePlan &plan)
    {
        this->tileElements = tiling.tileElements;
        outputGm.SetGlobalBuffer((__gm__ uint8_t *)output, tiling.totalElements);
        const uint32_t outputElementBytes =
            AliasInt32Scratch ? sizeof(int32_t) : sizeof(uint8_t);
        const uint32_t outputBytes = AlignUp(
            tiling.tileElements * outputElementBytes, UB_ALIGN_BYTES);
        pipe.InitBuffer(outputQueue, QueueDepth, outputBytes * plan.outputBatchRows);
    }

    __aicore__ inline AscendC::LocalTensor<uint8_t> Alloc()
    {
        return outputQueue.template AllocTensor<uint8_t>();
    }

    __aicore__ inline void EnQue(AscendC::LocalTensor<uint8_t> local)
    {
        outputQueue.EnQue(local);
    }

    __aicore__ inline void Copy(uint64_t offset, uint32_t validLength)
    {
        AscendC::LocalTensor<uint8_t> outputLocal =
            outputQueue.template DeQue<uint8_t>();
        AscendC::DataCopyExtParams copyParams{1, validLength, 0, 0, 0};
        AscendC::DataCopyPad(outputGm[offset], outputLocal, copyParams);
        outputQueue.FreeTensor(outputLocal);
    }

    __aicore__ inline void CopyRows(uint64_t offset, uint32_t rowCount, uint32_t validLength)
    {
        CopyRowsWithPitch(offset, rowCount, validLength, tileElements);
    }

    __aicore__ inline void CopyRowsWithPitch(
        uint64_t offset,
        uint32_t rowCount,
        uint32_t validLength,
        uint32_t sourceRowPitch)
    {
        CopyStridedRows(offset, rowCount, validLength, sourceRowPitch, validLength);
    }

    __aicore__ inline void CopyStridedRows(
        uint64_t offset,
        uint32_t rowCount,
        uint32_t validLength,
        uint32_t sourceRowPitch,
        uint64_t destinationRowPitch)
    {
        // VECOUT 中每行占 sourceRowPitch 字节。srcStride 的单位
        // 是 32B block；UB -> GM 的 dstStride 以字节计。对单 segment
        // 输出，destinationRowPitch == validLength；多 segment INNER_RUN
        // 则使用 runElements，避免把下一逻辑行的尾 segment 紧贴写出。
        AscendC::LocalTensor<uint8_t> outputLocal =
            outputQueue.template DeQue<uint8_t>();
        const uint32_t paddedRowBytes =
            AlignUp(validLength, UB_ALIGN_BYTES);
        const uint32_t sourceGapBlocks =
            (sourceRowPitch - paddedRowBytes) / UB_ALIGN_BYTES;
        const uint32_t destinationGapBytes = static_cast<uint32_t>(destinationRowPitch - validLength);
        AscendC::DataCopyExtParams copyParams{
            static_cast<uint16_t>(rowCount),
            validLength,
            sourceGapBlocks,
            destinationGapBytes,
            0,
        };
        AscendC::DataCopyPad(outputGm[offset], outputLocal, copyParams);
        outputQueue.FreeTensor(outputLocal);
    }

    __aicore__ inline AscendC::DataCopyExtParams BuildStridedRowsParams(
        uint32_t rowCount,
        uint32_t validLength,
        uint32_t sourceRowPitch,
        uint64_t destinationRowPitch)
    {
        const uint32_t paddedRowBytes =
            AlignUp(validLength, UB_ALIGN_BYTES);
        const uint32_t sourceGapBlocks =
            (sourceRowPitch - paddedRowBytes) / UB_ALIGN_BYTES;
        const uint32_t destinationGapBytes =
            static_cast<uint32_t>(destinationRowPitch - validLength);
        return AscendC::DataCopyExtParams{
            static_cast<uint16_t>(rowCount),
            validLength,
            sourceGapBlocks,
            destinationGapBytes,
            0,
        };
    }

    __aicore__ inline void CopyStridedRowsWithParams(
        uint64_t offset,
        const AscendC::DataCopyExtParams &copyParams)
    {
        AscendC::LocalTensor<uint8_t> outputLocal =
            outputQueue.template DeQue<uint8_t>();
        AscendC::DataCopyPad(outputGm[offset], outputLocal, copyParams);
        outputQueue.FreeTensor(outputLocal);
    }

    __aicore__ inline void CopyPackedPanel(
        uint64_t offset, uint32_t panelElements)
    {
        // Grouped cross-outer output is laid out in exactly the same
        // (outer,row,column) order in UB and GM. One panel command therefore
        // replaces every per-batch strided write without changing bytes.
        AscendC::LocalTensor<uint8_t> outputLocal =
            outputQueue.template DeQue<uint8_t>();
        AscendC::DataCopyExtParams copyParams{1, panelElements, 0, 0, 0};
        AscendC::DataCopyPad(
            outputGm[offset], outputLocal, copyParams);
        outputQueue.FreeTensor(outputLocal);
    }

    __aicore__ inline void CopyGroupedBatch(
        uint64_t offset,
        uint32_t outerCount,
        uint32_t batchRows,
        uint32_t periodRows,
        uint32_t validLength)
    {
        // UB stores the current batch for every owned outer row contiguously.
        // In GM, consecutive outer blocks are separated by the unprocessed
        // remainder of the period. One 2-D MTE3 keeps that bounded scatter in
        // a single command without retaining the complete G x period panel.
        AscendC::LocalTensor<uint8_t> outputLocal =
            outputQueue.template DeQue<uint8_t>();
        const uint32_t blockBytes = batchRows * validLength;
        const uint32_t destinationGapBytes =
            (periodRows - batchRows) * validLength;
        AscendC::DataCopyExtParams copyParams{
            static_cast<uint16_t>(outerCount),
            blockBytes,
            0,
            destinationGapBytes,
            0,
        };
        AscendC::DataCopyPad(outputGm[offset], outputLocal, copyParams);
        outputQueue.FreeTensor(outputLocal);
    }

    __aicore__ inline void CopyAligned(uint64_t offset, uint32_t length)
    {
        AscendC::LocalTensor<uint8_t> outputLocal =
            outputQueue.template DeQue<uint8_t>();
        AscendC::DataCopy(outputGm[offset], outputLocal, length);
        outputQueue.FreeTensor(outputLocal);
    }

private:
    AscendC::TQue<AscendC::TPosition::VECOUT, QueueDepth> outputQueue;
    AscendC::GlobalTensor<uint8_t> outputGm;
    uint32_t tileElements = 0;
};

template <typename Compute, bool Cast, bool ExactInt32, bool ScalarFill, bool CompareScalar>
struct ComputeSpec {
    using ComputeType = Compute;
    static constexpr bool IS_FP32 = false;
    static constexpr bool NEED_CAST = Cast;
    static constexpr bool USE_EXACT_INT32_VECTOR = ExactInt32;
    static constexpr bool USE_SCALAR_FILL = ScalarFill;
    static constexpr bool USE_COMPARE_SCALAR = CompareScalar;
    static constexpr bool USE_CAST_COMPARE_SCALAR = false;
};

// FP16/FP32 execute native GT and support direct CompareScalar.
template <typename T>
struct ComparePolicy : ComputeSpec<T, false, false, false, true> {};

template <>
struct ComparePolicy<float> : ComputeSpec<float, false, false, false, true> {
    static constexpr bool IS_FP32 = true;
};

template <>
struct ComparePolicy<bfloat16_t> : ComputeSpec<float, true, false, false, false> {
    // BF16 与 FP32 指数位相同，BF16 尾数是 FP32 尾数的子集，因此
    // BF16 -> FP32 不丢失数值，Inf/NaN 的 Greater 语义也保持不变。
};

template <>
struct ComparePolicy<int8_t> : ComputeSpec<half, true, false, true, false> {
    static constexpr bool USE_CAST_COMPARE_SCALAR = true;
    // 所有 int8 值都可以被 half 精确表示，先 Cast 再 Compare 不损失精度。
    // Atlas A2/Ascend 910B 的 Vector Duplicate 不支持 int8_t 输出。
    // 标量广播只转换连续输入，标量由寄存器精确转换成 half 后直接参与
    // CompareScalar，避免逐元素 SetValue 物化整个 int8 UB tile。
};

template <>
struct ComparePolicy<int32_t> : ComputeSpec<int32_t, false, true, false, false> {
    // CANN 8.5 将 Ascend 910B 归入 Atlas A2 系列；该系列的 Compare 对
    // int32 只支持 CMPMODE::EQ，不支持这里需要的 CMPMODE::GT。也不能
    // 简单转 FP32：大于 2^24 后，相邻 int32 可能映射为同一个 float。
    // 这里改用 ShiftRight/Sub/Compare(EQ) 拼出全范围精确的向量 GT。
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

template <typename T, typename Policy>
__aicore__ inline uint32_t CompactComputeAlignmentElements()
{
    // CANN's validated direct INT32 Max/Cast path consumes a whole pair of
    // 64-element repeats.  Only resident compact key22 pays the extra padding:
    // it amortizes the prepared lookup and executes this chain many times.
    if constexpr (
        Policy::IS_RESIDENT_REUSE && Policy::IS_COMPACT_GATHER &&
        AscendC::IsSameType<T, int32_t>::value) {
        return INT32_DIRECT_COUNT_ELEMENTS;
    }
    return ComputeAlignmentElements<T>();
}

template <typename T>
__aicore__ inline uint32_t CompactGatherRepeatElements()
{
    // Atlas A2/C220 vgather has 2-byte and 4-byte payload forms only.  INT8
    // compact rows therefore gather adjacent byte pairs as uint16_t units.
    constexpr uint32_t gatherUnitBytes = sizeof(T) < sizeof(uint16_t)
        ? sizeof(uint16_t)
        : sizeof(T);
    return VECTOR_ALIGN_BYTES / gatherUnitBytes;
}

// MTE2 owner：唯一持有两侧 VECIN queue 和输入 GM。OperandSide 把左右
// 对称路径折叠为同一个编译期实现，不在热循环增加运行时分支。
template <typename T, uint32_t SelfQueueDepth, uint32_t OtherQueueDepth,
          bool PadSelfQueue = false,
          bool UseSeparateSelfPhaseSpacer = false>
class InputTileIterator {
    struct LocalPair {
        AscendC::LocalTensor<T> self;
        AscendC::LocalTensor<T> other;
    };

public:
    __aicore__ inline void Init(
        AscendC::TPipe &pipe,
        GM_ADDR self,
        GM_ADDR other,
        const BroadcastTiling &tiling,
        const ResourcePlan &plan)
    {
        this->selfElements = tiling.selfElements;
        this->otherElements = tiling.otherElements;
        this->tileElements = tiling.tileElements;
        selfGm.SetGlobalBuffer((__gm__ T *)self, tiling.selfElements);
        otherGm.SetGlobalBuffer((__gm__ T *)other, tiling.otherElements);

        const uint32_t inputBytes = tiling.tileElements * sizeof(T);
        if (plan.initializeSelf) {
            // Preserve natural slot spacing, then phase-shift the following
            // operand once regardless of SELF queue depth.
            constexpr uint32_t SELF_BANK_PADDING_BYTES = 256;
            pipe.InitBuffer(
                selfQueue,
                SelfQueueDepth,
                inputBytes * plan.selfBatchRows +
                    plan.selfGuardElements * static_cast<uint32_t>(sizeof(T)) +
                    (PadSelfQueue && !UseSeparateSelfPhaseSpacer
                        ? SELF_BANK_PADDING_BYTES : 0));
            if constexpr (UseSeparateSelfPhaseSpacer) {
                pipe.InitBuffer(selfPhasePadding, SELF_BANK_PADDING_BYTES);
            }
        }
        if (plan.initializeOther) {
            pipe.InitBuffer(
                otherQueue,
                OtherQueueDepth,
                inputBytes * plan.otherBatchRows +
                    plan.otherGuardElements * static_cast<uint32_t>(sizeof(T)));
        }
    }

    template <OperandSide Side>
    __aicore__ inline T Value(uint64_t offset)
    {
        return Global<Side>().GetValue(offset);
    }

    template <OperandSide Side>
    __aicore__ inline void SetL2CacheHint(AscendC::CacheMode mode)
    {
        Global<Side>().SetL2CacheHint(mode);
    }

    template <OperandSide Side>
    __aicore__ inline uint64_t Length() const
    {
        if constexpr (Side == OperandSide::SELF) {
            return selfElements;
        }
        return otherElements;
    }

    template <OperandSide Side>
    __aicore__ inline AscendC::LocalTensor<T> Alloc()
    {
        if constexpr (Side == OperandSide::SELF) {
            return selfQueue.template AllocTensor<T>();
        }
        return otherQueue.template AllocTensor<T>();
    }

    template <OperandSide Side>
    __aicore__ inline void EnQue(AscendC::LocalTensor<T> local)
    {
        if constexpr (Side == OperandSide::SELF) {
            selfQueue.EnQue(local);
        } else {
            otherQueue.EnQue(local);
        }
    }

    template <OperandSide Side>
    __aicore__ inline AscendC::LocalTensor<T> DeQue()
    {
        if constexpr (Side == OperandSide::SELF) {
            return selfQueue.template DeQue<T>();
        }
        return otherQueue.template DeQue<T>();
    }

    template <OperandSide Side>
    __aicore__ inline void Free(AscendC::LocalTensor<T> local)
    {
        if constexpr (Side == OperandSide::SELF) {
            selfQueue.FreeTensor(local);
        } else {
            otherQueue.FreeTensor(local);
        }
    }

    __aicore__ inline void LoadAlignedPair(uint64_t offset, uint32_t length)
    {
        LocalPair local = AllocPair();
        AscendC::DataCopy(local.self, selfGm[offset], length);
        AscendC::DataCopy(local.other, otherGm[offset], length);
        EnQuePair(local);
    }

    __aicore__ inline void LoadPair(uint64_t offset, uint32_t validLength)
    {
        LocalPair local = AllocPair();
        const AscendC::DataCopyExtParams copyParams =
            OneBlockCopyParams(validLength);
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        CopyPadded<OperandSide::SELF>(local.self, offset, copyParams, padParams);
        CopyPadded<OperandSide::OTHER>(local.other, offset, copyParams, padParams);
        EnQuePair(local);
    }

#if CONFIG_FP32_DENSE_INPUT_ORDER
    __aicore__ inline void LoadOtherFirstPair(
        uint64_t offset, uint32_t validLength)
    {
        // Allocation, queue ownership and operand semantics stay unchanged.
        // Only the two MTE2 issue calls are exchanged.
        LocalPair local = AllocPair();
        const AscendC::DataCopyExtParams copyParams =
            OneBlockCopyParams(validLength);
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        CopyPadded<OperandSide::OTHER>(local.other, offset, copyParams, padParams);
        CopyPadded<OperandSide::SELF>(local.self, offset, copyParams, padParams);
        EnQuePair(local);
    }
#endif

    template <OperandSide ScalarSide>
    __aicore__ inline void LoadScalarPair(uint64_t offset, uint32_t validLength)
    {
        LocalPair local = AllocPair();
        const AscendC::DataCopyExtParams copyParams =
            OneBlockCopyParams(validLength);
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        if constexpr (ScalarSide == OperandSide::SELF) {
            FillBroadcastScalar(local.self, Value<OperandSide::SELF>(0));
            CopyPadded<OperandSide::OTHER>(local.other, offset, copyParams, padParams);
        } else {
            CopyPadded<OperandSide::SELF>(local.self, offset, copyParams, padParams);
            FillBroadcastScalar(local.other, Value<OperandSide::OTHER>(0));
        }
        EnQuePair(local);
    }

    template <OperandSide RepeatSide>
    __aicore__ inline void LoadFlatRepeatPair(uint64_t offset, uint32_t validLength)
    {
        LocalPair local = AllocPair();
        const AscendC::DataCopyExtParams copyParams =
            OneBlockCopyParams(validLength);
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        if constexpr (RepeatSide == OperandSide::SELF) {
            CopyFlatRepeat(local.self, selfGm, offset, validLength, selfElements);
            CopyPadded<OperandSide::OTHER>(local.other, offset, copyParams, padParams);
        } else {
            CopyPadded<OperandSide::SELF>(local.self, offset, copyParams, padParams);
            CopyFlatRepeat(local.other, otherGm, offset, validLength, otherElements);
        }
        EnQuePair(local);
    }

    template <OperandSide RepeatSide>
    __aicore__ inline void LoadUnalignedRepeatPair(uint64_t outputOffset, uint64_t sourceOffset, uint32_t validLength)
    {
        LocalPair local = AllocPair();
        const AscendC::DataCopyExtParams copyParams =
            OneBlockCopyParams(validLength);
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        const uint64_t selfOffset = SelectOperandValue<RepeatSide>(sourceOffset, outputOffset);
        const uint64_t otherOffset = SelectOperandValue<RepeatSide>(outputOffset, sourceOffset);
        CopyPadded<OperandSide::SELF>(local.self, selfOffset, copyParams, padParams);
        CopyPadded<OperandSide::OTHER>(local.other, otherOffset, copyParams, padParams);
        EnQuePair(local);
    }

    __aicore__ inline void LoadGeneralBroadcastPair(
        uint64_t offset,
        uint32_t validLength,
        const BroadcastMetadata &metadata)
    {
        LocalPair local = AllocPair();
        GeneralBroadcastCursor cursor;
        cursor.Init(offset, metadata);
        for (uint32_t i = 0; i < validLength; ++i) {
            local.self.SetValue(
                i,
                selfGm.GetValue(cursor.Offset<OperandSide::SELF>()));
            local.other.SetValue(
                i,
                otherGm.GetValue(cursor.Offset<OperandSide::OTHER>()));
            cursor.Advance(metadata);
        }
        for (uint32_t i = validLength; i < tileElements; ++i) {
            local.self.SetValue(i, static_cast<T>(0));
            local.other.SetValue(i, static_cast<T>(0));
        }
        EnQuePair(local);
    }

    template <OperandSide MaterializedSide>
    __aicore__ inline void LoadMaterializedPeriodPair(
        uint64_t outputOffset,
        uint64_t materializedOffset,
        uint32_t periodElements,
        uint32_t repeatElements)
    {
        LocalPair local = AllocPair();
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        const AscendC::DataCopyExtParams periodCopy =
            OneBlockCopyParams(periodElements);
        const AscendC::DataCopyExtParams repeatCopy =
            OneBlockCopyParams(repeatElements);
        if constexpr (MaterializedSide == OperandSide::SELF) {
            CopyPadded<OperandSide::SELF>(local.self, materializedOffset, repeatCopy, padParams);
            CopyPadded<OperandSide::OTHER>(local.other, outputOffset, periodCopy, padParams);
        } else {
            CopyPadded<OperandSide::SELF>(local.self, outputOffset, periodCopy, padParams);
            CopyPadded<OperandSide::OTHER>(local.other, materializedOffset, repeatCopy, padParams);
        }
        // EnQue/DeQue establishes the MTE2 -> Vector dependency before the
        // caller broadcasts the compact repeat into a disjoint LocalTensor.
        EnQuePair(local);
    }

    template <OperandSide MaterializedSide>
    __aicore__ inline void LoadPaddedMaterializedPeriodPair(
        uint64_t outputOffset,
        uint64_t materializedOffset,
        uint32_t repeatFactor,
        uint32_t repeatElements,
        uint32_t paddedRepeatElements)
    {
        // The compact side occupies only the first UB row.  Broadcast sees
        // the full padded row shape, so its source-inner span is 32B aligned;
        // values in the UB-only tail are intentionally unspecified and are
        // never copied to GM.  The continuous side is transformed from packed
        // GM rows into the same padded UB pitch by one 2D MTE2 operation.
        LocalPair local = AllocPair();
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        const AscendC::DataCopyExtParams repeatCopy =
            OneBlockCopyParams(repeatElements);
        const uint32_t blockBytes =
            repeatElements * static_cast<uint32_t>(sizeof(T));
        const uint32_t paddedBlockBytes =
            AlignUp(blockBytes, UB_ALIGN_BYTES);
        const uint32_t rowPitchBytes =
            paddedRepeatElements * static_cast<uint32_t>(sizeof(T));
        const uint32_t destinationGapBlocks =
            (rowPitchBytes - paddedBlockBytes) / UB_ALIGN_BYTES;
        const AscendC::DataCopyExtParams periodRowsCopy{
            static_cast<uint16_t>(repeatFactor),
            blockBytes,
            0,
            destinationGapBlocks,
            0,
        };
        if constexpr (MaterializedSide == OperandSide::SELF) {
            CopyPadded<OperandSide::SELF>(local.self, materializedOffset, repeatCopy, padParams);
            CopyPadded<OperandSide::OTHER>(local.other, outputOffset, periodRowsCopy, padParams);
        } else {
            CopyPadded<OperandSide::SELF>(local.self, outputOffset, periodRowsCopy, padParams);
            CopyPadded<OperandSide::OTHER>(local.other, materializedOffset, repeatCopy, padParams);
        }
        EnQuePair(local);
    }

    template <OperandSide Side>
    __aicore__ inline AscendC::LocalTensor<T> AllocInnerRun(
        uint64_t runBase,
        uint64_t segmentOffset,
        uint32_t validLength,
        uint32_t mode)
    {
        AscendC::LocalTensor<T> local = Alloc<Side>();
        const AscendC::DataCopyExtParams copyParams =
            OneBlockCopyParams(validLength);
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        if (mode == INNER_RUN_CONTIGUOUS) {
            AscendC::DataCopyPad(local, Global<Side>()[runBase + segmentOffset], copyParams, padParams);
        } else {
            // scalar inner run 保持原有整 tile 物化语义；FP16/FP32 的
            // direct CompareScalar 路径不会调用这一分支。
            FillBroadcastScalar(local, Value<Side>(runBase));
        }
        return local;
    }

    template <OperandSide Side>
    __aicore__ inline AscendC::LocalTensor<T> AllocInnerRunRows(
        uint64_t runBase,
        uint64_t segmentOffset,
        uint32_t rowCount,
        uint64_t rowStep,
        uint32_t validLength)
    {
        // key 10/11 的 Host gate 保证连续变化行不重叠，并且 GM byte gap
        // 可由 uint32_t srcStride 表达。每个 GM block 只搬 validLength，
        // DataCopyPad 将其补到 32B；dstStride 再跳到下一个 tileElements
        // 对齐的 UB row slot，因此尾部不会读过 GM 的逻辑行边界。
        AscendC::LocalTensor<T> local = Alloc<Side>();
        const uint32_t blockBytes =
            validLength * static_cast<uint32_t>(sizeof(T));
        const uint32_t paddedBlockBytes =
            AlignUp(blockBytes, UB_ALIGN_BYTES);
        const uint32_t rowPitchBytes =
            tileElements * static_cast<uint32_t>(sizeof(T));
        const uint32_t sourceGapBytes = static_cast<uint32_t>(
            (rowStep - validLength) * static_cast<uint64_t>(sizeof(T)));
        const uint32_t destinationGapBlocks =
            (rowPitchBytes - paddedBlockBytes) / UB_ALIGN_BYTES;
        AscendC::DataCopyExtParams copyParams{
            static_cast<uint16_t>(rowCount),
            blockBytes,
            sourceGapBytes,
            destinationGapBlocks,
            0,
        };
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        AscendC::DataCopyPad(local, Global<Side>()[runBase + segmentOffset], copyParams, padParams);
        return local;
    }

    __aicore__ inline AscendC::DataCopyExtParams BuildInnerRunRowsParams(
        uint32_t rowCount,
        uint64_t rowStep,
        uint32_t validLength)
    {
        const uint32_t blockBytes =
            validLength * static_cast<uint32_t>(sizeof(T));
        const uint32_t paddedBlockBytes =
            AlignUp(blockBytes, UB_ALIGN_BYTES);
        const uint32_t rowPitchBytes =
            tileElements * static_cast<uint32_t>(sizeof(T));
        const uint32_t sourceGapBytes = static_cast<uint32_t>(
            (rowStep - validLength) * static_cast<uint64_t>(sizeof(T)));
        const uint32_t destinationGapBlocks =
            (rowPitchBytes - paddedBlockBytes) / UB_ALIGN_BYTES;
        return AscendC::DataCopyExtParams{
            static_cast<uint16_t>(rowCount),
            blockBytes,
            sourceGapBytes,
            destinationGapBlocks,
            0,
        };
    }

    template <OperandSide Side>
    __aicore__ inline AscendC::LocalTensor<T> AllocInnerRunRowsWithParams(
        uint64_t runBase,
        uint64_t segmentOffset,
        const AscendC::DataCopyExtParams &copyParams,
        const AscendC::DataCopyPadExtParams<T> &padParams)
    {
        AscendC::LocalTensor<T> local = Alloc<Side>();
        AscendC::DataCopyPad(
            local,
            Global<Side>()[runBase + segmentOffset],
            copyParams,
            padParams);
        return local;
    }

    template <OperandSide Side>
    __aicore__ inline AscendC::LocalTensor<T> AllocCompactRows(
        uint64_t runBase,
        uint32_t rowCount,
        uint32_t rowLength)
    {
        // Host proves rowStep == rowLength. One packed MTE2 replaces a 2D
        // transfer into tileElements-pitched UB rows.
        AscendC::LocalTensor<T> local = Alloc<Side>();
        const AscendC::DataCopyExtParams copyParams{
            1,
            rowCount * rowLength * static_cast<uint32_t>(sizeof(T)),
            0,
            0,
            0,
        };
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        AscendC::DataCopyPad(
            local, Global<Side>()[runBase], copyParams, padParams);
        return local;
    }

    template <OperandSide DenseSide>
    __aicore__ inline void LoadCrossPeriodDenseRows(uint32_t rowCount, uint32_t validLength)
    {
        // The strict Host contract proves that the dense operand consists of
        // exactly one packed [rowCount, validLength] period and is broadcast
        // over all outer periods.  Load it once into row-pitched UB and retain
        // the dequeued tensor for every period assigned to this core.
        AscendC::LocalTensor<T> local = Alloc<DenseSide>();
        const uint32_t validBytes =
            validLength * static_cast<uint32_t>(sizeof(T));
        const uint32_t paddedRowBytes = AlignUp(validBytes, UB_ALIGN_BYTES);
        const uint32_t rowPitchBytes =
            tileElements * static_cast<uint32_t>(sizeof(T));
        const uint32_t destinationGapBlocks =
            (rowPitchBytes - paddedRowBytes) / UB_ALIGN_BYTES;
        const AscendC::DataCopyExtParams copyParams{
            static_cast<uint16_t>(rowCount),
            validBytes,
            0,
            destinationGapBlocks,
            0,
        };
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        AscendC::DataCopyPad(local, Global<DenseSide>()[0], copyParams, padParams);
        EnQue<DenseSide>(local);
    }

    template <OperandSide ScalarSide>
    __aicore__ inline void LoadCrossPeriodScalarStrip(uint64_t scalarOffset, uint32_t rowCount)
    {
        // Scalars are physically packed for one outer period.  One MTE2 call
        // replaces rowCount scalar GM GetValue operations; only the first
        // rowCount elements of the deliberately larger queue slot are used.
        AscendC::LocalTensor<T> local = Alloc<ScalarSide>();
        const AscendC::DataCopyExtParams copyParams{
            1,
            rowCount * static_cast<uint32_t>(sizeof(T)),
            0,
            0,
            0,
        };
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        AscendC::DataCopyPad(local, Global<ScalarSide>()[scalarOffset], copyParams, padParams);
        EnQue<ScalarSide>(local);
    }

private:
    __aicore__ inline LocalPair AllocPair()
    {
        return {
            Alloc<OperandSide::SELF>(),
            Alloc<OperandSide::OTHER>(),
        };
    }

    __aicore__ inline void EnQuePair(LocalPair local)
    {
        EnQue<OperandSide::SELF>(local.self);
        EnQue<OperandSide::OTHER>(local.other);
    }

    __aicore__ inline AscendC::DataCopyExtParams OneBlockCopyParams(uint32_t validLength)
    {
        // blockLen 以字节计；offset/validLength 仍以元素计。
        return {
            1,
            validLength * static_cast<uint32_t>(sizeof(T)),
            0,
            0,
            0,
        };
    }
    template <OperandSide Side>
    __aicore__ inline void CopyPadded(
        AscendC::LocalTensor<T> destination,
        uint64_t offset,
        const AscendC::DataCopyExtParams &copyParams,
        const AscendC::DataCopyPadExtParams<T> &padParams)
    {
        AscendC::DataCopyPad(destination, Global<Side>()[offset], copyParams, padParams);
    }

    template <OperandSide Side>
    __aicore__ inline AscendC::GlobalTensor<T> &Global()
    {
        if constexpr (Side == OperandSide::SELF) {
            return selfGm;
        }
        return otherGm;
    }

    __aicore__ inline void FillBroadcastScalar(AscendC::LocalTensor<T> destination, T value)
    {
        using Policy = ComparePolicy<T>;
        if constexpr (Policy::USE_SCALAR_FILL) {
            for (uint32_t i = 0; i < tileElements; ++i) {
                destination.SetValue(i, value);
            }
        } else {
            AscendC::Duplicate(destination, value, tileElements);
        }
    }

    __aicore__ inline void CopyFlatRepeat(
        AscendC::LocalTensor<T> destination,
        AscendC::GlobalTensor<T> source,
        uint64_t outputOffset,
        uint32_t validLength,
        uint64_t period)
    {
        // tile 可能从 repeat period 中间开始；每次只搬到当前 period
        // 末尾，再从 source[0] 继续，保持原有非越界语义。
        uint32_t localOffset = 0;
        while (localOffset < validLength) {
            const uint64_t sourceOffset =
                (outputOffset + localOffset) % period;
            const uint64_t remainingInPeriod = period - sourceOffset;
            const uint32_t remaining = validLength - localOffset;
            const uint32_t copyLength = remainingInPeriod < remaining
                ? static_cast<uint32_t>(remainingInPeriod)
                : remaining;
            const AscendC::DataCopyExtParams copyParams =
                OneBlockCopyParams(copyLength);
            AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
            AscendC::DataCopyPad(destination[localOffset], source[sourceOffset], copyParams, padParams);
            localOffset += copyLength;
        }
    }

    AscendC::TQue<AscendC::TPosition::VECIN, SelfQueueDepth> selfQueue;
    AscendC::TQue<AscendC::TPosition::VECIN, OtherQueueDepth> otherQueue;
    AscendC::TBuf<AscendC::TPosition::VECCALC> selfPhasePadding;
    AscendC::GlobalTensor<T> selfGm;
    AscendC::GlobalTensor<T> otherGm;
    uint64_t selfElements = 0;
    uint64_t otherElements = 0;
    uint32_t tileElements = 0;
};

// Optional input-layout transform. Compute receives only contiguous tensors;
// it does not know whether one operand was expanded from a reused row.
template <typename T, bool Enabled>
class InputMaterializer {
public:
    __aicore__ inline void Init(AscendC::TPipe &, uint32_t) {}

    __aicore__ inline AscendC::LocalTensor<int32_t> ScratchInt32()
    {
        return AscendC::LocalTensor<int32_t>();
    }

    __aicore__ inline uint32_t ScratchElements() const
    {
        return 0;
    }
};

template <typename T>
class InputMaterializer<T, true> {
public:
    __aicore__ inline void Init(AscendC::TPipe &pipe, uint32_t elements)
    {
        scratchElements = elements;
        if (elements > 0) {
            pipe.InitBuffer(buffer, elements * static_cast<uint32_t>(sizeof(T)));
        }
    }

    __aicore__ inline AscendC::LocalTensor<T> BroadcastRows(
        AscendC::LocalTensor<T> row, uint32_t rowCount, uint32_t rowLength)
    {
        AscendC::LocalTensor<T> output = buffer.Get<T>();
        const uint32_t outputShape[2] = {rowCount, rowLength};
        const uint32_t inputShape[2] = {1, rowLength};
        AscendC::Broadcast<T, 2, 0>(output, row, outputShape, inputShape);
        return output;
    }

    __aicore__ inline AscendC::LocalTensor<int32_t> ScratchInt32()
    {
        return buffer.Get<int32_t>();
    }

    __aicore__ inline uint32_t ScratchElements() const
    {
        return scratchElements * static_cast<uint32_t>(sizeof(T)) /
            static_cast<uint32_t>(sizeof(int32_t));
    }

    __aicore__ inline AscendC::LocalTensor<T> GatherRows(
        AscendC::LocalTensor<T> row,
        AscendC::LocalTensor<uint32_t> offsets,
        uint32_t computeElements,
        uint32_t phaseCount)
    {
        AscendC::LocalTensor<T> output = buffer.Get<T>();
        constexpr uint32_t GATHER_UNIT_BYTES = sizeof(T) < sizeof(uint16_t)
            ? sizeof(uint16_t)
            : sizeof(T);
        constexpr uint32_t GATHER_REPEAT_ELEMENTS =
            VECTOR_ALIGN_BYTES / GATHER_UNIT_BYTES;
        const uint32_t totalRepeats =
            computeElements * static_cast<uint32_t>(sizeof(T)) /
            GATHER_UNIT_BYTES / GATHER_REPEAT_ELEMENTS;
        uint32_t completedRepeats = 0;
        while (completedRepeats < totalRepeats) {
            const uint32_t remaining = totalRepeats - completedRepeats;
            const uint8_t repeats = static_cast<uint8_t>(
                remaining < phaseCount ? remaining : phaseCount);
            if constexpr (sizeof(T) == sizeof(int8_t)) {
                AscendC::Gather(
                    output.template ReinterpretCast<uint16_t>()[
                        completedRepeats * GATHER_REPEAT_ELEMENTS],
                    row.template ReinterpretCast<uint16_t>(),
                    offsets,
                    0,
                    static_cast<uint64_t>(GATHER_REPEAT_ELEMENTS),
                    repeats,
                    static_cast<uint16_t>(
                        GATHER_REPEAT_ELEMENTS * sizeof(uint16_t) /
                        UB_ALIGN_BYTES));
            } else {
                AscendC::Gather(
                    output[completedRepeats * GATHER_REPEAT_ELEMENTS],
                    row,
                    offsets,
                    0,
                    static_cast<uint64_t>(GATHER_REPEAT_ELEMENTS),
                    repeats,
                    static_cast<uint16_t>(
                        GATHER_REPEAT_ELEMENTS * sizeof(T) /
                        UB_ALIGN_BYTES));
            }
            completedRepeats += repeats;
        }
        return output;
    }

private:
    AscendC::TBuf<AscendC::TPosition::VECCALC> buffer;
    uint32_t scratchElements = 0;
};

template <bool Enabled>
class CompactGatherIndex {
public:
    __aicore__ inline void Init(
        AscendC::TPipe &, GM_ADDR, const BroadcastTiling &, uint32_t) {}
};

template <>
class CompactGatherIndex<true> {
public:
    __aicore__ inline void Init(
        AscendC::TPipe &pipe,
        GM_ADDR,
        const BroadcastTiling &tiling,
        uint32_t elementBytes)
    {
        indexCount = tiling.gatherIndexCount;
        runElements = static_cast<uint32_t>(tiling.runElements);
        reciprocalMultiplier = tiling.paddedRepeatElements;
        reciprocalShift = static_cast<uint32_t>(tiling.periodCount);
        if (elementBytes == sizeof(int8_t)) {
            runElements /= sizeof(uint16_t);
            this->elementBytes = sizeof(uint16_t);
        } else {
            this->elementBytes = elementBytes;
        }
        // Cross-outer key27 also instantiates this owner. Established
        // row-pitched plans carry no lookup table, but TPipe still requires a
        // non-zero aligned allocation for the compile-time resource owner.
        const uint32_t allocatedCount = indexCount == 0
            ? UB_ALIGN_BYTES / sizeof(uint32_t)
            : indexCount;
        pipe.InitBuffer(offsetBuffer, allocatedCount * sizeof(uint32_t));
    }

    __aicore__ inline void Prepare(
        AscendC::LocalTensor<int32_t> quotient,
        uint32_t quotientElements)
    {
        AscendC::LocalTensor<int32_t> offsets =
            offsetBuffer.Get<int32_t>();
        AscendC::CreateVecIndex(offsets, static_cast<int32_t>(0), indexCount);
        AscendC::PipeBarrier<PIPE_V>();
        uint32_t completed = 0;
        while (completed < indexCount) {
            const uint32_t remaining = indexCount - completed;
            const uint32_t current = remaining < quotientElements
                ? remaining
                : quotientElements;
            AscendC::Muls(
                quotient, offsets[completed],
                static_cast<int32_t>(reciprocalMultiplier), current);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ShiftRight(
                quotient, quotient, static_cast<int32_t>(reciprocalShift),
                current);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(
                quotient, quotient, -static_cast<int32_t>(runElements),
                current);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(
                offsets[completed], offsets[completed], quotient, current);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(
                offsets[completed], offsets[completed],
                static_cast<int32_t>(elementBytes), current);
            AscendC::PipeBarrier<PIPE_V>();
            completed += current;
        }
    }

    __aicore__ inline AscendC::LocalTensor<uint32_t> Offsets()
    {
        return offsetBuffer.Get<uint32_t>();
    }

private:
    AscendC::TBuf<AscendC::TPosition::VECCALC> offsetBuffer;
    uint32_t indexCount = 0;
    uint32_t runElements = 0;
    uint32_t reciprocalMultiplier = 0;
    uint32_t reciprocalShift = 0;
    uint32_t elementBytes = sizeof(int32_t);
};

__aicore__ inline void CompareHalfScalarLess(
    AscendC::LocalTensor<uint8_t> mask,
    AscendC::LocalTensor<half> source,
    half scalar,
    uint32_t count)
{
    if ASCEND_IS_AIV {
        constexpr uint32_t REPEAT_ELEMENTS = 256U / sizeof(half);
        constexpr uint32_t MAX_REPEATS = 252U;
        const uint32_t totalRepeats = count / REPEAT_ELEMENTS;
        uint32_t completed = 0;
        while (completed < totalRepeats) {
            const uint32_t remaining = totalRepeats - completed;
            const uint8_t repeats = static_cast<uint8_t>(
                remaining < MAX_REPEATS ? remaining : MAX_REPEATS);
            vcmpvs_lt(
                (__ubuf__ uint8_t*)mask.GetPhyAddr() +
                    completed * REPEAT_ELEMENTS / 8U,
                (__ubuf__ half*)source.GetPhyAddr() +
                    completed * REPEAT_ELEMENTS,
                scalar, repeats, 1, 1, 8, 8);
            completed += repeats;
        }
    }
}

__aicore__ inline void CompareHalfScalarGreater(
    AscendC::LocalTensor<uint8_t> mask,
    AscendC::LocalTensor<half> source,
    half scalar,
    uint32_t count)
{
    if ASCEND_IS_AIV {
        constexpr uint32_t REPEAT_ELEMENTS = 256U / sizeof(half);
        constexpr uint32_t MAX_REPEATS = 252U;
        const uint32_t totalRepeats = count / REPEAT_ELEMENTS;
        uint32_t completed = 0;
        while (completed < totalRepeats) {
            const uint32_t remaining = totalRepeats - completed;
            const uint8_t repeats = static_cast<uint8_t>(
                remaining < MAX_REPEATS ? remaining : MAX_REPEATS);
            vcmpvs_gt(
                (__ubuf__ uint8_t*)mask.GetPhyAddr() +
                    completed * REPEAT_ELEMENTS / 8U,
                (__ubuf__ half*)source.GetPhyAddr() +
                    completed * REPEAT_ELEMENTS,
                scalar, repeats, 1, 1, 8, 8);
            completed += repeats;
        }
    }
}

// Vector owner：管理 Compare/Cast/Select 的全部 TBuf，并封装五 dtype 的
// 数值语义。它不做 GM 寻址，也不拥有输入或输出 queue。
template <typename T, bool ReloadInt32SelectOne = false,
    bool InPlaceInt32Max = false, bool AliasInt32ScratchToOutput = false
#if CONFIG_KEY10_CURRENT_ZERO
    , bool RepeatedInt32Zero = false
#endif
    >
class CompareCompute {
    using Policy = ComparePolicy<T>;
    using ComputeType = typename Policy::ComputeType;

public:
    __aicore__ inline void Init(AscendC::TPipe &pipe, uint32_t computeElements)
    {
        // Vector Compare produces a packed mask; Select expands it to half
        // zero/one and Cast writes uint8/bool. Max/EQ already owns a zero
        // tensor, so it uses scalar one and does not allocate/initialize the
        // common ones tensor.
        const uint32_t maskBytes = AlignUp((computeElements + 7U) / 8U, UB_ALIGN_BYTES);
        const uint32_t selectBytes = computeElements * sizeof(half);
        pipe.InitBuffer(maskBuffer, maskBytes);
        if constexpr (!(Policy::USE_EXACT_INT32_VECTOR && USE_INT32_MAX_EQ)) {
            pipe.InitBuffer(onesBuffer, selectBytes);
            AscendC::Duplicate(onesBuffer.Get<half>(), static_cast<half>(1), computeElements);
        }
        if constexpr (!(Policy::USE_EXACT_INT32_VECTOR && USE_INT32_MAX_EQ)) {
            pipe.InitBuffer(selectBuffer, selectBytes);
        }

        if constexpr (Policy::NEED_CAST) {
            // BF16/INT8 继续使用两块 ComputeType 转换区；这里只移动了
            // buffer 的所有权，没有改变类型、大小或 InitBuffer 顺序。
            const uint32_t computeBytes = computeElements * sizeof(ComputeType);
            pipe.InitBuffer(selfComputeBuffer, computeBytes);
            pipe.InitBuffer(otherComputeBuffer, computeBytes);
        }

        if constexpr (Policy::USE_EXACT_INT32_VECTOR) {
            const uint32_t maskBytes =
                AlignUp((computeElements + 7U) / 8U, UB_ALIGN_BYTES);
            const uint32_t int32Bytes = computeElements * sizeof(int32_t);
            const uint32_t halfBytes = computeElements * sizeof(half);
            if constexpr (USE_INT32_MAX_EQ) {
                if constexpr (!InPlaceInt32Max && !AliasInt32ScratchToOutput) {
                    pipe.InitBuffer(int32Scratch0Buffer, int32Bytes);
                }
#if CONFIG_KEY10_CURRENT_ZERO
                if constexpr (RepeatedInt32Zero) {
                    pipe.InitBuffer(int32ZeroHalfBuffer, VECTOR_ALIGN_BYTES);
                } else {
#endif
                pipe.InitBuffer(int32ZeroHalfBuffer, halfBytes);
#if CONFIG_KEY10_CURRENT_ZERO
                }
#endif
                if constexpr (ReloadInt32SelectOne) {
                    pipe.InitBuffer(int32SelectOneBuffer, UB_ALIGN_BYTES);
                }
            } else {
                // Legacy exact comparison needs sign masks and three int32
                // scratch rows.  Keep it compiled as the default fallback
                // in its original allocation order so OFF remains a clean
                // comparison against the current champion.
                pipe.InitBuffer(int32NonNegativeAMaskBuffer, maskBytes);
                pipe.InitBuffer(int32ZeroDiffMaskBuffer, maskBytes);
                pipe.InitBuffer(int32NonNegativeDiffMaskBuffer, maskBytes);
                pipe.InitBuffer(int32Scratch0Buffer, int32Bytes);
                pipe.InitBuffer(int32Scratch1Buffer, int32Bytes);
                pipe.InitBuffer(int32Scratch2Buffer, int32Bytes);
                pipe.InitBuffer(int32ZeroHalfBuffer, halfBytes);
                pipe.InitBuffer(int32SameSignResultBuffer, halfBytes);
                pipe.InitBuffer(int32FinalResultBuffer, halfBytes);
            }
#if CONFIG_KEY10_CURRENT_ZERO
            if constexpr (USE_INT32_MAX_EQ && RepeatedInt32Zero) {
                AscendC::Duplicate(int32ZeroHalfBuffer.Get<half>(),
                    static_cast<half>(0), VECTOR_ALIGN_BYTES / sizeof(half));
            } else {
#endif
            AscendC::Duplicate(int32ZeroHalfBuffer.Get<half>(), static_cast<half>(0), computeElements);
#if CONFIG_KEY10_CURRENT_ZERO
            }
#endif
            if constexpr (USE_INT32_MAX_EQ && ReloadInt32SelectOne) {
                AscendC::Duplicate(
                    int32SelectOneBuffer.Get<half>(),
                    static_cast<half>(1),
                    UB_ALIGN_BYTES / sizeof(half));
            }
        }
    }

    __aicore__ inline void CompareInputs(
        AscendC::LocalTensor<T> selfLocal,
        AscendC::LocalTensor<T> otherLocal,
        AscendC::LocalTensor<uint8_t> outputLocal,
        uint32_t computeLength)
    {
        if constexpr (Policy::USE_EXACT_INT32_VECTOR) {
            ComputeExactInt32Vector(selfLocal, otherLocal, outputLocal, computeLength);
        } else if constexpr (AscendC::IsSameType<T, int8_t>::value) {
            // INT8 values widen to half exactly. A positive integer difference
            // remains non-zero after saturating SubReluCast, while every
            // non-positive difference becomes zero. Bool storage therefore
            // consumes the fused int8 result directly; it does not require the
            // old Compare -> Select -> Cast materialization chain.
            AscendC::LocalTensor<half> selfCompute =
                selfComputeBuffer.Get<half>();
            AscendC::LocalTensor<half> otherCompute =
                otherComputeBuffer.Get<half>();
            AscendC::Cast(
                selfCompute, selfLocal, AscendC::RoundMode::CAST_NONE,
                computeLength);
            AscendC::Cast(
                otherCompute, otherLocal, AscendC::RoundMode::CAST_NONE,
                computeLength);
            AscendC::SubReluCast(
                outputLocal.template ReinterpretCast<int8_t>(),
                selfCompute, otherCompute, computeLength);
        } else {
            AscendC::LocalTensor<uint8_t> maskLocal =
                maskBuffer.Get<uint8_t>();
            if constexpr (Policy::NEED_CAST) {
                AscendC::LocalTensor<ComputeType> selfCompute =
                    selfComputeBuffer.Get<ComputeType>();
                AscendC::LocalTensor<ComputeType> otherCompute =
                    otherComputeBuffer.Get<ComputeType>();
                AscendC::Cast(selfCompute, selfLocal, AscendC::RoundMode::CAST_NONE, computeLength);
                AscendC::Cast(otherCompute, otherLocal, AscendC::RoundMode::CAST_NONE, computeLength);
                AscendC::Compare(maskLocal, selfCompute, otherCompute, AscendC::CMPMODE::GT, computeLength);
            } else {
                AscendC::Compare(maskLocal, selfLocal, otherLocal, AscendC::CMPMODE::GT, computeLength);
            }
            MaterializeMask(maskLocal, outputLocal, computeLength);
        }
    }

    template <OperandSide ScalarSide>
    __aicore__ inline void CompareCastScalar(
        AscendC::LocalTensor<T> contiguousLocal,
        T scalar,
        AscendC::LocalTensor<uint8_t> outputLocal,
        uint32_t computeLength)
    {
        AscendC::LocalTensor<half> contiguousCompute =
            selfComputeBuffer.Get<half>();
        AscendC::LocalTensor<uint8_t> maskLocal =
            maskBuffer.Get<uint8_t>();
        AscendC::Cast(
            contiguousCompute, contiguousLocal,
            AscendC::RoundMode::CAST_NONE, computeLength);
        AscendC::PipeBarrier<PIPE_V>();
        const half computeScalar = static_cast<half>(scalar);
        if constexpr (ScalarSide == OperandSide::SELF) {
            CompareHalfScalarLess(
                maskLocal, contiguousCompute, computeScalar, computeLength);
        } else {
            CompareHalfScalarGreater(
                maskLocal, contiguousCompute, computeScalar, computeLength);
        }
        AscendC::PipeBarrier<PIPE_V>();
        MaterializeMask(maskLocal, outputLocal, computeLength);
    }

    template <OperandSide ReusedSide>
    __aicore__ inline void CompareReusedRows(
        AscendC::LocalTensor<int32_t> reused,
        AscendC::LocalTensor<int32_t> changing,
        AscendC::LocalTensor<uint8_t> outputLocal,
        uint32_t rowCount,
        uint32_t rowLength)
    {
        AscendC::LocalTensor<int32_t> extreme;
        if constexpr (AliasInt32ScratchToOutput) {
            extreme = outputLocal.template ReinterpretCast<int32_t>();
        } else {
            extreme = int32Scratch0Buffer.Get<int32_t>();
        }
        const uint32_t rowStrideBlocks =
            rowLength * static_cast<uint32_t>(sizeof(int32_t)) /
            UB_ALIGN_BYTES;
        const uint8_t rowStride = static_cast<uint8_t>(rowStrideBlocks);
        const uint8_t src0RepeatStride =
            ReusedSide == OperandSide::SELF ? 0 : rowStride;
        const uint8_t src1RepeatStride =
            ReusedSide == OperandSide::SELF ? rowStride : 0;
        const AscendC::BinaryRepeatParams repeatParams{
            1,
            1,
            1,
            rowStride,
            src0RepeatStride,
            src1RepeatStride,
        };

        // One VMIN/VMAX repeat covers 64 INT32 values. Traverse column strips
        // outside and logical rows inside the repeat instruction: the reused
        // operand keeps repeat stride zero, while the changing operand and
        // scratch advance by one complete UB row. repeatTime itself is also
        // 8-bit, so very large period batches are split without changing
        // their flat layout.
        uint32_t firstRow = 0;
        while (firstRow < rowCount) {
            const uint32_t rowsRemaining = rowCount - firstRow;
            const uint8_t repeatRows = static_cast<uint8_t>(
                rowsRemaining < MAX_BINARY_REPEAT_STRIDE_BLOCKS
                    ? rowsRemaining
                    : MAX_BINARY_REPEAT_STRIDE_BLOCKS);
            const uint32_t rowOffset = firstRow * rowLength;
            for (uint32_t columnOffset = 0;
                 columnOffset < rowLength;
                 columnOffset += INT32_MAX_REPEAT_ELEMENTS) {
                if constexpr (ReusedSide == OperandSide::SELF) {
                    AscendC::Max(
                        extreme[rowOffset + columnOffset],
                        reused[columnOffset],
                        changing[rowOffset + columnOffset],
                        static_cast<uint64_t>(INT32_MAX_REPEAT_ELEMENTS),
                        repeatRows,
                        repeatParams);
                } else {
                    AscendC::Min(
                        extreme[rowOffset + columnOffset],
                        changing[rowOffset + columnOffset],
                        reused[columnOffset],
                        static_cast<uint64_t>(INT32_MAX_REPEAT_ELEMENTS),
                        repeatRows,
                        repeatParams);
                }
            }
            firstRow += repeatRows;
        }

        // For reused SELF, max(SELF, OTHER) == OTHER means SELF <= OTHER.
        // For reused OTHER, min(SELF, OTHER) == SELF means the same thing.
        // In both cases the changing rectangle is already flat, so one
        // count-based EQ produces the not-greater mask without broadcasting
        // the reused row. Do not use a multi-repeat INT32 Compare here.
        AscendC::LocalTensor<uint8_t> notGreaterMask =
            maskBuffer.Get<uint8_t>();
        const uint32_t computeLength = rowCount * rowLength;
        AscendC::Compare(
            notGreaterMask,
            extreme,
            changing,
            AscendC::CMPMODE::EQ,
            computeLength);
        if constexpr (AliasInt32ScratchToOutput) {
            MaterializeInt32NotGreaterMaskTo(
                notGreaterMask,
                outputLocal,
                outputLocal.template ReinterpretCast<half>(),
                computeLength);
        } else {
            MaterializeInt32NotGreaterMask(
                notGreaterMask, outputLocal, computeLength);
    }
        }

    template <OperandSide ScalarSide>
    __aicore__ inline void CompareScalar(
        AscendC::LocalTensor<T> contiguousLocal,
        T scalar,
        AscendC::LocalTensor<uint8_t> outputLocal,
        uint32_t computeLength)
    {
        AscendC::LocalTensor<uint8_t> maskLocal =
            maskBuffer.Get<uint8_t>();
        if constexpr (ScalarSide == OperandSide::SELF) {
            AscendC::CompareScalar(maskLocal, contiguousLocal, scalar, AscendC::CMPMODE::LT, computeLength);
        } else {
            AscendC::CompareScalar(maskLocal, contiguousLocal, scalar, AscendC::CMPMODE::GT, computeLength);
        }
        MaterializeMask(maskLocal, outputLocal, computeLength);
    }

private:
    __aicore__ inline void MaterializeMask(
        AscendC::LocalTensor<uint8_t> maskLocal,
        AscendC::LocalTensor<uint8_t> outputLocal,
        uint32_t computeLength)
    {
        AscendC::LocalTensor<half> onesLocal = onesBuffer.Get<half>();
        AscendC::LocalTensor<half> selectLocal = selectBuffer.Get<half>();
        AscendC::Select(
            selectLocal,
            maskLocal,
            onesLocal,
            static_cast<half>(0),
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
            computeLength);
        AscendC::Cast(outputLocal, selectLocal, AscendC::RoundMode::CAST_NONE, computeLength);
    }

    __aicore__ inline void ComputeExactInt32Vector(
        AscendC::LocalTensor<int32_t> selfLocal,
        AscendC::LocalTensor<int32_t> otherLocal,
        AscendC::LocalTensor<uint8_t> outputLocal,
        uint32_t computeLength)
    {
        if constexpr (USE_INT32_MAX_EQ) {
            ComputeExactInt32MaxEq(selfLocal, otherLocal, outputLocal, computeLength);
        } else {
            ComputeExactInt32SignDiff(selfLocal, otherLocal, outputLocal, computeLength);
        }
    }

    // Signed max is exact over the full INT32 domain.  Therefore
    // a > b iff max(a, b) != b.  Compare(EQ) is supported for int32 on
    // 910B, so one mask can encode the complementary b >= a predicate.
    // Selecting zero for that mask and one otherwise reduces the exact hot
    // chain to Max + Compare + Select + Cast without overflow or FP32 loss.
    __aicore__ inline void ComputeExactInt32MaxEq(
        AscendC::LocalTensor<int32_t> selfLocal,
        AscendC::LocalTensor<int32_t> otherLocal,
        AscendC::LocalTensor<uint8_t> outputLocal,
        uint32_t computeLength)
    {
        AscendC::LocalTensor<int32_t> maximum;
        if constexpr (InPlaceInt32Max) {
            maximum = selfLocal;
        } else if constexpr (AliasInt32ScratchToOutput) {
            maximum = outputLocal.template ReinterpretCast<int32_t>();
        } else {
            maximum = int32Scratch0Buffer.Get<int32_t>();
        }
        AscendC::LocalTensor<uint8_t> notGreaterMask =
            maskBuffer.Get<uint8_t>();

        MaxInt32Aligned<T>(maximum, selfLocal, otherLocal, computeLength);
        AscendC::Compare(notGreaterMask, maximum, otherLocal, AscendC::CMPMODE::EQ, computeLength);

        if constexpr (InPlaceInt32Max || AliasInt32ScratchToOutput) {
            MaterializeInt32NotGreaterMaskTo(
                notGreaterMask,
                outputLocal,
                maximum.template ReinterpretCast<half>(),
                computeLength);
        } else {
            MaterializeInt32NotGreaterMask(
                notGreaterMask, outputLocal, computeLength);
        }
    }

    __aicore__ inline void MaterializeInt32NotGreaterMask(
        AscendC::LocalTensor<uint8_t> notGreaterMask,
        AscendC::LocalTensor<uint8_t> outputLocal,
        uint32_t computeLength)
    {
        // Max/EQ no longer needs the INT32 extrema after EQ has emitted its
        // packed predicate.  Reinterpret that dead 4-byte-per-element scratch
        // as the 2-byte Select result instead of reserving a second half row.
        // This is a lifetime alias, not an in-place VSEL: zeroHalf remains a
        // distinct immutable tensor and the following Cast consumes result
        // before the next comparison reuses the extrema storage.
        AscendC::LocalTensor<half> result =
            int32Scratch0Buffer.Get<half>();
        MaterializeInt32NotGreaterMaskTo(
            notGreaterMask, outputLocal, result, computeLength);
    }

    __aicore__ inline void MaterializeInt32NotGreaterMaskTo(
        AscendC::LocalTensor<uint8_t> notGreaterMask,
        AscendC::LocalTensor<uint8_t> outputLocal,
        AscendC::LocalTensor<half> result,
        uint32_t computeLength)
    {
        AscendC::LocalTensor<half> zeroHalf =
            int32ZeroHalfBuffer.Get<half>();
#if CONFIG_KEY10_CURRENT_ZERO
        if constexpr (RepeatedInt32Zero) {
            SelectInt32NotGreaterWithRepeatedZero(
                result, notGreaterMask, zeroHalf, computeLength);
        } else
#endif
        if constexpr (ReloadInt32SelectOne) {
            SelectInt32NotGreaterWithReloadedOne(
                result, notGreaterMask, zeroHalf, computeLength);
        } else {
            AscendC::Select(
                result,
                notGreaterMask,
                zeroHalf,
                static_cast<half>(1),
                AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
                computeLength);
        }
        CastInt32BooleanResult<T>(outputLocal, result, computeLength);
    }

#if CONFIG_KEY10_CURRENT_ZERO
    __aicore__ inline void SelectInt32NotGreaterWithRepeatedZero(
        AscendC::LocalTensor<half> destination,
        AscendC::LocalTensor<uint8_t> notGreaterMask,
        AscendC::LocalTensor<half> zeroSource,
        uint32_t computeLength)
    {
        const AscendC::BinaryRepeatParams repeatParams{1, 1, 1, 8, 0, 8};
        constexpr uint32_t REPEAT_ELEMENTS = VECTOR_ALIGN_BYTES / sizeof(half);
        // Half VSEL consumes 16 mask bytes per repeat.  An even chunk keeps
        // the next mask LocalTensor 32-byte aligned; 255 repeats would not.
        constexpr uint32_t MAX_ALIGNED_REPEATS = 254;
        uint32_t completed = 0;
        uint32_t remainingRepeats = computeLength / REPEAT_ELEMENTS;
        while (remainingRepeats != 0) {
            const uint8_t repeats = static_cast<uint8_t>(
                remainingRepeats < MAX_ALIGNED_REPEATS
                    ? remainingRepeats : MAX_ALIGNED_REPEATS);
            AscendC::Select(
                destination[completed], notGreaterMask[completed / 8U],
                zeroSource, static_cast<half>(1),
                AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
                static_cast<uint64_t>(REPEAT_ELEMENTS), repeats, repeatParams);
            completed += static_cast<uint32_t>(repeats) * REPEAT_ELEMENTS;
            remainingRepeats -= repeats;
        }
        const uint32_t tail = computeLength - completed;
        if (tail != 0) {
            // With an odd completed-repeat count, the tail mask starts 16B
            // into a 32B block.  Start one repeat earlier and run two masked
            // repeats: the first rewrites already-correct values identically,
            // the second writes only the valid tail.  No mask repack or UB
            // overrun is required, and zeroSource still stays at its base.
            const bool backUp = (completed / REPEAT_ELEMENTS) % 2U != 0;
            const uint32_t base = backUp ? completed - REPEAT_ELEMENTS : completed;
            AscendC::Select(
                destination[base], notGreaterMask[base / 8U],
                zeroSource, static_cast<half>(1),
                AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
                static_cast<uint64_t>(tail),
                static_cast<uint8_t>(backUp ? 2 : 1), repeatParams);
        }
    }

#endif

    __aicore__ inline void SelectInt32NotGreaterWithReloadedOne(
        AscendC::LocalTensor<half> destination,
        AscendC::LocalTensor<uint8_t> notGreaterMask,
        AscendC::LocalTensor<half> zeroSource,
        uint32_t computeLength)
    {
        if ASCEND_IS_AIV {
            // CMPMASK is mutable Vector state. Reload scalar one immediately
            // before VSEL. Compile this sequence only into reused-SELF
            // single-buffer and resident compact-gather specializations so
            // unrelated key9/key21/dtype instruction layouts remain unchanged.
            set_cmpmask((__ubuf__ half*)
                int32SelectOneBuffer.Get<half>().GetPhyAddr());
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::BinaryRepeatParams repeatParams;
            AscendC::SetMaskCount();
            AscendC::AscendCUtils::SetMask<uint8_t>(0, computeLength);
            AscendC::SelectCal<half, uint8_t>(
                (__ubuf__ half*)destination.GetPhyAddr(),
                (__ubuf__ uint8_t*)notGreaterMask.GetPhyAddr(),
                (__ubuf__ half*)zeroSource.GetPhyAddr(),
                1,
                repeatParams);
            AscendC::ResetMask();
            AscendC::SetMaskNorm();
        }
    }

    template <typename ExactT>
    __aicore__ inline void MaxInt32Aligned(
        AscendC::LocalTensor<int32_t> destination,
        AscendC::LocalTensor<int32_t> selfLocal,
        AscendC::LocalTensor<int32_t> otherLocal,
        uint32_t computeLength)
    {
        if constexpr (AscendC::IsSameType<ExactT, int32_t>::value) {
            constexpr uint32_t SAFE_NORMAL_MASK_ELEMENTS = 128;
            if (computeLength % SAFE_NORMAL_MASK_ELEMENTS == 0) {
                if ASCEND_IS_AIV {
                    // Two INT32 VMAX repeats cover one normal full mask.  The
                    // Level-2 count API switches mask mode to count and back
                    // for every tile; direct repeat lowering emits the same
                    // VMAX sequence without those scalar writes.  A lone
                    // 64-element repeat is deliberately left on Level-2: B4
                    // validation found different mask semantics for that tail.
                    const uint8_t repeatCount = static_cast<uint8_t>(
                        computeLength / INT32_MAX_REPEAT_ELEMENTS);
                    AscendC::BinaryRepeatParams repeatParams;
                    AscendC::MaxIntrinsicsImpl(
                        (__ubuf__ int32_t*)destination.GetPhyAddr(),
                        (__ubuf__ int32_t*)selfLocal.GetPhyAddr(),
                        (__ubuf__ int32_t*)otherLocal.GetPhyAddr(),
                        repeatCount,
                        repeatParams);
                }
                return;
            }
            AscendC::Max(
                destination, selfLocal, otherLocal, computeLength);
        }
    }

    template <typename ExactT>
    __aicore__ inline void CastInt32BooleanResult(
        AscendC::LocalTensor<uint8_t> destination,
        AscendC::LocalTensor<half> source,
        uint32_t computeLength)
    {
        if constexpr (AscendC::IsSameType<ExactT, int32_t>::value) {
            constexpr uint32_t CAST_REPEAT_ELEMENTS = 128;
            if (computeLength % CAST_REPEAT_ELEMENTS == 0) {
                if ASCEND_IS_AIV {
                    // One half->uint8 VCONV repeat consumes 128 elements.
                    // Select restores normal mode with a half-width mask, but
                    // VCONV interprets the mask using its uint8 destination.
                    // The Level-0 API resets the full destination mask without
                    // paying the Level-2 count-mode round trip.  A 64-element
                    // aligned tail keeps the original Level-2 lowering below.
                    const uint8_t repeatCount = static_cast<uint8_t>(
                        computeLength / CAST_REPEAT_ELEMENTS);
                    const uint64_t fullMask[2] = {
                        static_cast<uint64_t>(-1),
                        static_cast<uint64_t>(-1),
                    };
                    const AscendC::UnaryRepeatParams repeatParams{1, 1, 4, 8};
                    AscendC::Cast(
                        destination,
                        source,
                        AscendC::RoundMode::CAST_NONE,
                        fullMask,
                        repeatCount,
                        repeatParams);
                }
                return;
            }
            AscendC::Cast(
                destination,
                source,
                AscendC::RoundMode::CAST_NONE,
                computeLength);
        }
    }

    __aicore__ inline void ComputeExactInt32SignDiff(
        AscendC::LocalTensor<int32_t> selfLocal,
        AscendC::LocalTensor<int32_t> otherLocal,
        AscendC::LocalTensor<uint8_t> outputLocal,
        uint32_t computeLength)
    {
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

        AscendC::ShiftRight(scratch0, selfLocal, static_cast<int32_t>(31), computeLength);
        AscendC::ShiftRight(scratch1, otherLocal, static_cast<int32_t>(31), computeLength);
        AscendC::Duplicate(zeroInt, static_cast<int32_t>(0), computeLength);
        AscendC::Compare(sameSignMask, scratch0, scratch1, AscendC::CMPMODE::EQ, computeLength);
        AscendC::Compare(nonNegativeAMask, scratch0, zeroInt, AscendC::CMPMODE::EQ, computeLength);
        AscendC::Sub(scratch0, selfLocal, otherLocal, computeLength);
        AscendC::ShiftRight(scratch1, scratch0, static_cast<int32_t>(31), computeLength);
        AscendC::Compare(zeroDiffMask, scratch0, zeroInt, AscendC::CMPMODE::EQ, computeLength);
        AscendC::Compare(nonNegativeDiffMask, scratch1, zeroInt, AscendC::CMPMODE::EQ, computeLength);

        AscendC::LocalTensor<half> onesLocal = onesBuffer.Get<half>();
        AscendC::LocalTensor<half> zeroHalf =
            int32ZeroHalfBuffer.Get<half>();
        AscendC::LocalTensor<half> temporary = selectBuffer.Get<half>();
        AscendC::LocalTensor<half> sameSignResult =
            int32SameSignResultBuffer.Get<half>();
        AscendC::LocalTensor<half> finalResult =
            int32FinalResultBuffer.Get<half>();
        AscendC::Select(
            temporary,
            nonNegativeDiffMask,
            onesLocal,
            static_cast<half>(0),
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
            computeLength);
        AscendC::Select(
            sameSignResult,
            zeroDiffMask,
            zeroHalf,
            temporary,
            AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE,
            computeLength);
        AscendC::Select(
            temporary,
            nonNegativeAMask,
            onesLocal,
            static_cast<half>(0),
            AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
            computeLength);
        AscendC::Select(
            finalResult,
            sameSignMask,
            sameSignResult,
            temporary,
            AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE,
            computeLength);
        AscendC::Cast(outputLocal, finalResult, AscendC::RoundMode::CAST_NONE, computeLength);
    }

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
    AscendC::TBuf<AscendC::TPosition::VECCALC> int32SelectOneBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> int32SameSignResultBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> int32FinalResultBuffer;
};

template <typename T, typename Policy>
__aicore__ inline ResourcePlan BuildResourcePlan(const BroadcastTiling &tiling)
{
    ResourcePlan plan;
    plan.computeElements = tiling.tileElements;
    uint32_t batchRows = 1;
    if constexpr (Policy::METADATA == MetadataKind::INNER_RUN) {
        if constexpr (Policy::PIPELINE != PipelineKind::NONE ||
                      ComparePolicy<T>::USE_COMPARE_SCALAR ||
                      ComparePolicy<T>::USE_EXACT_INT32_VECTOR ||
                      (Policy::IS_RESIDENT_REUSE &&
                       ComparePolicy<T>::NEED_CAST)) {
            batchRows = tiling.batchRows;
        }
    }
    if constexpr (Policy::IS_COMPACT_GATHER) {
        const uint32_t computeGroupRows = tiling.repeatElements == 0
            ? 1
            : static_cast<uint32_t>(tiling.repeatElements);
        const uint32_t computeAlignment =
            CompactComputeAlignmentElements<T, Policy>();
        plan.computeElements = AlignUp(
            computeGroupRows * static_cast<uint32_t>(tiling.runElements),
            computeAlignment);
        plan.materializedElements = plan.computeElements;
        // The final packed group may be shorter than the Vector count
        // alignment. Keep its ignored read padding inside every changing-input
        // queue slot instead of relying on the following UB allocation.
        if constexpr (Policy::SIDE == OperandSide::SELF) {
            plan.otherGuardElements = computeAlignment - 1U;
        } else {
            plan.selfGuardElements = computeAlignment - 1U;
        }
    }
    if constexpr (
        Policy::IS_CROSS_OUTER_REUSE &&
        (AscendC::IsSameType<T, bfloat16_t>::value ||
         AscendC::IsSameType<T, int8_t>::value)) {
        // Narrow cross-outer is admitted only from a compact-gather base key.
        // Reserve exactly one accepted eight-row compute group rather than a
        // complete row-pitched period. The changing queue/output still own
        // batchRows slots through the existing resident NEED_CAST contract.
        if (tiling.gatherIndexCount != 0) {
            const uint32_t computeGroupRows = tiling.repeatElements == 0
                ? 1
                : static_cast<uint32_t>(tiling.repeatElements);
            plan.computeElements = AlignUp(
                computeGroupRows *
                    static_cast<uint32_t>(tiling.runElements),
                CompactComputeAlignmentElements<T, Policy>());
            plan.materializedElements = plan.computeElements;
        }
    }
    if constexpr (ComparePolicy<T>::USE_EXACT_INT32_VECTOR && USE_INT32_UB_BROADCAST) {
        if (batchRows > 1 && !Policy::IS_COMPACT_GATHER) {
            plan.computeElements *= batchRows;
            const uint32_t rowStrideBlocks =
                tiling.tileElements * static_cast<uint32_t>(sizeof(int32_t)) /
                UB_ALIGN_BYTES;
            const bool oneSideReused =
                (tiling.selfRowStep == 0 && tiling.otherRowStep != 0) ||
                (tiling.otherRowStep == 0 && tiling.selfRowStep != 0);
            const bool useStridedMinMax =
                oneSideReused &&
                tiling.tileElements % INT32_MAX_REPEAT_ELEMENTS == 0 &&
                rowStrideBlocks <= MAX_BINARY_REPEAT_STRIDE_BLOCKS;
            if (!useStridedMinMax) {
                plan.materializedElements = plan.computeElements;
            }
        }
        if constexpr (Policy::IS_CROSS_OUTER_REUSE) {
            // Plans promoted from compact gather retain a nonzero index count.
            // Reserve packed-period scratch only for that narrow plan; the
            // established large-run cross-outer keys retain zero here.
            if (tiling.gatherIndexCount != 0) {
                plan.materializedElements = plan.computeElements;
            }
        }
    }

    if constexpr (
        Policy::IS_CROSS_OUTER_REUSE &&
        ComparePolicy<T>::USE_EXACT_INT32_VECTOR &&
        USE_INT32_UB_BROADCAST &&
        INT32_CROSS_OUTER_OUTPUT_GROUP > 1) {
        const uint64_t batchesPerPeriod =
            (tiling.periodRows + tiling.batchRows - 1) /
            tiling.batchRows;
        if (tiling.gatherIndexCount == 0 &&
            batchesPerPeriod > CROSS_OUTER_MAX_BATCHES_PER_PERIOD) {
            // Bounded grouping changes the storage lifetime, not the compute
            // leaf: one reused row per outer coordinate, one changing batch,
            // and the same exact scratch batch. G=2 owns a complete output
            // panel; G=4 owns only the current batch and uses a bounded 2-D
            // MTE3 so its larger input reuse still fits in UB.
            if constexpr (Policy::SIDE == OperandSide::SELF) {
                plan.selfBatchRows = INT32_CROSS_OUTER_OUTPUT_GROUP;
                plan.otherBatchRows = tiling.batchRows;
            } else {
                plan.selfBatchRows = tiling.batchRows;
                plan.otherBatchRows = INT32_CROSS_OUTER_OUTPUT_GROUP;
            }
            plan.outputBatchRows = static_cast<uint32_t>(
                INT32_CROSS_OUTER_OUTPUT_GROUP *
                (INT32_CROSS_OUTER_OUTPUT_GROUP >= 4
                    ? tiling.batchRows : tiling.periodRows));
            return plan;
        }
    }

    if constexpr (Policy::IS_CROSS_SCALAR_PERIOD) {
        // Both operands and the output occupy one complete row-pitched period.
        // The scalar side uses only a compact prefix but shares the common
        // queue allocation contract.  Do not apply the generic key9 rule that
        // disables the scalar-side input queue.
        plan.selfBatchRows = batchRows;
        plan.otherBatchRows = batchRows;
        plan.outputBatchRows = batchRows;
        return plan;
    }

    if constexpr (
        ComparePolicy<T>::USE_COMPARE_SCALAR ||
        ComparePolicy<T>::USE_CAST_COMPARE_SCALAR) {
        if constexpr (Policy::MAINLOOP == MainloopKind::SCALAR_BROADCAST) {
            if constexpr (Policy::SIDE == OperandSide::SELF) {
                plan.initializeSelf = false;
            } else {
                plan.initializeOther = false;
            }
        } else if constexpr (Policy::METADATA == MetadataKind::INNER_RUN && Policy::PIPELINE == PipelineKind::NONE) {
            if (tiling.selfMode == INNER_RUN_SCALAR &&
                tiling.otherMode == INNER_RUN_CONTIGUOUS) {
                plan.initializeSelf = false;
            } else if (tiling.selfMode == INNER_RUN_CONTIGUOUS && tiling.otherMode == INNER_RUN_SCALAR) {
                plan.initializeOther = false;
            }
        }
    }

    if constexpr (Policy::PIPELINE == PipelineKind::REUSED_SELF) {
        plan.otherBatchRows = batchRows;
    } else if constexpr (Policy::PIPELINE == PipelineKind::REUSED_OTHER) {
        plan.selfBatchRows = batchRows;
    }
    if constexpr (
        Policy::METADATA == MetadataKind::INNER_RUN &&
        Policy::PIPELINE == PipelineKind::NONE &&
        ComparePolicy<T>::USE_EXACT_INT32_VECTOR) {
        // key 9 keeps queue depth one. Host marks only the strict
        // contiguous/reused INT32 layout and derives batchRows from the
        // platform UB, period and core range. Both row-wise and UB-broadcast
        // paths grow only the changing slot; the reused queue retains one row.
        if (batchRows > 1 &&
            tiling.selfRowStep == 0 &&
            tiling.otherRowStep != 0) {
            plan.otherBatchRows = batchRows;
        } else if (batchRows > 1 && tiling.otherRowStep == 0 && tiling.selfRowStep != 0) {
            plan.selfBatchRows = batchRows;
        }
    }
    if constexpr (
        Policy::IS_RESIDENT_REUSE &&
        Policy::PIPELINE == PipelineKind::NONE &&
        ComparePolicy<T>::NEED_CAST) {
        if constexpr (Policy::SIDE == OperandSide::SELF) {
            plan.otherBatchRows = batchRows;
        } else {
            plan.selfBatchRows = batchRows;
        }
    }
    plan.outputBatchRows = batchRows;
    return plan;
}

template <typename T, bool Enabled>
struct Key10StaticEventResources {};

template <typename T>
struct Key10StaticEventResources<T, true> {
    AscendC::TBuf<AscendC::TPosition::VECCALC> selfInputBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> changingInputBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> outputBuffer;
    AscendC::GlobalTensor<T> selfGm;
    AscendC::GlobalTensor<T> otherGm;
    AscendC::GlobalTensor<uint8_t> outputGm;
    int32_t reusedVectorToMte2Event = -1;
    int32_t changingMte2ToVectorEvent[DOUBLE_BUFFER] = {-1, -1};
    int32_t changingVectorToMte2Event[DOUBLE_BUFFER] = {-1, -1};
    int32_t outputMte3ToVectorEvent = -1;
    bool reusedNeedsWait = false;
    bool changingNeedsWait[DOUBLE_BUFFER] = {false, false};
    bool outputNeedsWait = false;
    bool enabled = false;
    uint32_t changingSlotElements = 0;
};

// CUTLASS-style single-file composition required by the submission format:
// KernelPolicy -> InputTileIterator/InnerRunWorkIterator -> Run mainloop ->
// OutputEpilogue. Kernel owns the resources but does not own key
// classification or raw metadata decoding rules.
template <typename T,
          typename Policy = KernelPolicy<BroadcastKey::CONTIGUOUS>>
class Kernel : private Key10StaticEventResources<T,
    KEY10_ARCH_VARIANT == KEY10_ARCH_STATIC_EVENTS &&
    Policy::PIPELINE == PipelineKind::REUSED_SELF &&
    !Policy::IS_COMPACT_GATHER &&
    !Policy::IS_RESIDENT_REUSE &&
    !Policy::IS_CROSS_OUTER_REUSE &&
    ComparePolicy<T>::USE_EXACT_INT32_VECTOR &&
    USE_INT32_UB_BROADCAST> {
    using Queues = QueueConfiguration<Policy::PIPELINE>;
    static constexpr bool USE_INPUT_MATERIALIZER =
        Policy::IS_COMPACT_GATHER ||
        Policy::IS_CROSS_OUTER_REUSE ||
        (ComparePolicy<T>::USE_EXACT_INT32_VECTOR &&
         USE_INT32_UB_BROADCAST);
    static constexpr uint32_t OUTPUT_QUEUE_DEPTH =
        Policy::PIPELINE != PipelineKind::NONE &&
        ComparePolicy<T>::USE_EXACT_INT32_VECTOR &&
        USE_INT32_UB_BROADCAST
        ? (Policy::IS_COMPACT_GATHER ? DOUBLE_BUFFER : SINGLE_BUFFER)
        : Queues::OUTPUT_DEPTH;
    static constexpr bool USE_INT32_OUTPUT_SCRATCH_ALIAS =
        ComparePolicy<T>::USE_EXACT_INT32_VECTOR &&
        !Policy::IS_RESIDENT_REUSE &&
        !Policy::IS_COMPACT_GATHER &&
        (Policy::IS_REUSED_SELF_SINGLE_BUFFER ||
         Policy::PIPELINE == PipelineKind::REUSED_SELF);
    static constexpr bool IS_EXACT_INT32_KEY10 =
        Policy::PIPELINE == PipelineKind::REUSED_SELF &&
        !Policy::IS_COMPACT_GATHER &&
        !Policy::IS_RESIDENT_REUSE &&
        !Policy::IS_CROSS_OUTER_REUSE &&
        ComparePolicy<T>::USE_EXACT_INT32_VECTOR &&
        USE_INT32_UB_BROADCAST;
    static constexpr bool IS_EXACT_INT32_KEY11 =
        Policy::PIPELINE == PipelineKind::REUSED_OTHER &&
        !Policy::IS_COMPACT_GATHER &&
        !Policy::IS_RESIDENT_REUSE &&
        !Policy::IS_CROSS_OUTER_REUSE &&
        ComparePolicy<T>::USE_EXACT_INT32_VECTOR &&
        USE_INT32_UB_BROADCAST;
    static constexpr bool USE_KEY10_STATIC_EVENTS =
        KEY10_ARCH_VARIANT == KEY10_ARCH_STATIC_EVENTS &&
        IS_EXACT_INT32_KEY10;


public:
    __aicore__ inline void Init(
        GM_ADDR self, GM_ADDR other, GM_ADDR output, GM_ADDR tilingGm,
        const BroadcastTiling &tiling)
    {
        this->tileElements = tiling.tileElements;
        this->compactGatherIndexCount = tiling.gatherIndexCount;
        const ResourcePlan resourcePlan =
            BuildResourcePlan<T, Policy>(tiling);

        // 所有 AIV 执行同一份 kernel，通过 block_idx 取得各自负责的扁平
        // 输出区间。最后一个核只处理剩余元素，不会越过 totalElements。
        const uint64_t blockIndex =
            static_cast<uint64_t>(AscendC::GetBlockIdx());
        this->blockOffset = blockIndex * tiling.blockElements;
        if (this->blockOffset < tiling.totalElements) {
            const uint64_t blockRemaining =
                tiling.totalElements - this->blockOffset;
            this->coreLength = blockRemaining < tiling.blockElements
                ? blockRemaining
                : tiling.blockElements;
        }

        // ResourcePlan 是 policy 和 tiling 的唯一交界；资源类只
        // 执行计划，不再识别 tiling key。InitBuffer 顺序保持
        // self -> other -> output -> Vector scratch。
#if CONFIG_KEY10_ARCH_VARIANT == 2
        if constexpr (USE_KEY10_STATIC_EVENTS) {
            this->enabled = !(
                tiling.segmentCount == 1 &&
                tiling.batchRows == tiling.periodRows);
            if (this->enabled) {
                InitKey10StaticEventResources(
                    pipe, self, other, output, tiling, resourcePlan);
            } else {
                InitCurrentTransportResources(
                    pipe, self, other, output, tiling, resourcePlan);
            }
        } else {
            InitCurrentTransportResources(
                pipe, self, other, output, tiling, resourcePlan);
        }
#else
        inputTransport.Init(pipe, self, other, tiling, resourcePlan);
        if constexpr (
            AscendC::IsSameType<T, float>::value &&
            Policy::METADATA == MetadataKind::BASIC &&
            Policy::MAINLOOP == MainloopKind::DENSE_TILES &&
            Policy::LOADER == LoaderKind::CONTIGUOUS) {
            if (tiling.totalElements >= FP32_DENSE_L2_BYPASS_MIN_ELEMENTS) {
                if constexpr ((FP32_DENSE_L2_BYPASS_MASK & 1U) != 0U) {
                    inputTransport.template SetL2CacheHint<OperandSide::SELF>(
                        AscendC::CacheMode::CACHE_MODE_DISABLE);
                }
                if constexpr ((FP32_DENSE_L2_BYPASS_MASK & 2U) != 0U) {
                    inputTransport.template SetL2CacheHint<OperandSide::OTHER>(
                        AscendC::CacheMode::CACHE_MODE_DISABLE);
                }
            }
        }
        if constexpr (
            INT32_PIPELINE_CHANGING_L2_BYPASS &&
            (IS_EXACT_INT32_KEY10 || IS_EXACT_INT32_KEY11)) {
            // Preserve normal caching for the reused row and output.  The
            // opposite operand is a no-reuse stream inside this executor;
            // selecting it through Policy::SIDE keeps key10/key11 symmetric.
            inputTransport.template SetL2CacheHint<
                OPPOSITE_SIDE<Policy::SIDE>>(
                AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        if constexpr (USE_INT32_OUTPUT_SCRATCH_ALIAS) {
            if (tiling.tileElements >= 4096U) {
                constexpr uint32_t UB_BANK_CYCLE_BYTES = 48U * UB_ALIGN_BYTES;
                const uint32_t legacyOutputBytes =
                    AlignUp(tiling.tileElements, UB_ALIGN_BYTES) *
                    resourcePlan.outputBatchRows;
                const uint32_t legacyMaskBytes = AlignUp(
                    (resourcePlan.computeElements + 7U) / 8U,
                    UB_ALIGN_BYTES);
                const uint32_t legacyScratchPhase =
                    (legacyOutputBytes + legacyMaskBytes) % UB_BANK_CYCLE_BYTES;
                if (legacyScratchPhase != 0U) {
                    pipe.InitBuffer(outputPhaseSpacer, legacyScratchPhase);
                }
            }
        }
        outputTransport.Init(pipe, output, tiling, resourcePlan);
#endif

        // Vector 临时区由不依赖 pipeline queue depth 的组件统一管理；
        // InitBuffer 调用顺序仍在三条 queue 之后。
        compute.Init(pipe, resourcePlan.computeElements);
        materializer.Init(pipe, resourcePlan.materializedElements);
        gatherIndex.Init(
            pipe, tilingGm, tiling,
            static_cast<uint32_t>(sizeof(T)));
        if constexpr (Policy::IS_MATERIALIZED_PERIOD) {
            // Broadcast 不允许 src/dst 地址重叠。两侧 VECIN queue 中的
            // materialized-side tensor 只保存 compact repeat；独立 TBuf
            // 保存展开后的完整 period，并直接交给 Compare。
            pipe.InitBuffer(materializedPeriodBuffer, tiling.tileElements * static_cast<uint32_t>(sizeof(T)));
        }

        if constexpr (Policy::METADATA == MetadataKind::BROADCAST ||
                      Policy::METADATA == MetadataKind::INNER_RUN) {
            broadcastMetadata.Load(tiling);
        }
        if constexpr (Policy::METADATA == MetadataKind::INNER_RUN) {
            innerRunMetadata.Load(tiling);
            // Most schedules use outputBatchRows as their effective batch.
            // Grouped cross-outer instead stores a complete G x period output
            // panel while keeping the Host-selected compute batch unchanged.
            if (resourcePlan.outputBatchRows == tiling.batchRows) {
                innerRunMetadata.batchRows = resourcePlan.outputBatchRows;
            }
        }
        if constexpr (Policy::METADATA == MetadataKind::MATERIALIZED_PERIOD) {
            materializedPeriodMetadata.Load(tiling);
        }
    }

#if CONFIG_KEY10_ARCH_VARIANT == 2
    __aicore__ inline void InitCurrentTransportResources(
        AscendC::TPipe &pipe,
        GM_ADDR self,
        GM_ADDR other,
        GM_ADDR output,
        const BroadcastTiling &tiling,
        const ResourcePlan &resourcePlan)
    {
        inputTransport.Init(pipe, self, other, tiling, resourcePlan);
        if constexpr (USE_INT32_OUTPUT_SCRATCH_ALIAS) {
            if (tiling.tileElements >= 4096U) {
                constexpr uint32_t UB_BANK_CYCLE_BYTES = 48U * UB_ALIGN_BYTES;
                const uint32_t legacyOutputBytes =
                    AlignUp(tiling.tileElements, UB_ALIGN_BYTES) *
                    resourcePlan.outputBatchRows;
                const uint32_t legacyMaskBytes = AlignUp(
                    (resourcePlan.computeElements + 7U) / 8U,
                    UB_ALIGN_BYTES);
                const uint32_t legacyScratchPhase =
                    (legacyOutputBytes + legacyMaskBytes) % UB_BANK_CYCLE_BYTES;
                if (legacyScratchPhase != 0U) {
                    pipe.InitBuffer(outputPhaseSpacer, legacyScratchPhase);
                }
            }
        }
        outputTransport.Init(pipe, output, tiling, resourcePlan);
    }

    __aicore__ inline void InitKey10StaticEventResources(
        AscendC::TPipe &pipe,
        GM_ADDR self,
        GM_ADDR other,
        GM_ADDR output,
        const BroadcastTiling &tiling,
        const ResourcePlan &resourcePlan)
    {
        static_assert(
            USE_KEY10_STATIC_EVENTS &&
            Queues::SELF_DEPTH == SINGLE_BUFFER &&
            Queues::OTHER_DEPTH == DOUBLE_BUFFER &&
            OUTPUT_QUEUE_DEPTH == SINGLE_BUFFER &&
            USE_INT32_OUTPUT_SCRATCH_ALIAS,
            "static-event C must preserve key10 resource topology");
        this->selfGm.SetGlobalBuffer(
            (__gm__ T *)self, tiling.selfElements);
        this->otherGm.SetGlobalBuffer(
            (__gm__ T *)other, tiling.otherElements);
        this->outputGm.SetGlobalBuffer(
            (__gm__ uint8_t *)output, tiling.totalElements);

        const uint32_t inputBytes =
            tiling.tileElements * static_cast<uint32_t>(sizeof(T));
        pipe.InitBuffer(
            this->selfInputBuffer,
            inputBytes * resourcePlan.selfBatchRows +
                resourcePlan.selfGuardElements *
                    static_cast<uint32_t>(sizeof(T)));
        this->changingSlotElements =
            tiling.tileElements * resourcePlan.otherBatchRows +
            resourcePlan.otherGuardElements;
        pipe.InitBuffer(
            this->changingInputBuffer,
            DOUBLE_BUFFER * this->changingSlotElements *
                static_cast<uint32_t>(sizeof(T)));

        if constexpr (USE_INT32_OUTPUT_SCRATCH_ALIAS) {
            if (tiling.tileElements >= 4096U) {
                constexpr uint32_t UB_BANK_CYCLE_BYTES =
                    48U * UB_ALIGN_BYTES;
                const uint32_t legacyOutputBytes =
                    AlignUp(tiling.tileElements, UB_ALIGN_BYTES) *
                    resourcePlan.outputBatchRows;
                const uint32_t legacyMaskBytes = AlignUp(
                    (resourcePlan.computeElements + 7U) / 8U,
                    UB_ALIGN_BYTES);
                const uint32_t legacyScratchPhase =
                    (legacyOutputBytes + legacyMaskBytes) %
                    UB_BANK_CYCLE_BYTES;
                if (legacyScratchPhase != 0U) {
                    pipe.InitBuffer(
                        outputPhaseSpacer, legacyScratchPhase);
                }
            }
        }
        const uint32_t outputBytes = AlignUp(
            tiling.tileElements * static_cast<uint32_t>(sizeof(int32_t)),
            UB_ALIGN_BYTES);
        pipe.InitBuffer(
            this->outputBuffer,
            outputBytes * resourcePlan.outputBatchRows);

    }
#endif

    __aicore__ inline void Run()
    {
        // Policy 是 key 到执行结构的唯一映射。这里等价于 CUTLASS 的
        // kernel mainloop 选择：所有分支均在编译期消除，device 稳态循环
        // 不再识别 tiling key。
        if constexpr (Policy::IS_COMPACT_GATHER) {
            ProcessCompactGatherInnerRun();
        } else if constexpr (Policy::IS_CROSS_OUTER_REUSE) {
            if constexpr (
                (ComparePolicy<T>::USE_EXACT_INT32_VECTOR &&
                 USE_INT32_MAX_EQ && USE_INT32_UB_BROADCAST) ||
                AscendC::IsSameType<T, bfloat16_t>::value ||
                AscendC::IsSameType<T, int8_t>::value) {
                CrossOuterReusePlan crossOuterPlan{};
                if (BuildCrossOuterReusePlan<Policy::SIDE>(
                        crossOuterPlan)) {
                    ProcessCrossOuterReusedPeriods<Policy::SIDE>(
                        crossOuterPlan);
                    return;
                }
            }
            this->template ProcessResidentReusedInnerRunPeriods<
                Policy::SIDE>();
        } else if constexpr (Policy::IS_RESIDENT_REUSE) {
            this->template ProcessResidentReusedInnerRunPeriods<
                Policy::SIDE>();
        } else if constexpr (Policy::MAINLOOP == MainloopKind::DENSE_TILES) {
#if CONFIG_FP32_DENSE_INPUT_ORDER
            if constexpr (AscendC::IsSameType<T, float>::value &&
                          Policy::METADATA == MetadataKind::BASIC &&
                          Policy::LOADER == LoaderKind::CONTIGUOUS) {
                if (inputTransport.template Length<OperandSide::SELF>() >=
                        FP32_DENSE_L2_BYPASS_MIN_ELEMENTS &&
                    (AscendC::GetBlockIdx() & 1U) != 0) {
                    ProcessFp32OtherFirstDenseTiles();
                    return;
                }
            }
#endif
            this->template ProcessDenseTiles<
                Policy::LOADER, Policy::SIDE>();
        } else if constexpr (Policy::MAINLOOP == MainloopKind::ALIGNED_ONE_TILE) {
            ProcessAlignedOneTile();
        } else if constexpr (Policy::MAINLOOP == MainloopKind::SCALAR_BROADCAST) {
            this->template ProcessScalarBroadcast<Policy::SIDE>();
        } else if constexpr (Policy::MAINLOOP == MainloopKind::INNER_RUN) {
            ProcessInnerRunBroadcast();
        } else if constexpr (Policy::MAINLOOP == MainloopKind::CROSS_SCALAR_PERIOD) {
            this->template ProcessCrossScalarPeriods<Policy::SIDE>();
        } else {
            this->template ProcessMaterializedPeriods<
                Policy::SIDE,
                Policy::IS_PADDED_MATERIALIZED_PERIOD>();
        }
    }

    template <OperandSide ScalarSide>
    __aicore__ inline void ProcessCrossScalarPeriods()
    {
        constexpr OperandSide DenseSide = OPPOSITE_SIDE<ScalarSide>;
        const uint32_t periodRows = static_cast<uint32_t>(innerRunMetadata.periodRows);
        const uint32_t validLength = static_cast<uint32_t>(innerRunMetadata.runElements);

        // The dense period is identical for every outer period by Host
        // contract.  Retaining it for the complete core range is the material
        // difference from the rejected 4/8-row batch implementation.
        inputTransport.template LoadCrossPeriodDenseRows<DenseSide>(periodRows, validLength);
        AscendC::LocalTensor<T> denseLocal =
            inputTransport.template DeQue<DenseSide>();

        CrossScalarPeriodWorkIterator workIterator;
        workIterator.Init(innerRunMetadata);
        CrossScalarPeriodWork work{};
        while (workIterator.Next(innerRunMetadata, work)) {
            inputTransport.template LoadCrossPeriodScalarStrip<ScalarSide>(work.scalarOffset, periodRows);
            AscendC::LocalTensor<T> scalarLocal =
                inputTransport.template DeQue<ScalarSide>();
            AscendC::LocalTensor<uint8_t> outputLocal =
                outputTransport.Alloc();
            for (uint32_t row = 0; row < periodRows; ++row) {
                compute.template CompareScalar<ScalarSide>(
                    denseLocal[row * tileElements],
                    scalarLocal.GetValue(row),
                    outputLocal[row * tileElements],
                    tileElements);
            }
            inputTransport.template Free<ScalarSide>(scalarLocal);
            outputTransport.EnQue(outputLocal);
            outputTransport.CopyRows(work.outputOffset, periodRows, validLength);
        }
        inputTransport.template Free<DenseSide>(denseLocal);
    }

    template <OperandSide MaterializedSide, bool PaddedRows>
    __aicore__ inline void ProcessMaterializedPeriods()
    {
        MaterializedPeriodWorkIterator workIterator;
        workIterator.Init(materializedPeriodMetadata);
        MaterializedPeriodWork work{};
        while (workIterator.Next(materializedPeriodMetadata, work)) {
            const uint32_t repeatFactor =
                materializedPeriodMetadata.periodElements /
                materializedPeriodMetadata.repeatElements;
            if constexpr (PaddedRows) {
                inputTransport.template LoadPaddedMaterializedPeriodPair<
                    MaterializedSide>(
                        work.outputOffset,
                        work.materializedOffset,
                        repeatFactor,
                        materializedPeriodMetadata.repeatElements,
                        materializedPeriodMetadata.paddedRepeatElements);
            } else {
                inputTransport.template LoadMaterializedPeriodPair<
                    MaterializedSide>(
                        work.outputOffset,
                        work.materializedOffset,
                        materializedPeriodMetadata.periodElements,
                        materializedPeriodMetadata.repeatElements);
            }
            AscendC::LocalTensor<T> selfLocal =
                inputTransport.template DeQue<OperandSide::SELF>();
            AscendC::LocalTensor<T> otherLocal =
                inputTransport.template DeQue<OperandSide::OTHER>();
            AscendC::LocalTensor<T> materializedLocal =
                materializedPeriodBuffer.template Get<T>();
            const uint32_t broadcastRepeatLength = PaddedRows
                ? materializedPeriodMetadata.paddedRepeatElements
                : materializedPeriodMetadata.repeatElements;
            const uint32_t destinationShape[2] = {
                repeatFactor,
                broadcastRepeatLength,
            };
            const uint32_t sourceShape[2] = {
                1,
                broadcastRepeatLength,
            };
            if constexpr (MaterializedSide == OperandSide::SELF) {
                AscendC::Broadcast<T, 2, 0>(materializedLocal, selfLocal, destinationShape, sourceShape);
                ComputeLoadedInputs(materializedLocal, otherLocal, tileElements);
            } else {
                AscendC::Broadcast<T, 2, 0>(materializedLocal, otherLocal, destinationShape, sourceShape);
                ComputeLoadedInputs(selfLocal, materializedLocal, tileElements);
            }
            inputTransport.template Free<OperandSide::SELF>(selfLocal);
            inputTransport.template Free<OperandSide::OTHER>(otherLocal);
            if constexpr (PaddedRows) {
                outputTransport.CopyRowsWithPitch(
                    work.outputOffset,
                    repeatFactor,
                    materializedPeriodMetadata.repeatElements,
                    materializedPeriodMetadata.paddedRepeatElements);
            } else {
                outputTransport.Copy(work.outputOffset, materializedPeriodMetadata.periodElements);
            }
        }
    }

    template <LoaderKind Loader,
              OperandSide PatternSide = OperandSide::SELF>
    __aicore__ inline void ProcessDenseTiles()
    {
        // 连续、物化 scalar、GENERAL 和 repeat 共用一个 tile
        // mainloop。Loader/PatternSide 是编译期 policy，不会在稳态
        // 循环增加运行时路由。
        uint64_t offset = blockOffset;
        const uint64_t blockEnd = blockOffset + coreLength;
        while (offset < blockEnd) {
            const uint64_t remaining = blockEnd - offset;
            uint32_t validLength = remaining < tileElements
                ? static_cast<uint32_t>(remaining)
                : tileElements;
            uint64_t sourceOffset = 0;
            if constexpr (Loader == LoaderKind::UNALIGNED_REPEAT) {
                const uint64_t period =
                    inputTransport.template Length<PatternSide>();
                sourceOffset = offset % period;
                const uint64_t remainingInPeriod = period - sourceOffset;
                if (remainingInPeriod < validLength) {
                    validLength = static_cast<uint32_t>(remainingInPeriod);
                }
            }

            if constexpr (Loader == LoaderKind::CONTIGUOUS) {
                inputTransport.LoadPair(offset, validLength);
            } else if constexpr (Loader == LoaderKind::MATERIALIZED_SCALAR) {
                inputTransport.template LoadScalarPair<PatternSide>(offset, validLength);
            } else if constexpr (Loader == LoaderKind::GENERAL_BROADCAST) {
                inputTransport.LoadGeneralBroadcastPair(offset, validLength, broadcastMetadata);
            } else if constexpr (Loader == LoaderKind::FLAT_REPEAT) {
                inputTransport.template LoadFlatRepeatPair<PatternSide>(offset, validLength);
            } else {
                inputTransport.template LoadUnalignedRepeatPair<PatternSide>(offset, sourceOffset, validLength);
            }
            Compute();
            outputTransport.Copy(offset, validLength);
            offset += validLength;
        }
    }

#if CONFIG_FP32_DENSE_INPUT_ORDER
    __aicore__ inline void ProcessFp32OtherFirstDenseTiles()
    {
        // Selected once per core. No parity or cache-policy branch is added
        // to the tile loop; both inputs retain their original UB slots.
        uint64_t offset = blockOffset;
        const uint64_t blockEnd = blockOffset + coreLength;
        while (offset < blockEnd) {
            const uint64_t remaining = blockEnd - offset;
            const uint32_t validLength = remaining < tileElements
                ? static_cast<uint32_t>(remaining)
                : tileElements;
            inputTransport.LoadOtherFirstPair(offset, validLength);
            Compute();
            outputTransport.Copy(offset, validLength);
            offset += validLength;
        }
    }
#endif

    __aicore__ inline void ProcessAlignedOneTile()
    {
        // 输入、输出均满足对齐且只需一个 tile 时，直接使用 DataCopy，
        // 省去 DataCopyPad 的扩展参数和循环控制开销。
        inputTransport.LoadAlignedPair(blockOffset, tileElements);
        Compute();
        outputTransport.CopyAligned(blockOffset, tileElements);
    }

    template <OperandSide ScalarSide>
    __aicore__ inline void ProcessScalarBroadcast()
    {
        constexpr OperandSide ContiguousSide = OPPOSITE_SIDE<ScalarSide>;
        using ComputePolicy = ComparePolicy<T>;
        if constexpr (
            ComputePolicy::USE_COMPARE_SCALAR ||
            ComputePolicy::USE_CAST_COMPARE_SCALAR) {
            // FP16/FP32：标量只读一次，另一侧连续搬入；CompareScalar
            // 直接消费标量，不初始化标量侧 queue。
            const T scalar =
                inputTransport.template Value<ScalarSide>(0);
            uint64_t offset = blockOffset;
            const uint64_t blockEnd = blockOffset + coreLength;
            while (offset < blockEnd) {
                const uint64_t remaining = blockEnd - offset;
                const uint32_t validLength = remaining < tileElements
                    ? static_cast<uint32_t>(remaining)
                    : tileElements;
                const uint32_t computeLength = AlignUp(validLength, ComputeAlignmentElements<T>());

                AscendC::LocalTensor<T> contiguousProduced =
                    inputTransport.template AllocInnerRun<ContiguousSide>(offset, 0, validLength, INNER_RUN_CONTIGUOUS);
                inputTransport.template EnQue<ContiguousSide>(contiguousProduced);
                AscendC::LocalTensor<T> contiguousLocal =
                    inputTransport.template DeQue<ContiguousSide>();
                ComputeLoadedScalar<ScalarSide>(contiguousLocal, scalar, computeLength);
                outputTransport.Copy(offset, validLength);
                inputTransport.template Free<ContiguousSide>(contiguousLocal);
                offset += validLength;
            }
            return;
        }

        // BF16/INT8/INT32：每个 tile 在 UB 展开标量，另一侧连续搬入。
        ProcessDenseTiles<
            LoaderKind::MATERIALIZED_SCALAR, ScalarSide>();
    }

    __aicore__ inline void ProcessCompactGatherInnerRun()
    {
        constexpr OperandSide ReusedSide = Policy::SIDE;
        constexpr OperandSide ChangingSide = OPPOSITE_SIDE<ReusedSide>;
        gatherIndex.Prepare(
            materializer.ScratchInt32(),
            materializer.ScratchElements());
        AscendC::LocalTensor<uint32_t> offsets = gatherIndex.Offsets();
        const uint32_t rowLength =
            static_cast<uint32_t>(innerRunMetadata.runElements);
        const uint32_t lookupPhaseCount =
            compactGatherIndexCount /
            CompactGatherRepeatElements<T>();
        // Derive compact-only alignment state here so unrelated policies do
        // not carry another persistent Kernel member. For a power-of-two
        // alignment, gcd(rowLength, alignment) is the smaller of these values.
        const uint32_t rowPowerOfTwo =
            rowLength & (~rowLength + 1U);
        const uint32_t rowAlignment =
            rowPowerOfTwo < 32U
            ? rowPowerOfTwo
            : 32U;
        const uint32_t alignedGroupRows =
            32U / rowAlignment;
        const uint32_t compactComputeGroupRows =
            alignedGroupRows < innerRunMetadata.batchRows
            ? alignedGroupRows
            : innerRunMetadata.batchRows;
        const uint32_t patternElements = AlignUp(
            compactComputeGroupRows * rowLength,
            CompactComputeAlignmentElements<T, Policy>());

        if (innerRunMetadata.batchRows >= innerRunMetadata.periodRows) {
            if constexpr (Policy::IS_RESIDENT_REUSE) {
                if (innerRunMetadata.batchRows >=
                    2U * innerRunMetadata.periodRows) {
                    ProcessPipelinedCompactGatherPeriodPairs<ReusedSide>(
                        offsets, rowLength, lookupPhaseCount,
                        patternElements,
                        compactComputeGroupRows);
                    return;
                }
            }
            ProcessPipelinedCompactGatherPeriods<ReusedSide>(
                offsets, rowLength, lookupPhaseCount,
                patternElements,
                compactComputeGroupRows);
            return;
        }

        CompactGatherPeriodWorkIterator workIterator;
        workIterator.Init(broadcastMetadata, innerRunMetadata);
        InnerRunPeriodWork work{};
        while (workIterator.Next(
            broadcastMetadata, innerRunMetadata, work)) {
            const uint64_t reusedBase = SelectOperandValue<ReusedSide>(
                work.selfBase, work.otherBase);
            const uint64_t changingBase = SelectOperandValue<ChangingSide>(
                work.selfBase, work.otherBase);
            AscendC::LocalTensor<T> reusedProduced =
                inputTransport.template AllocInnerRun<ReusedSide>(
                    reusedBase, 0, rowLength, INNER_RUN_CONTIGUOUS);
            inputTransport.template EnQue<ReusedSide>(reusedProduced);
            AscendC::LocalTensor<T> reusedLocal =
                inputTransport.template DeQue<ReusedSide>();
            AscendC::LocalTensor<T> materializedReused =
                materializer.GatherRows(
                    reusedLocal,
                    offsets,
                    patternElements,
                    lookupPhaseCount);

            uint64_t completedRows = 0;
            while (completedRows < work.rowCount) {
                const uint64_t remainingRows = work.rowCount - completedRows;
                const uint32_t currentRows = static_cast<uint32_t>(
                    remainingRows < innerRunMetadata.batchRows
                    ? remainingRows
                    : innerRunMetadata.batchRows);
                const uint32_t logicalElements = currentRows * rowLength;
                AscendC::LocalTensor<T> changingProduced =
                    inputTransport.template AllocCompactRows<ChangingSide>(
                        changingBase + completedRows * rowLength,
                        currentRows,
                        rowLength);
                inputTransport.template EnQue<ChangingSide>(
                    changingProduced);
                AscendC::LocalTensor<T> changingLocal =
                    inputTransport.template DeQue<ChangingSide>();
                AscendC::LocalTensor<uint8_t> outputLocal =
                    outputTransport.Alloc();
                ComputeCompactGroups<ReusedSide>(
                    materializedReused,
                    changingLocal,
                    outputLocal,
                    currentRows,
                    rowLength,
                    compactComputeGroupRows);
                inputTransport.template Free<ChangingSide>(
                    changingLocal);
                outputTransport.EnQue(outputLocal);
                outputTransport.Copy(
                    work.outputOffset + completedRows * rowLength,
                    logicalElements);
                completedRows += currentRows;
            }
            inputTransport.template Free<ReusedSide>(reusedLocal);
        }
    }

    template <OperandSide ReusedSide>
    __aicore__ inline void ProcessPipelinedCompactGatherPeriodPairs(
        AscendC::LocalTensor<uint32_t> offsets,
        uint32_t rowLength,
        uint32_t lookupPhaseCount,
        uint32_t patternElements,
        uint32_t compactComputeGroupRows)
    {
        constexpr OperandSide ChangingSide = OPPOSITE_SIDE<ReusedSide>;
        CompactGatherPeriodPairWorkIterator workIterator;
        workIterator.Init(broadcastMetadata, innerRunMetadata);
        CompactGatherPeriodGroupWork current{};
        if (!workIterator.template Next<ReusedSide>(
                broadcastMetadata, innerRunMetadata, current)) {
            return;
        }

        const uint64_t firstChangingBase =
            SelectOperandValue<ChangingSide>(
                current.selfBase, current.otherBase);
        AscendC::LocalTensor<T> changingProduced =
            inputTransport.template AllocCompactRows<ChangingSide>(
                firstChangingBase, current.rowCount, rowLength);
        inputTransport.template EnQue<ChangingSide>(changingProduced);

        const uint64_t firstReusedBase = SelectOperandValue<ReusedSide>(
            current.selfBase, current.otherBase);
        AscendC::LocalTensor<T> reusedProduced =
            inputTransport.template AllocInnerRun<ReusedSide>(
                firstReusedBase,
                0,
                rowLength,
                INNER_RUN_CONTIGUOUS);
        inputTransport.template EnQue<ReusedSide>(reusedProduced);
        AscendC::LocalTensor<T> residentReusedLocal =
            inputTransport.template DeQue<ReusedSide>();
        AscendC::LocalTensor<T> residentMaterializedReused =
            materializer.GatherRows(
                residentReusedLocal,
                offsets,
                patternElements,
                lookupPhaseCount);

        while (true) {
            AscendC::LocalTensor<T> changingLocal =
                inputTransport.template DeQue<ChangingSide>();

            CompactGatherPeriodGroupWork next{};
            const bool hasNext = workIterator.template Next<ReusedSide>(
                broadcastMetadata, innerRunMetadata, next);
            if (hasNext) {
                const uint64_t nextChangingBase =
                    SelectOperandValue<ChangingSide>(
                        next.selfBase, next.otherBase);
                AscendC::LocalTensor<T> nextChangingProduced =
                    inputTransport.template AllocCompactRows<
                        ChangingSide>(
                            nextChangingBase, next.rowCount, rowLength);
                inputTransport.template EnQue<ChangingSide>(
                    nextChangingProduced);
            }

            const uint32_t logicalElements = current.rowCount * rowLength;
            AscendC::LocalTensor<uint8_t> outputLocal =
                outputTransport.Alloc();
            ComputeCompactGroups<ReusedSide>(
                residentMaterializedReused,
                changingLocal,
                outputLocal,
                current.rowCount,
                rowLength,
                compactComputeGroupRows);
            inputTransport.template Free<ChangingSide>(
                changingLocal);
            outputTransport.EnQue(outputLocal);
            outputTransport.Copy(current.outputOffset, logicalElements);

            if (!hasNext) {
                inputTransport.template Free<ReusedSide>(
                    residentReusedLocal);
                break;
            }
            const uint64_t nextReusedBase = SelectOperandValue<ReusedSide>(
                next.selfBase, next.otherBase);
            const uint64_t currentReusedBase = SelectOperandValue<ReusedSide>(
                current.selfBase, current.otherBase);
            if (nextReusedBase != currentReusedBase) {
                inputTransport.template Free<ReusedSide>(
                    residentReusedLocal);
                AscendC::LocalTensor<T> nextReusedProduced =
                    inputTransport.template AllocInnerRun<ReusedSide>(
                        nextReusedBase,
                        0,
                        rowLength,
                        INNER_RUN_CONTIGUOUS);
                inputTransport.template EnQue<ReusedSide>(
                    nextReusedProduced);
                residentReusedLocal =
                    inputTransport.template DeQue<ReusedSide>();
                residentMaterializedReused = materializer.GatherRows(
                    residentReusedLocal,
                    offsets,
                    patternElements,
                    lookupPhaseCount);
            }
            current = next;
        }
    }

    template <OperandSide ReusedSide>
    __aicore__ inline void ProcessPipelinedCompactGatherPeriods(
        AscendC::LocalTensor<uint32_t> offsets,
        uint32_t rowLength,
        uint32_t lookupPhaseCount,
        uint32_t patternElements,
        uint32_t compactComputeGroupRows)
    {
        constexpr OperandSide ChangingSide = OPPOSITE_SIDE<ReusedSide>;
        const uint32_t currentRows =
            static_cast<uint32_t>(innerRunMetadata.periodRows);
        const uint32_t logicalElements = currentRows * rowLength;

        CompactGatherPeriodWorkIterator workIterator;
        workIterator.Init(broadcastMetadata, innerRunMetadata);
        InnerRunPeriodWork current{};
        if (!workIterator.Next(
                broadcastMetadata, innerRunMetadata, current)) {
            return;
        }

        const uint64_t firstChangingBase =
            SelectOperandValue<ChangingSide>(
                current.selfBase, current.otherBase);
        AscendC::LocalTensor<T> changingProduced =
            inputTransport.template AllocCompactRows<ChangingSide>(
                firstChangingBase, currentRows, rowLength);
        inputTransport.template EnQue<ChangingSide>(changingProduced);

        AscendC::LocalTensor<T> residentReusedLocal;
        AscendC::LocalTensor<T> residentMaterializedReused;
        if constexpr (Policy::IS_RESIDENT_REUSE) {
            const uint64_t firstReusedBase =
                SelectOperandValue<ReusedSide>(
                    current.selfBase, current.otherBase);
            AscendC::LocalTensor<T> reusedProduced =
                inputTransport.template AllocInnerRun<ReusedSide>(
                    firstReusedBase,
                    0,
                    rowLength,
                    INNER_RUN_CONTIGUOUS);
            inputTransport.template EnQue<ReusedSide>(reusedProduced);
            residentReusedLocal =
                inputTransport.template DeQue<ReusedSide>();
            // The compact materialization is a pure function of the reused
            // row and the prepared lookup table.  Keep it resident for the
            // complete selfBase domain instead of rebuilding it for every
            // changing period in that domain.
            residentMaterializedReused = materializer.GatherRows(
                residentReusedLocal,
                offsets,
                patternElements,
                lookupPhaseCount);
        }

        while (true) {
            AscendC::LocalTensor<T> reusedLocal;
            if constexpr (Policy::IS_RESIDENT_REUSE) {
                reusedLocal = residentReusedLocal;
            } else {
                const uint64_t currentReusedBase =
                    SelectOperandValue<ReusedSide>(
                        current.selfBase, current.otherBase);
                AscendC::LocalTensor<T> reusedProduced =
                    inputTransport.template AllocInnerRun<ReusedSide>(
                        currentReusedBase,
                        0,
                        rowLength,
                        INNER_RUN_CONTIGUOUS);
                inputTransport.template EnQue<ReusedSide>(reusedProduced);
                reusedLocal =
                    inputTransport.template DeQue<ReusedSide>();
            }
            AscendC::LocalTensor<T> changingLocal =
                inputTransport.template DeQue<ChangingSide>();

            InnerRunPeriodWork next{};
            const bool hasNext = workIterator.Next(
                broadcastMetadata, innerRunMetadata, next);
            if (hasNext) {
                const uint64_t nextChangingBase =
                    SelectOperandValue<ChangingSide>(
                        next.selfBase, next.otherBase);
                AscendC::LocalTensor<T> nextChangingProduced =
                    inputTransport.template AllocCompactRows<
                        ChangingSide>(
                            nextChangingBase, currentRows, rowLength);
                inputTransport.template EnQue<ChangingSide>(
                    nextChangingProduced);
            }

            AscendC::LocalTensor<T> materializedReused;
            if constexpr (Policy::IS_RESIDENT_REUSE) {
                materializedReused = residentMaterializedReused;
            } else {
                materializedReused = materializer.GatherRows(
                    reusedLocal,
                    offsets,
                    patternElements,
                    lookupPhaseCount);
            }
            AscendC::LocalTensor<uint8_t> outputLocal =
                outputTransport.Alloc();
            ComputeCompactGroups<ReusedSide>(
                materializedReused,
                changingLocal,
                outputLocal,
                currentRows,
                rowLength,
                compactComputeGroupRows);
            inputTransport.template Free<ChangingSide>(
                changingLocal);
            outputTransport.EnQue(outputLocal);
            outputTransport.Copy(current.outputOffset, logicalElements);

            if constexpr (!Policy::IS_RESIDENT_REUSE) {
                inputTransport.template Free<ReusedSide>(reusedLocal);
            }

            if (!hasNext) {
                if constexpr (Policy::IS_RESIDENT_REUSE) {
                    inputTransport.template Free<ReusedSide>(
                        residentReusedLocal);
                }
                break;
            }
            if constexpr (Policy::IS_RESIDENT_REUSE) {
                const uint64_t nextReusedBase =
                    SelectOperandValue<ReusedSide>(
                        next.selfBase, next.otherBase);
                const uint64_t currentReusedBase =
                    SelectOperandValue<ReusedSide>(
                        current.selfBase, current.otherBase);
                if (nextReusedBase != currentReusedBase) {
                    inputTransport.template Free<ReusedSide>(
                        residentReusedLocal);
                    AscendC::LocalTensor<T> nextReusedProduced =
                        inputTransport.template AllocInnerRun<ReusedSide>(
                            nextReusedBase,
                            0,
                            rowLength,
                            INNER_RUN_CONTIGUOUS);
                    inputTransport.template EnQue<ReusedSide>(
                        nextReusedProduced);
                    residentReusedLocal =
                        inputTransport.template DeQue<ReusedSide>();
                    residentMaterializedReused = materializer.GatherRows(
                        residentReusedLocal,
                        offsets,
                        patternElements,
                        lookupPhaseCount);
                }
            }
            current = next;
        }
    }

    template <OperandSide ReusedSide>
    __aicore__ inline void ComputeCompactGroups(
        AscendC::LocalTensor<T> materializedReused,
        AscendC::LocalTensor<T> changingLocal,
        AscendC::LocalTensor<uint8_t> outputLocal,
        uint32_t rowCount,
        uint32_t rowLength,
        uint32_t compactComputeGroupRows)
    {
        uint32_t completedRows = 0;
        while (completedRows < rowCount) {
            const uint32_t remainingRows = rowCount - completedRows;
            const uint32_t currentRows =
                remainingRows < compactComputeGroupRows
                ? remainingRows
                : compactComputeGroupRows;
            const uint32_t logicalElements = currentRows * rowLength;
            const uint32_t computeElements = AlignUp(
                logicalElements,
                CompactComputeAlignmentElements<T, Policy>());
            ComputeLoadedInputsOrderedTo<ReusedSide>(
                materializedReused,
                changingLocal[completedRows * rowLength],
                outputLocal[completedRows * rowLength],
                computeElements);
            completedRows += currentRows;
        }
    }

    template <OperandSide ReusedSide>
    __aicore__ inline bool BuildCrossOuterReusePlan(
        CrossOuterReusePlan &plan) const
    {
        if (innerRunMetadata.segmentCount != 1 ||
            innerRunMetadata.batchRows < 2 ||
            innerRunMetadata.periodAxis == 0 ||
            innerRunMetadata.periodAxis >= broadcastMetadata.rank) {
            return false;
        }

        constexpr OperandSide ChangingSide = OPPOSITE_SIDE<ReusedSide>;
        uint32_t crossAxis = MAX_BROADCAST_DIMS;
        for (uint32_t dimension = 0;
             dimension < innerRunMetadata.periodAxis;
             ++dimension) {
            if (broadcastMetadata.outputShape[dimension] <= 1) {
                continue;
            }
            const uint64_t reusedStride =
                SelectOperandValue<ReusedSide>(
                    broadcastMetadata.selfStride[dimension],
                    broadcastMetadata.otherStride[dimension]);
            const uint64_t changingStride =
                SelectOperandValue<ChangingSide>(
                    broadcastMetadata.selfStride[dimension],
                    broadcastMetadata.otherStride[dimension]);
            if (reusedStride != 0 && changingStride == 0) {
                if (crossAxis != MAX_BROADCAST_DIMS) {
                    return false;
                }
                crossAxis = dimension;
            }
        }
        if (crossAxis == MAX_BROADCAST_DIMS) {
            return false;
        }

        // Keep the first implementation to one outer Cartesian axis.  All
        // dimensions before it must be degenerate, while the reused operand
        // must stay invariant throughout the inner period grid.
        for (uint32_t dimension = 0; dimension < crossAxis; ++dimension) {
            if (broadcastMetadata.outputShape[dimension] > 1) {
                return false;
            }
        }
        for (uint32_t dimension = crossAxis + 1;
             dimension < innerRunMetadata.periodAxis;
             ++dimension) {
            if (broadcastMetadata.outputShape[dimension] <= 1) {
                continue;
            }
            const uint64_t reusedStride =
                SelectOperandValue<ReusedSide>(
                    broadcastMetadata.selfStride[dimension],
                    broadcastMetadata.otherStride[dimension]);
            if (reusedStride != 0) {
                return false;
            }
        }

        const uint64_t outerCount =
            broadcastMetadata.outputShape[crossAxis];
        if (outerCount < 2 || innerRunMetadata.rowCount % outerCount != 0) {
            return false;
        }
        const uint64_t rowsPerOuter =
            innerRunMetadata.rowCount / outerCount;
        if (rowsPerOuter % innerRunMetadata.periodRows != 0) {
            return false;
        }
        const uint64_t uniquePeriodCount =
            rowsPerOuter / innerRunMetadata.periodRows;
        // Loop interchange removes (outerCount - 1) copies of the changing
        // rows, but adds one reused-row load for every outer coordinate and
        // batch.  Require at least 25% net physical-block reduction before
        // changing the established executor.  This intentionally ignores the
        // baseline resident-row loads, so the admission test is conservative.
        const uint64_t batchesPerPeriod =
            (innerRunMetadata.periodRows +
                innerRunMetadata.batchRows - 1) /
            innerRunMetadata.batchRows;
        const uint32_t maximumBatchesPerPeriod =
            INT32_CROSS_OUTER_OUTPUT_GROUP > 1 && uniquePeriodCount == 1
            ? 16U
            : CROSS_OUTER_MAX_BATCHES_PER_PERIOD;
        if (batchesPerPeriod > maximumBatchesPerPeriod) {
            return false;
        }
        const uint64_t tailBatchRows =
            innerRunMetadata.periodRows -
            (batchesPerPeriod - 1) * innerRunMetadata.batchRows;
        const uint64_t fullBatchRows = batchesPerPeriod == 1
            ? tailBatchRows
            : innerRunMetadata.batchRows;
        const uint64_t minimumBatchRows =
            fullBatchRows < tailBatchRows ? fullBatchRows : tailBatchRows;
        const uint64_t minimumBatchBytes =
            minimumBatchRows * innerRunMetadata.runElements * sizeof(T);
        const uint64_t blockNum =
            static_cast<uint64_t>(AscendC::GetBlockNum());
        // Preserve the established INT32 multi-period admission contract.
        // Narrow compact periods may reuse one lookup across multiple GM
        // bases, provided every period has enough outer rows to occupy all
        // AIVs without falling back to the resident row schedule.
        if constexpr (
            AscendC::IsSameType<T, bfloat16_t>::value ||
            AscendC::IsSameType<T, int8_t>::value) {
            constexpr uint64_t MINIMUM_PERIOD_ELEMENTS = 3000;
            if (compactGatherIndexCount == 0 ||
                innerRunMetadata.batchRows < innerRunMetadata.periodRows ||
                outerCount < blockNum ||
                innerRunMetadata.template RowStep<ChangingSide>() !=
                    innerRunMetadata.runElements ||
                minimumBatchRows * innerRunMetadata.runElements <
                    MINIMUM_PERIOD_ELEMENTS) {
                return false;
            }
        } else {
            const bool establishedSchedule =
                uniquePeriodCount >= blockNum &&
                minimumBatchBytes >= CROSS_OUTER_MIN_DMA_BYTES;
            const bool singlePeriodSchedule =
                uniquePeriodCount == 1 && outerCount >= blockNum &&
                minimumBatchBytes >= CROSS_OUTER_SINGLE_PERIOD_MIN_DMA_BYTES;
            if ((!establishedSchedule && !singlePeriodSchedule) ||
                (fullBatchRows * tileElements) %
                    INT32_DIRECT_COUNT_ELEMENTS != 0 ||
                (tailBatchRows * tileElements) %
                    INT32_DIRECT_COUNT_ELEMENTS != 0) {
                return false;
            }
        }

        const uint64_t baselineChangingBlocks =
            outerCount * innerRunMetadata.periodRows;
        const uint64_t removedChangingBlocks =
            (outerCount - 1) * innerRunMetadata.periodRows;
        const uint64_t addedReusedBlocks =
            outerCount * batchesPerPeriod;
        if (removedChangingBlocks <= addedReusedBlocks ||
            removedChangingBlocks - addedReusedBlocks <
                baselineChangingBlocks / 4) {
            return false;
        }

        plan.outerCount = outerCount;
        plan.uniquePeriodCount = uniquePeriodCount;
        plan.reusedOuterStride = SelectOperandValue<ReusedSide>(
            broadcastMetadata.selfStride[crossAxis],
            broadcastMetadata.otherStride[crossAxis]);
        plan.outerOutputStride =
            rowsPerOuter * innerRunMetadata.runElements;
        return plan.reusedOuterStride != 0;
    }

    template <OperandSide ReusedSide>
    __aicore__ inline void ProcessGroupedInt32CrossOuter(
        const CrossOuterReusePlan &plan)
    {
        constexpr OperandSide ChangingSide = OPPOSITE_SIDE<ReusedSide>;
        const uint64_t blockIndex =
            static_cast<uint64_t>(AscendC::GetBlockIdx());
        const uint64_t blockCount =
            static_cast<uint64_t>(AscendC::GetBlockNum());
        const uint64_t totalGroups =
            (plan.outerCount + INT32_CROSS_OUTER_OUTPUT_GROUP - 1) /
            INT32_CROSS_OUTER_OUTPUT_GROUP;
        const uint64_t groupsPerBlock = totalGroups / blockCount;
        const uint64_t extraGroups = totalGroups % blockCount;
        uint64_t groupIndex = blockIndex * groupsPerBlock +
            (blockIndex < extraGroups ? blockIndex : extraGroups);
        const uint64_t endGroup = groupIndex + groupsPerBlock +
            static_cast<uint64_t>(blockIndex < extraGroups);
        const uint32_t validLength =
            static_cast<uint32_t>(innerRunMetadata.runElements);
        const uint64_t changingRowStep =
            innerRunMetadata.template RowStep<ChangingSide>();

        while (groupIndex < endGroup) {
            const uint64_t outerBegin =
                groupIndex * INT32_CROSS_OUTER_OUTPUT_GROUP;
            const uint32_t ownedOuterCount = static_cast<uint32_t>(
                plan.outerCount - outerBegin <
                        INT32_CROSS_OUTER_OUTPUT_GROUP
                    ? plan.outerCount - outerBegin
                    : INT32_CROSS_OUTER_OUTPUT_GROUP);
            InnerRunBroadcastCursor groupCursor;
            groupCursor.Init(
                outerBegin * plan.outerOutputStride,
                broadcastMetadata);
            const uint64_t reusedBase =
                SelectOperandValue<ReusedSide>(
                    groupCursor.selfOffset, groupCursor.otherOffset);
            const uint64_t changingBase =
                SelectOperandValue<ChangingSide>(
                    groupCursor.selfOffset, groupCursor.otherOffset);

            AscendC::LocalTensor<T> reusedProduced =
                inputTransport.template AllocInnerRunRows<ReusedSide>(
                    reusedBase, 0, ownedOuterCount,
                    plan.reusedOuterStride, validLength);
            inputTransport.template EnQue<ReusedSide>(reusedProduced);
            AscendC::LocalTensor<T> reusedLocal =
                inputTransport.template DeQue<ReusedSide>();
            if constexpr (INT32_CROSS_OUTER_OUTPUT_GROUP >= 4) {
                uint64_t completedRows = 0;
                while (completedRows < innerRunMetadata.periodRows) {
                    const uint64_t remainingRows =
                        innerRunMetadata.periodRows - completedRows;
                    const uint32_t currentRows = static_cast<uint32_t>(
                        remainingRows < innerRunMetadata.batchRows
                            ? remainingRows
                            : innerRunMetadata.batchRows);
                    AscendC::LocalTensor<T> changingProduced =
                        inputTransport.template AllocCompactRows<ChangingSide>(
                            changingBase + completedRows * changingRowStep,
                            currentRows, validLength);
                    inputTransport.template EnQue<ChangingSide>(
                        changingProduced);
                    AscendC::LocalTensor<T> changingLocal =
                        inputTransport.template DeQue<ChangingSide>();
                    AscendC::LocalTensor<uint8_t> outputLocal =
                        outputTransport.Alloc();

                    for (uint32_t outerWork = 0;
                         outerWork < ownedOuterCount;
                         ++outerWork) {
                        AscendC::LocalTensor<T> reusedRow =
                            reusedLocal[outerWork * tileElements];
                        AscendC::LocalTensor<uint8_t> outputBatch =
                            outputLocal[
                                static_cast<uint64_t>(outerWork) *
                                currentRows * tileElements];
                        if (currentRows == 1) {
                            ComputeLoadedInputsOrderedTo<ReusedSide>(
                                reusedRow, changingLocal, outputBatch,
                                tileElements);
                        } else {
                            compute.template CompareReusedRows<ReusedSide>(
                                reusedRow, changingLocal, outputBatch,
                                currentRows, tileElements);
                        }
                    }
                    inputTransport.template Free<ChangingSide>(changingLocal);
                    outputTransport.EnQue(outputLocal);
                    outputTransport.CopyGroupedBatch(
                        groupCursor.outputOffset +
                            completedRows * tileElements,
                        ownedOuterCount, currentRows,
                        static_cast<uint32_t>(innerRunMetadata.periodRows),
                        tileElements);
                    completedRows += currentRows;
                }
                inputTransport.template Free<ReusedSide>(reusedLocal);
            } else {
                AscendC::LocalTensor<uint8_t> outputLocal =
                    outputTransport.Alloc();
                uint64_t completedRows = 0;
                while (completedRows < innerRunMetadata.periodRows) {
                    const uint64_t remainingRows =
                        innerRunMetadata.periodRows - completedRows;
                    const uint32_t currentRows = static_cast<uint32_t>(
                        remainingRows < innerRunMetadata.batchRows
                            ? remainingRows
                            : innerRunMetadata.batchRows);
                    AscendC::LocalTensor<T> changingProduced =
                        inputTransport.template AllocCompactRows<ChangingSide>(
                            changingBase + completedRows * changingRowStep,
                            currentRows, validLength);
                    inputTransport.template EnQue<ChangingSide>(
                        changingProduced);
                    AscendC::LocalTensor<T> changingLocal =
                        inputTransport.template DeQue<ChangingSide>();

                    for (uint32_t outerWork = 0;
                         outerWork < ownedOuterCount;
                         ++outerWork) {
                        AscendC::LocalTensor<T> reusedRow =
                            reusedLocal[outerWork * tileElements];
                        AscendC::LocalTensor<uint8_t> outputBatch =
                            outputLocal[
                                (static_cast<uint64_t>(outerWork) *
                                     innerRunMetadata.periodRows +
                                 completedRows) * tileElements];
                        if (currentRows == 1) {
                            ComputeLoadedInputsOrderedTo<ReusedSide>(
                                reusedRow, changingLocal, outputBatch,
                                tileElements);
                        } else {
                            compute.template CompareReusedRows<ReusedSide>(
                                reusedRow, changingLocal, outputBatch,
                                currentRows, tileElements);
                        }
                    }
                    inputTransport.template Free<ChangingSide>(changingLocal);
                    completedRows += currentRows;
                }

                inputTransport.template Free<ReusedSide>(reusedLocal);
                outputTransport.EnQue(outputLocal);
                const uint32_t panelElements = static_cast<uint32_t>(
                    static_cast<uint64_t>(ownedOuterCount) *
                    innerRunMetadata.periodRows * tileElements);
                outputTransport.CopyPackedPanel(
                    groupCursor.outputOffset, panelElements);
            }
            ++groupIndex;
        }
    }

    template <OperandSide ReusedSide>
    __aicore__ inline void ProcessCrossOuterReusedPeriods(
        const CrossOuterReusePlan &plan)
    {
        if constexpr (
            ComparePolicy<T>::USE_EXACT_INT32_VECTOR &&
            USE_INT32_MAX_EQ && USE_INT32_UB_BROADCAST &&
            INT32_CROSS_OUTER_OUTPUT_GROUP > 1) {
            const uint64_t batchesPerPeriod =
                (innerRunMetadata.periodRows +
                    innerRunMetadata.batchRows - 1) /
                innerRunMetadata.batchRows;
            if (plan.uniquePeriodCount == 1 &&
                batchesPerPeriod > CROSS_OUTER_MAX_BATCHES_PER_PERIOD) {
                ProcessGroupedInt32CrossOuter<ReusedSide>(plan);
                return;
            }
        }
        constexpr OperandSide ChangingSide = OPPOSITE_SIDE<ReusedSide>;
        const uint32_t validLength =
            static_cast<uint32_t>(innerRunMetadata.runElements);
        const uint64_t changingRowStep =
            innerRunMetadata.template RowStep<ChangingSide>();
        const uint64_t blockIndex =
            static_cast<uint64_t>(AscendC::GetBlockIdx());
        const uint64_t blockCount =
            static_cast<uint64_t>(AscendC::GetBlockNum());
        constexpr bool IS_NARROW_COMPACT_CROSS_OUTER =
            AscendC::IsSameType<T, bfloat16_t>::value ||
            AscendC::IsSameType<T, int8_t>::value;
        const bool useCompactPeriod = compactGatherIndexCount != 0 &&
            changingRowStep == static_cast<uint64_t>(validLength) &&
            (IS_NARROW_COMPACT_CROSS_OUTER ||
                plan.uniquePeriodCount == 1);

        AscendC::LocalTensor<uint32_t> compactOffsets;
        uint32_t compactLookupPhaseCount = 0;
        uint32_t compactComputeGroupRows = 1;
        uint32_t compactPatternElements = 0;
        if (useCompactPeriod) {
            gatherIndex.Prepare(
                materializer.ScratchInt32(),
                materializer.ScratchElements());
            compactOffsets = gatherIndex.Offsets();
            compactLookupPhaseCount =
                compactGatherIndexCount /
                CompactGatherRepeatElements<T>();
            const uint32_t rowPowerOfTwo =
                validLength & (~validLength + 1U);
            const uint32_t rowAlignment =
                rowPowerOfTwo < 32U ? rowPowerOfTwo : 32U;
            const uint32_t alignedGroupRows = 32U / rowAlignment;
            compactComputeGroupRows =
                alignedGroupRows < innerRunMetadata.batchRows
                    ? alignedGroupRows
                    : innerRunMetadata.batchRows;
            compactPatternElements = AlignUp(
                compactComputeGroupRows * validLength,
                ComputeAlignmentElements<T>());
        }

        // A complete period is too coarse a scheduling unit when the number
        // of unique periods is not divisible by blockCount.  For example,
        // 64 periods on 48 AIVs assigns two periods to 16 cores and one to
        // the rest, making the kernel wait for a deterministic 2x tail.
        //
        // Partition the Cartesian (period, outer) cells instead.  Each core
        // owns one contiguous cell range, so cell counts differ by at most
        // one.  A range boundary can split a period and duplicate one
        // changing-row load, but all cells inside each period fragment still
        // share that changing batch.  Thus the transport remains far closer
        // to one load per period than the baseline one load per outer row.
        const uint64_t totalCells =
            plan.uniquePeriodCount * plan.outerCount;
        const uint64_t cellsPerBlock = totalCells / blockCount;
        const uint64_t extraCells = totalCells % blockCount;
        uint64_t nextCell = blockIndex * cellsPerBlock +
            (blockIndex < extraCells ? blockIndex : extraCells);
        const uint64_t endCell = nextCell + cellsPerBlock +
            static_cast<uint64_t>(blockIndex < extraCells);
        if (nextCell >= endCell) {
            return;
        }

        uint64_t periodIndex = nextCell / plan.outerCount;
        uint64_t outerBegin = nextCell - periodIndex * plan.outerCount;
        InnerRunBroadcastCursor periodCursor;
        periodCursor.Init(
            periodIndex * innerRunMetadata.periodRows *
                innerRunMetadata.runElements,
            broadcastMetadata);

        while (nextCell < endCell) {
            const uint64_t remainingCells = endCell - nextCell;
            const uint64_t remainingOuter = plan.outerCount - outerBegin;
            const uint64_t ownedOuterCount =
                remainingCells < remainingOuter
                    ? remainingCells
                    : remainingOuter;
            const uint64_t periodReusedBase =
                SelectOperandValue<ReusedSide>(
                    periodCursor.selfOffset,
                    periodCursor.otherOffset);
            const uint64_t periodChangingBase =
                SelectOperandValue<ChangingSide>(
                    periodCursor.selfOffset,
                    periodCursor.otherOffset);
            const uint64_t periodOutputOffset =
                periodCursor.outputOffset;

            uint64_t completedRows = 0;
            while (completedRows < innerRunMetadata.periodRows) {
                const uint64_t remainingRows =
                    innerRunMetadata.periodRows - completedRows;
                const uint32_t currentRows = static_cast<uint32_t>(
                    remainingRows < innerRunMetadata.batchRows
                    ? remainingRows
                    : innerRunMetadata.batchRows);
                AscendC::LocalTensor<T> changingProduced;
                if constexpr (IS_NARROW_COMPACT_CROSS_OUTER) {
                    changingProduced = inputTransport.template
                        AllocCompactRows<ChangingSide>(
                            periodChangingBase +
                                completedRows * changingRowStep,
                            currentRows,
                            validLength);
                } else if (useCompactPeriod) {
                    changingProduced = inputTransport.template
                        AllocCompactRows<ChangingSide>(
                            periodChangingBase +
                                completedRows * changingRowStep,
                            currentRows,
                            validLength);
                } else {
                    changingProduced = inputTransport.template
                        AllocInnerRunRows<ChangingSide>(
                            periodChangingBase +
                                completedRows * changingRowStep,
                            0, currentRows, changingRowStep, validLength);
                }
                inputTransport.template EnQue<ChangingSide>(
                    changingProduced);
                AscendC::LocalTensor<T> changingLocal =
                    inputTransport.template DeQue<ChangingSide>();

                uint64_t outerIndex = outerBegin;
                uint64_t reusedBase = periodReusedBase +
                    outerIndex * plan.reusedOuterStride;
                uint64_t outputOffset = periodOutputOffset +
                    outerIndex * plan.outerOutputStride +
                    completedRows * innerRunMetadata.runElements;
                for (uint64_t outerWork = 0;
                     outerWork < ownedOuterCount;
                     ++outerWork) {
                    AscendC::LocalTensor<T> reusedProduced =
                        inputTransport.template AllocInnerRun<ReusedSide>(
                            reusedBase,
                            0,
                            validLength,
                            innerRunMetadata.template Mode<ReusedSide>());
                    inputTransport.template EnQue<ReusedSide>(
                        reusedProduced);
                    AscendC::LocalTensor<T> reusedLocal =
                        inputTransport.template DeQue<ReusedSide>();
                    AscendC::LocalTensor<uint8_t> outputLocal =
                        outputTransport.Alloc();
                    if constexpr (IS_NARROW_COMPACT_CROSS_OUTER) {
                        AscendC::LocalTensor<T> materializedReused =
                            materializer.GatherRows(
                                reusedLocal,
                                compactOffsets,
                                compactPatternElements,
                                compactLookupPhaseCount);
                        ComputeCompactGroups<ReusedSide>(
                            materializedReused,
                            changingLocal,
                            outputLocal,
                            currentRows,
                            validLength,
                            compactComputeGroupRows);
                    } else if (useCompactPeriod) {
                        AscendC::LocalTensor<T> materializedReused =
                            materializer.GatherRows(
                                reusedLocal,
                                compactOffsets,
                                compactPatternElements,
                                compactLookupPhaseCount);
                        ComputeCompactGroups<ReusedSide>(
                            materializedReused,
                            changingLocal,
                            outputLocal,
                            currentRows,
                            validLength,
                            compactComputeGroupRows);
                    } else if (currentRows == 1) {
                        ComputeLoadedInputsOrderedTo<ReusedSide>(
                            reusedLocal,
                            changingLocal,
                            outputLocal,
                            tileElements);
                    } else {
                        const uint32_t rowStrideBlocks =
                            tileElements *
                            static_cast<uint32_t>(sizeof(int32_t)) /
                            UB_ALIGN_BYTES;
                        if (tileElements % INT32_MAX_REPEAT_ELEMENTS == 0 &&
                            rowStrideBlocks <=
                                MAX_BINARY_REPEAT_STRIDE_BLOCKS) {
                            compute.template CompareReusedRows<ReusedSide>(
                                reusedLocal,
                                changingLocal,
                                outputLocal,
                                currentRows,
                                tileElements);
                        } else {
                            AscendC::LocalTensor<T> materializedReused =
                                materializer.BroadcastRows(
                                    reusedLocal,
                                    currentRows,
                                    tileElements);
                            ComputeLoadedInputsOrderedTo<ReusedSide>(
                                materializedReused,
                                changingLocal,
                                outputLocal,
                                currentRows * tileElements);
                        }
                    }
                    inputTransport.template Free<ReusedSide>(reusedLocal);
                    outputTransport.EnQue(outputLocal);
                    if constexpr (IS_NARROW_COMPACT_CROSS_OUTER) {
                        outputTransport.Copy(
                            outputOffset, currentRows * validLength);
                    } else if (useCompactPeriod) {
                        outputTransport.Copy(
                            outputOffset, currentRows * validLength);
                    } else {
                        outputTransport.CopyStridedRows(
                            outputOffset,
                            currentRows,
                            validLength,
                            tileElements,
                            innerRunMetadata.runElements);
                    }

                    if (outerWork + 1 < ownedOuterCount) {
                        ++outerIndex;
                        reusedBase += plan.reusedOuterStride;
                        outputOffset += plan.outerOutputStride;
                    }
                }
                inputTransport.template Free<ChangingSide>(changingLocal);
                completedRows += currentRows;
            }

            nextCell += ownedOuterCount;
            if (nextCell < endCell) {
                outerBegin = 0;
                periodCursor.AdvanceRows(
                    innerRunMetadata.periodRows,
                    broadcastMetadata,
                    innerRunMetadata);
            }
        }
    }

    template <OperandSide ReusedSide>
    __aicore__ inline void ProcessResidentReusedInnerRunPeriods()
    {
        // Traverse segments outside period spans. This extends the lifetime
        // of one zero-stride segment across adjacent periods without growing
        // the resident queue slot to a complete logical row.
        constexpr OperandSide ChangingSide = OPPOSITE_SIDE<ReusedSide>;
        const uint64_t changingRowStep =
            innerRunMetadata.template RowStep<ChangingSide>();

        for (uint32_t segmentIndex = 0;
             segmentIndex < innerRunMetadata.segmentCount;
             ++segmentIndex) {
            const uint64_t segmentOffset =
                static_cast<uint64_t>(segmentIndex) * tileElements;
            const uint64_t remainingInRun =
                innerRunMetadata.runElements - segmentOffset;
            const uint32_t validLength = remainingInRun < tileElements
                ? static_cast<uint32_t>(remainingInRun)
                : tileElements;

            InnerRunWorkIterator workIterator;
            workIterator.Init(broadcastMetadata, innerRunMetadata);
            InnerRunPeriodWork current{};
            if (!workIterator.Next(
                    broadcastMetadata, innerRunMetadata, current)) {
                return;
            }

            uint64_t residentBase = SelectOperandValue<ReusedSide>(
                current.selfBase, current.otherBase);
            AscendC::LocalTensor<T> reusedProduced =
                inputTransport.template AllocInnerRun<ReusedSide>(
                    residentBase,
                    segmentOffset,
                    validLength,
                    innerRunMetadata.template Mode<ReusedSide>());
            inputTransport.template EnQue<ReusedSide>(reusedProduced);
            AscendC::LocalTensor<T> residentLocal =
                inputTransport.template DeQue<ReusedSide>();

            while (true) {
                // A period is a semantic boundary, not necessarily a physical
                // transport boundary. Join only when the resident address is
                // unchanged and both streaming GM ranges continue exactly.
                InnerRunPeriodWork span = current;
                InnerRunPeriodWork next{};
                bool hasNext = false;
                while (workIterator.Next(
                        broadcastMetadata, innerRunMetadata, next)) {
                    const uint64_t nextReusedBase =
                        SelectOperandValue<ReusedSide>(
                            next.selfBase, next.otherBase);
                    const uint64_t spanChangingBase =
                        SelectOperandValue<ChangingSide>(
                            span.selfBase, span.otherBase);
                    const uint64_t nextChangingBase =
                        SelectOperandValue<ChangingSide>(
                            next.selfBase, next.otherBase);
                    const uint64_t expectedChangingBase = spanChangingBase +
                        span.rowCount * changingRowStep;
                    const uint64_t expectedOutputOffset = span.outputOffset +
                        span.rowCount * innerRunMetadata.runElements;
                    if (nextReusedBase != residentBase ||
                        nextChangingBase != expectedChangingBase ||
                        next.outputOffset != expectedOutputOffset) {
                        hasNext = true;
                        break;
                    }
                    span.rowCount += next.rowCount;
                }

                InnerRunTileWork tile{};
                tile.selfBase = span.selfBase;
                tile.otherBase = span.otherBase;
                tile.rowCount = span.rowCount;
                tile.segmentOffset = segmentOffset;
                tile.validLength = validLength;
                tile.outputOffset = span.outputOffset + segmentOffset;

                if constexpr (Policy::PIPELINE != PipelineKind::NONE) {
                    ProcessPipelinedReusedInnerRunTilesWithLocal<ReusedSide>(
                        tile, residentLocal);
                } else {
                    constexpr MaterializeKind Materialize =
                        ComparePolicy<T>::USE_EXACT_INT32_VECTOR
                        ? MaterializeKind::REUSED_ROWS
                        : MaterializeKind::NONE;
                    ProcessSingleBufferedReusedRowsWithLocal<
                        ReusedSide, Materialize>(
                            tile, residentLocal);
                }

                if (!hasNext) {
                    break;
                }

                const uint64_t nextBase = SelectOperandValue<ReusedSide>(
                    next.selfBase, next.otherBase);
                if (nextBase != residentBase) {
                    inputTransport.template Free<ReusedSide>(residentLocal);
                    reusedProduced =
                        inputTransport.template AllocInnerRun<ReusedSide>(
                            nextBase,
                            segmentOffset,
                            validLength,
                            innerRunMetadata.template Mode<ReusedSide>());
                    inputTransport.template EnQue<ReusedSide>(reusedProduced);
                    residentLocal =
                        inputTransport.template DeQue<ReusedSide>();
                    residentBase = nextBase;
                }
                current = next;
            }
            inputTransport.template Free<ReusedSide>(residentLocal);
        }
    }

    __aicore__ inline void ProcessInnerRunBroadcast()
    {
        if constexpr (
            Policy::PIPELINE != PipelineKind::NONE &&
            ComparePolicy<T>::USE_EXACT_INT32_VECTOR &&
            USE_INT32_MAX_EQ && USE_INT32_UB_BROADCAST) {
            // A full-period INT32 batch has no within-period steady state.
            // Key10/11 therefore lift prefetch to the work-iterator level and
            // overlap the next period's changing rectangle with the current
            // period's zero-stride Min/Max chain.
            if (innerRunMetadata.segmentCount == 1 &&
                innerRunMetadata.batchRows == innerRunMetadata.periodRows) {
                constexpr OperandSide ReusedSide =
                    Policy::PIPELINE == PipelineKind::REUSED_SELF
                    ? OperandSide::SELF
                    : OperandSide::OTHER;
                ProcessPipelinedInt32FullPeriods<ReusedSide>();
                if constexpr (
                    PROBE_INT32_KEY10_FULL_PERIOD &&
                    Policy::PIPELINE == PipelineKind::REUSED_SELF) {
                    // Probe E is intentionally narrower than physical-key
                    // Probe D: only key10's full-period leaf is repeated.
                    // The multi-batch leaf below remains a single execution.
                    ProcessPipelinedInt32FullPeriods<ReusedSide>();
                    ProcessPipelinedInt32FullPeriods<ReusedSide>();
                }
                return;
            }
        }

        // Scheduler 独占分核、period 边界和 mixed-radix 游标；
        // mainloop 只消费完整 period work。
        InnerRunWorkIterator workIterator;
        workIterator.Init(broadcastMetadata, innerRunMetadata);
        InnerRunPeriodWork work{};
        while (workIterator.Next(broadcastMetadata, innerRunMetadata, work)) {
            ProcessInnerRunPeriodChunk(work);
        }
    }

    __aicore__ inline void ProcessInnerRunPeriodChunk(const InnerRunPeriodWork &work)
    {
        // chunk 左上角不再反解 ND 地址；调用方已用 N-D 游标维护好。
        for (uint32_t segmentIndex = 0;
             segmentIndex < innerRunMetadata.segmentCount;
             ++segmentIndex) {
            ProcessInnerRunSegment(work, segmentIndex);
        }
    }

    __aicore__ inline void ProcessInnerRunSegment(const InnerRunPeriodWork &period, uint32_t segmentIndex)
    {
        InnerRunTileWork tile{};
        tile.selfBase = period.selfBase;
        tile.otherBase = period.otherBase;
        tile.rowCount = period.rowCount;
        tile.segmentOffset =
            static_cast<uint64_t>(segmentIndex) * tileElements;
        const uint64_t remainingInRun =
            innerRunMetadata.runElements - tile.segmentOffset;
        tile.validLength = remainingInRun < tileElements
            ? static_cast<uint32_t>(remainingInRun)
            : tileElements;
        tile.outputOffset = period.outputOffset + tile.segmentOffset;

        // key 10/11 的 Host 契约已经把 pipeline side 固定为唯一复用侧。
        // 编译期直接进入对应 executor，避免为两个特化实例化无关 fallback。
        if constexpr (Policy::IS_REUSED_SELF_SINGLE_BUFFER) {
            if (tile.rowCount > 1) {
                ProcessReusedInnerRunSegmentByPolicy<OperandSide::SELF>(tile);
            } else {
                ProcessPerRowInnerRunSegment(tile);
            }
        } else if constexpr (Policy::PIPELINE != PipelineKind::NONE) {
            constexpr OperandSide ReusedSide =
                Policy::PIPELINE == PipelineKind::REUSED_SELF
                ? OperandSide::SELF
                : OperandSide::OTHER;
            ProcessPipelinedReusedInnerRunTiles<ReusedSide>(tile);
        } else {
            // CompareScalar 只对支持它的 dtype 实例化。仅在运行时保证
            // BF16/INT8/INT32 不会选择 scalar strategy 还不够：C++ 仍会
            // 实例化 switch 的所有叶子，并让 Bisheng 看到非法的
            // CompareScalar<T>。因此 dtype gate 必须位于调用点外层。
            using ComputePolicy = ComparePolicy<T>;
            if constexpr (
                ComputePolicy::USE_COMPARE_SCALAR ||
                ComputePolicy::USE_CAST_COMPARE_SCALAR) {
                if (innerRunMetadata.selfMode == INNER_RUN_SCALAR &&
                    innerRunMetadata.otherMode == INNER_RUN_CONTIGUOUS) {
                    ProcessScalarInnerRunSegment<OperandSide::SELF>(tile);
                    return;
                }
                if (innerRunMetadata.selfMode == INNER_RUN_CONTIGUOUS &&
                    innerRunMetadata.otherMode == INNER_RUN_SCALAR) {
                    ProcessScalarInnerRunSegment<OperandSide::OTHER>(tile);
                    return;
                }
            }
            if (innerRunMetadata.selfRowStep == 0 && tile.rowCount > 1) {
                ProcessReusedInnerRunSegmentByPolicy<OperandSide::SELF>(tile);
                return;
            }
            if (innerRunMetadata.otherRowStep == 0 && tile.rowCount > 1) {
                ProcessReusedInnerRunSegmentByPolicy<OperandSide::OTHER>(tile);
                return;
            }
            ProcessPerRowInnerRunSegment(tile);
        }
    }

    template <OperandSide ReusedSide>
    __aicore__ inline void ProcessReusedInnerRunSegmentByPolicy(const InnerRunTileWork &tile)
    {
        if constexpr (ComparePolicy<T>::USE_EXACT_INT32_VECTOR) {
            if (innerRunMetadata.batchRows > 1) {
                if constexpr (USE_INT32_UB_BROADCAST) {
                    ProcessSingleBufferedReusedRows<ReusedSide, MaterializeKind::REUSED_ROWS>(tile);
                } else {
                    ProcessSingleBufferedReusedRows<ReusedSide, MaterializeKind::NONE>(tile);
                }
                return;
            }
        }
        ProcessReusedInnerRunSegment<ReusedSide>(tile);
    }

    template <OperandSide ReusedSide>
    __aicore__ inline void ProcessReusedInnerRunSegment(const InnerRunTileWork &tile)
    {
        constexpr OperandSide ChangingSide = OPPOSITE_SIDE<ReusedSide>;
        const uint64_t reusedBase = SelectOperandValue<ReusedSide>(tile.selfBase, tile.otherBase);
        uint64_t changingBase = SelectOperandValue<ChangingSide>(tile.selfBase, tile.otherBase);

        AscendC::LocalTensor<T> reusedProduced =
            inputTransport.template AllocInnerRun<ReusedSide>(
                reusedBase,
                tile.segmentOffset,
                tile.validLength,
                innerRunMetadata.template Mode<ReusedSide>());
        inputTransport.template EnQue<ReusedSide>(reusedProduced);
        AscendC::LocalTensor<T> reusedLocal =
            inputTransport.template DeQue<ReusedSide>();
        uint64_t rowOutputOffset = tile.outputOffset;
        for (uint64_t row = 0; row < tile.rowCount; ++row) {
            AscendC::LocalTensor<T> changingProduced =
                inputTransport.template AllocInnerRun<ChangingSide>(
                    changingBase,
                    tile.segmentOffset,
                    tile.validLength,
                    innerRunMetadata.template Mode<ChangingSide>());
            inputTransport.template EnQue<ChangingSide>(changingProduced);
            AscendC::LocalTensor<T> changingLocal =
                inputTransport.template DeQue<ChangingSide>();
            ComputeInnerRunRowOrdered<ReusedSide>(reusedLocal, changingLocal, rowOutputOffset, tile.validLength);
            inputTransport.template Free<ChangingSide>(changingLocal);
            changingBase += innerRunMetadata.template RowStep<ChangingSide>();
            rowOutputOffset += innerRunMetadata.runElements;
        }
        inputTransport.template Free<ReusedSide>(reusedLocal);
    }

    template <OperandSide ReusedSide>
    __aicore__ inline void ProcessPipelinedInt32FullPeriods()
    {
        // Full-period batches previously stayed on key9 because there is only
        // one changing-input batch per period. Across outer periods, however,
        // every core owns a long FIFO of such batches. Keep the compact reused
        // row single-buffered and use key10/11's depth-2 changing queue to
        // prefetch the next large rectangle before computing the current one.
        // Output remains depth 1 and holds one complete row batch. The Host
        // admits this executor only for direct zero-stride
        // Min/Max tiles and when at least two period chunks exist per core.
        constexpr OperandSide ChangingSide = OPPOSITE_SIDE<ReusedSide>;
        const uint64_t changingRowStep =
            innerRunMetadata.template RowStep<ChangingSide>();
        const uint32_t validLength =
            static_cast<uint32_t>(innerRunMetadata.runElements);
        const uint32_t computeLength =
            AlignUp(validLength, ComputeAlignmentElements<T>());

        InnerRunWorkIterator workIterator;
        workIterator.Init(broadcastMetadata, innerRunMetadata);
        InnerRunPeriodWork current{};
        if (!workIterator.Next(
                broadcastMetadata, innerRunMetadata, current)) {
            return;
        }

        uint64_t currentReusedBase =
            SelectOperandValue<ReusedSide>(
                current.selfBase, current.otherBase);
        uint64_t currentChangingBase =
            SelectOperandValue<ChangingSide>(
                current.selfBase, current.otherBase);
        uint32_t currentRows = static_cast<uint32_t>(current.rowCount);

        AscendC::LocalTensor<T> reusedProduced =
            inputTransport.template AllocInnerRun<ReusedSide>(
                currentReusedBase,
                0,
                validLength,
                innerRunMetadata.template Mode<ReusedSide>());
        inputTransport.template EnQue<ReusedSide>(reusedProduced);
        AscendC::LocalTensor<T> reusedLocal =
            inputTransport.template DeQue<ReusedSide>();

        AscendC::LocalTensor<T> changingProduced =
            inputTransport.template AllocInnerRunRows<ChangingSide>(
                currentChangingBase,
                0,
                currentRows,
                changingRowStep,
                validLength);
        inputTransport.template EnQue<ChangingSide>(changingProduced);

        while (true) {
            InnerRunPeriodWork next{};
            const bool hasNext = workIterator.Next(
                broadcastMetadata, innerRunMetadata, next);
            if (hasNext) {
                const uint64_t nextChangingBase =
                    SelectOperandValue<ChangingSide>(
                        next.selfBase, next.otherBase);
                const uint32_t nextRows =
                    static_cast<uint32_t>(next.rowCount);
                AscendC::LocalTensor<T> nextChangingProduced =
                    inputTransport.template AllocInnerRunRows<ChangingSide>(
                        nextChangingBase,
                        0,
                        nextRows,
                        changingRowStep,
                        validLength);
                inputTransport.template EnQue<ChangingSide>(
                    nextChangingProduced);
            }

            AscendC::LocalTensor<T> changingLocal =
                inputTransport.template DeQue<ChangingSide>();
            AscendC::LocalTensor<uint8_t> outputLocal =
                outputTransport.Alloc();
            if (currentRows == 1) {
                ComputeLoadedInputsOrderedTo<ReusedSide>(
                    reusedLocal,
                    changingLocal,
                    outputLocal,
                    computeLength);
            } else {
                compute.template CompareReusedRows<ReusedSide>(
                    reusedLocal,
                    changingLocal,
                    outputLocal,
                    currentRows,
                    tileElements);
            }
            inputTransport.template Free<ChangingSide>(changingLocal);
            outputTransport.EnQue(outputLocal);
            outputTransport.CopyStridedRows(
                current.outputOffset,
                currentRows,
                validLength,
                tileElements,
                innerRunMetadata.runElements);
            inputTransport.template Free<ReusedSide>(reusedLocal);

            if (!hasNext) {
                break;
            }

            current = next;
            currentRows = static_cast<uint32_t>(current.rowCount);
            currentReusedBase = SelectOperandValue<ReusedSide>(
                current.selfBase, current.otherBase);
            reusedProduced =
                inputTransport.template AllocInnerRun<ReusedSide>(
                    currentReusedBase,
                    0,
                    validLength,
                    innerRunMetadata.template Mode<ReusedSide>());
            inputTransport.template EnQue<ReusedSide>(reusedProduced);
            reusedLocal = inputTransport.template DeQue<ReusedSide>();
        }
    }

    template <OperandSide ReusedSide, MaterializeKind Materialize>
    __aicore__ inline void ProcessSingleBufferedReusedRows(const InnerRunTileWork &tile)
    {
        const uint64_t reusedBase = SelectOperandValue<ReusedSide>(
            tile.selfBase, tile.otherBase);
        AscendC::LocalTensor<T> reusedProduced =
            inputTransport.template AllocInnerRun<ReusedSide>(
                reusedBase,
                tile.segmentOffset,
                tile.validLength,
                innerRunMetadata.template Mode<ReusedSide>());
        inputTransport.template EnQue<ReusedSide>(reusedProduced);
        AscendC::LocalTensor<T> reusedLocal =
            inputTransport.template DeQue<ReusedSide>();
        ProcessSingleBufferedReusedRowsWithLocal<ReusedSide, Materialize>(
            tile, reusedLocal);
        inputTransport.template Free<ReusedSide>(reusedLocal);
    }

    template <OperandSide ReusedSide, MaterializeKind Materialize>
    __aicore__ inline void ProcessSingleBufferedReusedRowsWithLocal(
        const InnerRunTileWork &tile,
        AscendC::LocalTensor<T> reusedLocal)
    {
        // One queue slot contains batchRows logical rows while queue depth
        // remains one. Loader and store geometry are shared; Materialize only
        // selects whether Compute sees one row at a time or one flat matrix.
        constexpr OperandSide ChangingSide = OPPOSITE_SIDE<ReusedSide>;
        uint64_t changingBase = SelectOperandValue<ChangingSide>(tile.selfBase, tile.otherBase);
        const uint64_t changingRowStep =
            innerRunMetadata.template RowStep<ChangingSide>();

        const uint32_t rowComputeLength = AlignUp(tile.validLength, ComputeAlignmentElements<T>());
        uint64_t completedRows = 0;
        while (completedRows < tile.rowCount) {
            const uint64_t remainingRows = tile.rowCount - completedRows;
            const uint32_t currentRows = static_cast<uint32_t>(
                remainingRows < innerRunMetadata.batchRows
                    ? remainingRows
                    : innerRunMetadata.batchRows);

            AscendC::LocalTensor<T> changingProduced =
                inputTransport.template AllocInnerRunRows<ChangingSide>(
                    changingBase,
                    tile.segmentOffset,
                    currentRows,
                    changingRowStep,
                    tile.validLength);
            inputTransport.template EnQue<ChangingSide>(changingProduced);
            AscendC::LocalTensor<T> changingLocal =
                inputTransport.template DeQue<ChangingSide>();
            AscendC::LocalTensor<uint8_t> outputLocal =
                outputTransport.Alloc();
            if constexpr (Materialize == MaterializeKind::REUSED_ROWS) {
                const uint32_t rowStrideBlocks =
                    tileElements * static_cast<uint32_t>(sizeof(int32_t)) /
                    UB_ALIGN_BYTES;
                if (currentRows == 1) {
                    ComputeLoadedInputsOrderedTo<ReusedSide>(
                        reusedLocal,
                        changingLocal,
                        outputLocal,
                        rowComputeLength);
                } else if (
                    tileElements % INT32_MAX_REPEAT_ELEMENTS == 0 &&
                    rowStrideBlocks <= MAX_BINARY_REPEAT_STRIDE_BLOCKS) {
                    compute.template CompareReusedRows<ReusedSide>(
                        reusedLocal,
                        changingLocal,
                        outputLocal,
                        currentRows,
                        tileElements);
                } else {
                    AscendC::LocalTensor<T> materializedReused =
                        materializer.BroadcastRows(
                            reusedLocal, currentRows, tileElements);
                    ComputeLoadedInputsOrderedTo<ReusedSide>(
                        materializedReused,
                        changingLocal,
                        outputLocal,
                        currentRows * tileElements);
                }
            } else {
                for (uint32_t row = 0; row < currentRows; ++row) {
                    ComputeLoadedInputsOrderedTo<ReusedSide>(
                        reusedLocal,
                        changingLocal[row * tileElements],
                        outputLocal[row * tileElements],
                        rowComputeLength);
                }
            }
            inputTransport.template Free<ChangingSide>(changingLocal);
            outputTransport.EnQue(outputLocal);
            outputTransport.CopyStridedRows(
                tile.outputOffset +
                    completedRows * innerRunMetadata.runElements,
                currentRows,
                tile.validLength,
                tileElements,
                innerRunMetadata.runElements);

            changingBase +=
                static_cast<uint64_t>(currentRows) * changingRowStep;
            completedRows += currentRows;
        }
    }

    template <OperandSide ReusedSide>
    __aicore__ inline void ProcessPipelinedReusedInnerRunTiles(const InnerRunTileWork &tile)
    {
#if CONFIG_KEY10_ARCH_VARIANT == 2
        if constexpr (
            USE_KEY10_STATIC_EVENTS &&
            ReusedSide == OperandSide::SELF) {
            ProcessKey10MultiStaticEvents(tile);
            return;
        }
#endif
        const uint64_t reusedBase = SelectOperandValue<ReusedSide>(
            tile.selfBase, tile.otherBase);
        AscendC::LocalTensor<T> reusedProduced =
            inputTransport.template AllocInnerRun<ReusedSide>(
                reusedBase,
                tile.segmentOffset,
                tile.validLength,
                innerRunMetadata.template Mode<ReusedSide>());
        inputTransport.template EnQue<ReusedSide>(reusedProduced);
        AscendC::LocalTensor<T> reusedLocal =
            inputTransport.template DeQue<ReusedSide>();
        ProcessPipelinedReusedInnerRunTilesWithLocal<ReusedSide>(
            tile, reusedLocal);
        inputTransport.template Free<ReusedSide>(reusedLocal);
    }

#if CONFIG_KEY10_ARCH_VARIANT == 2
    __aicore__ inline AscendC::DataCopyExtParams
    BuildKey10StaticInputRowsParams(
        uint32_t rowCount,
        uint64_t rowStep,
        uint32_t validLength)
    {
        const uint32_t blockBytes =
            validLength * static_cast<uint32_t>(sizeof(T));
        const uint32_t paddedBlockBytes =
            AlignUp(blockBytes, UB_ALIGN_BYTES);
        const uint32_t rowPitchBytes =
            tileElements * static_cast<uint32_t>(sizeof(T));
        const uint32_t sourceGapBytes = static_cast<uint32_t>(
            (rowStep - validLength) *
            static_cast<uint64_t>(sizeof(T)));
        const uint32_t destinationGapBlocks =
            (rowPitchBytes - paddedBlockBytes) / UB_ALIGN_BYTES;
        return AscendC::DataCopyExtParams{
            static_cast<uint16_t>(rowCount),
            blockBytes,
            sourceGapBytes,
            destinationGapBlocks,
            0,
        };
    }

    __aicore__ inline AscendC::DataCopyExtParams
    BuildKey10StaticOutputRowsParams(
        uint32_t rowCount,
        uint32_t validLength)
    {
        const uint32_t paddedRowBytes =
            AlignUp(validLength, UB_ALIGN_BYTES);
        const uint32_t sourceGapBlocks =
            (tileElements - paddedRowBytes) / UB_ALIGN_BYTES;
        const uint32_t destinationGapBytes = static_cast<uint32_t>(
            innerRunMetadata.runElements - validLength);
        return AscendC::DataCopyExtParams{
            static_cast<uint16_t>(rowCount),
            validLength,
            sourceGapBlocks,
            destinationGapBytes,
            0,
        };
    }

    __aicore__ inline AscendC::LocalTensor<T>
    LoadKey10StaticReused(const InnerRunTileWork &tile)
    {
        if (this->reusedNeedsWait) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(
                this->reusedVectorToMte2Event);
            pipe.ReleaseEventID<AscendC::HardEvent::V_MTE2>(
                this->reusedVectorToMte2Event);
            this->reusedNeedsWait = false;
        }
        AscendC::LocalTensor<T> reusedLocal =
            this->selfInputBuffer.template Get<T>();
        const AscendC::DataCopyExtParams copyParams{
            1,
            tile.validLength * static_cast<uint32_t>(sizeof(T)),
            0,
            0,
            0,
        };
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        AscendC::DataCopyPad(
            reusedLocal,
            this->selfGm[tile.selfBase + tile.segmentOffset],
            copyParams,
            padParams);
        const int32_t mte2ToVectorEvent = static_cast<int32_t>(
            pipe.AllocEventID<AscendC::HardEvent::MTE2_V>());
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(
            mte2ToVectorEvent);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(
            mte2ToVectorEvent);
        pipe.ReleaseEventID<AscendC::HardEvent::MTE2_V>(
            mte2ToVectorEvent);
        return reusedLocal;
    }

    __aicore__ inline void IssueKey10StaticChangingBatch(
        uint32_t slot,
        uint64_t changingBase,
        uint64_t segmentOffset,
        const AscendC::DataCopyExtParams &copyParams,
        const AscendC::DataCopyPadExtParams<T> &padParams)
    {
        if (this->changingNeedsWait[slot]) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(
                this->changingVectorToMte2Event[slot]);
            pipe.ReleaseEventID<AscendC::HardEvent::V_MTE2>(
                this->changingVectorToMte2Event[slot]);
            this->changingNeedsWait[slot] = false;
        }
        AscendC::LocalTensor<T> changingLocal =
            this->changingInputBuffer.template Get<T>()[
                slot * this->changingSlotElements];
        AscendC::DataCopyPad(
            changingLocal,
            this->otherGm[changingBase + segmentOffset],
            copyParams,
            padParams);
        this->changingMte2ToVectorEvent[slot] =
            static_cast<int32_t>(
                pipe.AllocEventID<AscendC::HardEvent::MTE2_V>());
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(
            this->changingMte2ToVectorEvent[slot]);
    }

    __aicore__ inline void ConsumeKey10StaticBatch(
        AscendC::LocalTensor<T> reusedLocal,
        uint32_t slot,
        uint32_t currentRows,
        uint64_t outputOffset,
        uint32_t computeLength,
        uint32_t rowStrideBlocks,
        const AscendC::DataCopyExtParams &outputCopyParams)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(
            this->changingMte2ToVectorEvent[slot]);
        pipe.ReleaseEventID<AscendC::HardEvent::MTE2_V>(
            this->changingMte2ToVectorEvent[slot]);
        if (this->outputNeedsWait) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(
                this->outputMte3ToVectorEvent);
            pipe.ReleaseEventID<AscendC::HardEvent::MTE3_V>(
                this->outputMte3ToVectorEvent);
            this->outputNeedsWait = false;
        }

        AscendC::LocalTensor<T> changingLocal =
            this->changingInputBuffer.template Get<T>()[
                slot * this->changingSlotElements];
        AscendC::LocalTensor<uint8_t> outputLocal =
            this->outputBuffer.template Get<uint8_t>();
        if (currentRows == 1) {
            ComputeLoadedInputsOrderedTo<OperandSide::SELF>(
                reusedLocal,
                changingLocal,
                outputLocal,
                computeLength);
        } else if (
            tileElements % INT32_MAX_REPEAT_ELEMENTS == 0 &&
            rowStrideBlocks <= MAX_BINARY_REPEAT_STRIDE_BLOCKS) {
            compute.template CompareReusedRows<OperandSide::SELF>(
                reusedLocal,
                changingLocal,
                outputLocal,
                currentRows,
                tileElements);
        } else {
            AscendC::LocalTensor<T> materializedReused =
                materializer.BroadcastRows(
                    reusedLocal, currentRows, tileElements);
            ComputeLoadedInputsOrderedTo<OperandSide::SELF>(
                materializedReused,
                changingLocal,
                outputLocal,
                currentRows * tileElements);
        }

        this->changingVectorToMte2Event[slot] =
            static_cast<int32_t>(
                pipe.AllocEventID<AscendC::HardEvent::V_MTE2>());
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(
            this->changingVectorToMte2Event[slot]);
        this->changingNeedsWait[slot] = true;
        const int32_t vectorToMte3Event = static_cast<int32_t>(
            pipe.AllocEventID<AscendC::HardEvent::V_MTE3>());
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(
            vectorToMte3Event);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(
            vectorToMte3Event);
        pipe.ReleaseEventID<AscendC::HardEvent::V_MTE3>(
            vectorToMte3Event);
        AscendC::DataCopyPad(
            this->outputGm[outputOffset],
            outputLocal,
            outputCopyParams);
        this->outputMte3ToVectorEvent = static_cast<int32_t>(
            pipe.AllocEventID<AscendC::HardEvent::MTE3_V>());
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(
            this->outputMte3ToVectorEvent);
        this->outputNeedsWait = true;
    }

    __aicore__ inline void ProcessKey10MultiStaticEvents(
        const InnerRunTileWork &tile)
    {
        static_assert(
            USE_KEY10_STATIC_EVENTS &&
            Queues::OTHER_DEPTH == DOUBLE_BUFFER &&
            OUTPUT_QUEUE_DEPTH == SINGLE_BUFFER &&
            USE_INT32_OUTPUT_SCRATCH_ALIAS,
            "static-event C must preserve key10 schedule and aliasing");

        AscendC::LocalTensor<T> reusedLocal =
            LoadKey10StaticReused(tile);
        const uint32_t batchRows = innerRunMetadata.batchRows;
        const uint64_t fullBatchCount = tile.rowCount / batchRows;
        const uint32_t tailRows = static_cast<uint32_t>(
            tile.rowCount % batchRows);
        const uint64_t changingRowStep =
            innerRunMetadata.template RowStep<OperandSide::OTHER>();
        const uint64_t fullChangingAdvance =
            static_cast<uint64_t>(batchRows) * changingRowStep;
        const uint64_t fullOutputAdvance =
            static_cast<uint64_t>(batchRows) *
            innerRunMetadata.runElements;
        const uint32_t computeLength =
            AlignUp(tile.validLength, ComputeAlignmentElements<T>());
        const uint32_t rowStrideBlocks =
            tileElements * static_cast<uint32_t>(sizeof(int32_t)) /
            UB_ALIGN_BYTES;
        AscendC::DataCopyPadExtParams<T> inputPadParams{
            false, 0, 0, 0};
        uint64_t changingBase = tile.otherBase;
        uint64_t currentOutputOffset = tile.outputOffset;
        uint32_t currentSlot = 0;

        if (fullBatchCount == 0) {
            const AscendC::DataCopyExtParams tailInputParams =
                BuildKey10StaticInputRowsParams(
                    tailRows, changingRowStep, tile.validLength);
            const AscendC::DataCopyExtParams tailOutputParams =
                BuildKey10StaticOutputRowsParams(
                    tailRows, tile.validLength);
            IssueKey10StaticChangingBatch(
                currentSlot,
                changingBase,
                tile.segmentOffset,
                tailInputParams,
                inputPadParams);
            ConsumeKey10StaticBatch(
                reusedLocal,
                currentSlot,
                tailRows,
                currentOutputOffset,
                computeLength,
                rowStrideBlocks,
                tailOutputParams);
        } else {
            const AscendC::DataCopyExtParams fullInputParams =
                BuildKey10StaticInputRowsParams(
                    batchRows, changingRowStep, tile.validLength);
            const AscendC::DataCopyExtParams fullOutputParams =
                BuildKey10StaticOutputRowsParams(
                    batchRows, tile.validLength);
            IssueKey10StaticChangingBatch(
                currentSlot,
                changingBase,
                tile.segmentOffset,
                fullInputParams,
                inputPadParams);
            uint64_t nextChangingBase =
                changingBase + fullChangingAdvance;

            for (uint64_t batch = 0;
                 batch + 1 < fullBatchCount;
                 ++batch) {
                const uint32_t nextSlot = currentSlot ^ 1U;
                IssueKey10StaticChangingBatch(
                    nextSlot,
                    nextChangingBase,
                    tile.segmentOffset,
                    fullInputParams,
                    inputPadParams);
                ConsumeKey10StaticBatch(
                    reusedLocal,
                    currentSlot,
                    batchRows,
                    currentOutputOffset,
                    computeLength,
                    rowStrideBlocks,
                    fullOutputParams);
                currentSlot = nextSlot;
                nextChangingBase += fullChangingAdvance;
                currentOutputOffset += fullOutputAdvance;
            }

            if (tailRows != 0) {
                const AscendC::DataCopyExtParams tailInputParams =
                    BuildKey10StaticInputRowsParams(
                        tailRows, changingRowStep, tile.validLength);
                const AscendC::DataCopyExtParams tailOutputParams =
                    BuildKey10StaticOutputRowsParams(
                        tailRows, tile.validLength);
                const uint32_t tailSlot = currentSlot ^ 1U;
                IssueKey10StaticChangingBatch(
                    tailSlot,
                    nextChangingBase,
                    tile.segmentOffset,
                    tailInputParams,
                    inputPadParams);
                ConsumeKey10StaticBatch(
                    reusedLocal,
                    currentSlot,
                    batchRows,
                    currentOutputOffset,
                    computeLength,
                    rowStrideBlocks,
                    fullOutputParams);
                currentOutputOffset += fullOutputAdvance;
                ConsumeKey10StaticBatch(
                    reusedLocal,
                    tailSlot,
                    tailRows,
                    currentOutputOffset,
                    computeLength,
                    rowStrideBlocks,
                    tailOutputParams);
            } else {
                ConsumeKey10StaticBatch(
                    reusedLocal,
                    currentSlot,
                    batchRows,
                    currentOutputOffset,
                    computeLength,
                    rowStrideBlocks,
                    fullOutputParams);
            }
        }

        this->reusedVectorToMte2Event = static_cast<int32_t>(
            pipe.AllocEventID<AscendC::HardEvent::V_MTE2>());
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(
            this->reusedVectorToMte2Event);
        this->reusedNeedsWait = true;
        DrainKey10StaticTileEvents();
    }

    __aicore__ inline void DrainKey10StaticTileEvents()
    {
        // TQue drains its final FreeTensor events from TPipe::Destroy.  These
        // static buffers do not register TBuf handles with that destructor,
        // so close the same dependencies explicitly at the tile boundary.
        // The full-batch steady loop remains overlapped; only work that the
        // next tile must wait for in any case is consumed here.
        if (this->reusedNeedsWait) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(
                this->reusedVectorToMte2Event);
            pipe.ReleaseEventID<AscendC::HardEvent::V_MTE2>(
                this->reusedVectorToMte2Event);
            this->reusedNeedsWait = false;
        }
        for (uint32_t slot = 0; slot < DOUBLE_BUFFER; ++slot) {
            if (this->changingNeedsWait[slot]) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(
                    this->changingVectorToMte2Event[slot]);
                pipe.ReleaseEventID<AscendC::HardEvent::V_MTE2>(
                    this->changingVectorToMte2Event[slot]);
                this->changingNeedsWait[slot] = false;
            }
        }
        if (this->outputNeedsWait) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(
                this->outputMte3ToVectorEvent);
            pipe.ReleaseEventID<AscendC::HardEvent::MTE3_V>(
                this->outputMte3ToVectorEvent);
            this->outputNeedsWait = false;
        }
    }
#endif

    __aicore__ inline void IssueKey10ChangingBatch(
        uint64_t changingBase,
        uint64_t segmentOffset,
        const AscendC::DataCopyExtParams &inputCopyParams,
        const AscendC::DataCopyPadExtParams<T> &inputPadParams)
    {
        AscendC::LocalTensor<T> changingProduced =
            inputTransport.template AllocInnerRunRowsWithParams<
                OperandSide::OTHER>(
                    changingBase,
                    segmentOffset,
                    inputCopyParams,
                    inputPadParams);
        inputTransport.template EnQue<OperandSide::OTHER>(changingProduced);
    }

    __aicore__ inline void ConsumeKey10Batch(
        AscendC::LocalTensor<T> reusedLocal,
        uint32_t currentRows,
        uint64_t outputOffset,
        uint32_t computeLength,
        uint32_t rowStrideBlocks,
        const AscendC::DataCopyExtParams &outputCopyParams)
    {
        AscendC::LocalTensor<T> changingLocal =
            inputTransport.template DeQue<OperandSide::OTHER>();
        AscendC::LocalTensor<uint8_t> outputLocal =
            outputTransport.Alloc();
        if (currentRows == 1) {
            ComputeLoadedInputsOrderedTo<OperandSide::SELF>(
                reusedLocal,
                changingLocal,
                outputLocal,
                computeLength);
        } else if (
            tileElements % INT32_MAX_REPEAT_ELEMENTS == 0 &&
            rowStrideBlocks <= MAX_BINARY_REPEAT_STRIDE_BLOCKS) {
            compute.template CompareReusedRows<OperandSide::SELF>(
                reusedLocal,
                changingLocal,
                outputLocal,
                currentRows,
                tileElements);
        } else {
            AscendC::LocalTensor<T> materializedReused =
                materializer.BroadcastRows(
                    reusedLocal, currentRows, tileElements);
            ComputeLoadedInputsOrderedTo<OperandSide::SELF>(
                materializedReused,
                changingLocal,
                outputLocal,
                currentRows * tileElements);
        }
        inputTransport.template Free<OperandSide::OTHER>(changingLocal);
        outputTransport.EnQue(outputLocal);
        outputTransport.CopyStridedRowsWithParams(
            outputOffset, outputCopyParams);
    }

    __aicore__ inline void ProcessKey10MultiFixedControl(
        const InnerRunTileWork &tile,
        AscendC::LocalTensor<T> reusedLocal)
    {
        // This is deliberately a lowering experiment, not a new schedule.
        // The queue topology, MTE geometry, exact compute leaf, output/scratch
        // alias and prefetch-before-consume order are identical to CURRENT.
        // Only full-batch invariants and copy descriptors leave the steady
        // loop, whose state machine is split into prologue/interior/tail.
        const uint32_t batchRows = innerRunMetadata.batchRows;
        const uint64_t fullBatchCount = tile.rowCount / batchRows;
        const uint32_t tailRows = static_cast<uint32_t>(
            tile.rowCount % batchRows);
        const uint64_t changingRowStep =
            innerRunMetadata.template RowStep<OperandSide::OTHER>();
        const uint64_t fullChangingAdvance =
            static_cast<uint64_t>(batchRows) * changingRowStep;
        const uint64_t fullOutputAdvance =
            static_cast<uint64_t>(batchRows) *
            innerRunMetadata.runElements;
        const uint32_t computeLength =
            AlignUp(tile.validLength, ComputeAlignmentElements<T>());
        const uint32_t rowStrideBlocks =
            tileElements * static_cast<uint32_t>(sizeof(int32_t)) /
            UB_ALIGN_BYTES;
        AscendC::DataCopyPadExtParams<T> inputPadParams{
            false, 0, 0, 0};
        uint64_t changingBase = tile.otherBase;
        uint64_t currentOutputOffset = tile.outputOffset;

        if (fullBatchCount == 0) {
            const AscendC::DataCopyExtParams tailInputParams =
                inputTransport.BuildInnerRunRowsParams(
                    tailRows, changingRowStep, tile.validLength);
            const AscendC::DataCopyExtParams tailOutputParams =
                outputTransport.BuildStridedRowsParams(
                    tailRows,
                    tile.validLength,
                    tileElements,
                    innerRunMetadata.runElements);
            IssueKey10ChangingBatch(
                changingBase,
                tile.segmentOffset,
                tailInputParams,
                inputPadParams);
            ConsumeKey10Batch(
                reusedLocal,
                tailRows,
                currentOutputOffset,
                computeLength,
                rowStrideBlocks,
                tailOutputParams);
            return;
        }

        const AscendC::DataCopyExtParams fullInputParams =
            inputTransport.BuildInnerRunRowsParams(
                batchRows, changingRowStep, tile.validLength);
        const AscendC::DataCopyExtParams fullOutputParams =
            outputTransport.BuildStridedRowsParams(
                batchRows,
                tile.validLength,
                tileElements,
                innerRunMetadata.runElements);
        IssueKey10ChangingBatch(
            changingBase,
            tile.segmentOffset,
            fullInputParams,
            inputPadParams);
        uint64_t nextChangingBase =
            changingBase + fullChangingAdvance;

        for (uint64_t batch = 0;
             batch + 1 < fullBatchCount;
             ++batch) {
            IssueKey10ChangingBatch(
                nextChangingBase,
                tile.segmentOffset,
                fullInputParams,
                inputPadParams);
            ConsumeKey10Batch(
                reusedLocal,
                batchRows,
                currentOutputOffset,
                computeLength,
                rowStrideBlocks,
                fullOutputParams);
            nextChangingBase += fullChangingAdvance;
            currentOutputOffset += fullOutputAdvance;
        }

        if (tailRows != 0) {
            const AscendC::DataCopyExtParams tailInputParams =
                inputTransport.BuildInnerRunRowsParams(
                    tailRows, changingRowStep, tile.validLength);
            const AscendC::DataCopyExtParams tailOutputParams =
                outputTransport.BuildStridedRowsParams(
                    tailRows,
                    tile.validLength,
                    tileElements,
                    innerRunMetadata.runElements);
            IssueKey10ChangingBatch(
                nextChangingBase,
                tile.segmentOffset,
                tailInputParams,
                inputPadParams);
            ConsumeKey10Batch(
                reusedLocal,
                batchRows,
                currentOutputOffset,
                computeLength,
                rowStrideBlocks,
                fullOutputParams);
            currentOutputOffset += fullOutputAdvance;
            ConsumeKey10Batch(
                reusedLocal,
                tailRows,
                currentOutputOffset,
                computeLength,
                rowStrideBlocks,
                tailOutputParams);
        } else {
            ConsumeKey10Batch(
                reusedLocal,
                batchRows,
                currentOutputOffset,
                computeLength,
                rowStrideBlocks,
                fullOutputParams);
        }
    }

    template <OperandSide ReusedSide>
    __aicore__ inline void ProcessPipelinedReusedInnerRunTilesWithLocal(
        const InnerRunTileWork &tile,
        AscendC::LocalTensor<T> reusedLocal)
    {
#if CONFIG_KEY10_BATCH_PHASE
        if constexpr (IS_EXACT_INT32_KEY10 &&
                      ReusedSide == OperandSide::SELF) {
            if (CanUseKey10BatchPhase(tile)) {
                ProcessKey10PhasedBatches(tile, reusedLocal);
                return;
            }
        }
#endif
#if CONFIG_KEY10_ARCH_VARIANT == 1
        if constexpr (
            ReusedSide == OperandSide::SELF &&
            Policy::PIPELINE == PipelineKind::REUSED_SELF &&
            !Policy::IS_COMPACT_GATHER &&
            !Policy::IS_RESIDENT_REUSE &&
            !Policy::IS_CROSS_OUTER_REUSE &&
            ComparePolicy<T>::USE_EXACT_INT32_VECTOR &&
            USE_INT32_UB_BROADCAST) {
            static_assert(
                Queues::OTHER_DEPTH == DOUBLE_BUFFER &&
                OUTPUT_QUEUE_DEPTH == SINGLE_BUFFER &&
                USE_INT32_OUTPUT_SCRATCH_ALIAS,
                "fixed-control must preserve key10 queue and alias topology");
            ProcessKey10MultiFixedControl(tile, reusedLocal);
        } else
#endif
        {

        constexpr OperandSide ChangingSide = OPPOSITE_SIDE<ReusedSide>;
        const uint64_t changingRowStep =
            innerRunMetadata.template RowStep<ChangingSide>();
        if constexpr (
            INT32_PIPELINE_CONTIGUOUS_CHANGING &&
            (IS_EXACT_INT32_KEY10 || IS_EXACT_INT32_KEY11)) {
            // The four equalities prove both GM and UB are the same packed
            // rectangle. Only the changing-input MTE2 expression changes;
            // output remains the production two-dimensional MTE3 path.
            const bool isPackedChangingRectangle =
                tile.segmentOffset == 0 &&
                tile.validLength == tileElements &&
                innerRunMetadata.runElements == tileElements &&
                changingRowStep == tileElements;
            if (isPackedChangingRectangle) {
                ProcessPipelinedReusedInnerRunTilesWithLocalImpl<
                    ReusedSide, true>(tile, reusedLocal);
                return;
            }
        }
        ProcessPipelinedReusedInnerRunTilesWithLocalImpl<
            ReusedSide, false>(tile, reusedLocal);
        }
    }

#if CONFIG_KEY10_BATCH_PHASE
    __aicore__ inline bool CanUseKey10BatchPhase(const InnerRunTileWork &tile)
    {
        return innerRunMetadata.segmentCount == 1 &&
            tile.segmentOffset == 0 &&
            tile.validLength == tileElements &&
            innerRunMetadata.runElements == tileElements &&
            tile.rowCount == innerRunMetadata.periodRows &&
            innerRunMetadata.batchRows > 0 &&
            tile.rowCount / innerRunMetadata.batchRows >= 2 &&
            tileElements % INT32_MAX_REPEAT_ELEMENTS == 0 &&
            tileElements * sizeof(int32_t) / UB_ALIGN_BYTES <=
                MAX_BINARY_REPEAT_STRIDE_BLOCKS &&
            tile.outputOffset % UB_ALIGN_BYTES == 0;
    }

    __aicore__ inline void ProcessKey10PhasedBatches(
        const InnerRunTileWork &tile,
        AscendC::LocalTensor<T> reusedLocal)
    {
        // Keep production's two changing slots, one aliased output slot,
        // two-dimensional DMA and prefetch-before-compute queue lifecycle.
        // The only scheduling change is the logical row attached to a slot.
        constexpr OperandSide ChangingSide = OperandSide::OTHER;
        const uint64_t changingRowStep =
            innerRunMetadata.template RowStep<ChangingSide>();
        const uint32_t batchRows = innerRunMetadata.batchRows;
        Key10BatchPhase phase;
        phase.Init(tile.rowCount, batchRows, AscendC::GetBlockIdx());
        uint64_t completedRows = 0;
        uint64_t currentRow = phase.row;
        uint32_t currentRows = batchRows;
        AscendC::LocalTensor<T> firstChangingProduced =
            inputTransport.template AllocInnerRunRows<ChangingSide>(
                tile.otherBase + currentRow * changingRowStep,
                tile.segmentOffset, currentRows, changingRowStep,
                tile.validLength);
        inputTransport.template EnQue<ChangingSide>(firstChangingProduced);

        const uint32_t computeLength =
            AlignUp(tile.validLength, ComputeAlignmentElements<T>());
        while (completedRows < tile.rowCount) {
            const uint64_t rowsAfterCurrent =
                tile.rowCount - completedRows - currentRows;
            uint32_t nextRows = 0;
            if (rowsAfterCurrent > 0) {
                nextRows = static_cast<uint32_t>(
                    rowsAfterCurrent < batchRows ? rowsAfterCurrent : batchRows);
                phase.Advance(completedRows + currentRows, batchRows);
                AscendC::LocalTensor<T> nextChangingProduced =
                    inputTransport.template AllocInnerRunRows<ChangingSide>(
                        tile.otherBase + phase.row * changingRowStep,
                        tile.segmentOffset, nextRows, changingRowStep,
                        tile.validLength);
                inputTransport.template EnQue<ChangingSide>(nextChangingProduced);
            }

            AscendC::LocalTensor<T> changingLocal =
                inputTransport.template DeQue<ChangingSide>();
            AscendC::LocalTensor<uint8_t> outputLocal = outputTransport.Alloc();
            if (currentRows == 1) {
                ComputeLoadedInputsOrderedTo<OperandSide::SELF>(
                    reusedLocal, changingLocal, outputLocal, computeLength);
            } else {
                compute.template CompareReusedRows<OperandSide::SELF>(
                    reusedLocal, changingLocal, outputLocal,
                    currentRows, tileElements);
            }
            inputTransport.template Free<ChangingSide>(changingLocal);
            outputTransport.EnQue(outputLocal);
            outputTransport.CopyStridedRows(
                tile.outputOffset + currentRow * innerRunMetadata.runElements,
                currentRows, tile.validLength, tileElements,
                innerRunMetadata.runElements);
            completedRows += currentRows;
            currentRows = nextRows;
            currentRow = phase.row;
        }
    }
#endif

    template <OperandSide ReusedSide, bool PackedChangingMte2>
    __aicore__ inline void ProcessPipelinedReusedInnerRunTilesWithLocalImpl(
        const InnerRunTileWork &tile,
        AscendC::LocalTensor<T> reusedLocal)
    {

        // 这是 key 10/11 唯一的 INNER_RUN executor。一个 tile 包含
        // 当前 period chunk 内最多 batchRows 个
        // logical row。生产路径用一条二维 MTE2 搬进带 tileElements pitch
        // 的 UB slot；实验路径只在 GM/UB 都严格 packed 时改写为等价的
        // 一维 MTE2。多行 Vector 结果写入同一个 VECOUT slot，再由一条
        // 二维 MTE3 紧凑写回 GM。调用方已经切开 core/period 边界，因而
        // executor 只需做加法推进，绝不会让 tile 跨到下一 period。
        // batchRows=1 和不整除尾部也走同一生命周期，不再保留
        // 另一套 row executor。
        constexpr OperandSide ChangingSide = OPPOSITE_SIDE<ReusedSide>;
        uint64_t changingBase = SelectOperandValue<ChangingSide>(tile.selfBase, tile.otherBase);
        const uint64_t changingRowStep =
            innerRunMetadata.template RowStep<ChangingSide>();

        uint64_t completedRows = 0;
        uint32_t currentRows = static_cast<uint32_t>(
            tile.rowCount < innerRunMetadata.batchRows
                ? tile.rowCount
                : innerRunMetadata.batchRows);
        AscendC::LocalTensor<T> firstChangingProduced;
        if constexpr (PackedChangingMte2) {
            firstChangingProduced =
                inputTransport.template AllocCompactRows<ChangingSide>(
                    changingBase, currentRows, tile.validLength);
        } else {
            firstChangingProduced =
                inputTransport.template AllocInnerRunRows<ChangingSide>(
                    changingBase,
                    tile.segmentOffset,
                    currentRows,
                    changingRowStep,
                    tile.validLength);
        }
        inputTransport.template EnQue<ChangingSide>(firstChangingProduced);
        changingBase +=
            static_cast<uint64_t>(currentRows) * changingRowStep;

        const uint32_t computeLength = AlignUp(tile.validLength, ComputeAlignmentElements<T>());
        while (completedRows < tile.rowCount) {
            const uint64_t rowsAfterCurrent =
                tile.rowCount - completedRows - currentRows;
            uint32_t nextRows = 0;
            if (rowsAfterCurrent > 0) {
                nextRows = static_cast<uint32_t>(
                    rowsAfterCurrent < innerRunMetadata.batchRows
                        ? rowsAfterCurrent
                        : innerRunMetadata.batchRows);
                AscendC::LocalTensor<T> nextChangingProduced;
                if constexpr (PackedChangingMte2) {
                    nextChangingProduced =
                        inputTransport.template AllocCompactRows<ChangingSide>(
                            changingBase, nextRows, tile.validLength);
                } else {
                    nextChangingProduced =
                        inputTransport.template AllocInnerRunRows<ChangingSide>(
                            changingBase,
                            tile.segmentOffset,
                            nextRows,
                            changingRowStep,
                            tile.validLength);
                }
                inputTransport.template EnQue<ChangingSide>(nextChangingProduced);
                changingBase +=
                    static_cast<uint64_t>(nextRows) * changingRowStep;
            }

            AscendC::LocalTensor<T> changingLocal =
                inputTransport.template DeQue<ChangingSide>();
            AscendC::LocalTensor<uint8_t> outputLocal =
                outputTransport.Alloc();
            if constexpr (
                ComparePolicy<T>::USE_EXACT_INT32_VECTOR &&
                USE_INT32_UB_BROADCAST) {
                const uint32_t rowStrideBlocks =
                    tileElements * static_cast<uint32_t>(sizeof(int32_t)) /
                    UB_ALIGN_BYTES;
                if (currentRows == 1) {
                    ComputeLoadedInputsOrderedTo<ReusedSide>(
                        reusedLocal,
                        changingLocal,
                        outputLocal,
                        computeLength);
                } else if (
                    tileElements % INT32_MAX_REPEAT_ELEMENTS == 0 &&
                    rowStrideBlocks <= MAX_BINARY_REPEAT_STRIDE_BLOCKS) {
                    compute.template CompareReusedRows<ReusedSide>(
                        reusedLocal,
                        changingLocal,
                        outputLocal,
                        currentRows,
                        tileElements);
                } else {
                    AscendC::LocalTensor<T> materializedReused =
                        materializer.BroadcastRows(
                            reusedLocal, currentRows, tileElements);
                    ComputeLoadedInputsOrderedTo<ReusedSide>(
                        materializedReused,
                        changingLocal,
                        outputLocal,
                        currentRows * tileElements);
                }
            } else {
                for (uint32_t row = 0; row < currentRows; ++row) {
                    ComputeLoadedInputsOrderedTo<ReusedSide>(
                        reusedLocal,
                        changingLocal[row * tileElements],
                        outputLocal[row * tileElements],
                        computeLength);
                }
            }
            inputTransport.template Free<ChangingSide>(changingLocal);
            outputTransport.EnQue(outputLocal);
            outputTransport.CopyStridedRows(
                tile.outputOffset +
                    completedRows * innerRunMetadata.runElements,
                currentRows,
                tile.validLength,
                tileElements,
                innerRunMetadata.runElements);

            completedRows += currentRows;
            currentRows = nextRows;
        }
    }

    __aicore__ inline void ProcessPerRowInnerRunSegment(const InnerRunTileWork &tile)
    {
        uint64_t selfRunBase = tile.selfBase;
        uint64_t otherRunBase = tile.otherBase;
        uint64_t rowOutputOffset = tile.outputOffset;
        for (uint64_t row = 0; row < tile.rowCount; ++row) {
            AscendC::LocalTensor<T> selfProduced =
                inputTransport.template AllocInnerRun<OperandSide::SELF>(
                    selfRunBase,
                    tile.segmentOffset,
                    tile.validLength,
                    innerRunMetadata.selfMode);
            AscendC::LocalTensor<T> otherProduced =
                inputTransport.template AllocInnerRun<OperandSide::OTHER>(
                    otherRunBase,
                    tile.segmentOffset,
                    tile.validLength,
                    innerRunMetadata.otherMode);
            inputTransport.template EnQue<OperandSide::SELF>(selfProduced);
            inputTransport.template EnQue<OperandSide::OTHER>(otherProduced);
            AscendC::LocalTensor<T> selfLocal =
                inputTransport.template DeQue<OperandSide::SELF>();
            AscendC::LocalTensor<T> otherLocal =
                inputTransport.template DeQue<OperandSide::OTHER>();
            ComputeInnerRunRowOrdered<OperandSide::SELF>(selfLocal, otherLocal, rowOutputOffset, tile.validLength);
            inputTransport.template Free<OperandSide::SELF>(selfLocal);
            inputTransport.template Free<OperandSide::OTHER>(otherLocal);
            selfRunBase += innerRunMetadata.selfRowStep;
            otherRunBase += innerRunMetadata.otherRowStep;
            rowOutputOffset += innerRunMetadata.runElements;
        }
    }

private:
    template <OperandSide FirstSide>
    __aicore__ inline void ComputeLoadedInputsOrderedTo(
        AscendC::LocalTensor<T> firstLocal,
        AscendC::LocalTensor<T> secondLocal,
        AscendC::LocalTensor<uint8_t> outputLocal,
        uint32_t computeLength)
    {
        if constexpr (FirstSide == OperandSide::SELF) {
            compute.CompareInputs(firstLocal, secondLocal, outputLocal, computeLength);
        } else {
            compute.CompareInputs(secondLocal, firstLocal, outputLocal, computeLength);
        }
    }

    template <OperandSide FirstSide>
    __aicore__ inline void ComputeInnerRunRowOrdered(
        AscendC::LocalTensor<T> firstLocal,
        AscendC::LocalTensor<T> secondLocal,
        uint64_t outputOffset,
        uint32_t validLength)
    {
        // 尾 segment 只向上补到 Vector 的 256B count 约束，
        // 不扩展到整个 UB tile。
        const uint32_t computeLength = AlignUp(validLength, ComputeAlignmentElements<T>());
        AscendC::LocalTensor<uint8_t> outputLocal =
            outputTransport.Alloc();
        ComputeLoadedInputsOrderedTo<FirstSide>(firstLocal, secondLocal, outputLocal, computeLength);
        outputTransport.EnQue(outputLocal);
        outputTransport.Copy(outputOffset, validLength);
    }

    template <OperandSide ScalarSide>
    __aicore__ inline void ProcessScalarInnerRunSegment(const InnerRunTileWork &tile)
    {
        constexpr OperandSide ContiguousSide = OPPOSITE_SIDE<ScalarSide>;
        uint64_t scalarBase = SelectOperandValue<ScalarSide>(tile.selfBase, tile.otherBase);
        uint64_t contiguousBase = SelectOperandValue<ContiguousSide>(tile.selfBase, tile.otherBase);
        const uint64_t scalarStep =
            innerRunMetadata.template RowStep<ScalarSide>();
        const uint64_t contiguousStep =
            innerRunMetadata.template RowStep<ContiguousSide>();
        const uint32_t computeLength = AlignUp(tile.validLength, ComputeAlignmentElements<T>());

        // 连续侧在外层行轴广播时，一个 LocalTensor 可供整个 chunk 复用；
        // 否则每行只更新地址并重新搬入连续输入。
        if (contiguousStep == 0 && tile.rowCount > 1) {
            AscendC::LocalTensor<T> contiguousProduced =
                inputTransport.template AllocInnerRun<ContiguousSide>(
                    contiguousBase,
                    tile.segmentOffset,
                    tile.validLength,
                    INNER_RUN_CONTIGUOUS);
            inputTransport.template EnQue<ContiguousSide>(contiguousProduced);
            AscendC::LocalTensor<T> contiguousLocal =
                inputTransport.template DeQue<ContiguousSide>();
            if constexpr (ComparePolicy<T>::USE_COMPARE_SCALAR) {
                if (CanUseBatchedMte3FastPath(tile.validLength)) {
                    ScalarBatchWork batch{
                        scalarBase,
                        tile.outputOffset,
                        tile.rowCount,
                        scalarStep,
                        computeLength};
                    ProcessBatchedMte3ScalarRows<ScalarSide>(
                        contiguousLocal, batch);
                    inputTransport.template Free<ContiguousSide>(
                        contiguousLocal);
                    return;
                }
            }
            uint64_t outputOffset = tile.outputOffset;
            for (uint64_t row = 0; row < tile.rowCount; ++row) {
                const T scalar =
                    inputTransport.template Value<ScalarSide>(scalarBase);
                ComputeLoadedScalar<ScalarSide>(contiguousLocal, scalar, computeLength);
                outputTransport.Copy(outputOffset, tile.validLength);
                scalarBase += scalarStep;
                outputOffset += innerRunMetadata.runElements;
            }
            inputTransport.template Free<ContiguousSide>(contiguousLocal);
            return;
        }

        uint64_t outputOffset = tile.outputOffset;
        for (uint64_t row = 0; row < tile.rowCount; ++row) {
            AscendC::LocalTensor<T> contiguousProduced =
                inputTransport.template AllocInnerRun<ContiguousSide>(
                    contiguousBase,
                    tile.segmentOffset,
                    tile.validLength,
                    INNER_RUN_CONTIGUOUS);
            inputTransport.template EnQue<ContiguousSide>(contiguousProduced);
            AscendC::LocalTensor<T> contiguousLocal =
                inputTransport.template DeQue<ContiguousSide>();
            const T scalar =
                inputTransport.template Value<ScalarSide>(scalarBase);
            ComputeLoadedScalar<ScalarSide>(contiguousLocal, scalar, computeLength);
            outputTransport.Copy(outputOffset, tile.validLength);
            inputTransport.template Free<ContiguousSide>(contiguousLocal);
            scalarBase += scalarStep;
            contiguousBase += contiguousStep;
            outputOffset += innerRunMetadata.runElements;
        }
    }

    __aicore__ inline void Compute()
    {
        AscendC::LocalTensor<T> selfLocal =
            inputTransport.template DeQue<OperandSide::SELF>();
        AscendC::LocalTensor<T> otherLocal =
            inputTransport.template DeQue<OperandSide::OTHER>();
        ComputeLoadedInputs(selfLocal, otherLocal, tileElements);
        // 输入 LocalTensor 已消费完毕，必须与 AllocTensor 成对释放，才能
        // 让下一 tile 重新使用队列对应的 UB 槽位。
        inputTransport.template Free<OperandSide::SELF>(selfLocal);
        inputTransport.template Free<OperandSide::OTHER>(otherLocal);
    }

    __aicore__ inline void ComputeLoadedInputs(
        AscendC::LocalTensor<T> selfLocal,
        AscendC::LocalTensor<T> otherLocal,
        uint32_t computeLength)
    {
        AscendC::LocalTensor<uint8_t> outputLocal =
            outputTransport.Alloc();
        compute.CompareInputs(selfLocal, otherLocal, outputLocal, computeLength);
        outputTransport.EnQue(outputLocal);
    }

    template <OperandSide ScalarSide>
    __aicore__ inline void ComputeLoadedScalar(
        AscendC::LocalTensor<T> contiguousLocal,
        T scalar,
        uint32_t computeLength)
    {
        AscendC::LocalTensor<uint8_t> outputLocal =
            outputTransport.Alloc();
        if constexpr (ComparePolicy<T>::USE_CAST_COMPARE_SCALAR) {
            compute.template CompareCastScalar<ScalarSide>(
                contiguousLocal, scalar, outputLocal, computeLength);
        } else {
            compute.template CompareScalar<ScalarSide>(
                contiguousLocal, scalar, outputLocal, computeLength);
        }
        outputTransport.EnQue(outputLocal);
    }

    __aicore__ inline bool CanUseBatchedMte3FastPath(uint32_t validLength)
    {
        // Host 只会为 FP16/FP32、单 segment、可跨行复用连续输入的
        // scalar-contiguous pattern 设置 batchRows > 1。Device 再次
        // 检查 segment/长度边界；失败时调用方继续执行逐行 MTE3。
        return innerRunMetadata.batchRows > 1 &&
            innerRunMetadata.segmentCount == 1 &&
            validLength == innerRunMetadata.runElements;
    }


    template <OperandSide ScalarSide>
    __aicore__ inline void ProcessBatchedMte3ScalarRows(AscendC::LocalTensor<T> contiguousLocal, ScalarBatchWork work)
    {
        // 将多行结果写入同一个 VECOUT tensor 的对齐 row slot，最后由
        // 一条二维 DataCopyPad 搬回连续 GM。对于 N=3000，UB row pitch
        // 是 3072B。DataCopyPad 会把 3000B 的 block 自动读到 3008B，
        // MTE3 再用 srcStride 跳过 UB 行距中剩余的 64B。
        uint64_t completedRows = 0;
        while (completedRows < work.rowCount) {
            const uint64_t remainingRows = work.rowCount - completedRows;
            const uint32_t batchRows = static_cast<uint32_t>(
                remainingRows < innerRunMetadata.batchRows
                    ? remainingRows
                    : innerRunMetadata.batchRows);
            AscendC::LocalTensor<uint8_t> outputLocal =
                outputTransport.Alloc();
            for (uint32_t row = 0; row < batchRows; ++row) {
                const T scalar =
                    inputTransport.template Value<ScalarSide>(work.scalarOffset);
                compute.template CompareScalar<ScalarSide>(
                    contiguousLocal,
                    scalar,
                    outputLocal[row * tileElements],
                    work.computeLength);
                work.scalarOffset += work.scalarStep;
            }
            outputTransport.EnQue(outputLocal);
            outputTransport.CopyRows(work.outputOffset, batchRows, static_cast<uint32_t>(innerRunMetadata.runElements));
            work.outputOffset +=
                static_cast<uint64_t>(batchRows) *
                innerRunMetadata.runElements;
            completedRows += batchRows;
        }
    }

private:
    // Kernel 只保留 metadata 与执行编排；MTE2、Vector、MTE3
    // 分别由三个拥有自身资源的组件管理。
    AscendC::TPipe pipe;
    InputTileIterator<T, Queues::SELF_DEPTH, Queues::OTHER_DEPTH,
        Policy::SIDE == OperandSide::OTHER &&
        !Policy::IS_COMPACT_GATHER &&
        (Policy::IS_CROSS_OUTER_REUSE ||
         (Policy::IS_RESIDENT_REUSE &&
          Policy::PIPELINE == PipelineKind::REUSED_OTHER)),
        Policy::IS_RESIDENT_REUSE &&
        !Policy::IS_COMPACT_GATHER &&
        Policy::PIPELINE == PipelineKind::REUSED_OTHER> inputTransport;
    CompareCompute<T,
        Policy::IS_REUSED_SELF_SINGLE_BUFFER ||
        (Policy::IS_RESIDENT_REUSE && Policy::IS_COMPACT_GATHER),
        false, USE_INT32_OUTPUT_SCRATCH_ALIAS
#if CONFIG_KEY10_CURRENT_ZERO
        // FIXED/REBATCH share this exact device specialization. Other dtype
        // and key instances keep the original zero storage and lowering.
        , IS_EXACT_INT32_KEY10
#endif
        > compute;
    InputMaterializer<T, USE_INPUT_MATERIALIZER> materializer;
    CompactGatherIndex<
        Policy::IS_COMPACT_GATHER || Policy::IS_CROSS_OUTER_REUSE> gatherIndex;
    OutputEpilogue<OUTPUT_QUEUE_DEPTH, USE_INT32_OUTPUT_SCRATCH_ALIAS> outputTransport;
    AscendC::TBuf<AscendC::TPosition::VECCALC>
        outputPhaseSpacer;
    AscendC::TBuf<AscendC::TPosition::VECCALC>
        materializedPeriodBuffer;
    uint64_t blockOffset = 0;
    uint64_t coreLength = 0;
    uint32_t tileElements = 0;
    uint32_t compactGatherIndexCount = 0;
    BroadcastMetadata broadcastMetadata;
    InnerRunMetadata innerRunMetadata;
    MaterializedPeriodMetadata materializedPeriodMetadata;
};

#if CONFIG_KEY10_PACKED_PANEL
#include "key10_packed_panel.h"
#if CONFIG_KEY10_PACKED_OWNER
#include "key10_packed_owner.h"
#endif
#endif

template <BroadcastKey Key, typename T>
__aicore__ inline void RunKey(
    GM_ADDR self, GM_ADDR other, GM_ADDR output, GM_ADDR tilingGm,
    const BroadcastTiling &tilingData)
{
    using Policy = KernelPolicy<Key>;
#if CONFIG_KEY10_PACKED_PANEL
    if constexpr (Key == BroadcastKey::INNER_RUN_REUSED_SELF_PIPELINE &&
        AscendC::IsSameType<T, int32_t>::value) {
#if CONFIG_KEY10_PACKED_OWNER
        greater_packed_owner::Plan owned;
        if (greater_packed_owner::MakePlan(tilingData, static_cast<uint64_t>(Key), true, owned)) {
            Key10PackedOwner op;
            op.Init(self, other, output, tilingData, owned);
            op.Run();
            return;
        }
#endif
        greater_packed_panel::Plan packed;
        if (greater_packed_panel::MakePlan(tilingData, static_cast<uint64_t>(Key), true, packed)) {
            Key10PackedPanel op;
            op.Init(self, other, output, tilingData, packed);
            op.Run();
            return;
        }
    }
#endif
    // key 10/11 normally use native FP16/FP32 Compare. Compact INT32 Max/EQ
    // may also instantiate them when its flat materializer and ping-pong UB
    // contract are enabled. Other dtype/key combinations remain compile-time
    // excluded so Bisheng never sees unsupported pipeline/Broadcast leaves.
    if constexpr (
        (!Policy::IS_MATERIALIZED_PERIOD &&
         !Policy::IS_CROSS_SCALAR_PERIOD &&
         !Policy::IS_COMPACT_GATHER &&
         !Policy::IS_RESIDENT_REUSE &&
         Policy::PIPELINE == PipelineKind::NONE) ||
        (Policy::IS_MATERIALIZED_PERIOD &&
         ComparePolicy<T>::NEED_CAST) ||
        (!Policy::IS_COMPACT_GATHER &&
         !Policy::IS_RESIDENT_REUSE &&
         ComparePolicy<T>::USE_COMPARE_SCALAR) ||
        (Policy::IS_COMPACT_GATHER &&
         ComparePolicy<T>::USE_EXACT_INT32_VECTOR &&
         USE_INT32_MAX_EQ && USE_INT32_UB_BROADCAST) ||
        (Policy::IS_COMPACT_GATHER &&
         AscendC::IsSameType<T, bfloat16_t>::value) ||
        (Policy::IS_COMPACT_GATHER &&
         AscendC::IsSameType<T, int8_t>::value) ||
        (Policy::IS_RESIDENT_REUSE &&
         !Policy::IS_COMPACT_GATHER &&
         ComparePolicy<T>::USE_EXACT_INT32_VECTOR &&
         USE_INT32_MAX_EQ && USE_INT32_UB_BROADCAST) ||
        (Policy::IS_RESIDENT_REUSE &&
         !Policy::IS_COMPACT_GATHER &&
         ComparePolicy<T>::NEED_CAST) ||
        (Policy::PIPELINE != PipelineKind::NONE &&
         ComparePolicy<T>::USE_EXACT_INT32_VECTOR &&
         USE_INT32_MAX_EQ && USE_INT32_UB_BROADCAST)) {
        Kernel<T, Policy> op;
        op.Init(self, other, output, tilingGm, tilingData);
        op.Run();
#if CONFIG_GREATER_PHYSICAL_PROBE
        if (PhysicalProbeMatches<Key, T>(tilingData)) {
            // Diagnostic only: same complete executor and same owned output.
            // No extra allocation, Host retiling, or change to cache roles.
            // Re-entry and signal strength must pass B4 before OJ packaging.
            op.Run();
            op.Run();
        }
#endif
        if constexpr (
            ComparePolicy<T>::USE_EXACT_INT32_VECTOR &&
            ROUTE_PROBED<Key>) {
            // Diagnostic only. Run the already-selected deterministic
            // executor three times in total without changing Host routing,
            // blockDim, partition, UB allocation, or queue ownership.
            op.Run();
            op.Run();
        }
    }
}

}  // namespace device

#if !defined(COMPILE_PROBE_BUILD)
extern "C" __global__ __aicore__ void greater(
    GM_ADDR self,
    GM_ADDR other,
    GM_ADDR output,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    // Host 写入 BroadcastTiling 和 tiling key；device 入口读取后分发到
    // 对应的 shape/broadcast 专用路径。workspace 当前未使用。
    REGISTER_TILING_DEFAULT(BroadcastTiling);
    GET_TILING_DATA(tilingData, tiling);

    if (tilingData.totalElements == 0) {
        // 空 tensor 没有 GM 数据可访问，也不需要初始化任何 UB 队列。
        return;
    }

#define DISPATCH_KEY(KEY_VALUE, KEY_NAME)                              \
    if (TILING_KEY_IS(KEY_VALUE)) {                                    \
        device::RunKey<BroadcastKey::KEY_NAME, DTYPE_SELF>(self, other, output, tiling, tilingData); \
        return;                                                        \
    }

    // TILING_KEY_IS 需要编译期字面量；handler 模板集中维护 key 的初始化、
    // queue 配置和执行函数，入口只保留 CANN 所需的字面量选择点。
    DISPATCH_KEY(0, CONTIGUOUS)
    DISPATCH_KEY(1, ALIGNED_ONE_TILE)
    DISPATCH_KEY(2, SELF_SCALAR)
    DISPATCH_KEY(3, OTHER_SCALAR)
    DISPATCH_KEY(4, GENERAL_BROADCAST)
    DISPATCH_KEY(5, SELF_FLAT_REPEAT)
    DISPATCH_KEY(6, OTHER_FLAT_REPEAT)
    DISPATCH_KEY(7, SELF_UNALIGNED_REPEAT)
    DISPATCH_KEY(8, OTHER_UNALIGNED_REPEAT)
    DISPATCH_KEY(9, INNER_RUN)
    DISPATCH_KEY(10, INNER_RUN_REUSED_SELF_PIPELINE)
    DISPATCH_KEY(11, INNER_RUN_REUSED_OTHER_PIPELINE)
    DISPATCH_KEY(14, MATERIALIZED_PERIOD_SELF)
    DISPATCH_KEY(15, MATERIALIZED_PERIOD_OTHER)
    DISPATCH_KEY(16, PADDED_MATERIALIZED_PERIOD_SELF)
    DISPATCH_KEY(17, PADDED_MATERIALIZED_PERIOD_OTHER)
    DISPATCH_KEY(18, CROSS_PERIOD_SELF_SCALAR)
    DISPATCH_KEY(19, CROSS_PERIOD_OTHER_SCALAR)
    DISPATCH_KEY(20, INNER_RUN_REUSED_SELF_SINGLE_BUFFER)
    DISPATCH_KEY(21, INNER_RUN_REUSED_SELF_COMPACT_GATHER)
    DISPATCH_KEY(22, INNER_RUN_REUSED_SELF_RESIDENT_GATHER)
    DISPATCH_KEY(23, INNER_RUN_REUSED_SELF_RESIDENT_SINGLE_BUFFER)
    DISPATCH_KEY(24, INNER_RUN_REUSED_OTHER_RESIDENT_SINGLE_BUFFER)
    DISPATCH_KEY(25, INNER_RUN_REUSED_SELF_RESIDENT_PIPELINE)
    DISPATCH_KEY(26, INNER_RUN_REUSED_OTHER_RESIDENT_PIPELINE)
    DISPATCH_KEY(27, INNER_RUN_REUSED_SELF_CROSS_OUTER)
    DISPATCH_KEY(28, INNER_RUN_REUSED_OTHER_CROSS_OUTER)
    DISPATCH_KEY(29, INNER_RUN_REUSED_OTHER_COMPACT_GATHER)
    DISPATCH_KEY(30, INNER_RUN_REUSED_OTHER_RESIDENT_GATHER)

#undef DISPATCH_KEY
}
#endif
