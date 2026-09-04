#include <algorithm>
#include <cstdint>
#include <limits>

#include "concat_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {

constexpr uint32_t DMA_ALIGN_BYTES = 32;
constexpr uint32_t CONCAT_UB_BYTES = 64 * 1024;
constexpr uint32_t CONCAT_COPY_CHUNK_BYTES = 16 * 1024;

bool CheckedMultiply(uint64_t lhs, uint64_t rhs, uint64_t &result)
{
    if (lhs != 0 && rhs > std::numeric_limits<uint64_t>::max() / lhs) {
        return false;
    }
    result = lhs * rhs;
    return true;
}

uint64_t Gcd(uint64_t lhs, uint64_t rhs)
{
    while (rhs != 0) {
        const uint64_t remainder = lhs % rhs;
        lhs = rhs;
        rhs = remainder;
    }
    return lhs;
}

uint64_t CeilDiv(uint64_t value, uint64_t divisor)
{
    return value / divisor + static_cast<uint64_t>(value % divisor != 0);
}

uint64_t AlignUp(uint64_t value, uint64_t alignment)
{
    return CeilDiv(value, alignment) * alignment;
}

uint32_t TypeSize(ge::DataType type)
{
    switch (type) {
        case ge::DT_INT8: return 1;
        case ge::DT_FLOAT16: return 2;
        case ge::DT_FLOAT:
        case ge::DT_INT32: return 4;
        default: return 0;
    }
}

bool GetInputCount(const gert::ExtendedKernelContext *context, uint32_t &count)
{
    const auto *node = context->GetComputeNodeInfo();
    if (node == nullptr) return false;
    const auto *instance = node->GetInputInstanceInfo(0);
    if (instance == nullptr) return false;
    count = instance->GetInstanceNum();
    return count > 0 && count <= CONCAT_MAX_INPUTS;
}

bool NormalizeDim(int64_t rawDim, uint32_t rank, uint32_t &dim)
{
    int64_t value = rawDim;
    if (value < 0) value += rank;
    if (value < 0 || value >= static_cast<int64_t>(rank)) return false;
    dim = static_cast<uint32_t>(value);
    return true;
}

bool ReadDim(const gert::RuntimeAttrs *attrs, int64_t &dim)
{
    if (attrs == nullptr) return false;
    const int64_t *value = attrs->GetInt(0);
    if (value == nullptr) return false;
    dim = *value;
    return true;
}

}  // namespace

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    uint32_t inputCount = 0;
    if (!GetInputCount(context, inputCount)) return ge::GRAPH_FAILED;
    const auto *firstStorage = context->GetDynamicInputShape(0, 0);
    const auto *firstDesc = context->GetDynamicInputDesc(0, 0);
    if (firstStorage == nullptr || firstDesc == nullptr) return ge::GRAPH_FAILED;
    const gert::Shape &first = firstStorage->GetOriginShape();
    const uint32_t rank = static_cast<uint32_t>(first.GetDimNum());
    int64_t rawDim = 0;
    uint32_t dim = 0;
    if (rank == 0 || !ReadDim(context->GetAttrs(), rawDim) ||
        !NormalizeDim(rawDim, rank, dim)) return ge::GRAPH_FAILED;
    const uint32_t typeBytes = TypeSize(firstDesc->GetDataType());
    if (typeBytes == 0) return ge::GRAPH_FAILED;

    ConcatTiling tiling{};
    tiling.inputCount = inputCount;
    tiling.outerElements = 1;
    uint64_t innerElements = 1;
    for (uint32_t axis = 0; axis < rank; ++axis) {
        const int64_t extent = first.GetDim(axis);
        if (extent < 0) return ge::GRAPH_FAILED;
        if (axis < dim && !CheckedMultiply(
                tiling.outerElements, static_cast<uint64_t>(extent), tiling.outerElements)) {
            return ge::GRAPH_FAILED;
        }
        if (axis > dim && !CheckedMultiply(
                innerElements, static_cast<uint64_t>(extent), innerElements)) {
            return ge::GRAPH_FAILED;
        }
    }

    uint64_t prefixElements = 0;
    for (uint32_t input = 0; input < inputCount; ++input) {
        const auto *storage = context->GetDynamicInputShape(0, input);
        if (storage == nullptr) return ge::GRAPH_FAILED;
        const gert::Shape &shape = storage->GetOriginShape();
        if (shape.GetDimNum() != rank || shape.GetDim(dim) < 0) return ge::GRAPH_FAILED;
        for (uint32_t axis = 0; axis < rank; ++axis) {
            if (axis != dim && shape.GetDim(axis) != first.GetDim(axis)) return ge::GRAPH_FAILED;
        }
        uint64_t rowElements = 0;
        if (!CheckedMultiply(
                static_cast<uint64_t>(shape.GetDim(dim)), innerElements, rowElements)) {
            return ge::GRAPH_FAILED;
        }
        uint64_t rowBytes = 0;
        uint64_t prefixBytes = 0;
        if (!CheckedMultiply(rowElements, typeBytes, rowBytes) ||
            !CheckedMultiply(prefixElements, typeBytes, prefixBytes) ||
            prefixBytes > std::numeric_limits<uint32_t>::max() ||
            prefixElements > std::numeric_limits<uint64_t>::max() - rowElements) {
            return ge::GRAPH_FAILED;
        }
        tiling.outputPrefixBytes[input] = static_cast<uint32_t>(prefixBytes);
        prefixElements += rowElements;
    }
    if (!CheckedMultiply(prefixElements, typeBytes, tiling.outputRowBytes)) {
        return ge::GRAPH_FAILED;
    }
    if (tiling.outputRowBytes > std::numeric_limits<uint32_t>::max()) {
        return ge::GRAPH_FAILED;
    }
    tiling.outputPrefixBytes[inputCount] =
        static_cast<uint32_t>(tiling.outputRowBytes);
    tiling.ubBytes = CONCAT_UB_BYTES;
    tiling.copyChunkBytes = CONCAT_COPY_CHUNK_BYTES;

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t cores = std::max<uint32_t>(platform.GetCoreNumAiv(), 1U);

    // If every input segment is an integral number of GM blocks, a task may
    // own one (outer row, input) segment independently.  This exposes
    // parallelism for dim=0 and small outer dimensions without introducing
    // MTE3 read-modify-write races at sub-32B boundaries.
    bool independentSegments = true;
    for (uint32_t input = 0; input < inputCount; ++input) {
        independentSegments = independentSegments &&
            (tiling.outputPrefixBytes[input + 1] -
                tiling.outputPrefixBytes[input]) % DMA_ALIGN_BYTES == 0;
    }
    tiling.inputGroupCount = static_cast<uint32_t>(
        CeilDiv(inputCount, CONCAT_INPUT_GROUP_SIZE));
    uint64_t inputGroupTasks = 0;
    const bool validInputGroupTasks = CheckedMultiply(
        tiling.outerElements, tiling.inputGroupCount, inputGroupTasks);
    // Dense TensorLists often contain sub-block slices.  They cannot be
    // assigned one input per core because adjacent MTE3 read-modify-write
    // operations would race on the same 32-byte block.  A group boundary is
    // nevertheless an independent ownership boundary when its output prefix
    // is block aligned.  Group 32 consecutive inputs, matching the runtime's
    // natural TensorList batching granularity, and keep every sub-block write
    // inside one group on the same AIV.
    bool independentInputGroups = validInputGroupTasks &&
        tiling.inputGroupCount > 1U &&
        (tiling.outerElements == 1U ||
            tiling.outputRowBytes % DMA_ALIGN_BYTES == 0U) &&
        // Group ownership is useful only while it reduces the maximum
        // number of serial CopyRows calls issued by one AIV. Once every AIV
        // already owns a complete output row, splitting rows into groups
        // adds task/address overhead and may increase cross-core GM pressure.
        CeilDiv(inputGroupTasks, cores) < tiling.inputGroupCount;
    for (uint32_t input = CONCAT_INPUT_GROUP_SIZE;
         input < inputCount;
         input += CONCAT_INPUT_GROUP_SIZE) {
        independentInputGroups = independentInputGroups &&
            tiling.outputPrefixBytes[input] % DMA_ALIGN_BYTES == 0U;
    }
    if (independentSegments) {
        if (!CheckedMultiply(
                tiling.outerElements, inputCount, tiling.taskCount)) {
            return ge::GRAPH_FAILED;
        }
        tiling.taskKind = static_cast<uint32_t>(
            ConcatTaskKind::ALIGNED_INPUT_SEGMENT);
    } else if (independentInputGroups) {
        tiling.taskCount = inputGroupTasks;
        tiling.taskKind = static_cast<uint32_t>(
            ConcatTaskKind::ALIGNED_INPUT_GROUP);
    } else {
        // Otherwise one core owns complete output rows. Assigning two
        // sub-32B segments in the same GM block to different cores would turn
        // logically disjoint concat slices into a lossy MTE3 update race.
        tiling.taskCount = tiling.outerElements;
        tiling.taskKind = static_cast<uint32_t>(ConcatTaskKind::OUTPUT_ROW);
    }

    uint32_t blockDim = 1;
    if (tiling.taskCount != 0 && tiling.outputRowBytes != 0) {
        const uint64_t tasksPerAlignment =
            tiling.taskKind == static_cast<uint32_t>(ConcatTaskKind::OUTPUT_ROW)
            ? DMA_ALIGN_BYTES / Gcd(DMA_ALIGN_BYTES, tiling.outputRowBytes)
            : 1U;
        const uint64_t workGroups = CeilDiv(tiling.taskCount, tasksPerAlignment);
        blockDim = static_cast<uint32_t>(std::min<uint64_t>(cores, workGroups));
        tiling.blockTasks = AlignUp(
            CeilDiv(tiling.taskCount, blockDim), tasksPerAlignment);
        // blockTasks is rounded up for ownership alignment. Recompute the
        // actual number of non-empty groups so the launch does not include
        // AIV blocks whose start is already beyond taskCount.
        blockDim = static_cast<uint32_t>(
            std::min<uint64_t>(
                blockDim,
                CeilDiv(tiling.taskCount, tiling.blockTasks)));
    } else {
        tiling.blockTasks = tiling.taskCount;
    }
    *context->GetTilingData<ConcatTiling>() = tiling;
    context->SetBlockDim(blockDim);
    context->SetTilingKey(
        tiling.taskKind == static_cast<uint32_t>(
            ConcatTaskKind::ALIGNED_INPUT_GROUP)
        ? 1
        : 0);
    context->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

static graphStatus InferShape(gert::InferShapeContext *context)
{
    const auto *node = context->GetComputeNodeInfo();
    if (node == nullptr) return GRAPH_FAILED;
    const auto *instance = node->GetInputInstanceInfo(0);
    if (instance == nullptr || instance->GetInstanceNum() == 0) return GRAPH_FAILED;
    const uint32_t count = instance->GetInstanceNum();
    const gert::Shape *first = context->GetDynamicInputShape(0, 0);
    gert::Shape *output = context->GetOutputShape(0);
    if (first == nullptr || output == nullptr || first->GetDimNum() == 0) return GRAPH_FAILED;
    int64_t rawDim = 0;
    uint32_t dim = 0;
    if (!ReadDim(context->GetAttrs(), rawDim) ||
        !NormalizeDim(rawDim, static_cast<uint32_t>(first->GetDimNum()), dim)) {
        return GRAPH_FAILED;
    }
    *output = *first;
    int64_t concatExtent = 0;
    for (uint32_t input = 0; input < count; ++input) {
        const gert::Shape *shape = context->GetDynamicInputShape(0, input);
        if (shape == nullptr || shape->GetDimNum() != first->GetDimNum()) return GRAPH_FAILED;
        for (uint32_t axis = 0; axis < first->GetDimNum(); ++axis) {
            if (axis != dim && shape->GetDim(axis) != first->GetDim(axis)) return GRAPH_FAILED;
        }
        concatExtent += shape->GetDim(dim);
    }
    output->SetDim(dim, concatExtent);
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetDynamicInputDataType(0, 0));
    return GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

class Concat : public OpDef {
public:
    explicit Concat(const char *name) : OpDef(name)
    {
        this->Input("inputs")
            .ParamType(DYNAMIC)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT32, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("output")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT32, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("dim").AttrType(OPTIONAL).Int(0);
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc).AddConfig("ascend910b");
    }
};

OP_ADD(Concat);

}  // namespace ops
