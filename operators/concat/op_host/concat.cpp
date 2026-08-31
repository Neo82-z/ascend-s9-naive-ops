#include <algorithm>
#include <cstdint>
#include <limits>

#include "concat_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {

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
        tiling.inputRowBytes[input] = rowElements * typeBytes;
        tiling.outputPrefixBytes[input] = prefixElements * typeBytes;
        prefixElements += rowElements;
    }
    tiling.outputRowBytes = prefixElements * typeBytes;
    // One core owns a complete output row.  Assigning (row, input) pairs to
    // different cores lets two sub-32B segments update the same GM block and
    // turns a logically disjoint concat into an MTE3 write race.
    tiling.taskCount = tiling.outerElements;
    tiling.tileBytes = 16 * 1024;

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t cores = std::max<uint32_t>(platform.GetCoreNumAiv(), 1U);
    uint32_t blockDim = 1;
    if (tiling.taskCount != 0 && tiling.outputRowBytes != 0) {
        const uint64_t rowsPerAlignment =
            32U / Gcd(32U, tiling.outputRowBytes);
        const uint64_t workGroups = CeilDiv(tiling.taskCount, rowsPerAlignment);
        blockDim = static_cast<uint32_t>(std::min<uint64_t>(cores, workGroups));
        tiling.blockRows = AlignUp(
            CeilDiv(tiling.taskCount, blockDim), rowsPerAlignment);
    } else {
        tiling.blockRows = tiling.taskCount;
    }
    *context->GetTilingData<ConcatTiling>() = tiling;
    context->SetBlockDim(blockDim);
    context->SetTilingKey(0);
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
