#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "transpose_tiling.h"

namespace {

bool CheckedMultiply(uint64_t lhs, uint64_t rhs, uint64_t &result)
{
    if (lhs != 0 && rhs > std::numeric_limits<uint64_t>::max() / lhs) return false;
    result = lhs * rhs;
    return true;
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

bool NormalizePermutation(
    const gert::RuntimeAttrs *attrs,
    uint32_t rank,
    std::vector<uint32_t> &permutation)
{
    if (attrs == nullptr) return false;
    const auto *dims = attrs->GetListInt(0);
    if (dims == nullptr || dims->GetSize() != rank) return false;
    permutation.assign(rank, 0);
    uint32_t seen = 0;
    for (uint32_t i = 0; i < rank; ++i) {
        int64_t axis = dims->GetData()[i];
        if (axis < 0) axis += rank;
        if (axis < 0 || axis >= static_cast<int64_t>(rank)) return false;
        const uint32_t normalized = static_cast<uint32_t>(axis);
        if ((seen & (1U << normalized)) != 0) return false;
        seen |= 1U << normalized;
        permutation[i] = normalized;
    }
    return true;
}

bool BuildTiling(
    const gert::Shape &input,
    const gert::RuntimeAttrs *attrs,
    TransposeTiling &tiling,
    bool &identity)
{
    const uint32_t rank = static_cast<uint32_t>(input.GetDimNum());
    if (rank > TRANSPOSE_MAX_RANK) return false;
    std::vector<uint32_t> permutation;
    if (!NormalizePermutation(attrs, rank, permutation)) return false;
    uint64_t inputShape[TRANSPOSE_MAX_RANK]{};
    uint64_t inputStride[TRANSPOSE_MAX_RANK]{};
    tiling = TransposeTiling{};
    tiling.rank = rank;
    tiling.totalElements = 1;
    identity = true;
    for (uint32_t i = 0; i < rank; ++i) {
        const int64_t extent = input.GetDim(i);
        if (extent < 0) return false;
        inputShape[i] = static_cast<uint64_t>(extent);
        if (!CheckedMultiply(tiling.totalElements, inputShape[i], tiling.totalElements)) return false;
        identity = identity && permutation[i] == i;
    }
    uint64_t stride = 1;
    for (int32_t i = static_cast<int32_t>(rank) - 1; i >= 0; --i) {
        inputStride[i] = stride;
        stride *= inputShape[i];
    }
    for (uint32_t outputAxis = 0; outputAxis < rank; ++outputAxis) {
        const uint32_t inputAxis = permutation[outputAxis];
        tiling.outputShape[outputAxis] = inputShape[inputAxis];
        tiling.inputStrideForOutputAxis[outputAxis] = inputStride[inputAxis];
    }
    tiling.tileElements = 4096;
    return true;
}

}  // namespace

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const auto *storage = context->GetInputShape(0);
    if (storage == nullptr) return ge::GRAPH_FAILED;
    TransposeTiling tiling{};
    bool identity = false;
    if (!BuildTiling(storage->GetOriginShape(), context->GetAttrs(), tiling, identity)) {
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t cores = std::max<uint32_t>(platform.GetCoreNumAiv(), 1U);
    const auto *inputDesc = context->GetInputDesc(0);
    if (inputDesc == nullptr) return ge::GRAPH_FAILED;
    const uint32_t typeBytes = TypeSize(inputDesc->GetDataType());
    if (typeBytes == 0) return ge::GRAPH_FAILED;
    uint32_t blockDim = 1;
    if (tiling.totalElements != 0) {
        const uint64_t alignmentElements = 32U / typeBytes;
        const uint64_t workGroups = CeilDiv(tiling.totalElements, alignmentElements);
        blockDim = static_cast<uint32_t>(std::min<uint64_t>(cores, workGroups));
        tiling.blockElements = AlignUp(
            CeilDiv(tiling.totalElements, blockDim), alignmentElements);
    }
    *context->GetTilingData<TransposeTiling>() = tiling;
    context->SetBlockDim(blockDim);
    context->SetTilingKey(identity ? 0 : 1);
    context->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *input = context->GetInputShape(0);
    gert::Shape *output = context->GetOutputShape(0);
    if (input == nullptr || output == nullptr) return GRAPH_FAILED;
    std::vector<uint32_t> permutation;
    const uint32_t rank = static_cast<uint32_t>(input->GetDimNum());
    if (rank > TRANSPOSE_MAX_RANK ||
        !NormalizePermutation(context->GetAttrs(), rank, permutation)) return GRAPH_FAILED;
    output->SetDimNum(rank);
    for (uint32_t i = 0; i < rank; ++i) output->SetDim(i, input->GetDim(permutation[i]));
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

class Transpose : public OpDef {
public:
    explicit Transpose(const char *name) : OpDef(name)
    {
        this->Input("input")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT32, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("output")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT32, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("dims").AttrType(REQUIRED).ListInt();
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc).AddConfig("ascend910b");
    }
};

OP_ADD(Transpose);

}  // namespace ops
