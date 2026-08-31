#include <algorithm>
#include <cstdint>
#include <limits>

#include "index_add_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {

bool CheckedMultiply(uint64_t lhs, uint64_t rhs, uint64_t &result)
{
    if (lhs != 0 && rhs > std::numeric_limits<uint64_t>::max() / lhs) return false;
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
        case ge::DT_FLOAT16:
        case ge::DT_BF16: return 2;
        case ge::DT_FLOAT:
        case ge::DT_INT32: return 4;
        default: return 0;
    }
}

bool ReadDim(const gert::RuntimeAttrs *attrs, uint32_t rank, uint32_t &dim)
{
    if (attrs == nullptr || rank == 0) return false;
    const int64_t *value = attrs->GetInt(0);
    if (value == nullptr) return false;
    int64_t normalized = *value;
    if (normalized < 0) normalized += rank;
    if (normalized < 0 || normalized >= static_cast<int64_t>(rank)) return false;
    dim = static_cast<uint32_t>(normalized);
    return true;
}

bool BuildTiling(
    const gert::Shape &self,
    const gert::Shape &index,
    const gert::Shape &source,
    const gert::RuntimeAttrs *attrs,
    IndexAddTiling &tiling)
{
    const uint32_t rank = static_cast<uint32_t>(self.GetDimNum());
    uint32_t dim = 0;
    if (!ReadDim(attrs, rank, dim) || index.GetDimNum() != 1 ||
        source.GetDimNum() != rank) return false;
    tiling = IndexAddTiling{};
    tiling.outerElements = 1;
    tiling.innerElements = 1;
    tiling.axisElements = static_cast<uint64_t>(self.GetDim(dim));
    tiling.indexElements = static_cast<uint64_t>(index.GetDim(0));
    if (source.GetDim(dim) != index.GetDim(0)) return false;
    for (uint32_t axis = 0; axis < rank; ++axis) {
        if (self.GetDim(axis) < 0 || source.GetDim(axis) < 0) return false;
        if (axis != dim && self.GetDim(axis) != source.GetDim(axis)) return false;
        if (axis < dim && !CheckedMultiply(
                tiling.outerElements, static_cast<uint64_t>(self.GetDim(axis)), tiling.outerElements)) {
            return false;
        }
        if (axis > dim && !CheckedMultiply(
                tiling.innerElements, static_cast<uint64_t>(self.GetDim(axis)), tiling.innerElements)) {
            return false;
        }
    }
    return CheckedMultiply(tiling.outerElements, tiling.axisElements, tiling.sliceCount);
}

}  // namespace

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const auto *self = context->GetInputShape(0);
    const auto *index = context->GetInputShape(1);
    const auto *source = context->GetInputShape(2);
    if (self == nullptr || index == nullptr || source == nullptr) return ge::GRAPH_FAILED;
    IndexAddTiling tiling{};
    if (!BuildTiling(
            self->GetOriginShape(), index->GetOriginShape(), source->GetOriginShape(),
            context->GetAttrs(), tiling)) return ge::GRAPH_FAILED;
    const auto *selfDesc = context->GetInputDesc(0);
    if (selfDesc == nullptr) return ge::GRAPH_FAILED;
    const uint32_t typeBytes = TypeSize(selfDesc->GetDataType());
    if (typeBytes == 0) return ge::GRAPH_FAILED;
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t cores = std::max<uint32_t>(platform.GetCoreNumAiv(), 1U);
    uint32_t blockDim = 1;
    if (tiling.outerElements != 0 && tiling.sliceCount != 0) {
        uint64_t slabElements = 0;
        if (!CheckedMultiply(
                tiling.axisElements, tiling.innerElements, slabElements)) {
            return ge::GRAPH_FAILED;
        }
        const uint64_t slabBytes = slabElements * typeBytes;
        const uint64_t outersPerAlignment = slabBytes == 0
            ? tiling.outerElements
            : 32U / Gcd(32U, slabBytes);
        const uint64_t workGroups = CeilDiv(
            tiling.outerElements, outersPerAlignment);
        blockDim = static_cast<uint32_t>(std::min<uint64_t>(cores, workGroups));
        tiling.blockOuterElements = AlignUp(
            CeilDiv(tiling.outerElements, blockDim), outersPerAlignment);
    }
    *context->GetTilingData<IndexAddTiling>() = tiling;
    context->SetBlockDim(blockDim);
    context->SetTilingKey(0);
    context->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *self = context->GetInputShape(0);
    gert::Shape *output = context->GetOutputShape(0);
    if (self == nullptr || output == nullptr) return GRAPH_FAILED;
    *output = *self;
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

class IndexAdd : public OpDef {
public:
    explicit IndexAdd(const char *name) : OpDef(name)
    {
        const std::initializer_list<ge::DataType> values{
            ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_INT32, ge::DT_INT8};
        const std::initializer_list<ge::Format> formats{
            ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};
        this->Input("self").ParamType(REQUIRED).DataType(values).Format(formats);
        this->Input("index")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32})
            .Format(formats);
        this->Input("source").ParamType(REQUIRED).DataType(values).Format(formats);
        this->Output("output").ParamType(REQUIRED).DataType(values).Format(formats);
        this->Attr("dim").AttrType(OPTIONAL).Int(0);
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc).AddConfig("ascend910b");
    }
};

OP_ADD(IndexAdd);

}  // namespace ops
