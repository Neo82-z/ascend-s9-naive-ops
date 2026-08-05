#include <algorithm>
#include <cstdint>

#include "greater_tiling.h"
#include "register/op_def_registry.h"

namespace {

constexpr uint32_t FIRST_VERSION_BLOCK_DIM = 1;
constexpr uint32_t VECTOR_BYTES = 256;
constexpr uint32_t DATA_COPY_ALIGN_BYTES = 32;
constexpr uint32_t MAX_INPUT_TILE_BYTES = 16 * 1024;
constexpr uint64_t GENERAL_TILING_KEY = 0;
constexpr uint64_t ALIGNED_ONE_TILE_TILING_KEY = 1;

bool ShapesEqual(const gert::Shape &lhs, const gert::Shape &rhs)
{
    if (lhs.GetDimNum() != rhs.GetDimNum()) {
        return false;
    }
    for (size_t i = 0; i < lhs.GetDimNum(); ++i) {
        if (lhs.GetDim(i) != rhs.GetDim(i)) {
            return false;
        }
    }
    return true;
}

uint32_t TypeSize(ge::DataType dataType)
{
    if (dataType == ge::DT_FLOAT16) {
        return sizeof(uint16_t);
    }
    if (dataType == ge::DT_FLOAT) {
        return sizeof(float);
    }
    return 0;
}

uint64_t AlignUp(uint64_t value, uint64_t alignment)
{
    return (value + alignment - 1U) / alignment * alignment;
}

}  // namespace

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::Shape &selfShape = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape &otherShape = context->GetInputShape(1)->GetOriginShape();
    if (!ShapesEqual(selfShape, otherShape)) {
        // The first correctness milestone intentionally has no broadcast path.
        return ge::GRAPH_FAILED;
    }

    const ge::DataType selfType = context->GetInputDesc(0)->GetDataType();
    const ge::DataType otherType = context->GetInputDesc(1)->GetDataType();
    if (selfType != otherType) {
        return ge::GRAPH_FAILED;
    }

    const uint32_t typeSize = TypeSize(selfType);
    if (typeSize == 0) {
        return ge::GRAPH_FAILED;
    }

    const int64_t shapeSize = selfShape.GetShapeSize();
    if (shapeSize <= 0) {
        return ge::GRAPH_FAILED;
    }

    const uint64_t totalLength = static_cast<uint64_t>(shapeSize);
    const uint32_t vectorElements = VECTOR_BYTES / typeSize;
    const uint32_t maxTileElements = MAX_INPUT_TILE_BYTES / typeSize;
    const uint64_t logicalTileLength = std::min<uint64_t>(totalLength, maxTileElements);
    const uint32_t tileLength = static_cast<uint32_t>(
        AlignUp(logicalTileLength, vectorElements));

    GreaterTilingData *tiling = context->GetTilingData<GreaterTilingData>();
    tiling->totalLength = totalLength;
    tiling->tileLength = tileLength;

    const bool inputBytesAligned =
        totalLength * typeSize % DATA_COPY_ALIGN_BYTES == 0;
    const bool outputBytesAligned =
        totalLength % DATA_COPY_ALIGN_BYTES == 0;
    const bool useAlignedOneTile =
        totalLength == tileLength && inputBytesAligned && outputBytesAligned;

    context->SetTilingKey(
        useAlignedOneTile ? ALIGNED_ONE_TILE_TILING_KEY : GENERAL_TILING_KEY);
    context->SetBlockDim(FIRST_VERSION_BLOCK_DIM);
    size_t *workspaceSizes = context->GetWorkspaceSizes(1);
    workspaceSizes[0] = 0;
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *selfShape = context->GetInputShape(0);
    const gert::Shape *otherShape = context->GetInputShape(1);
    gert::Shape *outputShape = context->GetOutputShape(0);

    const size_t selfRank = selfShape->GetDimNum();
    const size_t otherRank = otherShape->GetDimNum();
    const size_t outputRank = std::max(selfRank, otherRank);
    outputShape->SetDimNum(outputRank);

    for (size_t outputIndex = 0; outputIndex < outputRank; ++outputIndex) {
        const int64_t selfIndex = static_cast<int64_t>(outputIndex)
            - static_cast<int64_t>(outputRank - selfRank);
        const int64_t otherIndex = static_cast<int64_t>(outputIndex)
            - static_cast<int64_t>(outputRank - otherRank);
        const int64_t selfDim = selfIndex < 0 ? 1 : selfShape->GetDim(selfIndex);
        const int64_t otherDim = otherIndex < 0 ? 1 : otherShape->GetDim(otherIndex);

        if (selfDim != otherDim && selfDim != 1 && otherDim != 1) {
            return GRAPH_FAILED;
        }
        outputShape->SetDim(outputIndex, std::max(selfDim, otherDim));
    }
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    if (context->GetInputDataType(0) != context->GetInputDataType(1)) {
        return GRAPH_FAILED;
    }
    context->SetOutputDataType(0, ge::DT_BOOL);
    return GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

class Greater : public OpDef {
public:
    explicit Greater(const char *name) : OpDef(name)
    {
        this->Input("self")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("other")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("output")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BOOL, ge::DT_BOOL})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};

OP_ADD(Greater);

}  // namespace ops
