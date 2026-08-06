#include <algorithm>
#include <cstdint>
#include <limits>

#include "greater_tiling.h"
#include "register/op_def_registry.h"

namespace {

constexpr uint32_t FIRST_VERSION_BLOCK_DIM = 1;
constexpr uint32_t VECTOR_BYTES = 256;
constexpr uint32_t DATA_COPY_ALIGN_BYTES = 32;
constexpr uint32_t MAX_INPUT_TILE_BYTES = 16 * 1024;
constexpr uint64_t GENERAL_TILING_KEY = 0;
constexpr uint64_t ALIGNED_ONE_TILE_TILING_KEY = 1;
constexpr uint64_t SELF_SCALAR_BROADCAST_TILING_KEY = 2;
constexpr uint64_t OTHER_SCALAR_BROADCAST_TILING_KEY = 3;
constexpr uint64_t GENERAL_BROADCAST_TILING_KEY = 4;
constexpr uint64_t SELF_FLAT_REPEAT_TILING_KEY = 5;
constexpr uint64_t OTHER_FLAT_REPEAT_TILING_KEY = 6;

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
    switch (dataType) {
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
            return sizeof(uint16_t);
        case ge::DT_FLOAT:
            return sizeof(float);
        case ge::DT_INT32:
            return sizeof(int32_t);
        case ge::DT_INT8:
            return sizeof(int8_t);
        default:
            return 0;
    }
}

uint64_t AlignUp(uint64_t value, uint64_t alignment)
{
    return (value + alignment - 1U) / alignment * alignment;
}

bool MultiplyWithoutOverflow(uint64_t lhs, uint64_t rhs, uint64_t &result)
{
    if (lhs != 0 && rhs > std::numeric_limits<uint64_t>::max() / lhs) {
        return false;
    }
    result = lhs * rhs;
    return true;
}

bool GetShapeLength(const gert::Shape &shape, uint64_t &length)
{
    bool hasZero = false;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        const int64_t dim = shape.GetDim(i);
        if (dim < 0) {
            return false;
        }
        if (dim == 0) {
            hasZero = true;
        }
    }
    if (hasZero) {
        length = 0;
        return true;
    }

    length = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        if (!MultiplyWithoutOverflow(
                length,
                static_cast<uint64_t>(shape.GetDim(i)),
                length)) {
            return false;
        }
    }
    return true;
}

bool GetBroadcastDimension(int64_t selfDim, int64_t otherDim, int64_t &outputDim)
{
    if (selfDim < 0 || otherDim < 0) {
        return false;
    }
    if (selfDim == otherDim) {
        outputDim = selfDim;
        return true;
    }
    if (selfDim == 1) {
        outputDim = otherDim;
        return true;
    }
    if (otherDim == 1) {
        outputDim = selfDim;
        return true;
    }
    return false;
}

bool GetContiguousStrides(
    const gert::Shape &shape,
    uint64_t strides[GREATER_MAX_DIMS])
{
    uint64_t stride = 1;
    for (size_t i = shape.GetDimNum(); i > 0; --i) {
        const size_t index = i - 1;
        const int64_t dim = shape.GetDim(index);
        if (dim < 0) {
            return false;
        }
        strides[index] = stride;
        if (!MultiplyWithoutOverflow(
                stride, static_cast<uint64_t>(dim), stride)) {
            return false;
        }
    }
    return true;
}

bool BuildBroadcastMetadata(
    const gert::Shape &selfShape,
    const gert::Shape &otherShape,
    GreaterTilingData &tiling)
{
    const size_t selfRank = selfShape.GetDimNum();
    const size_t otherRank = otherShape.GetDimNum();
    const size_t outputRank = std::max(selfRank, otherRank);
    if (selfRank > GREATER_MAX_DIMS || otherRank > GREATER_MAX_DIMS ||
        outputRank > GREATER_MAX_DIMS) {
        return false;
    }

    if (!GetShapeLength(selfShape, tiling.selfLength) ||
        !GetShapeLength(otherShape, tiling.otherLength)) {
        return false;
    }

    uint64_t selfContiguousStride[GREATER_MAX_DIMS] = {};
    uint64_t otherContiguousStride[GREATER_MAX_DIMS] = {};
    if ((tiling.selfLength != 0 &&
         !GetContiguousStrides(selfShape, selfContiguousStride)) ||
        (tiling.otherLength != 0 &&
         !GetContiguousStrides(otherShape, otherContiguousStride))) {
        return false;
    }

    tiling.rank = static_cast<uint32_t>(outputRank);
    tiling.totalLength = 1;
    for (uint32_t i = 0; i < GREATER_MAX_DIMS; ++i) {
        tiling.outputShape[i] = 1;
        tiling.selfStride[i] = 0;
        tiling.otherStride[i] = 0;
    }

    for (size_t outputIndex = 0; outputIndex < outputRank; ++outputIndex) {
        const int64_t selfIndex = static_cast<int64_t>(outputIndex)
            - static_cast<int64_t>(outputRank - selfRank);
        const int64_t otherIndex = static_cast<int64_t>(outputIndex)
            - static_cast<int64_t>(outputRank - otherRank);
        const int64_t selfDim = selfIndex < 0 ? 1 : selfShape.GetDim(selfIndex);
        const int64_t otherDim = otherIndex < 0 ? 1 : otherShape.GetDim(otherIndex);
        int64_t outputDim = 0;
        if (!GetBroadcastDimension(selfDim, otherDim, outputDim)) {
            return false;
        }

        tiling.outputShape[outputIndex] = static_cast<uint64_t>(outputDim);
        if (selfIndex >= 0 && selfDim == outputDim) {
            tiling.selfStride[outputIndex] = selfContiguousStride[selfIndex];
        }
        if (otherIndex >= 0 && otherDim == outputDim) {
            tiling.otherStride[outputIndex] = otherContiguousStride[otherIndex];
        }
        if (!MultiplyWithoutOverflow(
                tiling.totalLength,
                static_cast<uint64_t>(outputDim),
                tiling.totalLength)) {
            return false;
        }
    }
    return true;
}

bool IsFlatRepeatPattern(
    uint64_t inputLength,
    const GreaterTilingData &tiling,
    const uint64_t inputStride[GREATER_MAX_DIMS])
{
    if (inputLength <= 1 || inputLength >= tiling.totalLength) {
        return false;
    }

    uint64_t expectedStride = 1;
    bool sawBroadcastDimension = false;
    for (uint32_t dimension = tiling.rank; dimension > 0; --dimension) {
        const uint32_t index = dimension - 1;
        if (tiling.outputShape[index] <= 1) {
            continue;
        }
        if (inputStride[index] == 0) {
            sawBroadcastDimension = true;
            continue;
        }
        if (sawBroadcastDimension || inputStride[index] != expectedStride) {
            return false;
        }
        if (!MultiplyWithoutOverflow(
                expectedStride,
                tiling.outputShape[index],
                expectedStride)) {
            return false;
        }
    }
    return sawBroadcastDimension && expectedStride == inputLength;
}

}  // namespace

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::Shape &selfShape = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape &otherShape = context->GetInputShape(1)->GetOriginShape();

    const ge::DataType selfType = context->GetInputDesc(0)->GetDataType();
    const ge::DataType otherType = context->GetInputDesc(1)->GetDataType();
    if (selfType != otherType) {
        return ge::GRAPH_FAILED;
    }

    const uint32_t typeSize = TypeSize(selfType);
    if (typeSize == 0) {
        return ge::GRAPH_FAILED;
    }

    GreaterTilingData *tiling = context->GetTilingData<GreaterTilingData>();
    if (!BuildBroadcastMetadata(selfShape, otherShape, *tiling)) {
        return ge::GRAPH_FAILED;
    }

    const uint64_t totalLength = tiling->totalLength;
    const bool shapesEqual = ShapesEqual(selfShape, otherShape);

    // Empty tensors still need successful shape/tiling inference, but the
    // kernel entry returns before touching GM or allocating UB buffers.
    if (totalLength == 0) {
        tiling->tileLength = 0;
        context->SetTilingKey(
            shapesEqual ? GENERAL_TILING_KEY : GENERAL_BROADCAST_TILING_KEY);
        context->SetBlockDim(FIRST_VERSION_BLOCK_DIM);
        size_t *workspaceSizes = context->GetWorkspaceSizes(1);
        workspaceSizes[0] = 0;
        return ge::GRAPH_SUCCESS;
    }

    const uint32_t vectorElements = VECTOR_BYTES / typeSize;
    const uint32_t maxTileElements = MAX_INPUT_TILE_BYTES / typeSize;
    const uint64_t logicalTileLength = std::min<uint64_t>(totalLength, maxTileElements);
    const uint32_t tileLength = static_cast<uint32_t>(
        AlignUp(logicalTileLength, vectorElements));

    tiling->tileLength = tileLength;

    const bool inputBytesAligned =
        totalLength % (DATA_COPY_ALIGN_BYTES / typeSize) == 0;
    const bool outputBytesAligned =
        totalLength % DATA_COPY_ALIGN_BYTES == 0;
    const bool useAlignedOneTile = shapesEqual &&
        totalLength == tileLength && inputBytesAligned && outputBytesAligned;

    uint64_t tilingKey = GENERAL_BROADCAST_TILING_KEY;
    if (shapesEqual) {
        tilingKey = useAlignedOneTile
            ? ALIGNED_ONE_TILE_TILING_KEY
            : GENERAL_TILING_KEY;
    } else if (tiling->selfLength == 1) {
        tilingKey = SELF_SCALAR_BROADCAST_TILING_KEY;
    } else if (tiling->otherLength == 1) {
        tilingKey = OTHER_SCALAR_BROADCAST_TILING_KEY;
    } else if (tiling->otherLength == totalLength &&
               tiling->selfLength % (DATA_COPY_ALIGN_BYTES / typeSize) == 0 &&
               IsFlatRepeatPattern(
                   tiling->selfLength, *tiling, tiling->selfStride)) {
        tilingKey = SELF_FLAT_REPEAT_TILING_KEY;
    } else if (tiling->selfLength == totalLength &&
               tiling->otherLength % (DATA_COPY_ALIGN_BYTES / typeSize) == 0 &&
               IsFlatRepeatPattern(
                   tiling->otherLength, *tiling, tiling->otherStride)) {
        tilingKey = OTHER_FLAT_REPEAT_TILING_KEY;
    }

    context->SetTilingKey(tilingKey);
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
    if (outputRank > GREATER_MAX_DIMS) {
        return GRAPH_FAILED;
    }
    outputShape->SetDimNum(outputRank);

    for (size_t outputIndex = 0; outputIndex < outputRank; ++outputIndex) {
        const int64_t selfIndex = static_cast<int64_t>(outputIndex)
            - static_cast<int64_t>(outputRank - selfRank);
        const int64_t otherIndex = static_cast<int64_t>(outputIndex)
            - static_cast<int64_t>(outputRank - otherRank);
        const int64_t selfDim = selfIndex < 0 ? 1 : selfShape->GetDim(selfIndex);
        const int64_t otherDim = otherIndex < 0 ? 1 : otherShape->GetDim(otherIndex);

        int64_t outputDim = 0;
        if (!GetBroadcastDimension(selfDim, otherDim, outputDim)) {
            return GRAPH_FAILED;
        }
        outputShape->SetDim(outputIndex, outputDim);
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
            .DataType({
                ge::DT_FLOAT16,
                ge::DT_FLOAT,
                ge::DT_BF16,
                ge::DT_INT32,
                ge::DT_INT8})
            .Format({
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_ND});
        this->Input("other")
            .ParamType(REQUIRED)
            .DataType({
                ge::DT_FLOAT16,
                ge::DT_FLOAT,
                ge::DT_BF16,
                ge::DT_INT32,
                ge::DT_INT8})
            .Format({
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_ND});
        this->Output("output")
            .ParamType(REQUIRED)
            .DataType({
                ge::DT_BOOL,
                ge::DT_BOOL,
                ge::DT_BOOL,
                ge::DT_BOOL,
                ge::DT_BOOL})
            .Format({
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_ND,
                ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};

OP_ADD(Greater);

}  // namespace ops
