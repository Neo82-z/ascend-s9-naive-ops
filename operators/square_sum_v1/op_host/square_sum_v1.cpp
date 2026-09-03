#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include "register/op_def_registry.h"
#include "square_sum_v1_tiling.h"
#include "tiling/platform/platform_ascendc.h"

namespace {

constexpr uint32_t FALLBACK_BLOCK_DIM = 1;
constexpr uint32_t UB_ALIGN_BYTES = 32;
constexpr uint32_t INPUT_ALIGN_ELEMENTS = 16;
constexpr uint32_t TARGET_TILE_INNER_ELEMENTS = 1024;
constexpr uint32_t TARGET_TILE_REDUCE_ELEMENTS = 8;
constexpr uint32_t TARGET_LAST_AXIS_ROWS = 32;
constexpr uint32_t TARGET_LAST_AXIS_REDUCE_ELEMENTS = 4096;
constexpr uint64_t RESERVED_UB_BYTES = 8 * 1024;

struct ReductionLayout {
    SquareSumV1Tiling tiling{};
    SquareSumV1Key key = SquareSumV1Key::CONTIGUOUS_AXES;
};

bool CheckedMultiply(uint64_t lhs, uint64_t rhs, uint64_t &result)
{
    if (lhs != 0 && rhs > std::numeric_limits<uint64_t>::max() / lhs) {
        return false;
    }
    result = lhs * rhs;
    return true;
}

bool ShapeElements(const gert::Shape &shape, uint64_t &elements)
{
    elements = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        const int64_t dim = shape.GetDim(i);
        if (dim < 0 || !CheckedMultiply(elements, static_cast<uint64_t>(dim), elements)) {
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
        default:
            return 0;
    }
}

uint64_t AlignUp(uint64_t value, uint64_t alignment)
{
    return (value + alignment - 1U) / alignment * alignment;
}

bool NormalizeAxes(
    const gert::RuntimeAttrs *attrs,
    uint32_t rank,
    std::vector<uint32_t> &axes)
{
    if (attrs == nullptr) {
        return false;
    }
    const auto *axisAttr = attrs->GetListInt(0);
    if (axisAttr == nullptr) {
        return false;
    }

    axes.clear();
    if (axisAttr->GetSize() == 0) {
        // PyTorch ReduceOps treats an explicitly empty dim list as all axes.
        // A scalar has no stored axes, so its normalized list remains empty.
        axes.resize(rank);
        for (uint32_t axis = 0; axis < rank; ++axis) {
            axes[axis] = axis;
        }
        return true;
    }

    // A scalar has no stored dimension, but PyTorch accepts dim=0 and dim=-1
    // as aliases for its only logical value. Both produce the same scalar
    // SquareSumV1 result, so no synthetic axis is needed in the Device ABI.
    if (rank == 0) {
        if (axisAttr->GetSize() != 1) {
            return false;
        }
        const int64_t axis = axisAttr->GetData()[0];
        return axis == 0 || axis == -1;
    }

    for (size_t i = 0; i < axisAttr->GetSize(); ++i) {
        int64_t axis = axisAttr->GetData()[i];
        if (axis < 0) {
            axis += rank;
        }
        if (axis < 0 || axis >= static_cast<int64_t>(rank)) {
            return false;
        }
        axes.push_back(static_cast<uint32_t>(axis));
    }
    std::sort(axes.begin(), axes.end());
    return std::adjacent_find(axes.begin(), axes.end()) == axes.end();
}

bool GetKeepDims(const gert::RuntimeAttrs *attrs, bool &keepDims)
{
    if (attrs == nullptr) {
        return false;
    }
    const bool *keepDimsAttr = attrs->GetBool(1);
    if (keepDimsAttr == nullptr) {
        return false;
    }
    keepDims = *keepDimsAttr;
    return true;
}

bool BuildReductionLayout(
    const gert::Shape &inputShape,
    const gert::RuntimeAttrs *attrs,
    ReductionLayout &layout)
{
    const size_t rank = inputShape.GetDimNum();
    if (rank > SQUARE_SUM_V1_MAX_RANK) {
        return false;
    }

    std::vector<uint32_t> axes;
    bool keepDims = false;
    if (!NormalizeAxes(attrs, static_cast<uint32_t>(rank), axes) ||
        !GetKeepDims(attrs, keepDims)) {
        return false;
    }

    layout = ReductionLayout{};
    SquareSumV1Tiling &tiling = layout.tiling;
    tiling.rank = static_cast<uint32_t>(rank);
    tiling.keepDims = keepDims ? 1U : 0U;
    for (size_t i = 0; i < rank; ++i) {
        const int64_t dim = inputShape.GetDim(i);
        if (dim < 0) {
            return false;
        }
        tiling.inputShape[i] = static_cast<uint64_t>(dim);
    }
    for (uint32_t axis : axes) {
        tiling.axisMask |= 1U << axis;
    }
    if (!ShapeElements(inputShape, tiling.inputElements)) {
        return false;
    }

    tiling.outputElements = 1;
    for (size_t i = 0; i < rank; ++i) {
        const bool reduced = (tiling.axisMask & (1U << i)) != 0;
        const uint64_t outputDim = reduced && keepDims ? 1 : tiling.inputShape[i];
        if (!reduced || keepDims) {
            if (!CheckedMultiply(tiling.outputElements, outputDim, tiling.outputElements)) {
                return false;
            }
        }
    }

    // A rank-0 scalar has no stored axis even though dim=[] reduces its only
    // logical value. Its collapsed representation is therefore [1, 1, 1].
    if (axes.empty()) {
        tiling.outerElements = 1;
        tiling.reduceElements = 1;
        tiling.innerElements = 1;
        tiling.prefixReduceElements = 1;
        layout.key = SquareSumV1Key::LAST_AXIS_ROWS;
        return true;
    }

    const bool contiguousAxes = axes.back() - axes.front() + 1 == axes.size();
    if (!contiguousAxes) {
        // Lower arbitrary axes around their final contiguous reduction run:
        //
        //   [mixed prefix axes, contiguous reduced run, surviving inner]
        //
        // Device decodes one prefix output coordinate, advances the reduced
        // prefix with additions, and sends every [run, inner] rectangle to
        // Vector ReduceSum. It never performs div/mod per input element.
        uint32_t runFirst = axes.back();
        while (runFirst > 0 &&
               (tiling.axisMask & (1U << (runFirst - 1U))) != 0) {
            --runFirst;
        }
        tiling.groupedRunFirst = runFirst;
        tiling.outerElements = 1;
        tiling.prefixReduceElements = 1;
        tiling.reduceElements = 1;
        tiling.innerElements = 1;
        for (uint32_t axis = 0; axis < runFirst; ++axis) {
            uint64_t &product =
                (tiling.axisMask & (1U << axis)) != 0
                ? tiling.prefixReduceElements
                : tiling.outerElements;
            if (!CheckedMultiply(product, tiling.inputShape[axis], product)) {
                return false;
            }
        }
        for (uint32_t axis = runFirst; axis <= axes.back(); ++axis) {
            if (!CheckedMultiply(
                    tiling.reduceElements,
                    tiling.inputShape[axis],
                    tiling.reduceElements)) {
                return false;
            }
        }
        for (uint32_t axis = axes.back() + 1U; axis < rank; ++axis) {
            if (!CheckedMultiply(
                    tiling.innerElements,
                    tiling.inputShape[axis],
                    tiling.innerElements)) {
                return false;
            }
        }
        layout.key = SquareSumV1Key::GENERAL_AXES;
        return true;
    }

    tiling.outerElements = 1;
    tiling.prefixReduceElements = 1;
    tiling.reduceElements = 1;
    tiling.innerElements = 1;
    for (uint32_t axis = 0; axis < axes.front(); ++axis) {
        if (!CheckedMultiply(
                tiling.outerElements, tiling.inputShape[axis], tiling.outerElements)) {
            return false;
        }
    }
    for (uint32_t axis = axes.back() + 1; axis < rank; ++axis) {
        if (!CheckedMultiply(
                tiling.innerElements, tiling.inputShape[axis], tiling.innerElements)) {
            return false;
        }
    }
    for (uint32_t axis = axes.front(); axis <= axes.back(); ++axis) {
        if (!CheckedMultiply(
                tiling.reduceElements,
                tiling.inputShape[axis],
                tiling.reduceElements)) {
            return false;
        }
    }
    tiling.groupedRunFirst = axes.front();
    layout.key = tiling.innerElements == 1
        ? SquareSumV1Key::LAST_AXIS_ROWS
        : SquareSumV1Key::CONTIGUOUS_AXES;
    return true;
}

uint64_t EstimateTileUbBytes(
    uint32_t inputTypeBytes,
    uint32_t tileInnerElements,
    uint32_t tileReduceElements)
{
    const uint64_t tileElements =
        static_cast<uint64_t>(tileInnerElements) * tileReduceElements;
    // FP32 reuses its VECIN allocation as the square/reduce source. FP16 and
    // BF16 need one additional FP32 tile for the cast. Both paths also own
    // one FP32 partial, one FP32 accumulator and one typed VECOUT tile.
    const uint64_t inputBytes = tileElements * inputTypeBytes;
    const uint64_t castBytes = inputTypeBytes == sizeof(float)
        ? 0
        : tileElements * sizeof(float);
    const uint64_t vectorBytes =
        static_cast<uint64_t>(tileInnerElements) * sizeof(float) * 2U;
    const uint64_t outputBytes =
        static_cast<uint64_t>(tileInnerElements) * inputTypeBytes;
    return inputBytes + castBytes + vectorBytes + outputBytes;
}

uint64_t EstimateLastAxisUbBytes(
    uint32_t inputTypeBytes,
    uint32_t tileRows,
    uint32_t tileReduceElements)
{
    const uint32_t inputAlignElements = UB_ALIGN_BYTES / inputTypeBytes;
    const uint64_t paddedReduce = AlignUp(
        tileReduceElements, inputAlignElements);
    const uint64_t tileElements =
        static_cast<uint64_t>(tileRows) * paddedReduce;
    const uint64_t inputBytes = tileElements * inputTypeBytes;
    const uint64_t castBytes = inputTypeBytes == sizeof(float)
        ? 0
        : tileElements * sizeof(float);
    const uint64_t rowVectorBytes =
        AlignUp(static_cast<uint64_t>(tileRows) * sizeof(float), UB_ALIGN_BYTES) * 2U;
    const uint64_t outputBytes = AlignUp(
        static_cast<uint64_t>(tileRows) * inputTypeBytes, UB_ALIGN_BYTES);
    return inputBytes + castBytes + rowVectorBytes + outputBytes;
}

bool HasSinglePrefixReductionRun(const SquareSumV1Tiling &tiling)
{
    int32_t firstReduced = -1;
    int32_t lastReduced = -1;
    for (uint32_t axis = 0; axis < tiling.groupedRunFirst; ++axis) {
        if ((tiling.axisMask & (1U << axis)) != 0) {
            if (firstReduced < 0) firstReduced = static_cast<int32_t>(axis);
            lastReduced = static_cast<int32_t>(axis);
        }
    }
    if (firstReduced < 0 || tiling.prefixReduceElements <= 1) return false;
    for (int32_t axis = firstReduced; axis <= lastReduced; ++axis) {
        if ((tiling.axisMask & (1U << axis)) == 0) return false;
    }
    return true;
}

bool ConfigureTile(
    uint64_t ubBytes,
    ge::DataType dataType,
    SquareSumV1Key key,
    SquareSumV1Tiling &tiling)
{
    const uint32_t typeBytes = TypeSize(dataType);
    if (typeBytes == 0 || ubBytes <= RESERVED_UB_BYTES) {
        return false;
    }

    if (tiling.outputElements == 0) {
        // Non-zero ABI values keep Device Init deterministic for empty output.
        tiling.tileInnerElements = 1;
        tiling.tileReduceElements = 1;
        tiling.tileRows = 1;
        return true;
    }

    const uint64_t usableUbBytes = ubBytes - RESERVED_UB_BYTES;
    if (key == SquareSumV1Key::LAST_AXIS_ROWS) {
        uint32_t tileRows = static_cast<uint32_t>(std::min<uint64_t>(
            std::max<uint64_t>(tiling.outputElements, 1U),
            TARGET_LAST_AXIS_ROWS));
        uint32_t tileReduce = static_cast<uint32_t>(std::min<uint64_t>(
            std::max<uint64_t>(tiling.reduceElements, 1U),
            TARGET_LAST_AXIS_REDUCE_ELEMENTS));
        const uint32_t inputAlignElements = UB_ALIGN_BYTES / typeBytes;

        while (EstimateLastAxisUbBytes(
                   typeBytes, tileRows, tileReduce) > usableUbBytes) {
            if (tileRows > 1) {
                tileRows = (tileRows + 1U) / 2U;
            } else if (tileReduce > inputAlignElements) {
                tileReduce = std::max<uint32_t>(
                    inputAlignElements,
                    static_cast<uint32_t>(AlignUp(
                        (tileReduce + 1U) / 2U,
                        inputAlignElements)));
            } else {
                return false;
            }
        }
        // Key 2 does not instantiate the RA inner tile. Keep this field at
        // its semantic minimum so Device Init does not reserve an unused
        // tileInner * tileReduce allocation.
        tiling.tileInnerElements = 1;
        tiling.tileReduceElements = tileReduce;
        tiling.tileRows = tileRows;
        return true;
    }

    const uint64_t logicalInner = std::max<uint64_t>(tiling.innerElements, 1U);
    const bool flatGeneralReduction =
        key == SquareSumV1Key::GENERAL_AXES && tiling.innerElements == 1;
    // The flat GENERAL_AXES leaf consumes one physically contiguous AR row;
    // it does not instantiate the 16-element RA inner pitch.  Keeping the
    // generic alignment here made the Host reserve 16 times the input/cast
    // storage that Device actually addresses and capped long reductions far
    // below the 192 KiB UB capacity.
    // CONTIGUOUS_AXES never consumes more surviving-inner elements than one
    // core owns.  Sizing UB from the old 1024-element logical cap can reserve
    // storage that Device never addresses (for example, only 208 outputs per
    // core) and correspondingly shorten the reduction tile.  Prefer one
    // physical inner segment per core and then fill the rest of UB vertically.
    const uint64_t targetInner = key == SquareSumV1Key::CONTIGUOUS_AXES
        ? std::min<uint64_t>(
            logicalInner, std::max<uint64_t>(tiling.blockElements, 1U))
        : TARGET_TILE_INNER_ELEMENTS;
    uint32_t tileInner = flatGeneralReduction
        ? 1U
        : static_cast<uint32_t>(AlignUp(
            std::min<uint64_t>(logicalInner, targetInner),
            INPUT_ALIGN_ELEMENTS));
    // GENERAL_AXES with no surviving inner dimension is consumed by the
    // Device as one contiguous AR reduction row. Give that path the largest
    // reduction tile the UB model permits; keeping the old target of eight
    // would preserve thousands of avoidable queue/Vector/Scalar iterations
    // even after the physical rows have been flattened.
    const uint64_t targetTileReduce =
        flatGeneralReduction
        ? std::min<uint64_t>(
            std::max<uint64_t>(tiling.reduceElements, 1U), 65535U)
        : std::min<uint64_t>(
            std::max<uint64_t>(tiling.reduceElements, 1U),
            TARGET_TILE_REDUCE_ELEMENTS);
    uint32_t tileReduce = key == SquareSumV1Key::CONTIGUOUS_AXES
        ? 1U
        : static_cast<uint32_t>(targetTileReduce);

    while (EstimateTileUbBytes(typeBytes, tileInner, tileReduce) > usableUbBytes) {
        if (tileInner > INPUT_ALIGN_ELEMENTS) {
            tileInner = std::max<uint32_t>(
                INPUT_ALIGN_ELEMENTS,
                tileInner / 2U / INPUT_ALIGN_ELEMENTS * INPUT_ALIGN_ELEMENTS);
        } else if (tileReduce > 1) {
            tileReduce = (tileReduce + 1U) / 2U;
        } else {
            return false;
        }
    }
    // A GENERAL_AXES reduction with no surviving inner dimension may still
    // contain many equally-strided prefix rows.  When those reduced prefix
    // axes form one contiguous group, one 2-D MTE2 descriptor can materialize
    // several complete rows and one flat AR reduction can consume them.  Fill
    // the remaining UB with prefix rows instead of issuing one queue/Vector
    // lifetime per prefix coordinate.
    uint32_t tileRows = 1;
    if (flatGeneralReduction && HasSinglePrefixReductionRun(tiling)) {
        const uint32_t maxRows = static_cast<uint32_t>(std::min<uint64_t>(
            tiling.prefixReduceElements, 65535U));
        while (tileRows < maxRows &&
               EstimateLastAxisUbBytes(
                   typeBytes, tileRows + 1U, tileReduce) <= usableUbBytes) {
            ++tileRows;
        }
    }
    // The contiguous-axes executor pays one queue lifetime, one RA reduction
    // and one accumulator update per reduction tile.  The old fixed target of
    // eight rows left most of the 192 KiB UB unused (about 44 KiB for FP32 at
    // tileInner=1024).  Once the full-width inner tile is legal, consume the
    // remaining UB with a taller reduction rectangle so long reductions issue
    // fewer physical MTE/Vector groups without changing output ownership.
    if (key == SquareSumV1Key::CONTIGUOUS_AXES) {
        const uint32_t maxReduce = static_cast<uint32_t>(
            std::min<uint64_t>(tiling.reduceElements, 65535U));
        while (tileReduce < maxReduce &&
               EstimateTileUbBytes(
                   typeBytes, tileInner, tileReduce + 1U) <= usableUbBytes) {
            ++tileReduce;
        }
    }
    tiling.tileInnerElements = tileInner;
    tiling.tileReduceElements = tileReduce;
    tiling.tileRows = tileRows;
    return true;
}

uint64_t CeilDiv(uint64_t value, uint64_t divisor)
{
    return value / divisor + static_cast<uint64_t>(value % divisor != 0);
}

}  // namespace

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::Shape &inputShape =
        context->GetInputShape(0)->GetOriginShape();
    ReductionLayout layout{};
    if (!BuildReductionLayout(inputShape, context->GetAttrs(), layout)) {
        return ge::GRAPH_FAILED;
    }

    SquareSumV1Tiling &tiling = layout.tiling;
    auto platform =
        platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);

    uint32_t blockDim = FALLBACK_BLOCK_DIM;
    if (tiling.outputElements != 0) {
        const uint32_t hardwareAiv = std::max<uint32_t>(
            platform.GetCoreNumAiv(), FALLBACK_BLOCK_DIM);
        const uint32_t typeBytes = TypeSize(context->GetInputDesc(0)->GetDataType());
        const uint64_t outputAlignmentElements = UB_ALIGN_BYTES / typeBytes;
        // GM block ownership is independent from the maximum number of rows
        // batched in one UB tile. Requiring a block range to be a tileRows
        // multiple needlessly collapses short last-axis reductions to fewer
        // AIVs; ReduceRows already accepts a partial row batch.
        const uint64_t ownershipGranularity = outputAlignmentElements;
        const uint64_t workUnits = CeilDiv(
            tiling.outputElements, ownershipGranularity);
        blockDim = static_cast<uint32_t>(
            std::min<uint64_t>(hardwareAiv, workUnits));
        tiling.blockElements = AlignUp(
            CeilDiv(tiling.outputElements, blockDim), ownershipGranularity);
        blockDim = static_cast<uint32_t>(
            std::min<uint64_t>(
                blockDim,
                CeilDiv(tiling.outputElements, tiling.blockElements)));
    }
    // The contiguous reduction tile must be sized from the physical output
    // segment owned by one AIV, so finalize blockElements before allocating
    // the [reduce, inner] UB rectangle.
    if (!ConfigureTile(
            ubBytes,
            context->GetInputDesc(0)->GetDataType(),
            layout.key,
            tiling)) {
        return ge::GRAPH_FAILED;
    }

    *context->GetTilingData<SquareSumV1Tiling>() = tiling;
    context->SetBlockDim(blockDim);
    context->SetTilingKey(static_cast<uint64_t>(layout.key));
    size_t *workspaceSizes = context->GetWorkspaceSizes(1);
    workspaceSizes[0] = 0;
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *inputShape = context->GetInputShape(0);
    gert::Shape *outputShape = context->GetOutputShape(0);
    const uint32_t rank = static_cast<uint32_t>(inputShape->GetDimNum());
    if (rank > SQUARE_SUM_V1_MAX_RANK) {
        return GRAPH_FAILED;
    }

    std::vector<uint32_t> axes;
    bool keepDims = false;
    if (!NormalizeAxes(context->GetAttrs(), rank, axes) ||
        !GetKeepDims(context->GetAttrs(), keepDims)) {
        return GRAPH_FAILED;
    }

    uint32_t axisMask = 0;
    for (uint32_t axis : axes) {
        axisMask |= 1U << axis;
    }
    outputShape->SetDimNum(keepDims ? rank : rank - axes.size());
    size_t outputAxis = 0;
    for (uint32_t axis = 0; axis < rank; ++axis) {
        const bool reduced = (axisMask & (1U << axis)) != 0;
        if (reduced && !keepDims) {
            continue;
        }
        outputShape->SetDim(outputAxis++, reduced ? 1 : inputShape->GetDim(axis));
    }
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

class SquareSumV1 : public OpDef {
public:
    explicit SquareSumV1(const char *name) : OpDef(name)
    {
        this->Input("input")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("output")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("axis").AttrType(REQUIRED).ListInt();
        this->Attr("keep_dims").AttrType(OPTIONAL).Bool(false);

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};

OP_ADD(SquareSumV1);

}  // namespace ops
