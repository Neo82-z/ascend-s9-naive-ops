#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "transpose_tiling.h"
#include "transpose_compact_plan.h"

#ifndef CONFIG_COMPACT_AXES
#define CONFIG_COMPACT_AXES 0
#endif

#ifndef CONFIG_RECTANGLE
#define CONFIG_RECTANGLE 0
#endif
#ifndef CONFIG_GENERAL_RECTANGLES
#define CONFIG_GENERAL_RECTANGLES 0
#endif
#ifndef CONFIG_PACKED_MATRICES
#define CONFIG_PACKED_MATRICES 0
#endif
#ifndef CONFIG_DMA_PIPELINE
#define CONFIG_DMA_PIPELINE 0
#endif

#ifndef CONFIG_KEY2_COALESCE_OUTPUT_GROUPS
#define CONFIG_KEY2_COALESCE_OUTPUT_GROUPS 0
#endif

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

uint64_t Gcd(uint64_t lhs, uint64_t rhs)
{
    while (rhs != 0) {
        const uint64_t remainder = lhs % rhs;
        lhs = rhs;
        rhs = remainder;
    }
    return lhs;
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
    bool &identity,
    bool &groupedSwap)
{
    uint32_t rank = static_cast<uint32_t>(input.GetDimNum());
    if (rank > TRANSPOSE_MAX_RANK) return false;
    std::vector<uint32_t> permutation;
    if (!NormalizePermutation(attrs, rank, permutation)) return false;
    uint64_t inputShape[TRANSPOSE_MAX_RANK]{};
    uint64_t inputStride[TRANSPOSE_MAX_RANK]{};
    tiling = TransposeTiling{};
    tiling.totalElements = 1;
    identity = true;
    groupedSwap = false;
    for (uint32_t i = 0; i < rank; ++i) {
        const int64_t extent = input.GetDim(i);
        if (extent < 0) return false;
        inputShape[i] = static_cast<uint64_t>(extent);
        if (!CheckedMultiply(tiling.totalElements, inputShape[i], tiling.totalElements)) return false;
    }
    if (CONFIG_COMPACT_AXES) {
        rank = transpose_plan::CompactAxes(inputShape, permutation.data(), rank);
        permutation.resize(rank);
    }
    tiling.rank = rank;
    for (uint32_t i = 0; i < rank; ++i) identity = identity && permutation[i] == i;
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
    tiling.genericInnerRunElements = 1;
    int32_t expectedInputAxis = static_cast<int32_t>(rank) - 1;
    for (int32_t outputAxis = static_cast<int32_t>(rank) - 1;
         outputAxis >= 0 && expectedInputAxis >= 0;
         --outputAxis, --expectedInputAxis) {
        if (permutation[outputAxis] !=
            static_cast<uint32_t>(expectedInputAxis)) {
            break;
        }
        if (!CheckedMultiply(
                tiling.genericInnerRunElements,
                inputShape[expectedInputAxis],
                tiling.genericInnerRunElements)) {
            return false;
        }
    }
    if (!identity) {
        // Recognize an identity batch prefix followed by a cyclic rotation of
        // the remaining contiguous axes. It is exactly a batched 2-D
        // transpose after flattening both axis groups. This includes ordinary
        // rank-2 transpose and common ND swaps such as (0, 3, 1, 2).
        for (uint32_t prefix = 0; prefix + 1U < rank && !groupedSwap; ++prefix) {
            bool prefixMatches = true;
            for (uint32_t axis = 0; axis < prefix; ++axis) {
                prefixMatches = prefixMatches && permutation[axis] == axis;
            }
            if (!prefixMatches) continue;
            for (uint32_t split = prefix + 1U; split < rank; ++split) {
                bool matches = true;
                const uint32_t suffixRank = rank - prefix;
                const uint32_t shift = split - prefix;
                for (uint32_t outputAxis = prefix;
                     outputAxis < rank;
                     ++outputAxis) {
                    const uint32_t suffixAxis = outputAxis - prefix;
                    const uint32_t expected =
                        prefix + (shift + suffixAxis) % suffixRank;
                    if (permutation[outputAxis] != expected) {
                        matches = false;
                        break;
                    }
                }
                if (!matches) continue;
                tiling.matrixBatches = 1;
                tiling.matrixRows = 1;
                tiling.matrixColumns = 1;
                for (uint32_t axis = 0; axis < prefix; ++axis) {
                    if (!CheckedMultiply(
                            tiling.matrixBatches, inputShape[axis],
                            tiling.matrixBatches)) {
                        return false;
                    }
                }
                for (uint32_t axis = prefix; axis < split; ++axis) {
                    if (!CheckedMultiply(
                            tiling.matrixRows, inputShape[axis],
                            tiling.matrixRows)) {
                        return false;
                    }
                }
                for (uint32_t axis = split; axis < rank; ++axis) {
                    if (!CheckedMultiply(
                            tiling.matrixColumns, inputShape[axis],
                            tiling.matrixColumns)) {
                        return false;
                    }
                }
                groupedSwap = true;
                break;
            }
        }
    }
    tiling.tileElements = 4096;
    return true;
}

void ConfigureMatrixCuts(
    uint32_t cores,
    uint32_t typeBytes,
    TransposeTiling &tiling)
{
    uint64_t outputRowBytes = 0;
    const bool outputRowsAreIndependent = CheckedMultiply(
        tiling.matrixRows, typeBytes, outputRowBytes) &&
        outputRowBytes % 32U == 0;
    if (!outputRowsAreIndependent) {
        // Adjacent transposed rows can share a 32-byte GM block, so assigning
        // one logical row to each AIV is unsafe.  The smallest consecutive
        // row group whose total byte length is block aligned is safe, though:
        // only the same core writes every partial block inside that group and
        // group boundaries never share a physical block.  Preserve complete
        // matrixRows ownership (no row cuts), but expose those aligned output
        // row groups as independent column tasks.
        const uint64_t ownershipColumns =
            32U / Gcd(32U, std::max<uint64_t>(outputRowBytes, 1U));
        const uint64_t columnGroups = CeilDiv(
            tiling.matrixColumns, ownershipColumns);
        const uint32_t batchParallelism = static_cast<uint32_t>(
            std::min<uint64_t>(tiling.matrixBatches, cores));
        const uint32_t coresPerBatch = std::max<uint32_t>(
            cores / std::max<uint32_t>(batchParallelism, 1U), 1U);
        tiling.matrixRowCuts = 1;
        tiling.matrixColumnCuts = static_cast<uint32_t>(
            std::min<uint64_t>(columnGroups, coresPerBatch));
        tiling.matrixTaskCount =
            tiling.matrixBatches * tiling.matrixColumnCuts;
        tiling.matrixBlockDim = static_cast<uint32_t>(
            std::min<uint64_t>(cores, tiling.matrixTaskCount));
        return;
    }
    const uint64_t rowUnit = typeBytes == 1 ? 32U : 16U;
    const uint64_t columnUnit = 32U / typeBytes;
    const uint64_t rowBlocks = CeilDiv(tiling.matrixRows, rowUnit);
    const uint64_t columnBlocks = CeilDiv(tiling.matrixColumns, columnUnit);
    uint32_t bestRows = 1;
    uint32_t bestColumns = 1;
    uint32_t bestProduct = 1;
    const uint32_t batchParallelism = static_cast<uint32_t>(
        std::min<uint64_t>(tiling.matrixBatches, cores));
    const uint32_t coresPerBatch = std::max<uint32_t>(
        cores / std::max<uint32_t>(batchParallelism, 1U), 1U);
    const uint32_t maxRowCuts = static_cast<uint32_t>(
        std::min<uint64_t>(rowBlocks, coresPerBatch));
    for (uint32_t rowCuts = 1; rowCuts <= maxRowCuts; ++rowCuts) {
        const uint32_t columnCuts = static_cast<uint32_t>(
            std::min<uint64_t>(columnBlocks, coresPerBatch / rowCuts));
        const uint32_t product = rowCuts * std::max<uint32_t>(columnCuts, 1U);
        if (product > bestProduct) {
            bestRows = rowCuts;
            bestColumns = std::max<uint32_t>(columnCuts, 1U);
            bestProduct = product;
        }
    }
    tiling.matrixRowCuts = bestRows;
    tiling.matrixColumnCuts = bestColumns;
    tiling.matrixTaskCount =
        tiling.matrixBatches * bestRows * bestColumns;
    tiling.matrixBlockDim = static_cast<uint32_t>(
        std::min<uint64_t>(cores, tiling.matrixTaskCount));
}

bool ConfigureRectangle(uint32_t cores, uint32_t typeBytes,
    uint64_t ubBytes, TransposeTiling &tiling)
{
    if (!(CONFIG_RECTANGLE || CONFIG_GENERAL_RECTANGLES) || tiling.rank < 3 || tiling.totalElements == 0 ||
        tiling.genericInnerRunElements != 1) return false;
    const uint32_t last = tiling.rank - 1;
    const uint64_t rows = tiling.outputShape[last];
    const bool alignedRows = rows * typeBytes % 32 == 0;
    uint32_t axis = 0;
    while (axis < last && tiling.inputStrideForOutputAxis[axis] != 1) ++axis;
    if (axis == last || tiling.outputShape[axis] * typeBytes < 32) return false;
    // If the two rectangle axes are adjacent in output, consecutive rows
    // are a flat contiguous sequence across every outer-coordinate boundary.
    // Assign whole groups of that sequence to one core, including any shared
    // 32B tail block. Other unaligned axis placements retain key1.
    if (!CONFIG_GENERAL_RECTANGLES && !alignedRows && axis != last - 1) return false;
    if (ubBytes < 184U * 1024U) return false;
    const uint32_t rowUnit = typeBytes == 1 ? 32 : 16;
    const uint32_t highTile = static_cast<uint32_t>(std::min<uint64_t>(rows, 256));
    const uint32_t roundHigh = static_cast<uint32_t>(AlignUp(highTile, rowUnit));
    const uint32_t blockElements = 32 / typeBytes;
    // The new route uses 2 * 80KiB tensor slots plus a 1KiB address table,
    // safely below the 184KiB TPipe limit including all dtype padding.
    const uint32_t lowCapacity = (80U * 1024U / typeBytes) /
        (roundHigh * blockElements) * blockElements;
    if (lowCapacity == 0) return false;
    const uint32_t lowTile = static_cast<uint32_t>(std::min<uint64_t>(
        lowCapacity, AlignUp(tiling.outputShape[axis], blockElements)));
    uint64_t outputStride = rows;
    for (uint32_t i = last - 1; i > axis; --i) {
        if (!CheckedMultiply(outputStride, tiling.outputShape[i], outputStride)) return false;
    }
    tiling.rectangleAxis = axis;
    tiling.rectangleHighTile = highTile;
    tiling.rectangleLowTile = lowTile;
    tiling.rectangleInputRowStride = tiling.inputStrideForOutputAxis[last];
    tiling.rectangleOutputRowStride = outputStride;
    tiling.matrixRows = rows;
    tiling.matrixColumns = tiling.outputShape[axis];
    tiling.matrixBatches = tiling.totalElements / rows / tiling.matrixColumns;
    tiling.matrixRowCuts = static_cast<uint32_t>(CeilDiv(rows, highTile));
    tiling.matrixColumnCuts = static_cast<uint32_t>(CeilDiv(tiling.matrixColumns, lowTile));
    if (CONFIG_GENERAL_RECTANGLES && !alignedRows) {
        // Output is [prefix, low, middle, high]. A complete middle*high
        // slab is contiguous even when low and high are not adjacent axes.
        // Aligned groups of those slabs have disjoint physical GM blocks.
        const uint64_t ownershipRows = 32 / Gcd(32, outputStride * typeBytes);
        const uint64_t flatRows = tiling.totalElements / outputStride;
        const uint64_t desiredRows = AlignUp(CeilDiv(flatRows, cores), ownershipRows);
        const uint64_t capacityRows = std::max<uint64_t>(ownershipRows,
            lowTile / ownershipRows * ownershipRows);
        tiling.rectangleSlabRows = std::min(desiredRows, capacityRows);
        tiling.rectangleMiddleElements = outputStride / rows;
        tiling.matrixRowCuts = 0;
        tiling.matrixTaskCount = CeilDiv(flatRows, tiling.rectangleSlabRows);
    } else if (alignedRows) {
        tiling.matrixTaskCount = tiling.matrixBatches * tiling.matrixRowCuts * tiling.matrixColumnCuts;
    } else {
        const uint64_t ownershipRows = 32 / Gcd(32, rows * typeBytes);
        tiling.matrixRowCuts = 0;  // whole, possibly unaligned output rows
        tiling.matrixTaskCount = CeilDiv(tiling.totalElements / rows, ownershipRows);
    }
    tiling.matrixBlockDim = static_cast<uint32_t>(std::min<uint64_t>(cores, tiling.matrixTaskCount));
    return true;
}

uint64_t CoalescedMatrixOutputRows(
    uint64_t rows, uint64_t flatRows, uint32_t typeBytes, uint32_t cores)
{
    if (rows == 0 || flatRows == 0 || typeBytes == 0) return 0;
    const uint64_t ownershipRows = 32U / Gcd(32U, rows * typeBytes);
    if (!CONFIG_KEY2_COALESCE_OUTPUT_GROUPS) return ownershipRows;
    const uint64_t rowUnit = typeBytes == 1 ? 32U : 16U;
    const uint64_t roundHigh = AlignUp(std::min<uint64_t>(rows, 1024U), rowUnit);
    const uint64_t blockElements = 32U / typeBytes;
    const uint64_t lowCapacity = (94U * 1024U / typeBytes) /
        (roundHigh * blockElements) * blockElements;
    // Use only complete physical ownership groups. Four tasks per AIV keep
    // small batches balanced; larger groups fill previously idle UB capacity.
    const uint64_t capacityRows = lowCapacity / ownershipRows * ownershipRows;
    const uint64_t fairRows = AlignUp(CeilDiv(flatRows,
        static_cast<uint64_t>(std::max<uint32_t>(cores, 1U)) * 4U), ownershipRows);
    return std::max<uint64_t>(ownershipRows, std::min(capacityRows, fairRows));
}

bool ConfigurePackedMatrices(uint32_t cores, uint32_t typeBytes,
    uint64_t ubBytes, TransposeTiling &tiling)
{
    if (!CONFIG_PACKED_MATRICES || !tiling.totalElements) return false;
    const uint64_t elements = tiling.matrixRows * tiling.matrixColumns;
    if (!elements || elements > 1024 || tiling.matrixBatches < 8 || ubBytes <= 8192) return false;
    const uint64_t batchGroup = 32 / Gcd(32, elements * typeBytes);
    // Includes both queues, offsets and two half buffers for int8. Each
    // group makes every allocation 32B aligned; reserve 8KiB for TPipe.
    const uint32_t bytesPerElement = typeBytes == 1 ? 10 : 2 * typeBytes + 4;
    const uint64_t capacity = (std::min<uint64_t>(ubBytes, 192U * 1024U) - 8192) /
        (elements * bytesPerElement) / batchGroup * batchGroup;
    if (capacity < batchGroup) return false;
    const uint64_t fair = AlignUp(CeilDiv(tiling.matrixBatches, cores), batchGroup);
    const uint64_t batchCount = std::min(capacity, std::max(fair, batchGroup));
    if (batchCount < 2) return false;
    tiling.packedBatchCount = static_cast<uint32_t>(batchCount);
    tiling.packedTileElements = static_cast<uint32_t>(batchCount * elements);
    tiling.packedPatternElements = static_cast<uint32_t>(elements / Gcd(elements, 8) * 8);
    tiling.matrixTaskCount = CeilDiv(tiling.matrixBatches, batchCount);
    tiling.matrixBlockDim = static_cast<uint32_t>(std::min<uint64_t>(cores, tiling.matrixTaskCount));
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
    bool groupedSwap = false;
    if (!BuildTiling(
            storage->GetOriginShape(), context->GetAttrs(), tiling,
            identity, groupedSwap)) {
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t cores = std::max<uint32_t>(platform.GetCoreNumAiv(), 1U);
    const auto *inputDesc = context->GetInputDesc(0);
    if (inputDesc == nullptr) return ge::GRAPH_FAILED;
    const uint32_t typeBytes = TypeSize(inputDesc->GetDataType());
    if (typeBytes == 0) return ge::GRAPH_FAILED;
    uint64_t totalBytes = 0;
    if (!CheckedMultiply(tiling.totalElements, typeBytes, totalBytes)) return ge::GRAPH_FAILED;
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    const bool rectangle = !identity && !groupedSwap &&
        ConfigureRectangle(cores, typeBytes, ubBytes, tiling);
    uint64_t matrixBatchBytes = 0;
    if (groupedSwap &&
        (!CheckedMultiply(
             tiling.matrixRows, tiling.matrixColumns, matrixBatchBytes) ||
         !CheckedMultiply(matrixBatchBytes, typeBytes, matrixBatchBytes))) {
        return ge::GRAPH_FAILED;
    }
    const bool serializeMatrixBatches = groupedSwap &&
        tiling.matrixBatches > 1 && matrixBatchBytes % 32U != 0;
    const bool packed = groupedSwap && ConfigurePackedMatrices(cores, typeBytes, ubBytes, tiling);
    uint32_t blockDim = 1;
    if (rectangle || packed) {
        blockDim = tiling.matrixBlockDim;
    } else if (groupedSwap && tiling.totalElements != 0) {
        ConfigureMatrixCuts(cores, typeBytes, tiling);
        if (serializeMatrixBatches) {
            // A matrix boundary can bisect one 32-byte output block. Flatten
            // [batch, output-row] ownership and cut only after the minimum
            // number of rows whose combined byte length is block aligned.
            // A sentinel rowCuts=0 selects that ownership mode on Device;
            // one task may cross a matrix boundary, but the same AIV writes
            // both sides of the shared physical block.
            uint64_t flatOutputRows = 0;
            if (!CheckedMultiply(
                    tiling.matrixBatches,
                    tiling.matrixColumns,
                    flatOutputRows)) {
                return ge::GRAPH_FAILED;
            }
            tiling.matrixRowCuts = 0;
            tiling.matrixColumnCuts = 1;
            tiling.matrixFlatGroupRows = CoalescedMatrixOutputRows(
                tiling.matrixRows, flatOutputRows, typeBytes, cores);
            tiling.matrixTaskCount = CeilDiv(
                flatOutputRows, tiling.matrixFlatGroupRows);
            tiling.matrixBlockDim = static_cast<uint32_t>(
                std::min<uint64_t>(cores, tiling.matrixTaskCount));
        }
        blockDim = tiling.matrixBlockDim;
    } else if (tiling.totalElements != 0) {
        const uint64_t alignmentElements = 32U / typeBytes;
        const uint64_t workGroups = CeilDiv(tiling.totalElements, alignmentElements);
        blockDim = static_cast<uint32_t>(std::min<uint64_t>(cores, workGroups));
        tiling.blockElements = AlignUp(
            CeilDiv(tiling.totalElements, blockDim), alignmentElements);
    }
    const uint32_t tilingKey = identity
        ? 0U
        : (packed ? 5U : (rectangle ? 4U : (groupedSwap
            ? 2U
            : (tiling.genericInnerRunElements > 1U ? 3U : 1U))));
    if (CONFIG_DMA_PIPELINE && (tilingKey == 0 || tilingKey == 3)) {
        if (ubBytes < 8192U + 64U) return ge::GRAPH_FAILED;
        const uint32_t slot = static_cast<uint32_t>(std::min<uint64_t>(
            92U * 1024U, (ubBytes - 8192U) / 2U / 32U * 32U));
        tiling.copyBufferBytes = slot;
        if (tilingKey == 0) tiling.tileElements = std::min(tiling.tileElements, slot / typeBytes);
    }
    *context->GetTilingData<TransposeTiling>() = tiling;
    context->SetBlockDim(blockDim);
    context->SetTilingKey(tilingKey);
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
