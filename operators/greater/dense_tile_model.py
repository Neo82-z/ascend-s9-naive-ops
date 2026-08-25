"""Host-equivalent coverage model for FP32 contiguous Greater tiles."""

from __future__ import annotations

import math


FP32_VECTOR_ELEMENTS = 64


def _align_up(value: int, alignment: int) -> int:
    return math.ceil(value / alignment) * alignment


def estimate_dense_ub_bytes(tile_elements: int, queue_depth: int) -> int:
    """Mirror two FP32 queues, bool output queue, and Compare scratch."""

    if tile_elements <= 0 or queue_depth not in (1, 2):
        raise ValueError("tile_elements must be positive and queue_depth must be 1 or 2")
    input_bytes = 2 * queue_depth * tile_elements * 4
    output_bytes = queue_depth * _align_up(tile_elements, 32)
    mask_bytes = _align_up(math.ceil(tile_elements / 8), 32)
    select_bytes = 2 * tile_elements * 2
    return input_bytes + output_bytes + mask_bytes + select_bytes


def analyze_dense_tiles(
    total_elements: int,
    tile_cap: int,
    hardware_cores: int = 40,
) -> dict[str, int | float]:
    """Mirror FP32 SAME_SHAPE tile selection and flat core partitioning."""

    if total_elements <= 0:
        raise ValueError("total_elements must be positive")
    if tile_cap not in (4096, 8192):
        raise ValueError("tile_cap must be 4096 or 8192")
    if hardware_cores <= 0:
        raise ValueError("hardware_cores must be positive")

    tile_elements = _align_up(
        min(total_elements, tile_cap),
        FP32_VECTOR_ELEMENTS,
    )
    useful_cores = max(total_elements // tile_elements, 1)
    target_cores = min(hardware_cores, useful_cores)
    block_elements = _align_up(
        math.ceil(total_elements / target_cores),
        FP32_VECTOR_ELEMENTS,
    )
    active_cores = math.ceil(total_elements / block_elements)
    core_lengths = [
        min(block_elements, total_elements - core * block_elements)
        for core in range(active_cores)
    ]
    tiles_per_core = [
        math.ceil(length / tile_elements) for length in core_lengths
    ]
    total_tiles = sum(tiles_per_core)
    partial_tiles = sum(length % tile_elements != 0 for length in core_lengths)
    pipelined_lengths = [
        length for length in core_lengths if length // tile_elements >= 3
    ]
    issued_elements = total_tiles * tile_elements
    tail_fraction = (issued_elements - total_elements) / issued_elements

    return {
        "totalElements": total_elements,
        "configuredTileElements": tile_cap,
        "tileElements": tile_elements,
        "blockElements": block_elements,
        "totalTiles": total_tiles,
        "activeCores": active_cores,
        "minTilesPerCore": min(tiles_per_core),
        "maxTilesPerCore": max(tiles_per_core),
        "partialTailTiles": partial_tiles,
        "tailFraction": tail_fraction,
        "densePipelineCores": len(pipelined_lengths),
        "densePipelineElementFraction": sum(pipelined_lengths) / total_elements,
        "estimatedUbBytes": estimate_dense_ub_bytes(tile_elements, 1),
        "estimatedDoubleBufferUbBytes": estimate_dense_ub_bytes(tile_elements, 2),
    }
