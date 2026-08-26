#!/usr/bin/env python3
"""Pure Host-side model for Greater broadcast-pattern reporting.

The C++ tiler remains the source of truth for device builds.  This module keeps
the same dense-ND/right-aligned rules in a dependency-free form so a shape pair
can be reduced to a finite stride signature before spending NPU profile time.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any


SCALAR = 0
CONTIGUOUS = 1
VECTOR_BYTES = 256
DATA_COPY_ALIGN_BYTES = 32
MAX_INPUT_TILE_BYTES = 16 * 1024
MAX_DIMS = 8
INNER_RUN_KEY = 9
REUSED_SELF_DOUBLE_BUFFER_KEY = 10
REUSED_OTHER_DOUBLE_BUFFER_KEY = 11
CROSS_PERIOD_SELF_SCALAR_KEY = 18
CROSS_PERIOD_OTHER_SCALAR_KEY = 19
MIN_BATCH_ROWS = 4
UB_LIMIT_BYTES = 128 * 1024
MATERIALIZED_KNOWN_UB_LIMIT_BYTES = 64 * 1024
INT32_PRODUCTION_TILE_ELEMENTS = 2048

DTYPE_BYTES = {
    "float16": 2,
    "float32": 4,
    "bfloat16": 2,
    "int32": 4,
    "int8": 1,
}


@dataclass(frozen=True)
class RunMetadata:
    output_shape: tuple[int, ...]
    self_stride: tuple[int, ...]
    other_stride: tuple[int, ...]
    run_length: int
    run_count: int
    self_mode: int
    other_mode: int
    period_rows: int
    period_count: int
    period_axis: int | None
    self_step: int
    other_step: int


@dataclass(frozen=True)
class BroadcastRun:
    """One maximal adjacent run with a stable broadcast state.

    ``raw_axes`` records the right-aligned output axes represented by the run.
    The strides are those of the innermost merged axis; together with ``extent``
    they retain the dense linear-address relation after coalescing.
    """

    state: str
    extent: int
    self_stride: int
    other_stride: int
    raw_axes: tuple[int, ...]


@dataclass(frozen=True)
class InnerRunCursorChunk:
    row_begin: int
    row_count: int
    output_offset: int
    self_offset: int
    other_offset: int


def contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    strides = [0] * len(shape)
    stride = 1
    for index in range(len(shape) - 1, -1, -1):
        strides[index] = stride
        stride *= shape[index]
    return tuple(strides)


def broadcast_metadata(
    self_shape: tuple[int, ...], other_shape: tuple[int, ...]
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    if any(dimension < 0 for dimension in (*self_shape, *other_shape)):
        raise ValueError("negative dimensions are not supported")

    rank = max(len(self_shape), len(other_shape))
    self_aligned = (1,) * (rank - len(self_shape)) + self_shape
    other_aligned = (1,) * (rank - len(other_shape)) + other_shape
    self_raw_stride = (0,) * (
        rank - len(self_shape)
    ) + contiguous_strides(self_shape)
    other_raw_stride = (0,) * (
        rank - len(other_shape)
    ) + contiguous_strides(other_shape)

    output: list[int] = []
    self_stride: list[int] = []
    other_stride: list[int] = []
    for self_dim, other_dim, self_step, other_step in zip(
        self_aligned,
        other_aligned,
        self_raw_stride,
        other_raw_stride,
    ):
        if self_dim != other_dim and self_dim != 1 and other_dim != 1:
            raise ValueError(
                f"incompatible broadcast dimensions: {self_dim}, {other_dim}"
            )
        if self_dim == other_dim:
            output_dim = self_dim
        elif self_dim == 1:
            output_dim = other_dim
        else:
            output_dim = self_dim
        output.append(output_dim)
        self_stride.append(self_step if self_dim == output_dim else 0)
        other_stride.append(other_step if other_dim == output_dim else 0)
    return tuple(output), tuple(self_stride), tuple(other_stride)


def general_broadcast_cursor_offsets(
    self_shape: tuple[int, ...],
    other_shape: tuple[int, ...],
    *,
    output_begin: int = 0,
    count: int | None = None,
) -> tuple[tuple[int, int], ...]:
    """Mirror the key4 mixed-radix cursor without per-element division."""
    output, self_stride, other_stride = broadcast_metadata(
        self_shape, other_shape
    )
    total = math.prod(output)
    if not 0 <= output_begin <= total:
        raise ValueError("output_begin is outside the broadcast output")
    if count is None:
        count = total - output_begin
    if count < 0 or output_begin + count > total:
        raise ValueError("cursor range is outside the broadcast output")
    if count == 0:
        return ()

    coordinates = [0] * len(output)
    remaining = output_begin
    self_offset = 0
    other_offset = 0
    for index in range(len(output) - 1, -1, -1):
        coordinates[index] = remaining % output[index]
        remaining //= output[index]
        self_offset += coordinates[index] * self_stride[index]
        other_offset += coordinates[index] * other_stride[index]

    offsets: list[tuple[int, int]] = []
    for _ in range(count):
        offsets.append((self_offset, other_offset))
        for index in range(len(output) - 1, -1, -1):
            next_coordinate = coordinates[index] + 1
            if next_coordinate < output[index]:
                coordinates[index] = next_coordinate
                self_offset += self_stride[index]
                other_offset += other_stride[index]
                break
            self_offset -= coordinates[index] * self_stride[index]
            other_offset -= coordinates[index] * other_stride[index]
            coordinates[index] = 0
    return tuple(offsets)


def derive_inner_run(
    self_shape: tuple[int, ...], other_shape: tuple[int, ...]
) -> RunMetadata | None:
    output, self_stride, other_stride = broadcast_metadata(
        self_shape, other_shape
    )
    if not output or math.prod(output) == 0:
        return None

    suffix = 1
    self_scalar = self_contiguous = True
    other_scalar = other_contiguous = True
    best: tuple[int, int, int, int] | None = None
    for index in range(len(output) - 1, -1, -1):
        output_dim = output[index]
        if output_dim > 1:
            self_scalar &= self_stride[index] == 0
            self_contiguous &= self_stride[index] == suffix
            other_scalar &= other_stride[index] == 0
            other_contiguous &= other_stride[index] == suffix
        if not (self_scalar or self_contiguous):
            break
        if not (other_scalar or other_contiguous):
            break
        suffix *= output_dim
        best = (
            suffix,
            CONTIGUOUS if self_contiguous else SCALAR,
            CONTIGUOUS if other_contiguous else SCALAR,
            index,
        )

    if best is None or best[0] <= 1:
        return None
    total = math.prod(output)
    outer_axis = next(
        (
            index
            for index in range(best[3] - 1, -1, -1)
            if output[index] > 1
        ),
        None,
    )
    period_rows = output[outer_axis] if outer_axis is not None else 1
    self_step = self_stride[outer_axis] if outer_axis is not None else 0
    other_step = other_stride[outer_axis] if outer_axis is not None else 0
    run_count = total // best[0]
    return RunMetadata(
        output_shape=output,
        self_stride=self_stride,
        other_stride=other_stride,
        run_length=best[0],
        run_count=run_count,
        self_mode=best[1],
        other_mode=best[2],
        period_rows=period_rows,
        period_count=run_count // period_rows,
        period_axis=outer_axis,
        self_step=self_step,
        other_step=other_step,
    )


def is_flat_repeat(
    input_length: int,
    output_shape: tuple[int, ...],
    input_stride: tuple[int, ...],
) -> bool:
    total = math.prod(output_shape)
    if input_length <= 1 or input_length >= total:
        return False
    expected_stride = 1
    saw_broadcast = False
    for output_dim, stride in zip(
        reversed(output_shape), reversed(input_stride)
    ):
        if output_dim <= 1:
            continue
        if stride == 0:
            saw_broadcast = True
            continue
        if saw_broadcast or stride != expected_stride:
            return False
        expected_stride *= output_dim
    return saw_broadcast and expected_stride == input_length


def choose_tile_length(
    total_length: int,
    type_size: int,
    pattern: str,
    run_length: int = 0,
    repeat_length: int = 0,
) -> int:
    if total_length == 0:
        return 0
    logical = min(total_length, MAX_INPUT_TILE_BYTES // type_size)
    if pattern == "inner-run":
        logical = min(logical, run_length)
    elif pattern.endswith("unaligned-repeat"):
        logical = min(logical, repeat_length)
    vector_elements = VECTOR_BYTES // type_size
    return math.ceil(logical / vector_elements) * vector_elements


def choose_int32_reused_tile_length(
    total_length: int,
    metadata: RunMetadata,
    maximum_tile_elements: int,
    *,
    available_cores: int = 40,
    ub_bytes: int = 192 * 1024,
) -> int:
    """Mirror the calibrated Host tile policy for its exact layout class."""
    tile_length = choose_tile_length(
        total_length,
        DTYPE_BYTES["int32"],
        "inner-run",
        metadata.run_length,
    )
    reuse_self = metadata.self_step == 0 and metadata.other_step != 0
    reuse_other = metadata.other_step == 0 and metadata.self_step != 0
    changing_step = (
        metadata.other_step
        if reuse_self
        else metadata.self_step if reuse_other else 0
    )
    eligible = (
        metadata.self_mode == CONTIGUOUS
        and metadata.other_mode == CONTIGUOUS
        and reuse_self != reuse_other
        and changing_step >= metadata.run_length
    )
    if not eligible:
        return tile_length
    if maximum_tile_elements > 0:
        return min(tile_length, maximum_tile_elements)

    candidate_tile = min(tile_length, INT32_PRODUCTION_TILE_ELEMENTS)
    if candidate_tile >= tile_length:
        return tile_length
    current_blocks = choose_block_count(
        total_length, tile_length, available_cores, metadata
    )
    candidate_blocks = choose_block_count(
        total_length, candidate_tile, available_cores, metadata
    )
    current_batch = _selected_int32_reused_batch_rows(
        metadata,
        tile_length,
        current_blocks,
        ub_bytes,
        ub_broadcast_flat=True,
    )
    candidate_batch = _selected_int32_reused_batch_rows(
        metadata,
        candidate_tile,
        candidate_blocks,
        ub_bytes,
        ub_broadcast_flat=True,
    )
    if candidate_batch < 4 or candidate_batch <= current_batch:
        return tile_length

    current_analysis = analyze_int32_reused_row_batch(
        metadata,
        tile_length,
        current_blocks,
        "int32",
        enabled=True,
        ub_bytes=ub_bytes,
        ub_broadcast_flat=True,
    )
    candidate_analysis = analyze_int32_reused_row_batch(
        metadata,
        candidate_tile,
        candidate_blocks,
        "int32",
        enabled=True,
        ub_bytes=ub_bytes,
        ub_broadcast_flat=True,
    )
    current_mte2 = (
        current_analysis["estimated_fast_mte2_calls"]
        + current_analysis["estimated_fallback_mte2_calls"]
    )
    candidate_mte2 = (
        candidate_analysis["estimated_fast_mte2_calls"]
        + candidate_analysis["estimated_fallback_mte2_calls"]
    )
    if (
        candidate_analysis["estimated_six_stage_chains"]
        < current_analysis["estimated_six_stage_chains"]
        and candidate_analysis["estimated_mte3_calls"]
        < current_analysis["estimated_mte3_calls"]
        and candidate_mte2 <= current_mte2
    ):
        return candidate_tile
    return tile_length


def choose_block_count(
    total_length: int,
    tile_length: int,
    available_cores: int,
    metadata: RunMetadata | None,
) -> int:
    if total_length == 0:
        return 1
    size_limited = max(total_length // tile_length, 1)
    if metadata is None:
        return min(available_cores, size_limited)
    return max(min(metadata.run_count, size_limited, available_cores), 1)


def core_row_range(
    row_count: int, block_count: int, block_index: int
) -> tuple[int, int]:
    rows_per_block, extra = divmod(row_count, block_count)
    row_begin = block_index * rows_per_block + min(block_index, extra)
    rows = rows_per_block + int(block_index < extra)
    return row_begin, row_begin + rows


def inner_run_cursor_chunks(
    metadata: RunMetadata,
    row_begin: int,
    row_end: int,
) -> tuple[InnerRunCursorChunk, ...]:
    """Mirror the Device mixed-radix INNER_RUN cursor for one core.

    Initial coordinate decoding uses division/modulo once for the core start.
    Chunk-to-chunk advancement uses additions and mixed-radix carry only.
    """
    if not 0 <= row_begin <= row_end <= metadata.run_count:
        raise ValueError("invalid INNER_RUN row range")
    if row_begin == row_end:
        return ()

    output_offset = row_begin * metadata.run_length
    remaining = output_offset
    coordinates = [0] * len(metadata.output_shape)
    self_offset = 0
    other_offset = 0
    for index in range(len(metadata.output_shape) - 1, -1, -1):
        coordinate = remaining % metadata.output_shape[index]
        remaining //= metadata.output_shape[index]
        coordinates[index] = coordinate
        self_offset += coordinate * metadata.self_stride[index]
        other_offset += coordinate * metadata.other_stride[index]

    chunks: list[InnerRunCursorChunk] = []
    current_row = row_begin
    while current_row < row_end:
        row_in_period = (
            coordinates[metadata.period_axis]
            if metadata.period_axis is not None
            else 0
        )
        row_count = min(
            row_end - current_row,
            metadata.period_rows - row_in_period,
        )
        chunks.append(
            InnerRunCursorChunk(
                row_begin=current_row,
                row_count=row_count,
                output_offset=output_offset,
                self_offset=self_offset,
                other_offset=other_offset,
            )
        )
        current_row += row_count
        if current_row >= row_end:
            break

        output_offset += row_count * metadata.run_length
        self_offset += row_count * metadata.self_step
        other_offset += row_count * metadata.other_step

        if metadata.period_axis is None:
            raise AssertionError("multiple chunks require a period axis")
        period_axis = metadata.period_axis
        coordinates[period_axis] += row_count
        if coordinates[period_axis] < metadata.output_shape[period_axis]:
            continue

        coordinates[period_axis] = 0
        self_offset -= (
            metadata.output_shape[period_axis] * metadata.self_step
        )
        other_offset -= (
            metadata.output_shape[period_axis] * metadata.other_step
        )
        for index in range(period_axis - 1, -1, -1):
            next_coordinate = coordinates[index] + 1
            if next_coordinate < metadata.output_shape[index]:
                coordinates[index] = next_coordinate
                self_offset += metadata.self_stride[index]
                other_offset += metadata.other_stride[index]
                break
            self_offset -= coordinates[index] * metadata.self_stride[index]
            other_offset -= coordinates[index] * metadata.other_stride[index]
            coordinates[index] = 0

    return tuple(chunks)


def period_chunk_count(
    row_begin: int, row_end: int, period_rows: int
) -> int:
    chunks = 0
    while row_begin < row_end:
        row_in_period = row_begin % period_rows
        row_begin += min(row_end - row_begin, period_rows - row_in_period)
        chunks += 1
    return chunks


def batched_period_chunk_count(
    row_begin: int,
    row_end: int,
    period_rows: int,
    batch_rows: int,
) -> int:
    batches = 0
    while row_begin < row_end:
        row_in_period = row_begin % period_rows
        chunk_rows = min(row_end - row_begin, period_rows - row_in_period)
        batches += math.ceil(chunk_rows / batch_rows)
        row_begin += chunk_rows
    return batches


def double_buffer_ub_bytes(
    tile_length: int, type_size: int, batch_rows: int = 1
) -> int:
    input_bytes = tile_length * type_size
    output_bytes = math.ceil(tile_length / 32) * 32
    mask_bytes = math.ceil(math.ceil(tile_length / 8) / 32) * 32
    select_bytes = tile_length * 2
    return (
        (1 + 2 * batch_rows) * input_bytes
        + 2 * batch_rows * output_bytes
        + mask_bytes
        + 2 * select_bytes
    )


def int32_row_batch_ub_bytes(
    tile_length: int,
    batch_rows: int,
    *,
    ub_broadcast_flat: bool,
) -> int:
    """Mirror the Host source-level UB budget for INT32 key-9 batching."""
    if tile_length <= 0 or batch_rows <= 0:
        raise ValueError("tile_length and batch_rows must be positive")
    if ub_broadcast_flat:
        flat_elements = tile_length * batch_rows
        reused_row_bytes = tile_length * 4
        flat_input_bytes = flat_elements * 4
        flat_output_bytes = _align_up(tile_length, 32) * batch_rows
        flat_mask_bytes = _align_up(math.ceil(flat_elements / 8), 32)
        flat_half_bytes = flat_elements * 2
        return (
            reused_row_bytes
            + 3 * flat_input_bytes
            + flat_output_bytes
            + 2 * flat_mask_bytes
            + 4 * flat_half_bytes
        )

    input_row_bytes = tile_length * 4
    output_row_bytes = _align_up(tile_length, 32)
    mask_bytes = _align_up(math.ceil(tile_length / 8), 32)
    half_row_bytes = tile_length * 2
    return (
        (4 + batch_rows) * input_row_bytes
        + batch_rows * output_row_bytes
        + 4 * mask_bytes
        + 5 * half_row_bytes
    )


def _int32_ub_limited_batch_rows(
    tile_length: int,
    ub_bytes: int,
    *,
    ub_broadcast_flat: bool,
) -> int:
    """Return the independent UB cap before period/core limits are applied."""
    if tile_length <= 0 or ub_bytes <= 0:
        return 1
    low = 2
    high = 0xFFFF
    selected = 1
    while low <= high:
        middle = low + (high - low) // 2
        if int32_row_batch_ub_bytes(
            tile_length,
            middle,
            ub_broadcast_flat=ub_broadcast_flat,
        ) <= ub_bytes:
            selected = middle
            low = middle + 1
        else:
            high = middle - 1
    return selected


def _selected_int32_reused_batch_rows(
    metadata: RunMetadata,
    tile_length: int,
    block_count: int,
    ub_bytes: int,
    *,
    ub_broadcast_flat: bool,
) -> int:
    if block_count <= 0 or ub_bytes <= 0:
        return 1
    semantic_limit = min(
        metadata.period_rows,
        metadata.run_count // block_count,
        (1 << 16) - 1,
    )
    ub_limit = _int32_ub_limited_batch_rows(
        tile_length,
        ub_bytes,
        ub_broadcast_flat=ub_broadcast_flat,
    )
    selected = min(semantic_limit, ub_limit)
    return selected if selected >= 2 else 1


def analyze_int32_reused_row_batch(
    metadata: RunMetadata,
    tile_length: int,
    block_count: int,
    dtype: str,
    *,
    enabled: bool,
    ub_bytes: int,
    ub_broadcast_flat: bool,
    include_coverage_details: bool = False,
) -> dict[str, Any]:
    """Explain Host selection and Device fast-path coverage for one layout.

    The selected batch size is global tiling metadata.  Device scheduling can
    still split a core range at a period boundary; a one-row period chunk uses
    the ordinary reused-row executor even when the selected batch is larger.
    This report therefore separates the Host resource caps from the actual
    per-core chunk and batch geometry.
    """
    gate_rejections: list[str] = []
    if not enabled:
        gate_rejections.append("feature-disabled")
    if dtype != "int32":
        gate_rejections.append("dtype-not-int32")
    if block_count <= 0:
        gate_rejections.append("invalid-block-dim")
    if (
        metadata.self_mode != CONTIGUOUS
        or metadata.other_mode != CONTIGUOUS
    ):
        gate_rejections.append("run-mode-not-contiguous-contiguous")

    reuse_self = metadata.self_step == 0 and metadata.other_step != 0
    reuse_other = metadata.other_step == 0 and metadata.self_step != 0
    if reuse_self == reuse_other:
        gate_rejections.append("exactly-one-row-reuse-required")
    reused_side = "self" if reuse_self else "other" if reuse_other else None
    changing_step = (
        metadata.other_step
        if reuse_self
        else metadata.self_step if reuse_other else 0
    )
    if reused_side is not None and changing_step < metadata.run_length:
        gate_rejections.append("overlapping-changing-rows")

    shortest_segment = 0
    if tile_length > 0:
        tail_length = metadata.run_length % tile_length
        shortest_segment = (
            min(metadata.run_length, tile_length)
            if tail_length == 0
            else tail_length
        )
    if reused_side is not None and shortest_segment > 0:
        maximum_source_gap_bytes = (
            changing_step - shortest_segment
        ) * 4
        maximum_output_gap_elements = (
            metadata.run_length - shortest_segment
        )
        if maximum_source_gap_bytes > 0xFFFFFFFF:
            gate_rejections.append("source-gap-overflow")
        if maximum_output_gap_elements > 0xFFFFFFFF:
            gate_rejections.append("output-gap-overflow")
    else:
        maximum_source_gap_bytes = 0
        maximum_output_gap_elements = 0

    minimum_rows_per_core = (
        metadata.run_count // block_count if block_count > 0 else 0
    )
    maximum_rows_per_core = (
        math.ceil(metadata.run_count / block_count) if block_count > 0 else 0
    )
    period_limit_rows = metadata.period_rows
    core_limit_rows = minimum_rows_per_core
    data_copy_limit_rows = 0xFFFF
    semantic_limit_rows = min(
        period_limit_rows,
        core_limit_rows,
        data_copy_limit_rows,
    )
    ub_limit_rows = _int32_ub_limited_batch_rows(
        tile_length,
        ub_bytes,
        ub_broadcast_flat=ub_broadcast_flat,
    )
    if ub_bytes <= 0:
        gate_rejections.append("ub-unavailable")
    if semantic_limit_rows < 2:
        gate_rejections.append("period-or-core-limit-below-two")
    if ub_limit_rows < 2:
        gate_rejections.append("ub-cannot-fit-two-rows")

    selected_batch_rows = 1
    if not gate_rejections:
        selected_batch_rows = min(semantic_limit_rows, ub_limit_rows)

    limiting_factors: list[str] = []
    if selected_batch_rows > 1:
        if period_limit_rows == selected_batch_rows:
            limiting_factors.append("periodRowCount")
        if core_limit_rows == selected_batch_rows:
            limiting_factors.append("minRowsPerCore")
        if data_copy_limit_rows == selected_batch_rows:
            limiting_factors.append("DataCopyPad.blockCount")
        if ub_limit_rows == selected_batch_rows:
            limiting_factors.append("UB")

    segment_count = (
        math.ceil(metadata.run_length / tile_length) if tile_length else 0
    )
    period_chunk_sizes: list[int] = []
    fast_path_rows = 0
    fallback_rows = 0
    fast_path_chunks = 0
    fallback_chunks = 0
    fast_batch_sizes: list[int] = []
    full_batch_rows = 0
    partial_batch_rows = 0
    singleton_fast_batch_rows = 0
    core_fast_path_rows: list[int] = []
    core_fast_path_batches: list[int] = []
    core_work_units: list[int] = []
    core_coverage: list[dict[str, Any]] = []
    period_chunk_size_histogram: Counter[int] = Counter()
    actual_batch_size_histogram: Counter[int] = Counter()
    full_period_chunks = 0
    core_boundary_fragment_chunks = 0
    core_boundary_fragment_rows = 0

    if block_count > 0:
        expected_core_begin = 0
        for block_index in range(block_count):
            row_begin, row_end = core_row_range(
                metadata.run_count, block_count, block_index
            )
            if row_begin != expected_core_begin or row_end < row_begin:
                raise AssertionError("core row ranges do not partition rows")
            expected_core_begin = row_end
            core_row_begin = row_begin
            core_fast_rows = 0
            core_batches = 0
            core_fallback_rows = 0
            core_full_batch_rows = 0
            core_partial_batch_rows = 0
            core_period_chunks: list[dict[str, Any]] = []
            cursor_chunks = inner_run_cursor_chunks(
                metadata, row_begin, row_end
            )
            expected_chunk_begin = row_begin
            for chunk_index, chunk in enumerate(cursor_chunks):
                if chunk.row_begin != expected_chunk_begin:
                    raise AssertionError(
                        "period chunks do not partition the core row range"
                    )
                chunk_rows = chunk.row_count
                chunk_end = chunk.row_begin + chunk_rows
                expected_chunk_begin = chunk_end
                row_in_period = chunk.row_begin % metadata.period_rows
                if chunk.output_offset != (
                    chunk.row_begin * metadata.run_length
                ):
                    raise AssertionError("chunk output base is inconsistent")
                starts_on_period_boundary = row_in_period == 0
                ends_on_period_boundary = (
                    chunk_end % metadata.period_rows == 0
                )
                if starts_on_period_boundary and ends_on_period_boundary:
                    full_period_chunks += 1
                else:
                    core_boundary_fragment_chunks += 1
                    core_boundary_fragment_rows += chunk_rows
                period_chunk_sizes.append(chunk_rows)
                period_chunk_size_histogram[chunk_rows] += 1
                chunk_batch_sizes: list[int] = []
                path = "fallback"
                if selected_batch_rows > 1 and chunk_rows > 1:
                    path = "fast"
                    fast_path_chunks += 1
                    fast_path_rows += chunk_rows
                    core_fast_rows += chunk_rows
                    completed_rows = 0
                    while completed_rows < chunk_rows:
                        current_rows = min(
                            selected_batch_rows,
                            chunk_rows - completed_rows,
                        )
                        fast_batch_sizes.append(current_rows)
                        actual_batch_size_histogram[current_rows] += 1
                        chunk_batch_sizes.append(current_rows)
                        core_batches += 1
                        if current_rows == selected_batch_rows:
                            full_batch_rows += current_rows
                            core_full_batch_rows += current_rows
                        else:
                            partial_batch_rows += current_rows
                            core_partial_batch_rows += current_rows
                        if current_rows == 1:
                            singleton_fast_batch_rows += 1
                        completed_rows += current_rows
                else:
                    fallback_chunks += 1
                    fallback_rows += chunk_rows
                    core_fallback_rows += chunk_rows
                if include_coverage_details:
                    segment_records: list[dict[str, Any]] = []
                    expected_segment_offset = 0
                    for segment_index in range(segment_count):
                        segment_offset = segment_index * tile_length
                        valid_length = min(
                            tile_length,
                            metadata.run_length - segment_offset,
                        )
                        if segment_offset != expected_segment_offset:
                            raise AssertionError(
                                "segments do not partition the run"
                            )
                        expected_segment_offset += valid_length
                        batch_count = len(chunk_batch_sizes)
                        if path == "fast":
                            segment_mte2_calls = 1 + batch_count
                            segment_mte3_calls = batch_count
                            segment_broadcast_calls = (
                                batch_count if ub_broadcast_flat else 0
                            )
                            segment_six_stage_chains = (
                                batch_count
                                if ub_broadcast_flat
                                else chunk_rows
                            )
                        else:
                            segment_mte2_calls = 1 + chunk_rows
                            segment_mte3_calls = chunk_rows
                            segment_broadcast_calls = 0
                            segment_six_stage_chains = chunk_rows
                        segment_records.append(
                            {
                                "segment_index": segment_index,
                                "segment_offset": segment_offset,
                                "valid_length": valid_length,
                                "self_offset": (
                                    chunk.self_offset + segment_offset
                                ),
                                "other_offset": (
                                    chunk.other_offset + segment_offset
                                ),
                                "output_offset": (
                                    chunk.output_offset + segment_offset
                                ),
                                "row_output_stride": metadata.run_length,
                                "last_row_output_end": (
                                    (chunk_end - 1) * metadata.run_length
                                    + segment_offset
                                    + valid_length
                                ),
                                "covered_output_elements": (
                                    chunk_rows * valid_length
                                ),
                                "mte2_calls": segment_mte2_calls,
                                "ub_broadcast_calls": (
                                    segment_broadcast_calls
                                ),
                                "six_stage_chains": (
                                    segment_six_stage_chains
                                ),
                                "mte3_calls": segment_mte3_calls,
                            }
                        )
                    if expected_segment_offset != metadata.run_length:
                        raise AssertionError(
                            "segments do not cover the complete run"
                        )
                    core_period_chunks.append(
                        {
                            "chunk_index": chunk_index,
                            "period_index": (
                                chunk.row_begin // metadata.period_rows
                            ),
                            "row_begin": chunk.row_begin,
                            "row_end": chunk_end,
                            "row_count": chunk_rows,
                            "row_in_period": row_in_period,
                            "starts_on_period_boundary": (
                                starts_on_period_boundary
                            ),
                            "ends_on_period_boundary": (
                                ends_on_period_boundary
                            ),
                            "output_offset": chunk.output_offset,
                            "self_offset": chunk.self_offset,
                            "other_offset": chunk.other_offset,
                            "path": path,
                            "batch_sizes": chunk_batch_sizes,
                            "segments": segment_records,
                        }
                    )
            if expected_chunk_begin != row_end:
                raise AssertionError(
                    "period chunks do not cover the core row range"
                )
            core_fast_path_rows.append(core_fast_rows)
            core_fast_path_batches.append(core_batches)
            core_units = (
                core_batches + core_fallback_rows
            ) * segment_count
            core_work_units.append(core_units)
            if include_coverage_details:
                core_mte2_calls = sum(
                    segment["mte2_calls"]
                    for chunk in core_period_chunks
                    for segment in chunk["segments"]
                )
                core_mte3_calls = sum(
                    segment["mte3_calls"]
                    for chunk in core_period_chunks
                    for segment in chunk["segments"]
                )
                core_broadcast_calls = sum(
                    segment["ub_broadcast_calls"]
                    for chunk in core_period_chunks
                    for segment in chunk["segments"]
                )
                core_six_stage_chains = sum(
                    segment["six_stage_chains"]
                    for chunk in core_period_chunks
                    for segment in chunk["segments"]
                )
                core_chunk_histogram = Counter(
                    chunk["row_count"] for chunk in core_period_chunks
                )
                core_batch_histogram = Counter(
                    batch_rows
                    for chunk in core_period_chunks
                    for batch_rows in chunk["batch_sizes"]
                )
                core_coverage.append(
                    {
                        "block_index": block_index,
                        "row_begin": core_row_begin,
                        "row_end": row_end,
                        "row_count": row_end - core_row_begin,
                        "starts_on_period_boundary": (
                            core_row_begin % metadata.period_rows == 0
                        ),
                        "ends_on_period_boundary": (
                            row_end % metadata.period_rows == 0
                        ),
                        "period_chunk_count": len(core_period_chunks),
                        "period_chunk_size_histogram": {
                            str(size): count
                            for size, count in sorted(
                                core_chunk_histogram.items()
                            )
                        },
                        "fast_path_rows": core_fast_rows,
                        "fallback_rows": core_fallback_rows,
                        "fast_batch_count": core_batches,
                        "actual_batch_size_histogram": {
                            str(size): count
                            for size, count in sorted(
                                core_batch_histogram.items()
                            )
                        },
                        "full_batch_rows": core_full_batch_rows,
                        "partial_batch_rows": core_partial_batch_rows,
                        "work_units": core_units,
                        "mte2_calls": core_mte2_calls,
                        "ub_broadcast_calls": core_broadcast_calls,
                        "six_stage_chains": core_six_stage_chains,
                        "mte3_calls": core_mte3_calls,
                        "covered_output_elements": (
                            (row_end - core_row_begin)
                            * metadata.run_length
                        ),
                        "period_chunks": core_period_chunks,
                    }
                )
        if expected_core_begin != metadata.run_count:
            raise AssertionError("core row ranges do not cover all rows")

    fast_batch_count = len(fast_batch_sizes)
    total_rows = metadata.run_count
    routed_rows = fast_path_rows + fallback_rows
    if routed_rows != total_rows:
        raise AssertionError("INT32 batch coverage does not match run_count")
    fast_path_row_ratio = (
        fast_path_rows / total_rows if total_rows else 0.0
    )
    full_batch_row_ratio = (
        full_batch_rows / total_rows if total_rows else 0.0
    )
    average_actual_batch_rows = (
        fast_path_rows / fast_batch_count if fast_batch_count else 0.0
    )
    batch_slot_utilization = (
        fast_path_rows / (fast_batch_count * selected_batch_rows)
        if fast_batch_count and selected_batch_rows > 0
        else 0.0
    )
    # One fast period chunk loads the reused row once; each batch loads the
    # changing rectangle and writes one output rectangle. Singleton chunks use
    # the ordinary reused-row executor. Multiply calls by segment count because
    # every run segment repeats the same row/chunk geometry.
    fast_mte2_calls = (fast_path_chunks + fast_batch_count) * segment_count
    fallback_mte2_calls = (
        fallback_chunks + fallback_rows
    ) * segment_count
    mte3_calls = (fast_batch_count + fallback_rows) * segment_count
    broadcast_calls = (
        fast_batch_count * segment_count if ub_broadcast_flat else 0
    )
    six_stage_chains = (
        (
            fast_batch_count
            if ub_broadcast_flat
            else fast_path_rows
        )
        + fallback_rows
    ) * segment_count

    segment_coverage: list[dict[str, Any]] = []
    covered_output_elements = 0
    expected_segment_offset = 0
    for segment_index in range(segment_count):
        segment_offset = segment_index * tile_length
        valid_length = min(
            tile_length, metadata.run_length - segment_offset
        )
        if segment_offset != expected_segment_offset:
            raise AssertionError("segment coverage contains a gap")
        expected_segment_offset += valid_length
        segment_elements = total_rows * valid_length
        covered_output_elements += segment_elements
        segment_coverage.append(
            {
                "segment_index": segment_index,
                "segment_offset": segment_offset,
                "valid_length": valid_length,
                "fast_path_rows": fast_path_rows,
                "fallback_rows": fallback_rows,
                "covered_output_elements": segment_elements,
                "estimated_fast_mte2_calls": (
                    fast_path_chunks + fast_batch_count
                ),
                "estimated_fallback_mte2_calls": (
                    fallback_chunks + fallback_rows
                ),
                "estimated_ub_broadcast_calls": (
                    fast_batch_count if ub_broadcast_flat else 0
                ),
                "estimated_six_stage_chains": (
                    fast_batch_count if ub_broadcast_flat else fast_path_rows
                ) + fallback_rows,
                "estimated_mte3_calls": fast_batch_count + fallback_rows,
            }
        )
    expected_output_elements = total_rows * metadata.run_length
    coverage_exact = (
        expected_segment_offset == metadata.run_length
        and covered_output_elements == expected_output_elements
    )
    if not coverage_exact:
        raise AssertionError("segment coverage does not cover output exactly")
    if include_coverage_details:
        if sum(core["covered_output_elements"] for core in core_coverage) != (
            expected_output_elements
        ):
            raise AssertionError("per-core output coverage is inconsistent")
        if sum(core["mte2_calls"] for core in core_coverage) != (
            fast_mte2_calls + fallback_mte2_calls
        ):
            raise AssertionError("per-core MTE2 call count is inconsistent")
        if sum(core["mte3_calls"] for core in core_coverage) != mte3_calls:
            raise AssertionError("per-core MTE3 call count is inconsistent")
        if sum(
            core["ub_broadcast_calls"] for core in core_coverage
        ) != broadcast_calls:
            raise AssertionError(
                "per-core UB broadcast call count is inconsistent"
            )
        if sum(
            core["six_stage_chains"] for core in core_coverage
        ) != six_stage_chains:
            raise AssertionError(
                "per-core six-stage chain count is inconsistent"
            )

    selected_ub_bytes = int32_row_batch_ub_bytes(
        tile_length,
        selected_batch_rows,
        ub_broadcast_flat=ub_broadcast_flat,
    ) if tile_length > 0 else 0
    return {
        "eligible": not gate_rejections,
        "fast_path_enabled": selected_batch_rows > 1,
        "gate_rejections": gate_rejections,
        "reused_side": reused_side,
        "changing_side": (
            "other" if reused_side == "self"
            else "self" if reused_side == "other"
            else None
        ),
        "tile_length": tile_length,
        "segment_count": segment_count,
        "period_row_count": metadata.period_rows,
        "row_count": metadata.run_count,
        "block_dim": block_count,
        "min_rows_per_core": minimum_rows_per_core,
        "max_rows_per_core": maximum_rows_per_core,
        "period_limit_rows": period_limit_rows,
        "core_limit_rows": core_limit_rows,
        "data_copy_limit_rows": data_copy_limit_rows,
        "semantic_limit_rows": semantic_limit_rows,
        "ub_limit_rows": ub_limit_rows,
        "selected_batch_rows": selected_batch_rows,
        "limiting_factors": limiting_factors,
        "platform_ub_bytes": ub_bytes,
        "selected_ub_bytes": selected_ub_bytes,
        "ub_headroom_bytes": ub_bytes - selected_ub_bytes,
        "maximum_source_gap_bytes": maximum_source_gap_bytes,
        "maximum_output_gap_elements": maximum_output_gap_elements,
        "period_chunk_count": len(period_chunk_sizes),
        "period_chunk_rows_min": min(period_chunk_sizes, default=0),
        "period_chunk_rows_max": max(period_chunk_sizes, default=0),
        "period_chunk_size_histogram": {
            str(size): count
            for size, count in sorted(period_chunk_size_histogram.items())
        },
        "full_period_chunk_count": full_period_chunks,
        "core_boundary_fragment_chunk_count": (
            core_boundary_fragment_chunks
        ),
        "core_boundary_fragment_rows": core_boundary_fragment_rows,
        "fast_path_chunk_count": fast_path_chunks,
        "fallback_chunk_count": fallback_chunks,
        "fast_path_rows": fast_path_rows,
        "fallback_rows": fallback_rows,
        "fast_path_row_ratio": fast_path_row_ratio,
        "fast_batch_count": fast_batch_count,
        "full_batch_rows": full_batch_rows,
        "partial_batch_rows": partial_batch_rows,
        "singleton_fast_batch_rows": singleton_fast_batch_rows,
        "full_batch_row_ratio": full_batch_row_ratio,
        "actual_batch_rows_min": min(fast_batch_sizes, default=0),
        "actual_batch_rows_max": max(fast_batch_sizes, default=0),
        "actual_batch_size_histogram": {
            str(size): count
            for size, count in sorted(actual_batch_size_histogram.items())
        },
        "average_actual_batch_rows": average_actual_batch_rows,
        "batch_slot_utilization": batch_slot_utilization,
        "core_fast_path_rows_min": min(core_fast_path_rows, default=0),
        "core_fast_path_rows_max": max(core_fast_path_rows, default=0),
        "core_fast_path_batches_min": min(
            core_fast_path_batches, default=0
        ),
        "core_fast_path_batches_max": max(
            core_fast_path_batches, default=0
        ),
        "work_units": sum(core_work_units),
        "work_units_per_core_min": min(core_work_units, default=0),
        "work_units_per_core_max": max(core_work_units, default=0),
        "estimated_fast_mte2_calls": fast_mte2_calls,
        "estimated_fallback_mte2_calls": fallback_mte2_calls,
        "estimated_mte3_calls": mte3_calls,
        "estimated_ub_broadcast_calls": broadcast_calls,
        "estimated_six_stage_chains": six_stage_chains,
        "expected_output_elements": expected_output_elements,
        "covered_output_elements": covered_output_elements,
        "coverage_exact": coverage_exact,
        "segment_coverage": segment_coverage,
        "core_coverage": core_coverage if include_coverage_details else None,
        "coverage_detail_level": (
            "core-period-segment" if include_coverage_details else "aggregate"
        ),
        "estimate_scope": "Host selection plus source-level Device calls",
    }


def analyze_int32_compact_batch(
    metadata: RunMetadata,
    tile_length: int,
    dtype: str,
    batch_analysis: dict[str, Any],
    *,
    ub_broadcast_flat: bool,
    ub_bytes: int,
) -> dict[str, Any]:
    """Bound removing per-row padding from one INT32 period.

    This is deliberately a shadow model. It cannot select a production policy
    until the standalone device probe verifies CANN 8.5 Broadcast support for
    an unaligned inner extent.
    """
    rejections: list[str] = []
    if dtype != "int32":
        rejections.append("dtype-not-int32")
    if not ub_broadcast_flat:
        rejections.append("ub-broadcast-flat-disabled")
    if not batch_analysis["fast_path_enabled"]:
        rejections.append("int32-row-batch-ineligible")
    if batch_analysis["segment_count"] != 1:
        rejections.append("segment-count-not-one")
    if batch_analysis["selected_batch_rows"] != metadata.period_rows:
        rejections.append("batch-does-not-cover-period")
    if tile_length <= metadata.run_length:
        rejections.append("no-row-padding-to-remove")

    reuse_self = metadata.self_step == 0 and metadata.other_step != 0
    reuse_other = metadata.other_step == 0 and metadata.self_step != 0
    changing_step = (
        metadata.other_step
        if reuse_self
        else metadata.self_step if reuse_other else 0
    )
    if changing_step != metadata.run_length:
        rejections.append("changing-period-not-contiguous")

    alignment_elements = VECTOR_BYTES // DTYPE_BYTES["int32"]
    period_rows = metadata.period_rows
    padded_period_elements = period_rows * tile_length
    logical_period_elements = period_rows * metadata.run_length
    compact_compute_elements = _align_up(
        logical_period_elements, alignment_elements
    )
    full_chunks = batch_analysis["full_period_chunk_count"]
    full_chunk_rows = full_chunks * period_rows
    residual_rows = metadata.run_count - full_chunk_rows
    current_compute_elements = metadata.run_count * tile_length
    candidate_compute_elements = (
        full_chunks * compact_compute_elements
        + residual_rows * tile_length
    )
    current_broadcast_elements = current_compute_elements
    candidate_broadcast_elements = (
        full_chunks * logical_period_elements
        + residual_rows * tile_length
    )

    reused_row_bytes = _align_up(
        metadata.run_length * DTYPE_BYTES["int32"],
        DATA_COPY_ALIGN_BYTES,
    )
    flat_input_bytes = compact_compute_elements * DTYPE_BYTES["int32"]
    flat_output_bytes = _align_up(
        compact_compute_elements, DATA_COPY_ALIGN_BYTES
    )
    flat_mask_bytes = _align_up(
        math.ceil(compact_compute_elements / 8),
        DATA_COPY_ALIGN_BYTES,
    )
    flat_half_bytes = compact_compute_elements * 2
    compact_ub_bytes = (
        reused_row_bytes
        + 3 * flat_input_bytes
        + flat_output_bytes
        + 2 * flat_mask_bytes
        + 4 * flat_half_bytes
    )
    if compact_ub_bytes > ub_bytes:
        rejections.append("ub-budget")
    if full_chunks == 0:
        rejections.append("no-full-period-chunk")

    compute_reduction = (
        1 - candidate_compute_elements / current_compute_elements
        if current_compute_elements
        else 0.0
    )
    broadcast_reduction = (
        1 - candidate_broadcast_elements / current_broadcast_elements
        if current_broadcast_elements
        else 0.0
    )
    probe_threshold = 0.08
    if compute_reduction < probe_threshold:
        rejections.append("optimistic-bound-below-eight-percent")

    device_contract_risks: list[str] = []
    if (
        metadata.run_length * DTYPE_BYTES["int32"]
    ) % DATA_COPY_ALIGN_BYTES != 0:
        device_contract_risks.append("broadcast-inner-bytes-not-32b-aligned")

    return {
        "eligible_for_micro_probe": not rejections,
        "production_eligible": False,
        "rejection_reasons": rejections,
        "device_contract_risks": device_contract_risks,
        "period_rows": period_rows,
        "logical_row_elements": metadata.run_length,
        "padded_row_elements": tile_length,
        "padded_period_elements": padded_period_elements,
        "logical_period_elements": logical_period_elements,
        "compact_compute_elements": compact_compute_elements,
        "full_period_chunk_count": full_chunks,
        "full_period_row_ratio": (
            full_chunk_rows / metadata.run_count
            if metadata.run_count
            else 0.0
        ),
        "current_compute_elements": current_compute_elements,
        "candidate_compute_elements": candidate_compute_elements,
        "compute_element_reduction_ratio": compute_reduction,
        "current_broadcast_elements": current_broadcast_elements,
        "candidate_broadcast_elements": candidate_broadcast_elements,
        "broadcast_element_reduction_ratio": broadcast_reduction,
        "current_ub_bytes": batch_analysis["selected_ub_bytes"],
        "compact_ub_bytes": compact_ub_bytes,
        "compact_ub_headroom_bytes": ub_bytes - compact_ub_bytes,
        "optimistic_task_reduction_bound": compute_reduction,
        "micro_probe_retention_threshold": probe_threshold,
        "estimate_scope": (
            "full-period compact Vector/Broadcast element counts; GM bytes "
            "and source-level API call counts are unchanged"
        ),
    }


def choose_pipelined_batch_rows(
    metadata: RunMetadata,
    tile_length: int,
    type_size: int,
    block_count: int,
    configured_batch_rows: int,
) -> int:
    """Mirror Host period-tile selection for key 10/11."""
    reuse_self = metadata.self_step == 0 and metadata.other_step != 0
    changing_step = metadata.other_step if reuse_self else metadata.self_step
    if changing_step < metadata.run_length:
        return 1
    if (changing_step - metadata.run_length) * type_size > (2**32 - 1):
        return 1

    rows_per_core = metadata.run_count // block_count
    batch_rows = max(
        min(configured_batch_rows, metadata.period_rows, rows_per_core), 1
    )
    while (
        batch_rows > 1
        and double_buffer_ub_bytes(
            tile_length, type_size, batch_rows
        ) > UB_LIMIT_BYTES
    ):
        batch_rows -= 1
    return batch_rows


def _coalesce_operand(
    outer_stride: int, inner_stride: int, inner_extent: int
) -> bool:
    return (outer_stride == 0 and inner_stride == 0) or (
        outer_stride == inner_stride * inner_extent
    )


def _broadcast_state(self_stride: int, other_stride: int) -> str:
    self_state = "V" if self_stride != 0 else "B"
    other_state = "V" if other_stride != 0 else "B"
    return f"{self_state}{other_state}"


def normalized_broadcast_runs(
    output_shape: tuple[int, ...],
    self_stride: tuple[int, ...],
    other_stride: tuple[int, ...],
) -> tuple[BroadcastRun, ...]:
    """Remove identity axes and coalesce adjacent dense broadcast states.

    Equal VV/VB/BV labels alone are insufficient: each operand must also be
    broadcast across both axes or physically contiguous across their boundary.
    This is the Host-side layout normalization that a future C++ tiler should
    perform before selecting a finite kernel policy.
    """
    axes = [
        BroadcastRun(
            state=_broadcast_state(self_step, other_step),
            extent=extent,
            self_stride=self_step,
            other_stride=other_step,
            raw_axes=(index,),
        )
        for index, (extent, self_step, other_step) in enumerate(
            zip(output_shape, self_stride, other_stride)
        )
        if extent != 1
    ]
    if not axes:
        return ()

    groups: list[BroadcastRun] = [axes[-1]]
    for outer in reversed(axes[:-1]):
        inner = groups[0]
        if (
            outer.state == inner.state
            and _coalesce_operand(
                outer.self_stride, inner.self_stride, inner.extent
            )
            and _coalesce_operand(
                outer.other_stride, inner.other_stride, inner.extent
            )
        ):
            groups[0] = BroadcastRun(
                state=inner.state,
                extent=outer.extent * inner.extent,
                self_stride=inner.self_stride,
                other_stride=inner.other_stride,
                raw_axes=outer.raw_axes + inner.raw_axes,
            )
        else:
            groups.insert(0, outer)
    return tuple(groups)


def coalesced_axes(
    output_shape: tuple[int, ...],
    self_stride: tuple[int, ...],
    other_stride: tuple[int, ...],
) -> list[dict[str, int]]:
    return [
        {
            "extent": run.extent,
            "self_stride": run.self_stride,
            "other_stride": run.other_stride,
        }
        for run in normalized_broadcast_runs(
            output_shape, self_stride, other_stride
        )
    ]


def axis_stride_pattern(
    output_shape: tuple[int, ...],
    self_stride: tuple[int, ...],
    other_stride: tuple[int, ...],
) -> list[str]:
    suffix = 1
    reversed_patterns: list[str] = []
    for extent, self_step, other_step in zip(
        reversed(output_shape), reversed(self_stride), reversed(other_stride)
    ):
        def classify(step: int) -> str:
            if extent == 1:
                return "I"
            if step == 0:
                return "B"
            if step == suffix:
                return "C"
            return "G"

        reversed_patterns.append(f"{classify(self_step)}/{classify(other_step)}")
        suffix *= extent
    return list(reversed(reversed_patterns))


def _mode_name(mode: int) -> str:
    return "scalar" if mode == SCALAR else "contiguous"


def _row_step_kind(step: int, mode: int, run_length: int) -> str:
    if step == 0:
        return "reused"
    if mode == SCALAR and step == 1:
        return "scalar-strip"
    if mode == CONTIGUOUS and step == run_length:
        return "row-contiguous"
    return "general"


def _align_up(value: int, alignment: int) -> int:
    return math.ceil(value / alignment) * alignment if value else 0


def _balanced_work_range(work_units: int, cores: int) -> tuple[int, int]:
    if work_units == 0:
        return 0, 0
    active_cores = max(min(work_units, cores), 1)
    per_core, extra = divmod(work_units, active_cores)
    return per_core, per_core + int(extra != 0)


def _current_policy_name(key: int | None) -> str:
    return {
        None: "GRAPH_FAILED_RAW_RANK",
        0: "CONTIGUOUS",
        1: "ALIGNED_ONE_TILE",
        2: "SELF_SCALAR",
        3: "OTHER_SCALAR",
        4: "GENERAL_ELEMENTWISE_ADDRESSING",
        5: "SELF_FLAT_REPEAT",
        6: "OTHER_FLAT_REPEAT",
        7: "SELF_UNALIGNED_REPEAT",
        8: "OTHER_UNALIGNED_REPEAT",
        9: "INNER_RUN_ROW_PERIOD",
        10: "INNER_RUN_REUSED_SELF_PIPELINE",
        11: "INNER_RUN_REUSED_OTHER_PIPELINE",
        14: "MATERIALIZED_PERIOD_SELF",
        15: "MATERIALIZED_PERIOD_OTHER",
        16: "PADDED_MATERIALIZED_PERIOD_SELF",
        17: "PADDED_MATERIALIZED_PERIOD_OTHER",
        18: "CROSS_PERIOD_SELF_SCALAR",
        19: "CROSS_PERIOD_OTHER_SCALAR",
    }[key]


def _estimate_current_policy(
    *,
    key: int | None,
    total: int,
    tile_length: int,
    block_count: int,
    segment_count: int,
    batch_rows: int,
    type_size: int,
    metadata: RunMetadata | None,
) -> dict[str, Any] | None:
    """Estimate source-level API issue counts, not hardware instructions."""
    if key is None:
        return None
    if total == 0:
        return {
            "policy": _current_policy_name(key),
            "mte2_calls": 0,
            "vector_calls": 0,
            "mte3_calls": 0,
            "mte2_bytes": 0,
            "mte3_bytes": 0,
            "scalar_gm_read_bytes": 0,
            "scalar_element_loads": 0,
            "work_units": 0,
            "work_units_per_core_min": 0,
            "work_units_per_core_max": 0,
            "estimated_issue_count": 0,
            "estimate_scope": "source-level API calls",
        }

    scalar_element_loads = 0
    scalar_gm_read_bytes = 0
    if metadata is None:
        work_units = math.ceil(total / tile_length)
        mte2_calls = 2 * work_units
        if key in (2, 3):
            mte2_calls = work_units
            scalar_element_loads = 1
        if key == 4:
            mte2_calls = 0
            scalar_element_loads = 2 * total
            scalar_gm_read_bytes = 2 * total * type_size
        minimum, maximum = _balanced_work_range(work_units, block_count)
        vector_calls = work_units
        mte3_calls = work_units
        mte2_bytes = 2 * total * type_size
        if key in (2, 3):
            mte2_bytes = total * type_size
            scalar_gm_read_bytes = type_size
        if key == 4:
            mte2_bytes = 0
        mte3_bytes = total
    else:
        if key in {
            CROSS_PERIOD_SELF_SCALAR_KEY,
            CROSS_PERIOD_OTHER_SCALAR_KEY,
        }:
            period_count = metadata.period_count
            dense_elements = metadata.period_rows * metadata.run_length
            scalar_elements = period_count * metadata.period_rows
            mte2_calls = block_count + period_count
            mte2_bytes = (
                block_count * dense_elements + scalar_elements
            ) * type_size
            vector_calls = metadata.run_count
            mte3_calls = period_count
            mte3_bytes = total
            work_units = period_count
            minimum, maximum = _balanced_work_range(
                work_units, block_count
            )
            scalar_element_loads = 0
            scalar_gm_read_bytes = 0
            estimated_issue_count = (
                mte2_calls + vector_calls + mte3_calls
            )
            return {
                "policy": _current_policy_name(key),
                "mte2_calls": mte2_calls,
                "vector_calls": vector_calls,
                "mte3_calls": mte3_calls,
                "mte2_bytes": mte2_bytes,
                "mte3_bytes": mte3_bytes,
                "scalar_gm_read_bytes": scalar_gm_read_bytes,
                "scalar_element_loads": scalar_element_loads,
                "work_units": work_units,
                "work_units_per_core_min": minimum,
                "work_units_per_core_max": maximum,
                "estimated_issue_count": estimated_issue_count,
                "estimate_scope": "source-level API calls",
            }

        core_rows = [
            core_row_range(metadata.run_count, block_count, block)
            for block in range(block_count)
        ]
        chunks_per_core = [
            period_chunk_count(begin, end, metadata.period_rows)
            for begin, end in core_rows
        ]
        batches_per_core = [
            batched_period_chunk_count(
                begin, end, metadata.period_rows, batch_rows
            )
            for begin, end in core_rows
        ]
        rows_per_core = [end - begin for begin, end in core_rows]
        segments = max(segment_count, 1)
        chunk_count = sum(chunks_per_core) * segments
        base_chunk_count = sum(chunks_per_core)
        row_count = sum(rows_per_core) * segments
        batch_count = sum(batches_per_core) * segments
        scalar_mode = (
            metadata.self_mode == SCALAR or metadata.other_mode == SCALAR
        )
        exactly_one_reused = (
            metadata.self_step == 0
        ) != (metadata.other_step == 0)

        vector_calls = row_count
        if key in (REUSED_SELF_DOUBLE_BUFFER_KEY,
                   REUSED_OTHER_DOUBLE_BUFFER_KEY):
            mte2_calls = chunk_count + batch_count
            mte2_bytes = (
                total + base_chunk_count * metadata.run_length
            ) * type_size
            mte3_calls = batch_count
            work_per_core = [value * segments for value in batches_per_core]
        elif scalar_mode:
            contiguous_step = (
                metadata.other_step
                if metadata.self_mode == SCALAR
                else metadata.self_step
            )
            mte2_calls = (
                chunk_count if contiguous_step == 0 else row_count
            )
            scalar_element_loads = row_count
            scalar_gm_read_bytes = row_count * type_size
            mte2_bytes = (
                base_chunk_count * metadata.run_length
                if contiguous_step == 0
                else total
            ) * type_size
            mte3_calls = batch_count if batch_rows > 1 else row_count
            work_per_core = [
                (batches if batch_rows > 1 else rows) * segments
                for batches, rows in zip(batches_per_core, rows_per_core)
            ]
        else:
            mte2_calls = (
                chunk_count + row_count
                if exactly_one_reused
                else 2 * row_count
            )
            mte2_bytes = (
                total + base_chunk_count * metadata.run_length
                if exactly_one_reused
                else 2 * total
            ) * type_size
            mte3_calls = row_count
            work_per_core = [value * segments for value in rows_per_core]
        work_units = sum(work_per_core)
        minimum = min(work_per_core, default=0)
        maximum = max(work_per_core, default=0)
        mte3_bytes = total

    estimated_issue_count = (
        mte2_calls + vector_calls + mte3_calls + scalar_element_loads
    )
    return {
        "policy": _current_policy_name(key),
        "mte2_calls": mte2_calls,
        "vector_calls": vector_calls,
        "mte3_calls": mte3_calls,
        "mte2_bytes": mte2_bytes,
        "mte3_bytes": mte3_bytes,
        "scalar_gm_read_bytes": scalar_gm_read_bytes,
        "scalar_element_loads": scalar_element_loads,
        "work_units": work_units,
        "work_units_per_core_min": minimum,
        "work_units_per_core_max": maximum,
        "estimated_issue_count": estimated_issue_count,
        "estimate_scope": "source-level API calls",
    }


def _side_stride(run: BroadcastRun, side: str) -> int:
    return run.self_stride if side == "self" else run.other_stride


def _side_is_contiguous(runs: tuple[BroadcastRun, ...], side: str) -> bool:
    expected_stride = 1
    for run in reversed(runs):
        if _side_stride(run, side) != expected_stride:
            return False
        expected_stride *= run.extent
    return True


def _materialization_vector_calls(
    runs: tuple[BroadcastRun, ...], side: str
) -> int:
    """Estimate calls needed to expand one dense source into output order.

    A scalar can be filled in one Duplicate. Repeating an existing vector block
    uses logarithmic doubling. If an outer varying run owns distinct blocks,
    the inner expansion must be repeated for every outer coordinate.
    """
    unique_elements = math.prod(
        run.extent for run in runs if _side_stride(run, side) != 0
    )
    if unique_elements == 1:
        return 1

    calls = 0
    inner_output_extent = 1
    for run in reversed(runs):
        if _side_stride(run, side) == 0:
            if inner_output_extent == 1:
                calls += 1
            else:
                calls += math.ceil(math.log2(run.extent))
        else:
            calls *= run.extent
        inner_output_extent *= run.extent
    return calls


def _materialized_period_candidates(
    runs: tuple[BroadcastRun, ...],
    *,
    total: int,
    self_length: int,
    other_length: int,
    type_size: int,
    dtype: str,
    current_key: int | None,
    available_cores: int,
    current_issue_count: int | None,
    current_core_count: int,
) -> list[dict[str, Any]]:
    """Enumerate suffixes accepted by the experimental materialized policy."""
    candidates: list[dict[str, Any]] = []
    if total == 0 or len(runs) < 2:
        return candidates

    for begin in range(len(runs) - 1):
        tile_runs = runs[begin:]
        tile_elements = math.prod(run.extent for run in tile_runs)
        if tile_elements <= 1 or total % tile_elements != 0:
            continue
        self_contiguous = _side_is_contiguous(tile_runs, "self")
        other_contiguous = _side_is_contiguous(tile_runs, "other")
        if self_contiguous == other_contiguous:
            continue

        materialized_side = "other" if self_contiguous else "self"
        saw_materialized_broadcast = False
        repeated_block_topology = True
        for run in reversed(tile_runs):
            side_stride = _side_stride(run, materialized_side)
            if side_stride == 0:
                saw_materialized_broadcast = True
            elif saw_materialized_broadcast:
                repeated_block_topology = False
                break
        unique_elements = math.prod(
            run.extent
            for run in tile_runs
            if _side_stride(run, materialized_side) != 0
        )
        materialize_calls = _materialization_vector_calls(
            tile_runs, materialized_side
        )
        tile_count = total // tile_elements
        repeat_factor = tile_elements // unique_elements
        vector_elements = VECTOR_BYTES // type_size
        uses_padded_rows = (unique_elements * type_size) % 32 != 0
        padded_repeat_elements = (
            _align_up(unique_elements, vector_elements)
            if uses_padded_rows
            else 0
        )
        execution_tile_elements = (
            repeat_factor * padded_repeat_elements
            if uses_padded_rows
            else _align_up(tile_elements, vector_elements)
        )
        input_bytes = execution_tile_elements * type_size
        output_bytes = _align_up(execution_tile_elements, 32)
        mask_bytes = _align_up(
            math.ceil(execution_tile_elements / 8), 32
        )
        select_bytes = execution_tile_elements * 2
        materialization_bytes = 2 * input_bytes
        peak_ub_bytes = (
            3 * input_bytes
            + output_bytes
            + mask_bytes
            + 2 * select_bytes
        )
        mte2_per_tile = 1 + int(unique_elements > 1)
        mte2_calls = tile_count * mte2_per_tile
        scalar_element_loads = tile_count if unique_elements == 1 else 0
        scalar_gm_read_bytes = scalar_element_loads * type_size
        mte2_bytes = tile_count * (
            tile_elements * type_size
            + (unique_elements * type_size if unique_elements > 1 else 0)
        )
        compare_calls = tile_count
        mte3_calls = tile_count
        mte3_bytes = total
        total_materialize_calls = tile_count * materialize_calls
        estimated_issue_count = (
            mte2_calls
            + compare_calls
            + mte3_calls
            + total_materialize_calls
            + scalar_element_loads
        )
        minimum, maximum = _balanced_work_range(
            tile_count, available_cores
        )
        rejection_reasons: list[str] = []
        if not repeated_block_topology or not saw_materialized_broadcast:
            rejection_reasons.append("not-repeated-contiguous-block")
        if dtype not in {"float16", "float32"}:
            rejection_reasons.append("dtype-not-fp16-or-fp32")
        if current_key not in {
            INNER_RUN_KEY,
            REUSED_SELF_DOUBLE_BUFFER_KEY,
            REUSED_OTHER_DOUBLE_BUFFER_KEY,
        }:
            rejection_reasons.append("current-path-not-inner-run")
        contiguous_length = (
            other_length if materialized_side == "self" else self_length
        )
        materialized_length = (
            self_length if materialized_side == "self" else other_length
        )
        if contiguous_length != total:
            rejection_reasons.append("contiguous-side-not-output-sized")
        if materialized_length != tile_count * unique_elements:
            rejection_reasons.append("materialized-side-not-period-dense")
        if uses_padded_rows and repeat_factor > 0xFFFF:
            rejection_reasons.append("padded-2d-block-count")
        if peak_ub_bytes > MATERIALIZED_KNOWN_UB_LIMIT_BYTES:
            rejection_reasons.append("ub-budget")
        # More than eight expansion calls per output tile usually describes a
        # scalar strip or alternating gather, not the cheap repeated-block
        # materialization this policy is intended to test first.
        if materialize_calls > 8:
            rejection_reasons.append("materialization-too-fragmented")
        if materialize_calls + 4 >= 2 * repeat_factor:
            rejection_reasons.append("insufficient-repeat-factor-benefit")
        if (
            current_issue_count is not None
            and estimated_issue_count >= current_issue_count
        ):
            rejection_reasons.append("no-estimated-issue-reduction")
        candidate_core_count = max(min(tile_count, available_cores), 1)
        if (
            current_issue_count is not None
            and math.ceil(estimated_issue_count / candidate_core_count)
            >= math.ceil(current_issue_count / current_core_count)
        ):
            rejection_reasons.append("per-core-cost-or-parallelism")

        reduction = None
        if current_issue_count:
            reduction = 1.0 - estimated_issue_count / current_issue_count
        candidates.append(
            {
                "policy": (
                    f"PADDED_MATERIALIZED_PERIOD_{materialized_side.upper()}"
                    if uses_padded_rows
                    else f"MATERIALIZED_PERIOD_{materialized_side.upper()}"
                ),
                "run_begin": begin,
                "run_states": [run.state for run in tile_runs],
                "tile_elements": tile_elements,
                "aligned_tile_elements": execution_tile_elements,
                "execution_tile_elements": execution_tile_elements,
                "uses_padded_rows": uses_padded_rows,
                "padded_repeat_elements": padded_repeat_elements,
                "tile_count": tile_count,
                "materialized_side": materialized_side,
                "materialized_unique_elements": unique_elements,
                "materialization_vector_calls_per_tile": materialize_calls,
                "mte2_calls": mte2_calls,
                "mte2_bytes": mte2_bytes,
                "scalar_element_loads": scalar_element_loads,
                "scalar_gm_read_bytes": scalar_gm_read_bytes,
                "vector_compare_calls": compare_calls,
                "vector_materialization_calls": total_materialize_calls,
                "mte3_calls": mte3_calls,
                "mte3_bytes": mte3_bytes,
                "ub_materialization_bytes": materialization_bytes,
                "estimated_peak_ub_bytes": peak_ub_bytes,
                "work_units": tile_count,
                "work_units_per_core_min": minimum,
                "work_units_per_core_max": maximum,
                "estimated_issue_count": estimated_issue_count,
                "estimated_issue_reduction_ratio": reduction,
                "eligible": not rejection_reasons,
                "rejection_reasons": rejection_reasons,
                "estimate_scope": "source-level API calls",
            }
        )
    return candidates


def build_pattern_report(
    self_shape: tuple[int, ...],
    other_shape: tuple[int, ...],
    dtype: str,
    *,
    available_cores: int = 40,
    configured_batch_rows: int = 8,
    double_buffer_enabled: bool = False,
    cross_scalar_period_enabled: bool = False,
    int32_reused_row_batch_enabled: bool = False,
    int32_ub_broadcast_flat_enabled: bool = False,
    int32_max_tile_elements: int = 0,
    int32_coverage_details_enabled: bool = False,
    platform_ub_bytes: int = 192 * 1024,
) -> dict[str, Any]:
    if dtype not in DTYPE_BYTES:
        raise ValueError(f"unsupported dtype: {dtype}")
    if configured_batch_rows not in (1, 4, 8):
        raise ValueError("configured_batch_rows must be 1, 4, or 8")
    if platform_ub_bytes < 0:
        raise ValueError("platform_ub_bytes must be non-negative")
    if (
        int32_ub_broadcast_flat_enabled
        and not int32_reused_row_batch_enabled
    ):
        raise ValueError(
            "INT32 UB-broadcast flat mode requires reused-row batching"
        )

    type_size = DTYPE_BYTES[dtype]
    output, self_stride, other_stride = broadcast_metadata(
        self_shape, other_shape
    )
    total = math.prod(output)
    self_length = math.prod(self_shape)
    other_length = math.prod(other_shape)
    metadata = derive_inner_run(self_shape, other_shape)
    pattern = "general"
    key = 4
    repeat_length = 0

    flat_one_to_one = (
        self_shape == other_shape
        or (self_length == total and other_length == total)
    )
    if flat_one_to_one:
        pattern = "same-shape"
        key = 0
    elif self_length == 1:
        pattern = "self-scalar"
        key = 2
    elif other_length == 1:
        pattern = "other-scalar"
        key = 3
    elif other_length == total and is_flat_repeat(
        self_length, output, self_stride
    ):
        repeat_length = self_length
        aligned = self_length % (DATA_COPY_ALIGN_BYTES // type_size) == 0
        pattern = "self-flat-repeat" if aligned else "self-unaligned-repeat"
        key = 5 if aligned else 7
    elif self_length == total and is_flat_repeat(
        other_length, output, other_stride
    ):
        repeat_length = other_length
        aligned = other_length % (DATA_COPY_ALIGN_BYTES // type_size) == 0
        pattern = "other-flat-repeat" if aligned else "other-unaligned-repeat"
        key = 6 if aligned else 8
    elif metadata is not None:
        pattern = "inner-run"
        key = INNER_RUN_KEY

    run_length = metadata.run_length if metadata else 0
    tile_length = choose_tile_length(
        total, type_size, pattern, run_length, repeat_length
    )
    if (
        dtype == "int32"
        and pattern == "inner-run"
        and metadata is not None
        and int32_reused_row_batch_enabled
        and int32_ub_broadcast_flat_enabled
    ):
        tile_length = choose_int32_reused_tile_length(
            total,
            metadata,
            int32_max_tile_elements,
            available_cores=available_cores,
            ub_bytes=platform_ub_bytes,
        )
    block_count = choose_block_count(
        total, tile_length, available_cores, metadata
    ) if tile_length else 1
    segment_count = (
        math.ceil(run_length / tile_length)
        if metadata is not None and tile_length
        else 0
    )
    selected_batch_rows = 1
    double_buffer_rejections: list[str] = []
    cross_scalar_period_rejections: list[str] = []

    if pattern == "same-shape" and self_shape == other_shape and total:
        input_aligned = total % (DATA_COPY_ALIGN_BYTES // type_size) == 0
        output_aligned = total % DATA_COPY_ALIGN_BYTES == 0
        if total == tile_length and input_aligned and output_aligned:
            key = 1

    if metadata is not None and pattern == "inner-run":
        compare_scalar_dtype = dtype in {"float16", "float32"}
        self_scalar = (
            metadata.self_mode == SCALAR
            and metadata.other_mode == CONTIGUOUS
        )
        other_scalar = (
            metadata.self_mode == CONTIGUOUS
            and metadata.other_mode == SCALAR
        )
        reused_scalar_contiguous = (
            self_scalar and metadata.other_step == 0
        ) or (other_scalar and metadata.self_step == 0)
        if (
            compare_scalar_dtype
            and segment_count == 1
            and reused_scalar_contiguous
        ):
            selected_batch_rows = configured_batch_rows
        rows_per_core = metadata.run_count // block_count

        if not double_buffer_enabled:
            double_buffer_rejections.append("feature-disabled")
        if segment_count != 1:
            double_buffer_rejections.append("multiple-segments")
        if (
            metadata.self_mode != CONTIGUOUS
            or metadata.other_mode != CONTIGUOUS
        ):
            double_buffer_rejections.append("run-mode-not-contiguous-contiguous")
        if dtype not in {"float16", "float32"}:
            double_buffer_rejections.append("dtype-not-fp16-or-fp32")
        reuse_self = metadata.self_step == 0 and metadata.other_step != 0
        reuse_other = metadata.other_step == 0 and metadata.self_step != 0
        if reuse_self == reuse_other:
            double_buffer_rejections.append("exactly-one-row-reuse-required")
        if metadata.period_rows < MIN_BATCH_ROWS:
            double_buffer_rejections.append("period-too-short")
        if rows_per_core < MIN_BATCH_ROWS:
            double_buffer_rejections.append("rows-per-core-too-small")
        if double_buffer_ub_bytes(tile_length, type_size) > UB_LIMIT_BYTES:
            double_buffer_rejections.append("ub-budget")
        if key == INNER_RUN_KEY and not double_buffer_rejections:
            key = (
                REUSED_SELF_DOUBLE_BUFFER_KEY
                if reuse_self
                else REUSED_OTHER_DOUBLE_BUFFER_KEY
            )
            selected_batch_rows = choose_pipelined_batch_rows(
                metadata,
                tile_length,
                type_size,
                block_count,
                configured_batch_rows,
            )

        if not cross_scalar_period_enabled:
            cross_scalar_period_rejections.append("feature-disabled")
        if not compare_scalar_dtype:
            cross_scalar_period_rejections.append("dtype-not-fp16-or-fp32")
        if segment_count != 1:
            cross_scalar_period_rejections.append("multiple-segments")
        if metadata.period_rows < MIN_BATCH_ROWS:
            cross_scalar_period_rejections.append("period-too-short")
        if metadata.period_rows > 0xFFFF:
            cross_scalar_period_rejections.append("2d-block-count")
        if self_scalar == other_scalar:
            cross_scalar_period_rejections.append(
                "exactly-one-scalar-side-required"
            )
        scalar_step = metadata.self_step if self_scalar else metadata.other_step
        dense_step = metadata.other_step if self_scalar else metadata.self_step
        if scalar_step != 1 or dense_step != metadata.run_length:
            cross_scalar_period_rejections.append("not-packed-cross-period")
        scalar_length = self_length if self_scalar else other_length
        dense_length = other_length if self_scalar else self_length
        expected_scalar_length = metadata.period_count * metadata.period_rows
        expected_dense_length = metadata.period_rows * metadata.run_length
        if scalar_length != expected_scalar_length:
            cross_scalar_period_rejections.append("scalar-side-not-period-dense")
        if dense_length != expected_dense_length:
            cross_scalar_period_rejections.append("dense-side-not-outer-reused")
        input_row_bytes = tile_length * type_size
        output_row_bytes = _align_up(tile_length, DATA_COPY_ALIGN_BYTES)
        mask_bytes = _align_up(math.ceil(tile_length / 8), 32)
        select_bytes = tile_length * 2
        cross_peak_ub_bytes = metadata.period_rows * (
            2 * input_row_bytes + output_row_bytes
        ) + mask_bytes + 2 * select_bytes
        if cross_peak_ub_bytes > UB_LIMIT_BYTES:
            cross_scalar_period_rejections.append("ub-budget")
        execution_period_elements = metadata.period_rows * tile_length
        if execution_period_elements * type_size > 0xFFFFFFFF:
            cross_scalar_period_rejections.append("queue-size-overflow")
        candidate_core_count = max(
            min(metadata.period_count, available_cores), 1
        )
        current_issue_count = 4 * metadata.run_count
        candidate_issue_count = (
            candidate_core_count
            + 2 * metadata.period_count
            + metadata.run_count
        )
        if (
            math.ceil(candidate_issue_count / candidate_core_count)
            >= math.ceil(current_issue_count / block_count)
        ):
            cross_scalar_period_rejections.append(
                "per-core-cost-or-parallelism"
            )

        if not cross_scalar_period_rejections:
            key = (
                CROSS_PERIOD_SELF_SCALAR_KEY
                if self_scalar
                else CROSS_PERIOD_OTHER_SCALAR_KEY
            )
            selected_batch_rows = metadata.period_rows
            block_count = candidate_core_count

    int32_batch_analysis = None
    int32_compact_batch_analysis = None
    if metadata is not None and pattern == "inner-run":
        int32_batch_analysis = analyze_int32_reused_row_batch(
            metadata,
            tile_length,
            block_count,
            dtype,
            enabled=int32_reused_row_batch_enabled,
            ub_bytes=platform_ub_bytes,
            ub_broadcast_flat=int32_ub_broadcast_flat_enabled,
            include_coverage_details=int32_coverage_details_enabled,
        )
        if int32_batch_analysis["fast_path_enabled"]:
            selected_batch_rows = int32_batch_analysis[
                "selected_batch_rows"
            ]
        if int32_batch_analysis["segment_count"] == 1:
            int32_compact_batch_analysis = analyze_int32_compact_batch(
                metadata,
                tile_length,
                dtype,
                int32_batch_analysis,
                ub_broadcast_flat=int32_ub_broadcast_flat_enabled,
                ub_bytes=platform_ub_bytes,
            )

    raw_rank = max(len(self_shape), len(other_shape))
    current_cpp_rank_supported = raw_rank <= MAX_DIMS
    current_key = key if current_cpp_rank_supported else None
    runs = normalized_broadcast_runs(output, self_stride, other_stride)
    current_cost = _estimate_current_policy(
        key=current_key,
        total=total,
        tile_length=tile_length,
        block_count=block_count,
        segment_count=segment_count,
        batch_rows=selected_batch_rows,
        type_size=type_size,
        metadata=metadata,
    )
    if (
        current_cost is not None
        and int32_batch_analysis is not None
        and int32_batch_analysis["fast_path_enabled"]
    ):
        analysis = int32_batch_analysis
        reused_loads = (
            analysis["fast_path_chunk_count"]
            + analysis["fallback_rows"]
        )
        current_cost.update(
            {
                "policy": (
                    "INT32_UB_BROADCAST_FLAT"
                    if int32_ub_broadcast_flat_enabled
                    else "INT32_REUSED_ROW_BATCH"
                ),
                "mte2_calls": (
                    analysis["estimated_fast_mte2_calls"]
                    + analysis["estimated_fallback_mte2_calls"]
                ),
                "vector_calls": (
                    analysis["estimated_ub_broadcast_calls"]
                    + 6 * analysis["estimated_six_stage_chains"]
                ),
                "mte3_calls": analysis["estimated_mte3_calls"],
                "mte2_bytes": (
                    total + reused_loads * metadata.run_length
                ) * type_size,
                "mte3_bytes": total,
                "work_units": analysis["work_units"],
                "work_units_per_core_min": analysis[
                    "work_units_per_core_min"
                ],
                "work_units_per_core_max": analysis[
                    "work_units_per_core_max"
                ],
                "estimated_issue_count": (
                    analysis["estimated_fast_mte2_calls"]
                    + analysis["estimated_fallback_mte2_calls"]
                    + analysis["estimated_ub_broadcast_calls"]
                    + 6 * analysis["estimated_six_stage_chains"]
                    + analysis["estimated_mte3_calls"]
                ),
                "estimate_scope": (
                    "INT32 source-level API calls including six-stage chains"
                ),
            }
        )
    materialized_candidates = _materialized_period_candidates(
        runs,
        total=total,
        self_length=self_length,
        other_length=other_length,
        type_size=type_size,
        dtype=dtype,
        current_key=current_key,
        available_cores=available_cores,
        current_issue_count=(
            current_cost["estimated_issue_count"]
            if current_cost is not None
            else None
        ),
        current_core_count=block_count,
    )
    eligible_candidates = [
        candidate
        for candidate in materialized_candidates
        if candidate["eligible"]
    ]
    selected_candidate = min(
        eligible_candidates,
        key=lambda candidate: candidate["estimated_issue_count"],
        default=None,
    )
    if selected_candidate is not None:
        candidate_policy = selected_candidate["policy"]
    elif current_cpp_rank_supported:
        candidate_policy = (
            current_cost["policy"]
            if current_cost is not None
            else _current_policy_name(current_key)
        )
    else:
        candidate_policy = f"FUTURE_NORMALIZED_{_current_policy_name(key)}"

    report: dict[str, Any] = {
        "dtype": dtype,
        "type_size": type_size,
        "self_shape": list(self_shape),
        "other_shape": list(other_shape),
        "output_shape": list(output),
        "self_effective_stride": list(self_stride),
        "other_effective_stride": list(other_stride),
        "axis_stride_pattern": axis_stride_pattern(
            output, self_stride, other_stride
        ),
        "raw_rank": raw_rank,
        "normalized_run_count": len(runs),
        "broadcast_runs": [asdict(run) for run in runs],
        "coalesced_axes": coalesced_axes(output, self_stride, other_stride),
        "pattern": pattern,
        "tiling_key": current_key,
        "current_cpp_rank_supported": current_cpp_rank_supported,
        "current_policy": (
            current_cost["policy"]
            if current_cost is not None
            else _current_policy_name(current_key)
        ),
        "candidate_policy": candidate_policy,
        "current_cost": current_cost,
        "candidate_costs": materialized_candidates,
        "total_length": total,
        "tile_length": tile_length,
        "block_dim": block_count,
        "segment_count": segment_count,
        "batch_rows": selected_batch_rows,
        "double_buffer_rejections": double_buffer_rejections,
        "cross_scalar_period_rejections": cross_scalar_period_rejections,
        "int32_batch_analysis": int32_batch_analysis,
        "int32_compact_batch_analysis": int32_compact_batch_analysis,
        "general_fallback": {
            "selected": current_key == 4,
            "nonempty": current_key == 4 and total > 0,
            "reason": (
                "empty-output-no-device-work"
                if current_key == 4 and total == 0
                else "nonempty-unclassified-layout"
                if current_key == 4
                else "classified-fast-path"
            ),
        },
    }
    if metadata is not None:
        core_rows = [
            core_row_range(metadata.run_count, block_count, block)
            for block in range(block_count)
        ]
        period_chunks = [
            period_chunk_count(begin, end, metadata.period_rows)
            for begin, end in core_rows
        ]
        # Device jointly decodes self/other coordinates once at each non-empty
        # core start.  Period transitions are mixed-radix carries, not another
        # ND decode; source-level initialization still has one div/mod step per
        # output dimension (the compiler may simplify constant extents).
        nd_decodes = [int(begin < end) for begin, end in core_rows]
        period_carries = [max(chunks - 1, 0) for chunks in period_chunks]
        queue_lifetimes = [
            batched_period_chunk_count(
                begin,
                end,
                metadata.period_rows,
                selected_batch_rows,
            )
            for begin, end in core_rows
        ]
        rows = [end - begin for begin, end in core_rows]
        report.update(
            {
                "inner_run": {
                    **asdict(metadata),
                    "self_mode_name": _mode_name(metadata.self_mode),
                    "other_mode_name": _mode_name(metadata.other_mode),
                    "self_row_step_kind": _row_step_kind(
                        metadata.self_step,
                        metadata.self_mode,
                        metadata.run_length,
                    ),
                    "other_row_step_kind": _row_step_kind(
                        metadata.other_step,
                        metadata.other_mode,
                        metadata.run_length,
                    ),
                },
                "rows_per_core_min": min(rows),
                "rows_per_core_max": max(rows),
                "nd_base_decodes_per_core_min": min(nd_decodes),
                "nd_base_decodes_per_core_max": max(nd_decodes),
                "nd_decode_dimensions_per_nonempty_core": len(output),
                "core_range_divmod_pairs_per_core": 1,
                "steady_state_period_divmods_per_core": 0,
                "period_carries_per_core_min": min(period_carries),
                "period_carries_per_core_max": max(period_carries),
                "estimated_row_queue_lifetimes_per_core_max": max(
                    queue_lifetimes
                ),
                "run_input_bytes": metadata.run_length * type_size,
                "run_output_bytes": metadata.run_length,
                "tile_padding_elements": tile_length - metadata.run_length
                if segment_count == 1
                else 0,
            }
        )
    return report
