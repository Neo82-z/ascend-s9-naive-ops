#!/usr/bin/env python3
"""Pure Host-side model for Greater broadcast-pattern reporting.

The C++ tiler remains the source of truth for device builds.  This module keeps
the same dense-ND/right-aligned rules in a dependency-free form so a shape pair
can be reduced to a finite stride signature before spending NPU profile time.
"""

from __future__ import annotations

import math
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
MIN_BATCH_ROWS = 4
UB_LIMIT_BYTES = 128 * 1024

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
    if len(self_shape) > MAX_DIMS or len(other_shape) > MAX_DIMS:
        raise ValueError(f"rank exceeds {MAX_DIMS}")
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


def coalesced_axes(
    output_shape: tuple[int, ...],
    self_stride: tuple[int, ...],
    other_stride: tuple[int, ...],
) -> list[dict[str, int]]:
    axes = [
        (extent, self_step, other_step)
        for extent, self_step, other_step in zip(
            output_shape, self_stride, other_stride
        )
        if extent != 1
    ]
    if not axes:
        return []
    groups: list[tuple[int, int, int]] = [axes[-1]]
    for outer_extent, outer_self, outer_other in reversed(axes[:-1]):
        inner_extent, inner_self, inner_other = groups[0]
        if _coalesce_operand(outer_self, inner_self, inner_extent) and \
           _coalesce_operand(outer_other, inner_other, inner_extent):
            groups[0] = (
                outer_extent * inner_extent,
                inner_self,
                inner_other,
            )
        else:
            groups.insert(0, (outer_extent, outer_self, outer_other))
    return [
        {"extent": extent, "self_stride": self_step, "other_stride": other_step}
        for extent, self_step, other_step in groups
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


def build_pattern_report(
    self_shape: tuple[int, ...],
    other_shape: tuple[int, ...],
    dtype: str,
    *,
    available_cores: int = 40,
    configured_batch_rows: int = 8,
    double_buffer_enabled: bool = False,
) -> dict[str, Any]:
    if dtype not in DTYPE_BYTES:
        raise ValueError(f"unsupported dtype: {dtype}")
    if configured_batch_rows not in (1, 4, 8):
        raise ValueError("configured_batch_rows must be 1, 4, or 8")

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
        "coalesced_axes": coalesced_axes(output, self_stride, other_stride),
        "pattern": pattern,
        "tiling_key": key,
        "total_length": total,
        "tile_length": tile_length,
        "block_dim": block_count,
        "segment_count": segment_count,
        "batch_rows": selected_batch_rows,
        "double_buffer_rejections": double_buffer_rejections,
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
