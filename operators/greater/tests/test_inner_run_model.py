#!/usr/bin/env python3
"""Host-side model checks for Greater INNER_RUN tiling.

This test does not replace the 910B correctness matrix. It freezes the pure
shape/stride rules and verifies that periodic two-dimensional scheduling covers
the output exactly once before the corresponding C++ is compiled on the device
host.
"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from dataclasses import replace

from operators.greater.pattern_model import (
    CONTIGUOUS,
    INNER_RUN_KEY as INNER_RUN_TILING_KEY,
    MAX_INPUT_TILE_BYTES,
    MIN_BATCH_ROWS as INNER_RUN_DOUBLE_BUFFER_MIN_ROWS,
    REUSED_OTHER_DOUBLE_BUFFER_KEY,
    REUSED_SELF_DOUBLE_BUFFER_KEY,
    SCALAR,
    UB_LIMIT_BYTES as INNER_RUN_DOUBLE_BUFFER_UB_LIMIT,
    VECTOR_BYTES,
    RunMetadata,
    analyze_int32_reused_row_batch,
    broadcast_metadata,
    build_pattern_report,
    choose_pipelined_batch_rows,
    choose_int32_reused_tile_length,
    choose_tile_length,
    core_row_range,
    derive_inner_run,
    double_buffer_ub_bytes as inner_run_double_buffer_ub_bytes,
    inner_run_cursor_chunks,
    int32_row_batch_ub_bytes as reported_int32_row_batch_ub_bytes,
)

INNER_RUN_REUSED_OTHER_DOUBLE_BUFFER_TILING_KEY = (
    REUSED_OTHER_DOUBLE_BUFFER_KEY
)
INNER_RUN_REUSED_SELF_DOUBLE_BUFFER_TILING_KEY = REUSED_SELF_DOUBLE_BUFFER_KEY


def is_flat_one_to_one(
    self_shape: tuple[int, ...], other_shape: tuple[int, ...]
) -> bool:
    """Mirror the no-expansion alias classification in ClassifyBroadcastPattern."""
    output, _, _ = broadcast_metadata(self_shape, other_shape)
    total = math.prod(output)
    return self_shape == other_shape or (
        math.prod(self_shape) == total and math.prod(other_shape) == total
    )


def choose_inner_run_block_count(
    metadata: RunMetadata,
    tile_length: int,
    available_cores: int,
) -> int:
    """Mirror ConfigureInnerRunMultiCoreTiling without legacy row tiles."""
    size_limited_cores = max(
        math.prod(metadata.output_shape) // tile_length, 1
    )
    return max(
        min(metadata.run_count, size_limited_cores, available_cores), 1
    )


def precleanup_inner_run_block_count(
    metadata: RunMetadata,
    tile_length: int,
    available_cores: int,
) -> int:
    """Freeze the removed row-tile/work-unit round trip."""
    size_limited_cores = max(
        math.prod(metadata.output_shape) // tile_length, 1
    )
    target_parallelism = min(available_cores, size_limited_cores)
    row_tile_count = max(
        min(metadata.run_count, target_parallelism), 1
    )
    return max(
        min(row_tile_count, size_limited_cores, available_cores), 1
    )


def period_chunks(
    row_begin: int,
    row_end: int,
    period_row_count: int,
) -> list[tuple[int, int]]:
    """Mirror Device GetPeriodChunkRowCount and its enclosing loop."""
    chunks: list[tuple[int, int]] = []
    while row_begin < row_end:
        row_in_period = row_begin % period_row_count
        chunk_row_count = min(
            row_end - row_begin,
            period_row_count - row_in_period,
        )
        chunks.append((row_begin, chunk_row_count))
        row_begin += chunk_row_count
    return chunks


def period_tile_groups(
    row_begin: int,
    row_end: int,
    period_row_count: int,
    batch_rows: int,
) -> list[tuple[int, int]]:
    """Split one core range exactly as the period-tile executor does."""
    groups: list[tuple[int, int]] = []
    for chunk_begin, chunk_rows in period_chunks(
        row_begin, row_end, period_row_count
    ):
        completed = 0
        while completed < chunk_rows:
            group_rows = min(batch_rows, chunk_rows - completed)
            groups.append((chunk_begin + completed, group_rows))
            completed += group_rows
    return groups


ScheduleEntry = tuple[int, int, int, int, int, int]


def schedule_mapping(
    metadata: RunMetadata,
    tile_length: int,
    block_count: int,
) -> list[ScheduleEntry]:
    """Return block/chunk/segment/output mapping from the refactored model."""
    block_count = min(block_count, metadata.run_count)
    segment_count = math.ceil(metadata.run_length / tile_length)
    mapping: list[ScheduleEntry] = []
    for block_index in range(block_count):
        row_begin, row_end = core_row_range(
            metadata.run_count, block_count, block_index
        )
        for chunk_row_begin, chunk_row_count in period_chunks(
            row_begin, row_end, metadata.period_rows
        ):
            for segment_index in range(segment_count):
                segment_offset = segment_index * tile_length
                valid_length = min(
                    tile_length, metadata.run_length - segment_offset
                )
                for row in range(chunk_row_count):
                    output_begin = (
                        (chunk_row_begin + row) * metadata.run_length
                        + segment_offset
                    )
                    mapping.append(
                        (
                            block_index,
                            chunk_row_begin,
                            chunk_row_count,
                            segment_index,
                            output_begin,
                            output_begin + valid_length,
                        )
                    )
    return mapping


def precleanup_schedule_mapping(
    metadata: RunMetadata,
    tile_length: int,
    block_count: int,
) -> list[ScheduleEntry]:
    """Freeze the pre-refactor kernel formula as an equivalence oracle."""
    block_count = min(block_count, metadata.run_count)
    segment_count = math.ceil(metadata.run_length / tile_length)
    rows_per_block, extra = divmod(metadata.run_count, block_count)
    mapping: list[ScheduleEntry] = []
    for block_index in range(block_count):
        run_index = (
            block_index * rows_per_block + min(block_index, extra)
        )
        run_end = run_index + rows_per_block + int(block_index < extra)
        while run_index < run_end:
            row_in_period = run_index % metadata.period_rows
            chunk_row_count = min(
                run_end - run_index,
                metadata.period_rows - row_in_period,
            )
            for segment_index in range(segment_count):
                segment_offset = segment_index * tile_length
                valid_length = min(
                    tile_length, metadata.run_length - segment_offset
                )
                for row in range(chunk_row_count):
                    output_begin = (
                        (run_index + row) * metadata.run_length
                        + segment_offset
                    )
                    mapping.append(
                        (
                            block_index,
                            run_index,
                            chunk_row_count,
                            segment_index,
                            output_begin,
                            output_begin + valid_length,
                        )
                    )
            run_index += chunk_row_count
    return mapping


def scheduled_ranges(
    metadata: RunMetadata,
    tile_length: int,
    block_count: int,
) -> list[tuple[int, int]]:
    return [
        (entry[-2], entry[-1])
        for entry in schedule_mapping(metadata, tile_length, block_count)
    ]


def block_workloads(
    metadata: RunMetadata,
    block_count: int,
) -> list[int]:
    block_count = min(block_count, metadata.run_count)
    workloads: list[int] = []
    for block_index in range(block_count):
        row_begin, row_end = core_row_range(
            metadata.run_count, block_count, block_index
        )
        workloads.append((row_end - row_begin) * metadata.run_length)
    return workloads


def choose_inner_run_tile_length(
    total_length: int, run_length: int, type_size: int
) -> int:
    """Mirror the Host INNER_RUN tile cap and 256B vector alignment."""
    max_elements = MAX_INPUT_TILE_BYTES // type_size
    vector_elements = VECTOR_BYTES // type_size
    logical = min(total_length, max_elements, run_length)
    return math.ceil(logical / vector_elements) * vector_elements


def mte3_next_source_row(
    valid_bytes: int, output_row_pitch: int
) -> int:
    """Model VECOUT->GM DataCopyPad source stepping in bytes."""
    padded_block = math.ceil(valid_bytes / 32) * 32
    src_stride_blocks = (output_row_pitch - padded_block) // 32
    return padded_block + src_stride_blocks * 32


def mte2_next_destination_row(
    valid_bytes: int, input_row_pitch: int
) -> int:
    """Model GM->VECIN DataCopyPad stepping after one padded block."""
    padded_block = math.ceil(valid_bytes / 32) * 32
    dst_stride_blocks = (input_row_pitch - padded_block) // 32
    return padded_block + dst_stride_blocks * 32


def compare_scalar_ub_bytes(
    tile_length: int, type_size: int, output_batch_rows: int
) -> int:
    """Model buffers live in the FP16/FP32 scalar-contiguous key-9 path."""
    input_queue = tile_length * type_size
    output_queue = math.ceil(tile_length / 32) * 32 * output_batch_rows
    mask = math.ceil(math.ceil(tile_length / 8) / 32) * 32
    ones_and_select = 2 * tile_length * 2
    return input_queue + output_queue + mask + ones_and_select


def int32_single_buffer_row_batch_ub_bytes(
    tile_length: int,
    batch_rows: int,
    ub_broadcast_flat: bool = False,
) -> int:
    """Mirror the exact Host UB budget for INT32 key-9 batching."""
    if ub_broadcast_flat:
        flat_elements = tile_length * batch_rows
        reused_row = tile_length * 4
        flat_input = flat_elements * 4
        flat_output = math.ceil(tile_length / 32) * 32 * batch_rows
        flat_mask = math.ceil(math.ceil(flat_elements / 8) / 32) * 32
        flat_half = flat_elements * 2
        return (
            reused_row
            + 3 * flat_input
            + flat_output
            + 2 * flat_mask
            + 4 * flat_half
        )

    input_row = tile_length * 4
    output_row = math.ceil(tile_length / 32) * 32
    mask = math.ceil(math.ceil(tile_length / 8) / 32) * 32
    half_row = tile_length * 2
    return (
        (4 + batch_rows) * input_row
        + batch_rows * output_row
        + 4 * mask
        + 5 * half_row
    )


def choose_int32_reused_row_batch(
    metadata: RunMetadata,
    tile_length: int,
    block_count: int,
    dtype: str,
    enabled: bool,
    ub_bytes: int,
    ub_broadcast_flat: bool = False,
) -> int:
    """Mirror the Host's period/core/UB-limited INT32 batch selection."""
    if (
        not enabled
        or dtype != "int32"
        or block_count == 0
        or metadata.self_mode != CONTIGUOUS
        or metadata.other_mode != CONTIGUOUS
    ):
        return 1

    reuse_self = metadata.self_step == 0 and metadata.other_step != 0
    reuse_other = metadata.other_step == 0 and metadata.self_step != 0
    if reuse_self == reuse_other:
        return 1
    maximum_rows = min(
        metadata.period_rows,
        metadata.run_count // block_count,
        (1 << 16) - 1,
    )
    if (
        maximum_rows < 2
        or int32_single_buffer_row_batch_ub_bytes(
            tile_length, 2, ub_broadcast_flat
        )
        > ub_bytes
    ):
        return 1

    changing_step = (
        metadata.other_step if reuse_self else metadata.self_step
    )
    if changing_step < metadata.run_length:
        return 1
    tail_length = metadata.run_length % tile_length
    shortest_segment = (
        min(metadata.run_length, tile_length)
        if tail_length == 0
        else tail_length
    )
    maximum_gap_bytes = (changing_step - shortest_segment) * 4
    maximum_output_gap_bytes = metadata.run_length - shortest_segment
    if (
        maximum_gap_bytes > (1 << 32) - 1
        or maximum_output_gap_bytes > (1 << 32) - 1
    ):
        return 1
    low = 2
    high = maximum_rows
    selected = 1
    while low <= high:
        middle = low + (high - low) // 2
        if (
            int32_single_buffer_row_batch_ub_bytes(
                tile_length, middle, ub_broadcast_flat
            )
            <= ub_bytes
        ):
            selected = middle
            low = middle + 1
        else:
            high = middle - 1
    return selected


def choose_inner_run_tiling_key(
    metadata: RunMetadata,
    tile_length: int,
    block_count: int,
    dtype: str,
    enabled: bool,
) -> int:
    """Mirror the conservative Host gate for path-local double buffering."""
    segment_count = math.ceil(metadata.run_length / tile_length)
    if (
        not enabled
        or block_count == 0
        or segment_count != 1
        or metadata.self_mode != CONTIGUOUS
        or metadata.other_mode != CONTIGUOUS
        or dtype not in {"float16", "float32"}
    ):
        return INNER_RUN_TILING_KEY

    reuse_self = metadata.self_step == 0 and metadata.other_step != 0
    reuse_other = metadata.other_step == 0 and metadata.self_step != 0
    if reuse_self == reuse_other:
        return INNER_RUN_TILING_KEY

    min_rows_per_core = metadata.run_count // block_count
    type_size = 2 if dtype == "float16" else 4
    if (
        metadata.period_rows < INNER_RUN_DOUBLE_BUFFER_MIN_ROWS
        or min_rows_per_core < INNER_RUN_DOUBLE_BUFFER_MIN_ROWS
        or inner_run_double_buffer_ub_bytes(tile_length, type_size)
        > INNER_RUN_DOUBLE_BUFFER_UB_LIMIT
    ):
        return INNER_RUN_TILING_KEY
    return (
        INNER_RUN_REUSED_SELF_DOUBLE_BUFFER_TILING_KEY
        if reuse_self
        else INNER_RUN_REUSED_OTHER_DOUBLE_BUFFER_TILING_KEY
    )


def pipelined_tile_stream_order(
    row_count: int,
    batch_rows: int,
    first_base: int,
    row_step: int,
) -> tuple[list[int], int]:
    """Mirror the unified key 10/11 tile prefetch and FIFO consumption."""
    if row_count <= 0 or batch_rows <= 0:
        return [], 0

    current_rows = min(row_count, batch_rows)
    queue = [(first_base, current_rows)]
    next_base = first_base + current_rows * row_step
    completed_rows = 0
    consumed: list[int] = []
    peak_depth = 1

    while completed_rows < row_count:
        rows_after_current = row_count - completed_rows - current_rows
        next_rows = min(rows_after_current, batch_rows)
        if next_rows:
            queue.append((next_base, next_rows))
            next_base += next_rows * row_step
            peak_depth = max(peak_depth, len(queue))

        tile_base, tile_rows = queue.pop(0)
        consumed.extend(
            tile_base + row * row_step for row in range(tile_rows)
        )
        completed_rows += current_rows
        current_rows = next_rows

    assert not queue
    return consumed, peak_depth


def broadcast_offset(
    output_offset: int,
    output_shape: tuple[int, ...],
    input_stride: tuple[int, ...],
) -> int:
    result = 0
    for output_dim, stride in zip(
        reversed(output_shape), reversed(input_stride)
    ):
        coordinate = output_offset % output_dim
        output_offset //= output_dim
        result += coordinate * stride
    return result


def assert_cursor_range_matches_general_broadcast(
    testcase: unittest.TestCase,
    metadata: RunMetadata,
    row_begin: int,
    row_end: int,
) -> None:
    chunks = inner_run_cursor_chunks(metadata, row_begin, row_end)
    testcase.assertEqual(
        [(chunk.row_begin, chunk.row_count) for chunk in chunks],
        period_chunks(row_begin, row_end, metadata.period_rows),
    )
    for chunk in chunks:
        testcase.assertEqual(
            chunk.output_offset,
            chunk.row_begin * metadata.run_length,
        )
        testcase.assertEqual(
            chunk.self_offset,
            broadcast_offset(
                chunk.output_offset,
                metadata.output_shape,
                metadata.self_stride,
            ),
        )
        testcase.assertEqual(
            chunk.other_offset,
            broadcast_offset(
                chunk.output_offset,
                metadata.output_shape,
                metadata.other_stride,
            ),
        )
        for row in range(chunk.row_count):
            output_offset = (
                chunk.output_offset + row * metadata.run_length
            )
            testcase.assertEqual(
                chunk.self_offset + row * metadata.self_step,
                broadcast_offset(
                    output_offset,
                    metadata.output_shape,
                    metadata.self_stride,
                ),
            )
            testcase.assertEqual(
                chunk.other_offset + row * metadata.other_step,
                broadcast_offset(
                    output_offset,
                    metadata.output_shape,
                    metadata.other_stride,
                ),
            )


class InnerRunModelTest(unittest.TestCase):
    def test_int32_tile_cap_trades_tile_length_for_batch_rows(self) -> None:
        metadata = derive_inner_run(
            (80, 8, 9001), (80, 1, 9001)
        )
        assert metadata is not None
        total_length = math.prod(metadata.output_shape)
        baseline_tile = choose_tile_length(
            total_length,
            4,
            "inner-run",
            metadata.run_length,
        )
        production_tile = choose_int32_reused_tile_length(
            total_length,
            metadata,
            0,
        )
        legacy_tile = choose_int32_reused_tile_length(
            total_length,
            metadata,
            4096,
        )
        self.assertEqual(baseline_tile, 4096)
        self.assertEqual(production_tile, 2048)
        self.assertEqual(legacy_tile, 4096)

        baseline_blocks = choose_inner_run_block_count(
            metadata, baseline_tile, 40
        )
        candidate_blocks = choose_inner_run_block_count(
            metadata, production_tile, 40
        )
        self.assertEqual((baseline_blocks, candidate_blocks), (40, 40))

        production = build_pattern_report(
            (80, 8, 9001),
            (80, 1, 9001),
            "int32",
            int32_reused_row_batch_enabled=True,
            int32_ub_broadcast_flat_enabled=True,
            platform_ub_bytes=192 * 1024,
        )["int32_batch_analysis"]
        assert production is not None
        legacy = analyze_int32_reused_row_batch(
            metadata,
            legacy_tile,
            baseline_blocks,
            "int32",
            enabled=True,
            ub_bytes=192 * 1024,
            ub_broadcast_flat=True,
        )
        self.assertEqual(production["selected_batch_rows"], 4)
        self.assertEqual(legacy["selected_batch_rows"], 2)
        self.assertEqual(production["fallback_rows"], 0)

        scalar_metadata = derive_inner_run((80, 1), (1, 9001))
        assert scalar_metadata is not None
        self.assertEqual(
            choose_int32_reused_tile_length(
                math.prod(scalar_metadata.output_shape),
                scalar_metadata,
                0,
            ),
            4096,
        )

    def assert_run(
        self,
        self_shape: tuple[int, ...],
        other_shape: tuple[int, ...],
        expected_length: int,
        expected_modes: tuple[int, int],
    ) -> None:
        metadata = derive_inner_run(self_shape, other_shape)
        self.assertIsNotNone(metadata)
        assert metadata is not None
        self.assertEqual(metadata.run_length, expected_length)
        self.assertEqual(
            (metadata.self_mode, metadata.other_mode), expected_modes
        )

    def test_nonempty_dense_broadcast_always_has_an_inner_run(self) -> None:
        # For a legal dense broadcast with more than one output element, the
        # innermost non-singleton output axis gives each input stride 0 or 1.
        # BuildInnerRunMetadata must therefore find at least a scalar or
        # contiguous run of length two. A large key-4 observation would be a
        # classifier/metadata anomaly, not an ordinary broadcast pattern.
        for rank in range(1, 5):
            for output_shape in itertools.product((1, 2, 3), repeat=rank):
                if math.prod(output_shape) <= 1:
                    continue
                axis_choices = [
                    ((1, 1),)
                    if output_dim == 1
                    else (
                        (output_dim, output_dim),
                        (1, output_dim),
                        (output_dim, 1),
                    )
                    for output_dim in output_shape
                ]
                for axes in itertools.product(*axis_choices):
                    self_shape = tuple(axis[0] for axis in axes)
                    other_shape = tuple(axis[1] for axis in axes)
                    self.assertIsNotNone(
                        derive_inner_run(self_shape, other_shape),
                        (self_shape, other_shape),
                    )

        rng = random.Random(0x4B455934)
        for _ in range(1000):
            rank = rng.randint(5, 8)
            output_shape = tuple(
                rng.choice((1, 2, 3, 5)) for _ in range(rank)
            )
            if math.prod(output_shape) <= 1:
                output_shape = output_shape[:-1] + (2,)
            axes = [
                (1, 1)
                if output_dim == 1
                else rng.choice(
                    (
                        (output_dim, output_dim),
                        (1, output_dim),
                        (output_dim, 1),
                    )
                )
                for output_dim in output_shape
            ]
            self_shape = tuple(axis[0] for axis in axes)
            other_shape = tuple(axis[1] for axis in axes)

            # Exercise right-aligned rank mismatch by removing only leading
            # size-one axes, which preserves the represented dense tensor.
            self_leading_ones = next(
                (
                    index
                    for index, dimension in enumerate(self_shape)
                    if dimension != 1
                ),
                len(self_shape),
            )
            other_leading_ones = next(
                (
                    index
                    for index, dimension in enumerate(other_shape)
                    if dimension != 1
                ),
                len(other_shape),
            )
            self_trim = rng.randint(0, self_leading_ones)
            other_trim = rng.randint(0, other_leading_ones)
            self_shape = self_shape[self_trim:]
            other_shape = other_shape[other_trim:]
            self.assertIsNotNone(
                derive_inner_run(self_shape, other_shape),
                (self_shape, other_shape),
            )

    def test_common_broadcast_classes(self) -> None:
        self.assert_run(
            (2024, 3000), (2024, 1), 3000, (CONTIGUOUS, SCALAR)
        )
        self.assert_run(
            (2024, 1), (2024, 3000), 3000, (SCALAR, CONTIGUOUS)
        )
        self.assert_run(
            (2024, 30, 100),
            (2024, 1, 100),
            100,
            (CONTIGUOUS, CONTIGUOUS),
        )
        self.assert_run((2024, 1), (1, 3000), 3000, (SCALAR, CONTIGUOUS))
        self.assert_run((1, 3000), (2024, 1), 3000, (CONTIGUOUS, SCALAR))
        self.assert_run((2, 1, 4), (1, 3, 1), 4, (CONTIGUOUS, SCALAR))
        self.assert_run((5,), (2, 3, 1), 5, (CONTIGUOUS, SCALAR))

    def test_scalar_strip_pattern_reporter_stays_on_key9(self) -> None:
        report = build_pattern_report(
            (2024, 30, 1),
            (1, 30, 100),
            "float16",
            double_buffer_enabled=True,
        )
        self.assertEqual(report["tiling_key"], INNER_RUN_TILING_KEY)
        self.assertEqual(
            report["axis_stride_pattern"],
            ["G/B", "G/C", "B/C"],
        )
        self.assertEqual(report["inner_run"]["run_length"], 100)
        self.assertEqual(report["inner_run"]["period_rows"], 30)
        self.assertEqual(report["inner_run"]["period_count"], 2024)
        self.assertEqual(report["nd_base_decodes_per_core_min"], 1)
        self.assertEqual(report["nd_base_decodes_per_core_max"], 1)
        self.assertEqual(
            report["nd_decode_dimensions_per_nonempty_core"], 3
        )
        self.assertEqual(report["core_range_divmod_pairs_per_core"], 1)
        self.assertEqual(report["steady_state_period_divmods_per_core"], 0)
        self.assertGreater(report["period_carries_per_core_max"], 0)
        self.assertEqual(
            report["inner_run"]["self_row_step_kind"],
            "scalar-strip",
        )
        self.assertEqual(
            report["inner_run"]["other_row_step_kind"],
            "row-contiguous",
        )
        self.assertEqual(
            report["estimated_row_queue_lifetimes_per_core_max"],
            1518,
        )
        self.assertIn(
            "run-mode-not-contiguous-contiguous",
            report["double_buffer_rejections"],
        )

    def test_empty_broadcast_uses_the_non_one_dimension(self) -> None:
        output, self_stride, other_stride = broadcast_metadata(
            (0, 3), (1, 3)
        )
        self.assertEqual(output, (0, 3))
        self.assertEqual(self_stride, (3, 1))
        self.assertEqual(other_stride, (0, 1))

        reverse_output, reverse_self_stride, reverse_other_stride = (
            broadcast_metadata((1, 3), (0, 3))
        )
        self.assertEqual(reverse_output, (0, 3))
        self.assertEqual(reverse_self_stride, (0, 1))
        self.assertEqual(reverse_other_stride, (3, 1))

        with self.assertRaises(ValueError):
            broadcast_metadata((0, 3), (2, 3))

    def test_shape_alias_without_expansion_stays_flat_multicore(self) -> None:
        self.assertTrue(is_flat_one_to_one((1, 16385), (16385,)))
        self.assertTrue(is_flat_one_to_one((2, 3), (1, 2, 3)))
        self.assertFalse(is_flat_one_to_one((1, 16385), (40, 1)))

    def test_inner_run_tile_is_capped_before_alignment(self) -> None:
        total = 2024 * 3000
        self.assertEqual(
            choose_inner_run_tile_length(total, 3000, type_size=2),
            3072,
        )
        self.assertEqual(
            choose_inner_run_tile_length(total, 3000, type_size=4),
            3008,
        )
        # A run larger than the 16KiB input budget still requires segments.
        self.assertEqual(
            choose_inner_run_tile_length(3 * 9001, 9001, type_size=2),
            8192,
        )

    def test_non_aligned_mte3_row_stride_reaches_next_ub_slot(self) -> None:
        # 3000B is padded to 3008B by DataCopyPad.  srcStride=2 then skips
        # another 64B, reaching the next 3072B-aligned output slot exactly.
        self.assertEqual(mte3_next_source_row(3000, 3072), 3072)
        self.assertEqual(mte3_next_source_row(3072, 3072), 3072)

    def test_period_tile_mte2_stride_reaches_next_ub_row(self) -> None:
        self.assertEqual(mte2_next_destination_row(200, 256), 256)
        self.assertEqual(mte2_next_destination_row(400, 512), 512)
        self.assertEqual(mte2_next_destination_row(6000, 6144), 6144)

    def test_compare_scalar_mte3_batch_ub_budget(self) -> None:
        # Static model only: the target compiler report remains authoritative.
        # Worst enabled batch is FP16 tile=8192, one live input queue, eight
        # bool output rows, packed mask, and two half materialization buffers.
        self.assertEqual(compare_scalar_ub_bytes(8192, 2, 8), 115712)
        self.assertLess(compare_scalar_ub_bytes(8192, 2, 8), 128 * 1024)

    def test_int32_single_buffer_dynamic_batch_gate_and_ub_budget(self) -> None:
        platform_ub_bytes = 192 * 1024
        reuse_other = derive_inner_run(
            (2024, 30, 100), (2024, 1, 100)
        )
        reuse_self = derive_inner_run(
            (2024, 1, 100), (2024, 30, 100)
        )
        assert reuse_other is not None and reuse_self is not None
        tile_length = choose_inner_run_tile_length(
            math.prod(reuse_self.output_shape), reuse_self.run_length, 4
        )
        block_count = choose_inner_run_block_count(
            reuse_self, tile_length, 40
        )
        self.assertEqual(tile_length, 128)
        for metadata in (reuse_self, reuse_other):
            self.assertEqual(
                choose_inner_run_tiling_key(
                    metadata, tile_length, block_count, "int32", True
                ),
                INNER_RUN_TILING_KEY,
            )
            self.assertEqual(
                choose_int32_reused_row_batch(
                    metadata,
                    tile_length,
                    block_count,
                    "int32",
                    True,
                    platform_ub_bytes,
                ),
                30,
            )
            self.assertEqual(
                choose_int32_reused_row_batch(
                    metadata,
                    tile_length,
                    block_count,
                    "int32",
                    True,
                    platform_ub_bytes,
                    ub_broadcast_flat=True,
                ),
                30,
            )

        # At the Case2-like 128-element row, the complete 30-row rectangle
        # occupies only 82,112 bytes including one reused source row, its
        # disjoint broadcast destination and the flat six-stage scratch.
        self.assertEqual(
            int32_single_buffer_row_batch_ub_bytes(
                128, 30, ub_broadcast_flat=True
            ),
            82112,
        )

        fallback_cases = (
            ("disabled", reuse_self, "int32", False),
            ("wrong-dtype", reuse_self, "float32", True),
            ("both-reused", replace(reuse_self, other_step=0), "int32", True),
            ("scalar-mode", replace(reuse_self, self_mode=SCALAR), "int32", True),
            (
                "overlapping-rows",
                replace(reuse_self, other_step=reuse_self.run_length - 1),
                "int32",
                True,
            ),
            (
                "unrepresentable-stride",
                replace(reuse_self, other_step=(1 << 30) + 128),
                "int32",
                True,
            ),
        )
        for name, metadata, dtype, enabled in fallback_cases:
            with self.subTest(name=name):
                self.assertEqual(
                    choose_int32_reused_row_batch(
                        metadata,
                        tile_length,
                        block_count,
                        dtype,
                        enabled,
                        platform_ub_bytes,
                    ),
                    1,
                )

        multi_segment = derive_inner_run(
            (80, 1, 9001), (80, 8, 9001)
        )
        assert multi_segment is not None
        multi_segment_tile = choose_inner_run_tile_length(
            math.prod(multi_segment.output_shape),
            multi_segment.run_length,
            4,
        )
        multi_segment_blocks = choose_inner_run_block_count(
            multi_segment, multi_segment_tile, 40
        )
        self.assertEqual(multi_segment_tile, 4096)
        # At a 4096-element INT32 tile, the actual 192 KiB platform budget
        # admits four changing/output rows; periodRows=8 is no longer the cap.
        self.assertEqual(
            choose_int32_reused_row_batch(
                multi_segment,
                multi_segment_tile,
                multi_segment_blocks,
                "int32",
                True,
                platform_ub_bytes,
            ),
            4,
        )
        # Flat scratch grows with the complete rectangle, so the same 4096
        # element tile admits two rows rather than the legacy row-wise four.
        self.assertEqual(
            choose_int32_reused_row_batch(
                multi_segment,
                multi_segment_tile,
                multi_segment_blocks,
                "int32",
                True,
                platform_ub_bytes,
                ub_broadcast_flat=True,
            ),
            2,
        )

        self.assertEqual(
            period_tile_groups(0, 5, period_row_count=5, batch_rows=2),
            [(0, 2), (2, 2), (4, 1)],
        )
        self.assertEqual(
            period_tile_groups(3, 10, period_row_count=5, batch_rows=2),
            [(3, 2), (5, 2), (7, 2), (9, 1)],
        )
        self.assertEqual(
            period_tile_groups(0, 60, period_row_count=30, batch_rows=30),
            [(0, 30), (30, 30)],
        )
        self.assertEqual(
            period_tile_groups(17, 37, period_row_count=30, batch_rows=30),
            [(17, 13), (30, 7)],
        )

        # With the existing tile unchanged, 3584 INT32 elements are the
        # largest 256B-aligned row that admits two changing/output rows under
        # the conservative 128 KiB source-level budget.
        self.assertEqual(int32_single_buffer_row_batch_ub_bytes(3584, 2), 130816)
        self.assertLessEqual(
            int32_single_buffer_row_batch_ub_bytes(3584, 2),
            INNER_RUN_DOUBLE_BUFFER_UB_LIMIT,
        )
        self.assertGreater(
            int32_single_buffer_row_batch_ub_bytes(3648, 2),
            INNER_RUN_DOUBLE_BUFFER_UB_LIMIT,
        )

        maximum = derive_inner_run((40, 8, 4096), (40, 1, 4096))
        assert maximum is not None
        maximum_tile = choose_inner_run_tile_length(
            math.prod(maximum.output_shape), maximum.run_length, 4
        )
        maximum_blocks = choose_inner_run_block_count(
            maximum, maximum_tile, 40
        )
        self.assertEqual(maximum_tile, 4096)
        self.assertEqual(
            choose_int32_reused_row_batch(
                maximum,
                maximum_tile,
                maximum_blocks,
                "int32",
                True,
                platform_ub_bytes,
            ),
            4,
        )
        self.assertEqual(
            choose_int32_reused_row_batch(
                reuse_self,
                tile_length,
                block_count,
                "int32",
                True,
                int32_single_buffer_row_batch_ub_bytes(tile_length, 2) - 1,
            ),
            1,
        )
        self.assertEqual(
            choose_int32_reused_row_batch(
                reuse_self,
                tile_length,
                block_count,
                "int32",
                True,
                int32_single_buffer_row_batch_ub_bytes(
                    tile_length, 2, ub_broadcast_flat=True
                ) - 1,
                ub_broadcast_flat=True,
            ),
            1,
        )

    def test_int32_reporter_matches_host_mirror_across_layout_space(self) -> None:
        platform_ub_bytes = 192 * 1024
        for outer, period_rows, run_length in itertools.product(
            (2, 4, 41, 80, 2024),
            (2, 3, 8, 20, 30, 100),
            (17, 100, 128, 1024, 3000, 4096, 9001),
        ):
            with self.subTest(
                outer=outer,
                period_rows=period_rows,
                run_length=run_length,
            ):
                self_shape = (outer, period_rows, run_length)
                other_shape = (outer, 1, run_length)
                metadata = derive_inner_run(self_shape, other_shape)
                assert metadata is not None
                tile_length = choose_int32_reused_tile_length(
                    math.prod(metadata.output_shape), metadata, 0
                )
                block_count = choose_inner_run_block_count(
                    metadata, tile_length, 40
                )
                expected = choose_int32_reused_row_batch(
                    metadata,
                    tile_length,
                    block_count,
                    "int32",
                    True,
                    platform_ub_bytes,
                    ub_broadcast_flat=True,
                )
                report = build_pattern_report(
                    self_shape,
                    other_shape,
                    "int32",
                    int32_reused_row_batch_enabled=True,
                    int32_ub_broadcast_flat_enabled=True,
                    platform_ub_bytes=platform_ub_bytes,
                )
                analysis = report["int32_batch_analysis"]
                assert analysis is not None
                self.assertEqual(analysis["selected_batch_rows"], expected)
                self.assertEqual(
                    analysis["fast_path_rows"] + analysis["fallback_rows"],
                    metadata.run_count,
                )

        for tile_length, batch_rows in itertools.product(
            (64, 128, 256, 1024, 3000, 4096),
            (1, 2, 3, 8, 30, 72),
        ):
            self.assertEqual(
                reported_int32_row_batch_ub_bytes(
                    tile_length,
                    batch_rows,
                    ub_broadcast_flat=True,
                ),
                int32_single_buffer_row_batch_ub_bytes(
                    tile_length,
                    batch_rows,
                    ub_broadcast_flat=True,
                ),
            )

    def test_path_local_double_buffer_gate_and_ub_budget(self) -> None:
        forward = derive_inner_run(
            (2024, 30, 100), (2024, 1, 100)
        )
        reverse = derive_inner_run(
            (2024, 1, 100), (2024, 30, 100)
        )
        assert forward is not None and reverse is not None
        tile_length = choose_inner_run_tile_length(
            math.prod(forward.output_shape), forward.run_length, 2
        )
        block_count = choose_inner_run_block_count(
            forward, tile_length, 40
        )
        self.assertEqual(tile_length, 128)
        self.assertEqual(
            choose_inner_run_tiling_key(
                forward, tile_length, block_count, "float16", True
            ),
            INNER_RUN_REUSED_OTHER_DOUBLE_BUFFER_TILING_KEY,
        )
        self.assertEqual(
            choose_inner_run_tiling_key(
                reverse, tile_length, block_count, "float16", True
            ),
            INNER_RUN_REUSED_SELF_DOUBLE_BUFFER_TILING_KEY,
        )
        self.assertEqual(
            choose_inner_run_tiling_key(
                forward, tile_length, block_count, "float16", False
            ),
            INNER_RUN_TILING_KEY,
        )

        # Worst admitted FP16 tile remains below the conservative 128 KiB
        # source-level budget: self/other queues 16+32 KiB, VECOUT 16 KiB,
        # plus the common mask/half temporaries.
        self.assertEqual(
            inner_run_double_buffer_ub_bytes(8192, 2), 99328
        )
        self.assertLess(
            inner_run_double_buffer_ub_bytes(8192, 2),
            INNER_RUN_DOUBLE_BUFFER_UB_LIMIT,
        )

    def test_period_tile_batch_rows_respect_ub_budget(self) -> None:
        middle = derive_inner_run(
            (2024, 30, 100), (2024, 1, 100)
        )
        wide = derive_inner_run(
            (2024, 30, 3000), (2024, 1, 3000)
        )
        maximum = derive_inner_run(
            (2024, 30, 8192), (2024, 1, 8192)
        )
        assert middle is not None and wide is not None and maximum is not None

        middle_tile = choose_inner_run_tile_length(
            math.prod(middle.output_shape), middle.run_length, 2
        )
        wide_tile = choose_inner_run_tile_length(
            math.prod(wide.output_shape), wide.run_length, 2
        )
        maximum_tile = choose_inner_run_tile_length(
            math.prod(maximum.output_shape), maximum.run_length, 2
        )
        self.assertEqual((middle_tile, wide_tile, maximum_tile), (128, 3072, 8192))

        self.assertEqual(
            choose_pipelined_batch_rows(middle, middle_tile, 2, 40, 8),
            8,
        )
        # Six rows fit below 128 KiB; seven do not.
        self.assertEqual(
            choose_pipelined_batch_rows(wide, wide_tile, 2, 40, 8),
            6,
        )
        self.assertLessEqual(
            inner_run_double_buffer_ub_bytes(wide_tile, 2, 6),
            INNER_RUN_DOUBLE_BUFFER_UB_LIMIT,
        )
        self.assertGreater(
            inner_run_double_buffer_ub_bytes(wide_tile, 2, 7),
            INNER_RUN_DOUBLE_BUFFER_UB_LIMIT,
        )
        # At the 16 KiB input ceiling, the unified executor uses one row/tile.
        self.assertEqual(
            choose_pipelined_batch_rows(maximum, maximum_tile, 2, 40, 8),
            1,
        )

        forward_report = build_pattern_report(
            (2024, 30, 100),
            (2024, 1, 100),
            "float16",
            configured_batch_rows=8,
            double_buffer_enabled=True,
        )
        reverse_report = build_pattern_report(
            (2024, 1, 100),
            (2024, 30, 100),
            "float16",
            configured_batch_rows=8,
            double_buffer_enabled=True,
        )
        self.assertEqual(
            (
                forward_report["tiling_key"],
                reverse_report["tiling_key"],
            ),
            (
                INNER_RUN_REUSED_OTHER_DOUBLE_BUFFER_TILING_KEY,
                INNER_RUN_REUSED_SELF_DOUBLE_BUFFER_TILING_KEY,
            ),
        )
        self.assertEqual(
            (forward_report["batch_rows"], reverse_report["batch_rows"]),
            (8, 8),
        )
        self.assertLess(
            forward_report["estimated_row_queue_lifetimes_per_core_max"],
            forward_report["rows_per_core_max"],
        )

    def test_period_tiles_never_cross_core_or_period_boundaries(self) -> None:
        for period_rows, expected_tail in ((13, 5), (14, 6), (15, 7)):
            self.assertEqual(
                period_tile_groups(0, period_rows, period_rows, 8),
                [(0, 8), (8, expected_tail)],
            )

        metadata = derive_inner_run(
            (41, 13, 17), (41, 1, 17)
        )
        self.assertIsNotNone(metadata)
        assert metadata is not None
        block_count = choose_inner_run_block_count(
            metadata,
            choose_inner_run_tile_length(
                math.prod(metadata.output_shape), metadata.run_length, 2
            ),
            40,
        )
        covered_rows = [0] * metadata.run_count
        saw_tail_sizes: set[int] = set()
        for block in range(block_count):
            begin, end = core_row_range(
                metadata.run_count, block_count, block
            )
            for group_begin, group_rows in period_tile_groups(
                begin, end, metadata.period_rows, 8
            ):
                self.assertGreaterEqual(group_begin, begin)
                self.assertLessEqual(group_begin + group_rows, end)
                self.assertLessEqual(group_rows, 8)
                self.assertLessEqual(
                    group_begin % metadata.period_rows + group_rows,
                    metadata.period_rows,
                )
                if group_rows < 8:
                    saw_tail_sizes.add(group_rows)
                for row in range(group_begin, group_begin + group_rows):
                    covered_rows[row] += 1
        self.assertTrue(all(count == 1 for count in covered_rows))
        self.assertTrue({1, 2, 3, 4, 5, 6}.intersection(saw_tail_sizes))

    def test_path_local_double_buffer_gate_keeps_fallbacks(self) -> None:
        scalar = derive_inner_run((2024, 1), (1, 3000))
        short_period = derive_inner_run(
            (2024, 3, 100), (2024, 1, 100)
        )
        short_per_core = derive_inner_run(
            (2, 30, 100), (2, 1, 100)
        )
        multi_segment = derive_inner_run(
            (10, 3, 9001), (10, 1, 9001)
        )
        assert scalar is not None
        assert short_period is not None
        assert short_per_core is not None
        assert multi_segment is not None

        cases = (
            (scalar, "float16"),
            (short_period, "float16"),
            (short_per_core, "float16"),
            (multi_segment, "float16"),
            (
                derive_inner_run(
                    (2024, 30, 100), (2024, 1, 100)
                ),
                "bfloat16",
            ),
        )
        for metadata, dtype in cases:
            assert metadata is not None
            type_size = 4 if dtype == "float32" else 2
            tile_length = choose_inner_run_tile_length(
                math.prod(metadata.output_shape),
                metadata.run_length,
                type_size,
            )
            block_count = choose_inner_run_block_count(
                metadata, tile_length, 40
            )
            self.assertEqual(
                choose_inner_run_tiling_key(
                    metadata,
                    tile_length,
                    block_count,
                    dtype,
                    True,
                ),
                INNER_RUN_TILING_KEY,
            )

    def test_path_local_double_buffer_prefetch_is_fifo_and_bounded(self) -> None:
        expected = [700 + row * 100 for row in range(30)]
        for batch_rows in (1, 4, 8):
            with self.subTest(batch_rows=batch_rows):
                consumed, peak_depth = pipelined_tile_stream_order(
                    row_count=30,
                    batch_rows=batch_rows,
                    first_base=700,
                    row_step=100,
                )
                self.assertEqual(consumed, expected)
                self.assertEqual(peak_depth, 2)

        one_row, one_row_peak = pipelined_tile_stream_order(
            row_count=1,
            batch_rows=8,
            first_base=19,
            row_step=7,
        )
        self.assertEqual(one_row, [19])
        self.assertEqual(one_row_peak, 1)

    def test_pipeline_probe_scheduler_geometry(self) -> None:
        # Aligned N=3072 makes rows map cleanly to 40 AIVs.  This gives the
        # profile suite true 1/2/about-51-row-per-core slope controls.
        for rows, expected_max_core_rows in ((40, 1), (80, 2), (2024, 51)):
            metadata = derive_inner_run((rows, 1), (1, 3072))
            self.assertIsNotNone(metadata)
            assert metadata is not None
            tile_length = choose_inner_run_tile_length(
                rows * 3072, 3072, type_size=2
            )
            self.assertEqual(tile_length, 3072)
            block_count = choose_inner_run_block_count(
                metadata, tile_length, 40
            )
            self.assertEqual(
                block_count,
                precleanup_inner_run_block_count(
                    metadata, tile_length, 40
                ),
            )
            core_rows = [
                end - begin
                for begin, end in (
                    core_row_range(metadata.run_count, block_count, block)
                    for block in range(block_count)
                )
            ]
            self.assertEqual(max(core_rows), expected_max_core_rows)

        # 8192 and 8193 have nearly equal element counts but cross from one
        # segment to two.  Row tiling must stay identical: each core receives
        # one row group, and the 8193 case gives that core both full and tail
        # segments instead of splitting them across heavy/light cores.
        one_segment = derive_inner_run((760, 1), (1, 8192))
        two_segments = derive_inner_run((760, 1), (1, 8193))
        assert one_segment is not None and two_segments is not None
        one_tile = choose_inner_run_tile_length(760 * 8192, 8192, 2)
        two_tile = choose_inner_run_tile_length(760 * 8193, 8193, 2)
        self.assertEqual((one_tile, two_tile), (8192, 8192))
        self.assertEqual(
            choose_inner_run_block_count(one_segment, one_tile, 40), 40
        )
        self.assertEqual(
            choose_inner_run_block_count(two_segments, two_tile, 40), 40
        )
        workloads = block_workloads(two_segments, block_count=40)
        self.assertEqual(len(set(workloads)), 1)

        # 608 / 40 is not integral. Quotient/remainder row groups keep all 40
        # cores active and bound the load difference to one complete row.
        two_large_segments = derive_inner_run((608, 1), (1, 10000))
        assert two_large_segments is not None
        large_tile = choose_inner_run_tile_length(608 * 10000, 10000, 2)
        large_workloads = block_workloads(two_large_segments, block_count=40)
        self.assertEqual(len(large_workloads), 40)
        self.assertLessEqual(
            max(large_workloads) - min(large_workloads),
            two_large_segments.run_length,
        )

    def test_multi_period_multi_segment_scheduler_balances_complete_rows(
        self,
    ) -> None:
        # This shape is the regression for the old segment-work-unit model:
        # periodCount=3 and two unequal segments produced 63,007..137,544
        # elements/core. Complete-row scheduling keeps every row's full/tail
        # together and bounds the difference to one 9,001-element row.
        metadata = derive_inner_run((3, 1, 9001), (1, 100, 1))
        self.assertIsNotNone(metadata)
        assert metadata is not None
        tile_length = choose_inner_run_tile_length(
            math.prod(metadata.output_shape), metadata.run_length, 2
        )
        self.assertEqual(metadata.period_count, 3)
        self.assertEqual(math.ceil(metadata.run_length / tile_length), 2)
        block_count = choose_inner_run_block_count(
            metadata, tile_length, 40
        )
        workloads = block_workloads(metadata, block_count)
        self.assertEqual(len(workloads), 40)
        self.assertLessEqual(
            max(workloads) - min(workloads), metadata.run_length
        )

        covered = [0] * math.prod(metadata.output_shape)
        for begin, end in scheduled_ranges(
            metadata,
            tile_length=tile_length,
            block_count=block_count,
        ):
            for index in range(begin, end):
                covered[index] += 1
        self.assertTrue(all(count == 1 for count in covered))

    def test_outer_period_metadata(self) -> None:
        cases = (
            # 一侧标量每行前进，另一侧整行在 UB 中复用。
            ((2024, 1), (1, 3000), 2024, 1, 1, 0),
            # 每个前导 batch 含 3 行；self 行向量复用，other 标量递增。
            ((2, 1, 4), (1, 3, 1), 3, 2, 0, 1),
            # 中间轴是周期行，每个最外层坐标重新初始化。
            ((2024, 30, 100), (2024, 1, 100), 30, 2024, 100, 0),
        )
        for (
            self_shape,
            other_shape,
            period_rows,
            period_count,
            self_step,
            other_step,
        ) in cases:
            metadata = derive_inner_run(self_shape, other_shape)
            self.assertIsNotNone(metadata)
            assert metadata is not None
            self.assertEqual(metadata.period_rows, period_rows)
            self.assertEqual(metadata.period_count, period_count)
            self.assertEqual(metadata.self_step, self_step)
            self.assertEqual(metadata.other_step, other_step)

    def test_long_run_segment_scheduler_is_exact(self) -> None:
        metadata = derive_inner_run((3, 1), (1, 9001))
        self.assertIsNotNone(metadata)
        assert metadata is not None
        ranges = scheduled_ranges(
            metadata,
            tile_length=4096,
            block_count=40,
        )
        covered = [0] * math.prod(metadata.output_shape)
        for begin, end in ranges:
            for index in range(begin, end):
                covered[index] += 1
        self.assertTrue(all(count == 1 for count in covered))

    def test_two_dimensional_scheduler_is_exact(self) -> None:
        shapes = (
            ((2024, 1), (1, 3000)),
            ((2, 1, 4), (1, 3, 1)),
            ((2024, 30, 100), (2024, 1, 100)),
            ((5,), (2, 3, 1)),
        )
        for self_shape, other_shape in shapes:
            metadata = derive_inner_run(self_shape, other_shape)
            self.assertIsNotNone(metadata)
            assert metadata is not None
            block_count = choose_inner_run_block_count(
                metadata, tile_length=4096, available_cores=40
            )
            ranges = scheduled_ranges(
                metadata,
                tile_length=4096,
                block_count=block_count,
            )
            covered = [0] * math.prod(metadata.output_shape)
            for begin, end in ranges:
                for index in range(begin, end):
                    covered[index] += 1
            self.assertTrue(all(count == 1 for count in covered))

        metadata = derive_inner_run((2024, 1), (1, 3000))
        assert metadata is not None
        old_units = metadata.run_count * math.ceil(
            metadata.run_length / 4096
        )
        block_count = choose_inner_run_block_count(
            metadata, tile_length=4096, available_cores=40
        )
        core_rows = [
            end - begin
            for begin, end in (
                core_row_range(metadata.run_count, block_count, block)
                for block in range(block_count)
            )
        ]
        self.assertEqual(max(core_rows), 51)
        self.assertEqual(old_units, 2024)
        self.assertEqual(block_count, 40)

    def test_rank8_and_seeded_random_scheduler_is_exact(self) -> None:
        cases = [
            (
                (2, 1, 2, 1, 2, 1, 2, 1),
                (1, 3, 1, 3, 1, 3, 1, 5),
            )
        ]
        rng = random.Random(20260814)
        for _ in range(200):
            rank = rng.randint(2, 8)
            output = tuple(rng.randint(1, 3) for _ in range(rank - 1)) + (
                rng.randint(2, 9),
            )
            self_shape = tuple(
                dim if rng.randrange(2) else 1 for dim in output
            )
            other_shape = tuple(
                dim if rng.randrange(2) else 1 for dim in output
            )
            cases.append((self_shape, other_shape))

        checked = 0
        for self_shape, other_shape in cases:
            metadata = derive_inner_run(self_shape, other_shape)
            if metadata is None:
                continue
            total = math.prod(metadata.output_shape)
            tile_length = min(8, metadata.run_length)
            block_count = choose_inner_run_block_count(
                metadata, tile_length, 8
            )
            covered = [0] * total
            for begin, end in scheduled_ranges(
                metadata,
                tile_length=tile_length,
                block_count=block_count,
            ):
                for index in range(begin, end):
                    covered[index] += 1
            self.assertTrue(all(count == 1 for count in covered))
            checked += 1
        self.assertGreater(checked, 100)

    def test_run_address_formula_matches_general_broadcast(self) -> None:
        shapes = (
            ((7, 11), (7, 1)),
            ((7, 1), (7, 11)),
            ((2, 3, 5), (2, 1, 5)),
            ((2, 1), (1, 7)),
            ((2, 1, 4), (1, 3, 1)),
            ((5,), (2, 3, 1)),
        )
        for self_shape, other_shape in shapes:
            metadata = derive_inner_run(self_shape, other_shape)
            self.assertIsNotNone(metadata)
            assert metadata is not None
            total = math.prod(metadata.output_shape)
            for output_offset in range(total):
                run_start = (
                    output_offset // metadata.run_length
                ) * metadata.run_length
                inner = output_offset - run_start
                expected_self = broadcast_offset(
                    output_offset,
                    metadata.output_shape,
                    metadata.self_stride,
                )
                expected_other = broadcast_offset(
                    output_offset,
                    metadata.output_shape,
                    metadata.other_stride,
                )
                actual_self = broadcast_offset(
                    run_start,
                    metadata.output_shape,
                    metadata.self_stride,
                ) + (inner if metadata.self_mode == CONTIGUOUS else 0)
                actual_other = broadcast_offset(
                    run_start,
                    metadata.output_shape,
                    metadata.other_stride,
                ) + (inner if metadata.other_mode == CONTIGUOUS else 0)
                self.assertEqual(actual_self, expected_self)
                self.assertEqual(actual_other, expected_other)

    def test_stateful_cursor_matches_general_broadcast(self) -> None:
        # The first two shapes are regressions for the invalid fixed-carry
        # implementation.  Their period-base deltas change when a higher
        # dimension wraps; the first also has a size-1 axis immediately above
        # the period axis, so using stride[period_axis - 1] reads past self GM.
        shapes = (
            ((1, 1, 3, 4), (2, 1, 1, 4)),
            ((2, 1, 3, 4), (1, 5, 1, 4)),
            ((2024, 1), (1, 3000)),
            ((2, 1, 4), (1, 3, 1)),
            ((5,), (2, 3, 1)),
            ((2, 3, 5), (2, 1, 5)),
        )
        for self_shape, other_shape in shapes:
            metadata = derive_inner_run(self_shape, other_shape)
            self.assertIsNotNone(metadata)
            assert metadata is not None
            block_count = min(metadata.run_count, 7)
            for block_index in range(block_count):
                row_begin, row_end = core_row_range(
                    metadata.run_count, block_count, block_index
                )
                assert_cursor_range_matches_general_broadcast(
                    self, metadata, row_begin, row_end
                )

        # High-rank deterministic cases exercise multiple carry levels without
        # turning the regression into an unbounded random-shape benchmark.
        rng = random.Random(20260817)
        checked = 0
        for rank in range(5, 9):
            for _ in range(50):
                output = tuple(rng.randint(1, 3) for _ in range(rank - 1)) + (
                    rng.randint(2, 5),
                )
                self_shape = tuple(
                    dimension if rng.randrange(2) else 1
                    for dimension in output
                )
                other_shape = tuple(
                    dimension if rng.randrange(2) else 1
                    for dimension in output
                )
                metadata = derive_inner_run(self_shape, other_shape)
                if metadata is None:
                    continue
                block_count = min(metadata.run_count, 7)
                for block_index in range(block_count):
                    row_begin, row_end = core_row_range(
                        metadata.run_count, block_count, block_index
                    )
                    assert_cursor_range_matches_general_broadcast(
                        self, metadata, row_begin, row_end
                    )
                checked += 1
        self.assertGreater(checked, 100)

    def test_core_ranges_split_at_period_boundaries(self) -> None:
        # Model the three scheduling layers exactly when a core range starts
        # midway through a period and later crosses one or more boundaries.
        # The frozen pre-cleanup formula must produce the same block/chunk/
        # segment/output mapping as the refactored helpers.
        shapes = (
            ((3, 1, 9001), (1, 100, 1)),
            ((5,), (2, 3, 1)),
            ((2024, 30, 100), (2024, 1, 100)),
        )
        for self_shape, other_shape in shapes:
            metadata = derive_inner_run(self_shape, other_shape)
            self.assertIsNotNone(metadata)
            assert metadata is not None
            block_count = min(40, metadata.run_count)
            tile_length = min(4096, metadata.run_length)
            self.assertEqual(
                schedule_mapping(metadata, tile_length, block_count),
                precleanup_schedule_mapping(
                    metadata, tile_length, block_count
                ),
            )
            for block in range(block_count):
                row_begin, row_end = core_row_range(
                    metadata.run_count, block_count, block
                )
                for chunk_begin, chunk_row_count in period_chunks(
                    row_begin, row_end, metadata.period_rows
                ):
                    output_offset = chunk_begin * metadata.run_length
                    self_base = broadcast_offset(
                        output_offset,
                        metadata.output_shape,
                        metadata.self_stride,
                    )
                    other_base = broadcast_offset(
                        output_offset,
                        metadata.output_shape,
                        metadata.other_stride,
                    )
                    for row in range(chunk_row_count):
                        current = (chunk_begin + row) * metadata.run_length
                        self.assertEqual(
                            self_base + row * metadata.self_step,
                            broadcast_offset(
                                current,
                                metadata.output_shape,
                                metadata.self_stride,
                            ),
                        )
                        self.assertEqual(
                            other_base + row * metadata.other_step,
                            broadcast_offset(
                                current,
                                metadata.output_shape,
                                metadata.other_stride,
                            ),
                        )

    def test_period_model_exhaustive_small_shapes(self) -> None:
        shapes: list[tuple[int, ...]] = [()]
        for rank in range(1, 5):
            shapes.extend(itertools.product((1, 2, 3), repeat=rank))

        checked = 0
        for self_shape in shapes:
            for other_shape in shapes:
                try:
                    metadata = derive_inner_run(self_shape, other_shape)
                except ValueError:
                    continue
                if metadata is None:
                    continue
                total = math.prod(metadata.output_shape)
                assert_cursor_range_matches_general_broadcast(
                    self, metadata, 0, metadata.run_count
                )
                for period in range(metadata.period_count):
                    first_run = period * metadata.period_rows
                    output_base = first_run * metadata.run_length
                    self_base = broadcast_offset(
                        output_base,
                        metadata.output_shape,
                        metadata.self_stride,
                    )
                    other_base = broadcast_offset(
                        output_base,
                        metadata.output_shape,
                        metadata.other_stride,
                    )
                    for row in range(metadata.period_rows):
                        run_offset = (first_run + row) * metadata.run_length
                        for inner in range(metadata.run_length):
                            output_offset = run_offset + inner
                            actual_self = (
                                self_base
                                + row * metadata.self_step
                                + (
                                    inner
                                    if metadata.self_mode == CONTIGUOUS
                                    else 0
                                )
                            )
                            actual_other = (
                                other_base
                                + row * metadata.other_step
                                + (
                                    inner
                                    if metadata.other_mode == CONTIGUOUS
                                    else 0
                                )
                            )
                            self.assertEqual(
                                actual_self,
                                broadcast_offset(
                                    output_offset,
                                    metadata.output_shape,
                                    metadata.self_stride,
                                ),
                            )
                            self.assertEqual(
                                actual_other,
                                broadcast_offset(
                                    output_offset,
                                    metadata.output_shape,
                                    metadata.other_stride,
                                ),
                            )
                block_count = choose_inner_run_block_count(
                    metadata, tile_length=8, available_cores=8
                )
                self.assertEqual(
                    block_count,
                    precleanup_inner_run_block_count(
                        metadata, tile_length=8, available_cores=8
                    ),
                )
                covered = [0] * total
                for begin, end in scheduled_ranges(
                    metadata,
                    tile_length=8,
                    block_count=block_count,
                ):
                    for index in range(begin, end):
                        covered[index] += 1
                self.assertTrue(all(count == 1 for count in covered))
                checked += 1
        self.assertGreater(checked, 1000)


if __name__ == "__main__":
    unittest.main()
