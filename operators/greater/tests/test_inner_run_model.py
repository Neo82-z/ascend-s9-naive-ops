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
import unittest
from dataclasses import dataclass
from typing import Optional


SCALAR = 0
CONTIGUOUS = 1
VECTOR_BYTES = 256
MAX_INPUT_TILE_BYTES = 16 * 1024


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
    self_step: int
    other_step: int


def contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    result = [0] * len(shape)
    stride = 1
    for index in range(len(shape) - 1, -1, -1):
        result[index] = stride
        stride *= shape[index]
    return tuple(result)


def broadcast_metadata(
    self_shape: tuple[int, ...], other_shape: tuple[int, ...]
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    rank = max(len(self_shape), len(other_shape))
    self_aligned = (1,) * (rank - len(self_shape)) + self_shape
    other_aligned = (1,) * (rank - len(other_shape)) + other_shape
    self_raw_stride = (0,) * (
        rank - len(self_shape)
    ) + contiguous_strides(self_shape)
    other_raw_stride = (0,) * (
        rank - len(other_shape)
    ) + contiguous_strides(other_shape)

    output = []
    self_stride = []
    other_stride = []
    for self_dim, other_dim, self_step, other_step in zip(
        self_aligned,
        other_aligned,
        self_raw_stride,
        other_raw_stride,
    ):
        if self_dim != other_dim and self_dim != 1 and other_dim != 1:
            raise ValueError("incompatible broadcast")
        output_dim = max(self_dim, other_dim)
        output.append(output_dim)
        self_stride.append(self_step if self_dim == output_dim else 0)
        other_stride.append(other_step if other_dim == output_dim else 0)
    return tuple(output), tuple(self_stride), tuple(other_stride)


def derive_inner_run(
    self_shape: tuple[int, ...], other_shape: tuple[int, ...]
) -> Optional[RunMetadata]:
    output, self_stride, other_stride = broadcast_metadata(self_shape, other_shape)
    suffix = 1
    self_scalar = self_contiguous = True
    other_scalar = other_contiguous = True
    best: Optional[tuple[int, int, int, int]] = None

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
    suffix_begin = best[3]
    outer_axis = next(
        (
            index
            for index in range(suffix_begin - 1, -1, -1)
            if output[index] > 1
        ),
        None,
    )
    period_rows = output[outer_axis] if outer_axis is not None else 1
    self_step = self_stride[outer_axis] if outer_axis is not None else 0
    other_step = other_stride[outer_axis] if outer_axis is not None else 0
    run_count = total // best[0]
    assert run_count % period_rows == 0
    return RunMetadata(
        output,
        self_stride,
        other_stride,
        best[0],
        run_count,
        best[1],
        best[2],
        period_rows,
        run_count // period_rows,
        self_step,
        other_step,
    )


def scheduled_ranges(
    metadata: RunMetadata,
    tile_length: int,
    rows_per_tile: int,
    block_count: int,
) -> list[tuple[int, int]]:
    segments = math.ceil(metadata.run_length / tile_length)
    row_tiles = math.ceil(metadata.period_rows / rows_per_tile)
    unit_count = metadata.period_count * row_tiles * segments
    block_count = min(block_count, unit_count)
    ranges: list[tuple[int, int]] = []
    for block_index in range(block_count):
        units_per_block, extra = divmod(unit_count, block_count)
        begin = block_index * units_per_block + min(block_index, extra)
        count = units_per_block + int(block_index < extra)
        for unit in range(begin, begin + count):
            period, within_period = divmod(unit, row_tiles * segments)
            row_tile, segment = divmod(within_period, segments)
            row_begin = row_tile * rows_per_tile
            row_count = min(rows_per_tile, metadata.period_rows - row_begin)
            run_begin = period * metadata.period_rows + row_begin
            segment_offset = segment * tile_length
            length = min(
                tile_length, metadata.run_length - segment_offset
            )
            for row in range(row_count):
                offset = (
                    (run_begin + row) * metadata.run_length
                    + segment_offset
                )
                ranges.append((offset, offset + length))
    return ranges


def choose_rows_per_tile(
    metadata: RunMetadata,
    tile_length: int,
    available_cores: int,
) -> int:
    segments = math.ceil(metadata.run_length / tile_length)
    size_limited_cores = max(
        math.prod(metadata.output_shape) // tile_length, 1
    )
    target_parallelism = min(available_cores, size_limited_cores)
    base_units = metadata.period_count * segments
    desired_row_tiles = min(
        metadata.period_rows,
        max(math.ceil(target_parallelism / base_units), 1),
    )
    return math.ceil(metadata.period_rows / desired_row_tiles)


def choose_inner_run_tile_length(
    total_length: int, run_length: int, type_size: int
) -> int:
    """Mirror the Host INNER_RUN tile cap and 256B vector alignment."""
    max_elements = MAX_INPUT_TILE_BYTES // type_size
    vector_elements = VECTOR_BYTES // type_size
    logical = min(total_length, max_elements, run_length)
    return math.ceil(logical / vector_elements) * vector_elements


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


class InnerRunModelTest(unittest.TestCase):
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

    def test_pipeline_probe_scheduler_geometry(self) -> None:
        # Aligned N=3072 makes rows map cleanly to 40 AIVs.  This gives the
        # profile suite true 1/2/about-51-row-per-core slope controls.
        for rows, expected_rows_per_tile in ((40, 1), (80, 2), (2024, 51)):
            metadata = derive_inner_run((rows, 1), (1, 3072))
            self.assertIsNotNone(metadata)
            assert metadata is not None
            tile_length = choose_inner_run_tile_length(
                rows * 3072, 3072, type_size=2
            )
            self.assertEqual(tile_length, 3072)
            self.assertEqual(
                choose_rows_per_tile(metadata, tile_length, 40),
                expected_rows_per_tile,
            )

        # 8192 and 8193 have nearly equal element counts but cross from one
        # segment to two.  With 760 rows both produce 40 work units; the 8193
        # units alternate between one full and one one-element segment.  This
        # intentionally exposes the current unit-count load balancer.
        one_segment = derive_inner_run((760, 1), (1, 8192))
        two_segments = derive_inner_run((760, 1), (1, 8193))
        assert one_segment is not None and two_segments is not None
        one_tile = choose_inner_run_tile_length(760 * 8192, 8192, 2)
        two_tile = choose_inner_run_tile_length(760 * 8193, 8193, 2)
        self.assertEqual((one_tile, two_tile), (8192, 8192))
        self.assertEqual(choose_rows_per_tile(one_segment, one_tile, 40), 19)
        self.assertEqual(choose_rows_per_tile(two_segments, two_tile, 40), 38)
        self.assertEqual(math.ceil(760 / 19), 40)
        self.assertEqual(math.ceil(760 / 38) * 2, 40)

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
            rows_per_tile=1,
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
            rows_per_tile = choose_rows_per_tile(
                metadata, tile_length=4096, available_cores=40
            )
            ranges = scheduled_ranges(
                metadata,
                tile_length=4096,
                rows_per_tile=rows_per_tile,
                block_count=40,
            )
            covered = [0] * math.prod(metadata.output_shape)
            for begin, end in ranges:
                for index in range(begin, end):
                    covered[index] += 1
            self.assertTrue(all(count == 1 for count in covered))

        metadata = derive_inner_run((2024, 1), (1, 3000))
        assert metadata is not None
        self.assertEqual(
            choose_rows_per_tile(
                metadata, tile_length=4096, available_cores=40
            ),
            51,
        )
        old_units = metadata.run_count * math.ceil(
            metadata.run_length / 4096
        )
        rows_per_tile = choose_rows_per_tile(
            metadata, tile_length=4096, available_cores=40
        )
        new_units = (
            metadata.period_count
            * math.ceil(metadata.period_rows / rows_per_tile)
            * math.ceil(metadata.run_length / 4096)
        )
        self.assertEqual(old_units, 2024)
        self.assertEqual(new_units, 40)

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

    def test_period_base_plus_step_matches_general_broadcast(self) -> None:
        shapes = (
            ((2024, 1), (1, 3000)),
            ((2, 1, 4), (1, 3, 1)),
            ((5,), (2, 3, 1)),
            ((2, 3, 5), (2, 1, 5)),
        )
        for self_shape, other_shape in shapes:
            metadata = derive_inner_run(self_shape, other_shape)
            self.assertIsNotNone(metadata)
            assert metadata is not None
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
                    output_offset = (first_run + row) * metadata.run_length
                    self.assertEqual(
                        self_base + row * metadata.self_step,
                        broadcast_offset(
                            output_offset,
                            metadata.output_shape,
                            metadata.self_stride,
                        ),
                    )
                    self.assertEqual(
                        other_base + row * metadata.other_step,
                        broadcast_offset(
                            output_offset,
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
                rows_per_tile = choose_rows_per_tile(
                    metadata, tile_length=8, available_cores=8
                )
                covered = [0] * total
                for begin, end in scheduled_ranges(
                    metadata,
                    tile_length=8,
                    rows_per_tile=rows_per_tile,
                    block_count=8,
                ):
                    for index in range(begin, end):
                        covered[index] += 1
                self.assertTrue(all(count == 1 for count in covered))
                checked += 1
        self.assertGreater(checked, 1000)


if __name__ == "__main__":
    unittest.main()
