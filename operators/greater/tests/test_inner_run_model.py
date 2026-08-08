#!/usr/bin/env python3
"""Host-side model checks for Greater INNER_RUN tiling.

This test does not replace the 910B correctness matrix. It freezes the pure
shape/stride rules and verifies that run-segment scheduling covers the output
exactly once before the corresponding C++ is compiled on the device host.
"""

from __future__ import annotations

import math
import unittest
from dataclasses import dataclass
from typing import Optional


SCALAR = 0
CONTIGUOUS = 1


@dataclass(frozen=True)
class RunMetadata:
    output_shape: tuple[int, ...]
    self_stride: tuple[int, ...]
    other_stride: tuple[int, ...]
    run_length: int
    run_count: int
    self_mode: int
    other_mode: int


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
    self_raw_stride = (0,) * (rank - len(self_shape)) + contiguous_strides(self_shape)
    other_raw_stride = (0,) * (rank - len(other_shape)) + contiguous_strides(other_shape)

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
    best: Optional[tuple[int, int, int]] = None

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
        )

    if best is None or best[0] <= 1:
        return None
    total = math.prod(output)
    return RunMetadata(
        output,
        self_stride,
        other_stride,
        best[0],
        total // best[0],
        best[1],
        best[2],
    )


def scheduled_ranges(
    metadata: RunMetadata, tile_length: int, block_count: int
) -> list[tuple[int, int]]:
    segments = math.ceil(metadata.run_length / tile_length)
    unit_count = metadata.run_count * segments
    block_count = min(block_count, unit_count)
    ranges: list[tuple[int, int]] = []
    for block_index in range(block_count):
        units_per_block, extra = divmod(unit_count, block_count)
        begin = block_index * units_per_block + min(block_index, extra)
        count = units_per_block + int(block_index < extra)
        for unit in range(begin, begin + count):
            run, segment = divmod(unit, segments)
            offset = run * metadata.run_length + segment * tile_length
            length = min(tile_length, metadata.run_length - segment * tile_length)
            ranges.append((offset, offset + length))
    return ranges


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
        self.assert_run((2024, 3000), (2024, 1), 3000, (CONTIGUOUS, SCALAR))
        self.assert_run((2024, 1), (2024, 3000), 3000, (SCALAR, CONTIGUOUS))
        self.assert_run((2024, 30, 100), (2024, 1, 100), 100, (CONTIGUOUS, CONTIGUOUS))
        self.assert_run((2024, 1), (1, 3000), 3000, (SCALAR, CONTIGUOUS))
        self.assert_run((2, 1, 4), (1, 3, 1), 4, (CONTIGUOUS, SCALAR))
        self.assert_run((5,), (2, 3, 1), 5, (CONTIGUOUS, SCALAR))

    def test_long_run_segment_scheduler_is_exact(self) -> None:
        metadata = derive_inner_run((3, 1), (1, 9001))
        self.assertIsNotNone(metadata)
        assert metadata is not None
        ranges = scheduled_ranges(metadata, tile_length=4096, block_count=40)
        covered = [0] * math.prod(metadata.output_shape)
        for begin, end in ranges:
            for index in range(begin, end):
                covered[index] += 1
        self.assertTrue(all(count == 1 for count in covered))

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


if __name__ == "__main__":
    unittest.main()
