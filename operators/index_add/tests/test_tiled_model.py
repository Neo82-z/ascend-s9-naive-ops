#!/usr/bin/env python3
"""CPU model for the IndexAdd destination-tile ownership contract."""

from __future__ import annotations

import math
import random
import unittest


def align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def schedule(shape: tuple[int, ...], dim: int, item_count: int, item_bytes: int):
    dim %= len(shape)
    outer = math.prod(shape[:dim])
    axis = shape[dim]
    inner = math.prod(shape[dim + 1 :])
    slices = outer * axis
    align_elements = 32 // item_bytes
    index_bytes = align_up(max(item_count * 4, 1), 32)
    usable = 160 * 1024 - 8 * 1024 - index_bytes
    tile_inner = min(max(inner, 1), 16 * 1024 // item_bytes)
    if inner > tile_inner:
        tile_inner = tile_inner // align_elements * align_elements
    pitch = align_up(tile_inner, align_elements)
    tile_axis = min(max(axis, 1), (usable - pitch * item_bytes) // (2 * pitch * item_bytes), 65535)
    row_bytes = inner * item_bytes
    ownership_rows = 1 if row_bytes == 0 else 32 // math.gcd(32, row_bytes)
    balanced_rows = max((slices + 160 - 1) // 160, 1)
    task_rows = align_up(balanced_rows, ownership_rows)
    return outer, axis, inner, slices, tile_inner, tile_axis, pitch, task_rows


def tiled_index_add(
    self_array: list[float],
    shape: tuple[int, ...],
    dim: int,
    index: list[int],
    source: list[float],
    item_bytes: int = 4,
) -> tuple[list[float], list[int], tuple[int, ...]]:
    outer, axis, inner, slices, tile_inner, tile_axis, pitch, task_rows = schedule(
        shape, dim, len(index), item_bytes
    )
    result = self_array.copy()
    owners = [0] * slices
    for task_start in range(0, slices, task_rows):
        row = task_start
        row_end = min(task_start + task_rows, slices)
        while row < row_end:
            outer_index, axis_start = divmod(row, axis)
            axis_count = min(tile_axis, row_end - row, axis - axis_start)
            for inner_start in range(0, inner, tile_inner):
                valid = min(tile_inner, inner - inner_start)
                local = [0.0] * (axis_count * pitch)
                for local_axis in range(axis_count):
                    destination_base = (
                        (outer_index * axis + axis_start + local_axis) * inner
                        + inner_start
                    )
                    local_base = local_axis * pitch
                    local[local_base : local_base + valid] = result[
                        destination_base : destination_base + valid
                    ]
                for item, destination in enumerate(index):
                    if axis_start <= destination < axis_start + axis_count:
                        local_base = (destination - axis_start) * pitch
                        source_base = (
                            (outer_index * len(index) + item) * inner
                            + inner_start
                        )
                        for inner_offset in range(valid):
                            local[local_base + inner_offset] += source[
                                source_base + inner_offset
                            ]
                for local_axis in range(axis_count):
                    destination_base = (
                        (outer_index * axis + axis_start + local_axis) * inner
                        + inner_start
                    )
                    local_base = local_axis * pitch
                    result[destination_base : destination_base + valid] = local[
                        local_base : local_base + valid
                    ]
            for owned_row in range(row, row + axis_count):
                owners[owned_row] += 1
            row += axis_count
    return result, owners, (
        tile_inner, tile_axis, pitch, task_rows
    )


class IndexAddTileModelTest(unittest.TestCase):
    def test_duplicate_indices_and_write_ownership(self) -> None:
        rng = random.Random(7)
        for shape, dim, count in (
            ((32, 128), 0, 120),
            ((3, 5, 7), 1, 9),
            ((2, 4, 3), -1, 7),
            ((5, 3, 4097), 1, 23),
        ):
            normalized = dim % len(shape)
            index = [rng.randrange(shape[normalized]) for _ in range(count)]
            element_count = math.prod(shape)
            self_array = [rng.uniform(-2.0, 2.0) for _ in range(element_count)]
            source_shape = list(shape)
            source_shape[normalized] = count
            source = [
                rng.uniform(-2.0, 2.0)
                for _ in range(math.prod(source_shape))
            ]
            expected = self_array.copy()
            outer = math.prod(shape[:normalized])
            inner = math.prod(shape[normalized + 1 :])
            axis = shape[normalized]
            for outer_index in range(outer):
                for item, destination in enumerate(index):
                    output_base = (outer_index * axis + destination) * inner
                    source_base = (outer_index * count + item) * inner
                    for inner_offset in range(inner):
                        expected[output_base + inner_offset] += source[
                            source_base + inner_offset
                        ]
            actual, owners, _ = tiled_index_add(
                self_array, shape, dim, index, source
            )
            for lhs, rhs in zip(actual, expected):
                self.assertAlmostEqual(lhs, rhs, places=10)
            self.assertTrue(all(owner == 1 for owner in owners))

    def test_visible_case_exposes_parallel_tasks(self) -> None:
        *_, task_rows = schedule((32, 128), 0, 120, 1)
        self.assertEqual(task_rows, 1)

    def test_empty_index_and_empty_output(self) -> None:
        self_array = [float(index) for index in range(12)]
        actual, owners, _ = tiled_index_add(
            self_array, (3, 4), 0, [], [], item_bytes=2
        )
        self.assertEqual(actual, self_array)
        self.assertEqual(owners, [1, 1, 1])

        actual, owners, _ = tiled_index_add(
            [], (0, 4), 0, [], [], item_bytes=2
        )
        self.assertEqual(actual, [])
        self.assertEqual(owners, [])


if __name__ == "__main__":
    unittest.main()
