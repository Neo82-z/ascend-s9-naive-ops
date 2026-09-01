#!/usr/bin/env python3
"""CPU model for lowering a suffix-axis rotation to batched 2-D transpose."""

from __future__ import annotations

import math
import unittest


def classify(shape: tuple[int, ...], permutation: tuple[int, ...]):
    rank = len(shape)
    if permutation == tuple(range(rank)):
        return None
    for prefix in range(max(rank - 1, 0)):
        if permutation[:prefix] != tuple(range(prefix)):
            continue
        suffix_rank = rank - prefix
        for split in range(prefix + 1, rank):
            shift = split - prefix
            expected = tuple(range(prefix)) + tuple(
                prefix + (shift + axis) % suffix_rank
                for axis in range(suffix_rank)
            )
            if permutation == expected:
                return (
                    math.prod(shape[:prefix]),
                    math.prod(shape[prefix:split]),
                    math.prod(shape[split:]),
                )
    return None


def contiguous_suffix_run(
    shape: tuple[int, ...], permutation: tuple[int, ...]
) -> int:
    """Longest output suffix that is the unchanged contiguous input suffix."""
    run = 1
    expected_input_axis = len(shape) - 1
    for output_axis in range(len(shape) - 1, -1, -1):
        if permutation[output_axis] != expected_input_axis:
            break
        run *= shape[expected_input_axis]
        expected_input_axis -= 1
    return run


def strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    result = [1] * len(shape)
    for axis in range(len(shape) - 2, -1, -1):
        result[axis] = result[axis + 1] * shape[axis + 1]
    return tuple(result)


def reference_permute(
    data: list[int], shape: tuple[int, ...], permutation: tuple[int, ...]
) -> list[int]:
    output_shape = tuple(shape[axis] for axis in permutation)
    input_strides = strides(shape)
    output_strides = strides(output_shape)
    result = [0] * math.prod(output_shape)
    for output_offset in range(len(result)):
        remaining = output_offset
        input_offset = 0
        for output_axis, extent in enumerate(output_shape):
            coordinate = 0 if extent == 0 else remaining // output_strides[output_axis]
            remaining = 0 if extent == 0 else remaining % output_strides[output_axis]
            input_offset += coordinate * input_strides[permutation[output_axis]]
        result[output_offset] = data[input_offset]
    return result


def grouped_transpose(
    data: list[int], shape: tuple[int, ...], permutation: tuple[int, ...]
):
    plan = classify(shape, permutation)
    if plan is None:
        return None
    batches, rows, columns = plan
    result = [0] * len(data)
    for batch in range(batches):
        for row in range(rows):
            for column in range(columns):
                source = (batch * rows + row) * columns + column
                destination = (batch * columns + column) * rows + row
                result[destination] = data[source]
    return result


def odometer_permute(
    data: list[int], shape: tuple[int, ...], permutation: tuple[int, ...]
) -> list[int]:
    """Model the key-1 one-decode-per-tile coordinate recurrence."""
    output_shape = tuple(shape[axis] for axis in permutation)
    input_strides = tuple(strides(shape)[axis] for axis in permutation)
    if not data:
        return []
    coordinates = [0] * len(shape)
    result: list[int] = []
    input_offset = 0
    for output_offset in range(len(data)):
        result.append(data[input_offset])
        if output_offset + 1 == len(data):
            break
        for axis in range(len(shape) - 1, -1, -1):
            coordinates[axis] += 1
            input_offset += input_strides[axis]
            if coordinates[axis] < output_shape[axis]:
                break
            coordinates[axis] = 0
            input_offset -= output_shape[axis] * input_strides[axis]
    return result


class GroupedMatrixModelTest(unittest.TestCase):
    def test_supported_rotations(self) -> None:
        for shape, permutation in (
            ((128, 256), (1, 0)),
            ((2, 3, 5), (2, 0, 1)),
            ((3, 1, 4, 2), (0, 3, 1, 2)),
            ((2, 3, 4, 5), (0, 2, 3, 1)),
        ):
            data = list(range(math.prod(shape)))
            actual = grouped_transpose(data, shape, permutation)
            self.assertIsNotNone(actual)
            self.assertEqual(actual, reference_permute(data, shape, permutation))

    def test_non_rotation_keeps_generic_fallback(self) -> None:
        self.assertIsNone(classify((2, 3, 4, 5), (2, 0, 3, 1)))

    def test_generic_suffix_dma_and_odometer_paths(self) -> None:
        suffix_shape = (2, 3, 5)
        suffix_permutation = (1, 0, 2)
        self.assertIsNone(classify(suffix_shape, suffix_permutation))
        self.assertEqual(
            contiguous_suffix_run(suffix_shape, suffix_permutation), 5
        )

        generic_shape = (2, 3, 4, 5)
        generic_permutation = (2, 0, 3, 1)
        data = list(range(math.prod(generic_shape)))
        self.assertEqual(
            contiguous_suffix_run(generic_shape, generic_permutation), 1
        )
        self.assertEqual(
            odometer_permute(data, generic_shape, generic_permutation),
            reference_permute(data, generic_shape, generic_permutation),
        )

    def test_empty_rotation(self) -> None:
        shape = (2, 0, 3)
        permutation = (2, 0, 1)
        actual = grouped_transpose([], shape, permutation)
        self.assertIsNotNone(actual)
        self.assertEqual(actual, [])


if __name__ == "__main__":
    unittest.main()
