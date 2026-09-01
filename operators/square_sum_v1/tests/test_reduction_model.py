#!/usr/bin/env python3
"""Executable address and partition model for SquareSumV1's three paths."""

from itertools import product


CONTIGUOUS_AXES = 0
GENERAL_AXES = 1
LAST_AXIS_ROWS = 2


def elements(shape):
    result = 1
    for dim in shape:
        result *= dim
    return result


def flat_offset(shape, coordinate):
    result = 0
    stride = 1
    for dim, index in zip(reversed(shape), reversed(coordinate)):
        result += index * stride
        stride *= dim
    return result


def coordinates(shape):
    if not shape:
        return [()]
    return product(*(range(dim) for dim in shape))


def normalize_axes(shape, axes):
    """Match PyTorch sum: an explicitly empty dim list reduces all axes."""
    return tuple(range(len(shape))) if not axes else tuple(axes)


def classify_path(shape, axes):
    """Mirror Host's semantic lowering into the three Device contracts."""
    normalized = normalize_axes(shape, axes)
    if not normalized:
        return LAST_AXIS_ROWS
    first, last = min(normalized), max(normalized)
    if last - first + 1 != len(normalized):
        return GENERAL_AXES
    inner = elements(shape[last + 1:])
    return LAST_AXIS_ROWS if inner == 1 else CONTIGUOUS_AXES


def output_shape(shape, axes, keep_dims):
    normalized = set(normalize_axes(shape, axes))
    if keep_dims:
        return tuple(
            1 if axis in normalized else dim
            for axis, dim in enumerate(shape)
        )
    return tuple(
        dim for axis, dim in enumerate(shape) if axis not in normalized
    )


def reference_groups(shape, axes):
    axes = set(axes)
    output_axes = [axis for axis in range(len(shape)) if axis not in axes]
    reduced_axes = [axis for axis in range(len(shape)) if axis in axes]
    output_shape = tuple(shape[axis] for axis in output_axes)
    reduced_shape = tuple(shape[axis] for axis in reduced_axes)
    groups = []
    for output_coordinate in coordinates(output_shape):
        offsets = []
        for reduced_coordinate in coordinates(reduced_shape):
            coordinate = [0] * len(shape)
            for axis, index in zip(output_axes, output_coordinate):
                coordinate[axis] = index
            for axis, index in zip(reduced_axes, reduced_coordinate):
                coordinate[axis] = index
            offsets.append(flat_offset(shape, coordinate))
        groups.append(offsets)
    return groups


def decode_output_offset(shape, axis_mask, output_offset):
    remaining = output_offset
    input_stride = 1
    input_offset = 0
    for axis in reversed(range(len(shape))):
        dim = shape[axis]
        if axis not in axis_mask:
            coordinate = 0 if dim == 0 else remaining % dim
            remaining = 0 if dim == 0 else remaining // dim
            input_offset += coordinate * input_stride
        input_stride *= dim
    return input_offset


def decode_reduction_offset(shape, axis_mask, base, reduce_offset):
    remaining = reduce_offset
    input_stride = 1
    input_offset = base
    for axis in reversed(range(len(shape))):
        dim = shape[axis]
        if axis in axis_mask:
            coordinate = 0 if dim == 0 else remaining % dim
            remaining = 0 if dim == 0 else remaining // dim
            input_offset += coordinate * input_stride
        input_stride *= dim
    return input_offset


def general_groups(shape, axes):
    axes = set(axes)
    output_elements = elements(tuple(
        dim for axis, dim in enumerate(shape) if axis not in axes
    ))
    reduce_elements = elements(tuple(shape[axis] for axis in sorted(axes)))
    groups = []
    for output_offset in range(output_elements):
        base = decode_output_offset(shape, axes, output_offset)
        groups.append([
            decode_reduction_offset(shape, axes, base, reduce_offset)
            for reduce_offset in range(reduce_elements)
        ])
    return groups


def grouped_general_groups(shape, axes):
    """Model Device's [prefix odometer, reduce run, inner] lowering."""
    axes = set(axes)
    last = max(axes)
    run_first = last
    while run_first > 0 and run_first - 1 in axes:
        run_first -= 1

    strides = [1] * len(shape)
    for axis in reversed(range(len(shape) - 1)):
        strides[axis] = strides[axis + 1] * shape[axis + 1]
    inner = elements(shape[last + 1:])
    run_reduce = elements(shape[run_first:last + 1])
    prefix_output_shape = tuple(
        shape[axis] for axis in range(run_first) if axis not in axes
    )
    prefix_reduce_axes = tuple(
        axis for axis in range(run_first) if axis in axes
    )
    prefix_reduce_elements = elements(tuple(
        shape[axis] for axis in prefix_reduce_axes
    ))

    groups = []
    for prefix_output_index in range(elements(prefix_output_shape)):
        remaining = prefix_output_index
        prefix_base = 0
        for axis in reversed(range(run_first)):
            if axis not in axes:
                coordinate = 0 if shape[axis] == 0 else remaining % shape[axis]
                remaining = 0 if shape[axis] == 0 else remaining // shape[axis]
                prefix_base += coordinate * strides[axis]

        for inner_index in range(inner):
            offsets = []
            reduced_coordinates = [0] * len(shape)
            reduce_base = prefix_base
            for _ in range(prefix_reduce_elements):
                offsets.extend(
                    reduce_base + run_index * inner + inner_index
                    for run_index in range(run_reduce)
                )
                for axis in reversed(range(run_first)):
                    if axis in axes:
                        reduced_coordinates[axis] += 1
                        reduce_base += strides[axis]
                        if reduced_coordinates[axis] < shape[axis]:
                            break
                        reduced_coordinates[axis] = 0
                        reduce_base -= shape[axis] * strides[axis]
            groups.append(offsets)
    return groups


def contiguous_groups(shape, axes):
    if not axes:
        outer, reduce, inner = 1, 1, elements(shape)
    else:
        first, last = min(axes), max(axes)
        assert last - first + 1 == len(axes)
        outer = elements(shape[:first])
        reduce = elements(shape[first:last + 1])
        inner = elements(shape[last + 1:])
    return [
        [outer_index * reduce * inner + reduce_index * inner + inner_index
         for reduce_index in range(reduce)]
        for outer_index in range(outer)
        for inner_index in range(inner)
    ]


def last_axis_chunk_groups(row_count, reduce_length, tile_rows, tile_reduce):
    """Model key 2's two nested tiles without modeling padded UB zeros."""
    groups = [[] for _ in range(row_count)]
    for row_start in range(0, row_count, tile_rows):
        rows = min(tile_rows, row_count - row_start)
        for reduce_start in range(0, reduce_length, tile_reduce):
            width = min(tile_reduce, reduce_length - reduce_start)
            for local_row in range(rows):
                row = row_start + local_row
                base = row * reduce_length + reduce_start
                groups[row].extend(range(base, base + width))
    return groups


def main():
    cases = [
        ((2, 3, 4), (1,)),
        ((2, 3, 4), (0, 2)),
        ((2, 3, 4, 5), (0, 2)),
        ((2, 3, 4, 5), (0, 1, 3)),
        ((0, 3, 4), (0, 2)),
        ((2, 3, 4), ()),
        ((0, 3), (0,)),
        ((2, 0, 3), (0, 1)),
        ((), ()),
    ]
    for shape, axes in cases:
        normalized_axes = normalize_axes(shape, axes)
        expected = reference_groups(shape, normalized_axes)
        actual = general_groups(shape, normalized_axes)
        assert actual == expected, (shape, axes, actual, expected)
        if normalized_axes and (
            max(normalized_axes) - min(normalized_axes) + 1 !=
            len(normalized_axes)
        ):
            actual = grouped_general_groups(shape, normalized_axes)
            assert actual == expected, (shape, axes, actual, expected)
        if (not normalized_axes or
                max(normalized_axes) - min(normalized_axes) + 1 ==
                len(normalized_axes)):
            actual = contiguous_groups(shape, normalized_axes)
            assert actual == expected, (shape, axes, actual, expected)
        print(
            f"[PASS] shape={shape} axes={axes} "
            f"normalized={normalized_axes} outputs={len(expected)}"
        )

    path_cases = [
        ((123, 31), (-1,), LAST_AXIS_ROWS),
        ((2, 3, 4), (1,), CONTIGUOUS_AXES),
        ((2, 3, 4), (0, 2), GENERAL_AXES),
        ((2, 3, 4), (), LAST_AXIS_ROWS),
        ((), (), LAST_AXIS_ROWS),
    ]
    for shape, axes, expected_path in path_cases:
        # The executable model receives already normalized non-negative axes,
        # just as Host does after reading the runtime attribute.
        normalized_axes = tuple(
            axis + len(shape) if axis < 0 else axis for axis in axes
        )
        actual_path = classify_path(shape, normalized_axes)
        assert actual_path == expected_path, (
            shape, axes, actual_path, expected_path
        )
        print(
            f"[PASS] path shape={shape} axes={axes} key={actual_path}"
        )

    shape_cases = [
        ((123, 31), (-1,), False, (123,)),
        ((123, 31), (-1,), True, (123, 1)),
        ((2, 3, 4), (), False, ()),
        ((2, 0, 3), (0, 1), False, (3,)),
        ((0, 3), (0,), True, (1, 3)),
    ]
    for shape, axes, keep_dims, expected_shape in shape_cases:
        normalized_axes = tuple(
            axis + len(shape) if axis < 0 else axis for axis in axes
        )
        actual_shape = output_shape(shape, normalized_axes, keep_dims)
        assert actual_shape == expected_shape, (
            shape, axes, keep_dims, actual_shape, expected_shape
        )
        print(
            f"[PASS] output-shape shape={shape} axes={axes} "
            f"keep_dims={keep_dims} output={actual_shape}"
        )

    # LAST_AXIS_ROWS partitions output rows into disjoint core ranges, then
    # batches rows only inside each range. It must never skip or duplicate a
    # row when output count is not divisible by either tileRows or blockDim.
    for output_rows, tile_rows, output_alignment, hardware_blocks, expected_blocks in [
        (1, 32, 16, 40, 1),
        (123, 32, 16, 40, 8),
        (2024, 8, 16, 40, 32),
        (10001, 32, 16, 40, 40),
    ]:
        work_units = (output_rows + output_alignment - 1) // output_alignment
        block_dim = min(hardware_blocks, work_units)
        logical_rows = (output_rows + block_dim - 1) // block_dim
        block_rows = (
            (logical_rows + output_alignment - 1) // output_alignment *
            output_alignment
        )
        block_dim = min(
            block_dim,
            (output_rows + block_rows - 1) // block_rows,
        )
        assert block_dim == expected_blocks
        visited = []
        for block in range(block_dim):
            block_start = block * block_rows
            block_end = min(block_start + block_rows, output_rows)
            for row_start in range(block_start, block_end, tile_rows):
                row_count = min(tile_rows, block_end - row_start)
                visited.extend(range(row_start, row_start + row_count))
        assert visited == list(range(output_rows)), (
            output_rows, tile_rows, block_dim, visited
        )
        print(
            f"[PASS] last-axis rows={output_rows} "
            f"tile_rows={tile_rows} blocks={block_dim}"
        )

    for rows, reduce, tile_rows, tile_reduce in [
        (123, 31, 32, 31),
        (7, 10000, 3, 4096),
        (4, 0, 4, 1),
    ]:
        expected = [
            list(range(row * reduce, (row + 1) * reduce))
            for row in range(rows)
        ]
        actual = last_axis_chunk_groups(
            rows, reduce, tile_rows, tile_reduce
        )
        assert actual == expected, (
            rows, reduce, tile_rows, tile_reduce, actual, expected
        )
        print(
            f"[PASS] last-axis chunks rows={rows} reduce={reduce} "
            f"tile=({tile_rows},{tile_reduce})"
        )


if __name__ == "__main__":
    main()
