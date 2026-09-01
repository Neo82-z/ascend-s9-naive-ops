#!/usr/bin/env python3
"""Executable ownership model for Concat's aligned and row-owned DMA paths."""

from math import gcd


OUTPUT_ROW = 0
ALIGNED_INPUT_SEGMENT = 1


def ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


def lower(outer, segment_bytes, cores):
    output_row_bytes = sum(segment_bytes)
    independent = all(length % 32 == 0 for length in segment_bytes)
    kind = ALIGNED_INPUT_SEGMENT if independent else OUTPUT_ROW
    task_count = outer * len(segment_bytes) if independent else outer
    tasks_per_alignment = (
        1 if independent or output_row_bytes == 0
        else 32 // gcd(32, output_row_bytes)
    )
    work_groups = ceil_div(task_count, tasks_per_alignment)
    block_dim = max(1, min(cores, work_groups))
    block_tasks = (
        task_count if task_count == 0
        else ceil_div(
            ceil_div(task_count, block_dim), tasks_per_alignment
        ) * tasks_per_alignment
    )
    return kind, output_row_bytes, task_count, block_dim, block_tasks


def owned_intervals(outer, segment_bytes, cores):
    kind, row_bytes, task_count, block_dim, block_tasks = lower(
        outer, segment_bytes, cores
    )
    prefixes = []
    prefix = 0
    for length in segment_bytes:
        prefixes.append(prefix)
        prefix += length

    intervals = []
    for block in range(block_dim):
        start = block * block_tasks
        end = min(start + block_tasks, task_count)
        if kind == ALIGNED_INPUT_SEGMENT:
            for task in range(start, end):
                row, input_index = divmod(task, len(segment_bytes))
                length = segment_bytes[input_index]
                intervals.append((
                    row * row_bytes + prefixes[input_index],
                    row * row_bytes + prefixes[input_index] + length,
                    block,
                ))
        else:
            for row in range(start, end):
                for input_index, length in enumerate(segment_bytes):
                    intervals.append((
                        row * row_bytes + prefixes[input_index],
                        row * row_bytes + prefixes[input_index] + length,
                        block,
                    ))
    return kind, row_bytes, block_dim, intervals


def compact_data_indices(segment_bytes):
    """Mirror the runtime TensorList's non-empty data-pointer table."""
    result = []
    data_index = 0
    for length in segment_bytes:
        result.append(data_index)
        data_index += int(length != 0)
    return result


def main():
    cases = [
        # Aligned segments expose (row,input) tasks, including dim=0-like work.
        (1, (64, 96, 32), 40, ALIGNED_INPUT_SEGMENT),
        (19, (32, 64), 8, ALIGNED_INPUT_SEGMENT),
        # Sub-block segments keep complete rows on one core.
        (101, (6, 10, 14), 40, OUTPUT_ROW),
        (33, (3, 5), 16, OUTPUT_ROW),
        # Empty slices remain legal and own no bytes.
        (7, (0, 32, 0), 8, ALIGNED_INPUT_SEGMENT),
    ]
    for outer, segments, cores, expected_kind in cases:
        kind, row_bytes, block_dim, intervals = owned_intervals(
            outer, segments, cores
        )
        assert kind == expected_kind
        visited = [0] * (outer * row_bytes)
        byte_owner = [-1] * (outer * row_bytes)
        for start, end, block in intervals:
            for offset in range(start, end):
                visited[offset] += 1
                byte_owner[offset] = block
        assert all(count == 1 for count in visited), (
            outer, segments, visited
        )

        # Any boundary between cores must be a GM block boundary. Sub-32B
        # MTE3 read-modify-write regions can therefore never cross cores.
        for offset in range(1, len(byte_owner)):
            if byte_owner[offset] != byte_owner[offset - 1]:
                assert offset % 32 == 0, (
                    outer, segments, offset, byte_owner[offset - 1:offset + 1]
                )
        print(
            f"[PASS] outer={outer} segments={segments} kind={kind} "
            f"blocks={block_dim} bytes={outer * row_bytes}"
        )

    assert compact_data_indices((12, 0, 24)) == [0, 1, 1]
    assert compact_data_indices((0, 0, 32, 0, 64)) == [0, 0, 0, 1, 1]
    print("[PASS] compact TensorList data-pointer indices")


if __name__ == "__main__":
    main()
