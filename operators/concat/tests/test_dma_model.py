#!/usr/bin/env python3
"""Executable ownership model for Concat's aligned and row-owned DMA paths."""

from math import gcd


OUTPUT_ROW = 0
ALIGNED_INPUT_SEGMENT = 1
ALIGNED_INPUT_GROUP = 2
INPUT_GROUP_SIZE = 32


def ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


def lower(outer, segment_bytes, cores):
    output_row_bytes = sum(segment_bytes)
    independent = all(length % 32 == 0 for length in segment_bytes)
    prefixes = [0]
    for length in segment_bytes:
        prefixes.append(prefixes[-1] + length)
    group_count = ceil_div(len(segment_bytes), INPUT_GROUP_SIZE)
    independent_groups = (
        group_count > 1
        and (outer == 1 or output_row_bytes % 32 == 0)
        and ceil_div(outer * group_count, cores) < group_count
        and all(
            prefixes[index] % 32 == 0
            for index in range(
                INPUT_GROUP_SIZE, len(segment_bytes), INPUT_GROUP_SIZE
            )
        )
    )
    kind = (
        ALIGNED_INPUT_SEGMENT
        if independent
        else ALIGNED_INPUT_GROUP
        if independent_groups
        else OUTPUT_ROW
    )
    task_count = (
        outer * len(segment_bytes)
        if kind == ALIGNED_INPUT_SEGMENT
        else outer * group_count
        if kind == ALIGNED_INPUT_GROUP
        else outer
    )
    tasks_per_alignment = (
        1 if kind != OUTPUT_ROW or output_row_bytes == 0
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
        elif kind == ALIGNED_INPUT_GROUP:
            group_count = ceil_div(len(segment_bytes), INPUT_GROUP_SIZE)
            for task in range(start, end):
                row, group = divmod(task, group_count)
                input_start = group * INPUT_GROUP_SIZE
                input_end = min(
                    input_start + INPUT_GROUP_SIZE,
                    len(segment_bytes),
                )
                for input_index in range(input_start, input_end):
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
        # Hidden performance cases may split one large axis into hundreds of
        # dynamic inputs. The physical ownership rule must not depend on the
        # old 64-input metadata ceiling.
        (1, (32,) * 256, 40, ALIGNED_INPUT_SEGMENT),
        # Dense sub-block TensorLists become independently owned 32-input
        # groups instead of forcing one AIV to serialize the complete row.
        (1, (1,) * 256, 40, ALIGNED_INPUT_GROUP),
        (3, (1,) * 256, 40, ALIGNED_INPUT_GROUP),
        (1, (1,) * 129, 40, ALIGNED_INPUT_GROUP),
        # Group tasks stop being profitable once they no longer reduce the
        # maximum serial input-copy count per AIV. The threshold depends on
        # the device's available vector cores.
        (35, (1,) * 256, 40, ALIGNED_INPUT_GROUP),
        (40, (1,) * 256, 48, ALIGNED_INPUT_GROUP),
        (40, (1,) * 256, 40, OUTPUT_ROW),
        (48, (1,) * 256, 48, OUTPUT_ROW),
        (64, (1,) * 256, 48, OUTPUT_ROW),
        # Multiple 129-byte rows still share a GM block at row boundaries;
        # preserve whole-row ownership in that case.
        (3, (1,) * 129, 40, OUTPUT_ROW),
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


if __name__ == "__main__":
    main()
