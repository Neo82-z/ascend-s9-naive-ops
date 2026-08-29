#!/usr/bin/env python3
"""Report the 512-byte GM request-window geometry of compact Greater.

This is a static, phase-synchronous census. It mirrors the complete-period
quotient/remainder partition used by CompactGatherPeriodWorkIterator and the
resident SELF lifetime used by key22. It does not claim to be a hardware bus
trace: request order is only a reproducible upper-bound model for deciding
whether a controlled stagger/colour microbenchmark is justified.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


GM_WINDOW_BYTES = 512


def parse_shape(text: str) -> tuple[int, ...]:
    values = tuple(int(value) for value in text.replace("x", ",").split(","))
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError(f"invalid positive shape: {text}")
    return values


def product(values: Iterable[int]) -> int:
    result = 1
    for value in values:
        result *= value
    return result


def align_shape(shape: Sequence[int], rank: int) -> tuple[int, ...]:
    return (1,) * (rank - len(shape)) + tuple(shape)


def output_shape(lhs: Sequence[int], rhs: Sequence[int]) -> tuple[int, ...]:
    rank = max(len(lhs), len(rhs))
    lhs = align_shape(lhs, rank)
    rhs = align_shape(rhs, rank)
    output: list[int] = []
    for left, right in zip(lhs, rhs):
        if left != right and left != 1 and right != 1:
            raise ValueError(f"incompatible broadcast dimensions: {left}, {right}")
        output.append(max(left, right))
    return tuple(output)


def broadcast_strides(shape: Sequence[int], output: Sequence[int]) -> tuple[int, ...]:
    shape = align_shape(shape, len(output))
    dense = [0] * len(output)
    stride = 1
    for index in range(len(output) - 1, -1, -1):
        dense[index] = stride
        stride *= shape[index]
    return tuple(
        0 if input_extent == 1 and result_extent != 1 else dense[index]
        for index, (input_extent, result_extent) in enumerate(zip(shape, output))
    )


def infer_inner_run(
    self_shape: Sequence[int], other_shape: Sequence[int], output: Sequence[int]
) -> tuple[int, int]:
    lhs = align_shape(self_shape, len(output))
    rhs = align_shape(other_shape, len(output))
    run = 1
    boundary = len(output) - 1
    while boundary >= 0 and lhs[boundary] == rhs[boundary] == output[boundary]:
        run *= output[boundary]
        boundary -= 1
    if boundary < 0:
        raise ValueError("shape is dense rather than an INNER_RUN broadcast")
    return run, boundary


def decode_offset(
    output_offset: int, output: Sequence[int], strides: Sequence[int]
) -> int:
    result = 0
    remaining = output_offset
    for dimension in range(len(output) - 1, -1, -1):
        coordinate = remaining % output[dimension]
        remaining //= output[dimension]
        result += coordinate * strides[dimension]
    return result


def has_adjacent_self_reuse(
    output: Sequence[int], self_strides: Sequence[int], period_axis: int
) -> bool:
    for dimension in range(period_axis - 1, -1, -1):
        if output[dimension] > 1:
            return self_strides[dimension] == 0
    return False


@dataclass(frozen=True)
class Request:
    core_id: int
    request_order: int
    period_id: int
    operand: str
    start_byte: int
    byte_count: int

    @property
    def start_mod_512(self) -> int:
        return self.start_byte % GM_WINDOW_BYTES

    @property
    def windows(self) -> tuple[int, ...]:
        first = self.start_byte // GM_WINDOW_BYTES
        last = (self.start_byte + self.byte_count - 1) // GM_WINDOW_BYTES
        return tuple(range(first, last + 1))


def period_range(period_count: int, block_dim: int, core_id: int) -> range:
    base, extra = divmod(period_count, block_dim)
    start = core_id * base + min(core_id, extra)
    count = base + int(core_id < extra)
    return range(start, start + count)


def build_requests(
    self_shape: Sequence[int],
    other_shape: Sequence[int],
    block_dim: int,
    input_bytes: int,
) -> tuple[list[Request], dict[str, object]]:
    output = output_shape(self_shape, other_shape)
    self_strides = broadcast_strides(self_shape, output)
    other_strides = broadcast_strides(other_shape, output)
    run_elements, period_axis = infer_inner_run(self_shape, other_shape, output)
    period_rows = output[period_axis]
    period_elements = period_rows * run_elements
    period_count = product(output) // period_elements
    block_dim = min(block_dim, period_count)
    resident = has_adjacent_self_reuse(output, self_strides, period_axis)

    requests: list[Request] = []
    for core_id in range(block_dim):
        orders = defaultdict(int)
        previous_self_base: int | None = None
        for period_id in period_range(period_count, block_dim, core_id):
            output_offset = period_id * period_elements
            self_base = decode_offset(output_offset, output, self_strides)
            other_base = decode_offset(output_offset, output, other_strides)

            if not resident or self_base != previous_self_base:
                requests.append(Request(
                    core_id, orders["self"], period_id, "self",
                    self_base * input_bytes, run_elements * input_bytes,
                ))
                orders["self"] += 1
            previous_self_base = self_base

            requests.append(Request(
                core_id, orders["other"], period_id, "other",
                other_base * input_bytes, period_elements * input_bytes,
            ))
            orders["other"] += 1
            requests.append(Request(
                core_id, orders["output"], period_id, "output",
                output_offset, period_elements,
            ))
            orders["output"] += 1

    metadata: dict[str, object] = {
        "output_shape": output,
        "self_strides": self_strides,
        "other_strides": other_strides,
        "run_elements": run_elements,
        "period_axis": period_axis,
        "period_rows": period_rows,
        "period_count": period_count,
        "block_dim": block_dim,
        "resident_self": resident,
    }
    return requests, metadata


def collision_rows(
    requests: Sequence[Request],
) -> tuple[list[dict[str, int | str]], dict[str, dict[str, float | int]]]:
    occupants: dict[tuple[str, int, int], set[int]] = defaultdict(set)
    exact_starts: dict[tuple[str, int, int], set[int]] = defaultdict(set)
    for request in requests:
        exact_starts[(request.operand, request.request_order, request.start_byte)].add(
            request.core_id
        )
        for window in request.windows:
            occupants[(request.operand, request.request_order, window)].add(
                request.core_id
            )

    detail: list[dict[str, int | str]] = []
    colliding_requests: set[tuple[str, int, int]] = set()
    collided_visits = defaultdict(int)
    max_contenders = defaultdict(int)
    for (operand, order, window), cores in sorted(occupants.items()):
        if len(cores) < 2:
            continue
        collided_visits[operand] += len(cores) - 1
        max_contenders[operand] = max(max_contenders[operand], len(cores))
        for core in cores:
            colliding_requests.add((operand, order, core))
        detail.append({
            "operand": operand,
            "request_order": order,
            "window": window,
            "contender_count": len(cores),
            "core_ids": ";".join(str(core) for core in sorted(cores)),
        })

    summary: dict[str, dict[str, float | int]] = {}
    for operand in ("self", "other", "output"):
        selected = [request for request in requests if request.operand == operand]
        visits = sum(len(request.windows) for request in selected)
        colliding = sum(
            (operand, request.request_order, request.core_id) in colliding_requests
            for request in selected
        )
        duplicate_starts = sum(
            len(cores) - 1
            for (kind, _order, _start), cores in exact_starts.items()
            if kind == operand and len(cores) > 1
        )
        summary[operand] = {
            "requests": len(selected),
            "window_visits": visits,
            "collided_window_visits": collided_visits[operand],
            "colliding_requests": colliding,
            "colliding_request_pct": 100.0 * colliding / len(selected) if selected else 0.0,
            "duplicate_exact_starts": duplicate_starts,
            "max_window_contenders": max_contenders[operand],
        }
    return detail, summary


def write_requests(path: Path, requests: Sequence[Request]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow((
            "core_id", "request_order", "period_id", "operand",
            "start_byte", "byte_count", "start_mod_512", "first_window",
            "last_window", "window_count",
        ))
        for request in requests:
            windows = request.windows
            writer.writerow((
                request.core_id, request.request_order, request.period_id,
                request.operand, request.start_byte, request.byte_count,
                request.start_mod_512, windows[0], windows[-1], len(windows),
            ))


def write_collisions(path: Path, rows: Sequence[dict[str, int | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        fields = ("operand", "request_order", "window", "contender_count", "core_ids")
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-shape", required=True, type=parse_shape)
    parser.add_argument("--other-shape", required=True, type=parse_shape)
    parser.add_argument("--block-dim", type=int, default=40)
    parser.add_argument("--input-bytes", type=int, default=4)
    parser.add_argument("--requests-csv", type=Path)
    parser.add_argument("--collisions-csv", type=Path)
    args = parser.parse_args()
    if args.block_dim <= 0 or args.input_bytes <= 0:
        parser.error("block-dim and input-bytes must be positive")

    requests, metadata = build_requests(
        args.self_shape, args.other_shape, args.block_dim, args.input_bytes
    )
    collisions, summary = collision_rows(requests)
    if args.requests_csv:
        write_requests(args.requests_csv, requests)
    if args.collisions_csv:
        write_collisions(args.collisions_csv, collisions)

    for key, value in metadata.items():
        print(f"{key}={value}")
    for operand, values in summary.items():
        fields = " ".join(f"{key}={value}" for key, value in values.items())
        print(f"operand={operand} {fields}")
    print(f"collision_windows={len(collisions)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
