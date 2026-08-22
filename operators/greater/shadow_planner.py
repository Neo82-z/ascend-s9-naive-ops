#!/usr/bin/env python3
"""Read-only execution-policy search for INT32 one-side-reused Greater.

The production C++ tiler remains authoritative.  This module deliberately does
not predict microseconds or emit a tiling key.  It generates a finite policy
space, separates legality from source-level work estimates, and retains the
non-dominated candidates for later device calibration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable

from operators.greater.pattern_model import (
    CONTIGUOUS,
    MAX_INPUT_TILE_BYTES,
    VECTOR_BYTES,
    RunMetadata,
    analyze_int32_reused_row_batch,
    build_pattern_report,
    choose_block_count,
    choose_tile_length,
    core_row_range,
    derive_inner_run,
    int32_row_batch_ub_bytes,
)


ROW_EXECUTOR = "INT32_REUSED_ROW"
ROW_BATCH_EXECUTOR = "INT32_REUSED_ROW_BATCH"
UB_FLAT_EXECUTOR = "INT32_UB_BROADCAST_FLAT"
EXECUTORS = (ROW_EXECUTOR, ROW_BATCH_EXECUTOR, UB_FLAT_EXECUTOR)
INT32_BYTES = 4
DMA_BLOCK_COUNT_LIMIT = 0xFFFF
DMA_GAP_LIMIT = 0xFFFFFFFF


@dataclass(frozen=True)
class ShadowPolicy:
    executor: str
    tile_length: int
    batch_rows: int
    block_dim: int

    @property
    def policy_id(self) -> str:
        return (
            f"{self.executor}:tile={self.tile_length}:"
            f"batch={self.batch_rows}:cores={self.block_dim}"
        )


PARETO_COST_FIELDS = (
    "mte2_bytes",
    "mte3_bytes",
    "mte2_calls",
    "mte3_calls",
    "six_stage_chains",
    "ub_broadcast_calls",
    "ub_materialization_bytes",
    "rowwise_rows",
    "scalar_work_units",
    "core_work_spread_over_mean",
)


def _align_up(value: int, alignment: int) -> int:
    return math.ceil(value / alignment) * alignment if value else 0


def _divisors(value: int) -> tuple[int, ...]:
    low: list[int] = []
    high: list[int] = []
    for divisor in range(1, math.isqrt(value) + 1):
        if value % divisor != 0:
            continue
        low.append(divisor)
        paired = value // divisor
        if paired != divisor:
            high.append(paired)
    return tuple(low + list(reversed(high)))


def _period_chunk_histogram(
    row_begin: int,
    row_end: int,
    period_rows: int,
) -> dict[int, int]:
    """Count period-bounded chunk sizes in O(1) for one core range."""
    if not 0 <= row_begin <= row_end:
        raise ValueError("invalid row range")
    if period_rows <= 0:
        raise ValueError("period_rows must be positive")
    if row_begin == row_end:
        return {}

    histogram: dict[int, int] = {}
    first_rows = min(
        row_end - row_begin,
        period_rows - (row_begin % period_rows),
    )
    histogram[first_rows] = 1
    row_begin += first_rows
    if row_begin == row_end:
        return histogram

    full_periods, tail_rows = divmod(row_end - row_begin, period_rows)
    if full_periods:
        histogram[period_rows] = (
            histogram.get(period_rows, 0) + full_periods
        )
    if tail_rows:
        histogram[tail_rows] = histogram.get(tail_rows, 0) + 1
    return histogram


def _ub_limited_rows(
    tile_length: int,
    ub_bytes: int,
    *,
    ub_broadcast_flat: bool,
) -> int:
    if tile_length <= 0 or ub_bytes <= 0:
        return 0
    low = 1
    high = DMA_BLOCK_COUNT_LIMIT
    selected = 0
    while low <= high:
        middle = low + (high - low) // 2
        required = int32_row_batch_ub_bytes(
            tile_length,
            middle,
            ub_broadcast_flat=ub_broadcast_flat,
        )
        if required <= ub_bytes:
            selected = middle
            low = middle + 1
        else:
            high = middle - 1
    return selected


def shadow_tile_candidates(run_length: int) -> tuple[int, ...]:
    """Return vector-aligned semantic and UB transition tile landmarks."""
    if run_length <= 0:
        return ()
    vector_elements = VECTOR_BYTES // INT32_BYTES
    maximum_tile = MAX_INPUT_TILE_BYTES // INT32_BYTES
    aligned_run = _align_up(run_length, vector_elements)
    upper = min(aligned_run, maximum_tile)
    candidates = {upper}

    tile = vector_elements
    while tile <= upper:
        candidates.add(tile)
        tile *= 2

    # Include the current Host choice explicitly even if a future constant
    # stops being a power of two.
    candidates.add(
        choose_tile_length(
            run_length,
            INT32_BYTES,
            "inner-run",
            run_length=run_length,
        )
    )
    return tuple(sorted(tile for tile in candidates if 0 < tile <= upper))


def _batch_candidates(
    metadata: RunMetadata,
    tile_length: int,
    block_dim: int,
    ub_bytes: int,
    executor: str,
) -> tuple[int, ...]:
    if executor == ROW_EXECUTOR:
        return (1,)

    minimum_rows_per_core = metadata.run_count // block_dim
    semantic_limit = min(
        metadata.period_rows,
        minimum_rows_per_core,
        DMA_BLOCK_COUNT_LIMIT,
    )
    ub_limit = _ub_limited_rows(
        tile_length,
        ub_bytes,
        ub_broadcast_flat=executor == UB_FLAT_EXECUTOR,
    )
    maximum = min(semantic_limit, ub_limit)
    if maximum < 2:
        return ()

    values = {2, maximum}
    power = 2
    while power <= maximum:
        values.add(power)
        power *= 2

    period_divisors = [
        value for value in _divisors(metadata.period_rows)
        if 2 <= value <= maximum
    ]
    if period_divisors:
        values.add(period_divisors[-1])

    common_chunk_size = 0
    for block_index in range(block_dim):
        row_begin, row_end = core_row_range(
            metadata.run_count, block_dim, block_index
        )
        for chunk_rows in _period_chunk_histogram(
            row_begin, row_end, metadata.period_rows
        ):
            common_chunk_size = math.gcd(
                common_chunk_size, chunk_rows
            )
    common_divisors = [
        value for value in _divisors(common_chunk_size)
        if 2 <= value <= maximum
    ] if common_chunk_size else []
    if common_divisors:
        values.add(common_divisors[-1])

    return tuple(sorted(value for value in values if value <= maximum))


def _base_legality(
    metadata: RunMetadata | None,
    dtype: str,
) -> list[str]:
    rejections: list[str] = []
    if dtype != "int32":
        rejections.append("dtype-not-int32")
    if metadata is None:
        rejections.append("not-inner-run")
        return rejections
    if (
        metadata.self_mode != CONTIGUOUS
        or metadata.other_mode != CONTIGUOUS
    ):
        rejections.append("run-mode-not-contiguous-contiguous")
    reuse_self = metadata.self_step == 0 and metadata.other_step != 0
    reuse_other = metadata.other_step == 0 and metadata.self_step != 0
    if reuse_self == reuse_other:
        rejections.append("exactly-one-row-reuse-required")
    changing_step = (
        metadata.other_step
        if reuse_self
        else metadata.self_step if reuse_other else 0
    )
    if changing_step < metadata.run_length:
        rejections.append("overlapping-changing-rows")
    return rejections


def evaluate_shadow_policy(
    metadata: RunMetadata,
    policy: ShadowPolicy,
    *,
    ub_bytes: int,
) -> dict[str, Any]:
    """Evaluate legality and an unweighted source-level cost vector."""
    rejections: list[str] = []
    vector_elements = VECTOR_BYTES // INT32_BYTES
    maximum_tile = MAX_INPUT_TILE_BYTES // INT32_BYTES
    aligned_run = _align_up(metadata.run_length, vector_elements)
    if policy.executor not in EXECUTORS:
        rejections.append("unknown-executor")
    if policy.tile_length <= 0:
        rejections.append("tile-not-positive")
    if policy.tile_length % vector_elements != 0:
        rejections.append("tile-not-vector-aligned")
    if policy.tile_length > maximum_tile:
        rejections.append("tile-exceeds-input-budget")
    if policy.tile_length > aligned_run:
        rejections.append("tile-exceeds-aligned-run")
    if not 1 <= policy.block_dim <= metadata.run_count:
        rejections.append("invalid-block-dim")

    minimum_rows_per_core = (
        metadata.run_count // policy.block_dim
        if policy.block_dim > 0
        else 0
    )
    if policy.executor == ROW_EXECUTOR:
        if policy.batch_rows != 1:
            rejections.append("row-executor-requires-batch-one")
    else:
        if policy.batch_rows < 2:
            rejections.append("batched-executor-requires-two-rows")
        if policy.batch_rows > metadata.period_rows:
            rejections.append("batch-crosses-period")
        if policy.batch_rows > minimum_rows_per_core:
            rejections.append("batch-exceeds-min-rows-per-core")
        if policy.batch_rows > DMA_BLOCK_COUNT_LIMIT:
            rejections.append("batch-exceeds-dma-block-count")

    ub_broadcast_flat = policy.executor == UB_FLAT_EXECUTOR
    required_ub_bytes = 0
    if policy.tile_length > 0 and policy.batch_rows > 0:
        required_ub_bytes = int32_row_batch_ub_bytes(
            policy.tile_length,
            policy.batch_rows,
            ub_broadcast_flat=ub_broadcast_flat,
        )
        if required_ub_bytes > ub_bytes:
            rejections.append("ub-budget")

    segment_count = (
        math.ceil(metadata.run_length / policy.tile_length)
        if policy.tile_length > 0
        else 0
    )
    shortest_segment = (
        metadata.run_length % policy.tile_length
        if policy.tile_length > 0
        else 0
    )
    if shortest_segment == 0 and policy.tile_length > 0:
        shortest_segment = min(metadata.run_length, policy.tile_length)
    changing_step = (
        metadata.other_step
        if metadata.self_step == 0
        else metadata.self_step
    )
    source_gap_bytes = max(changing_step - shortest_segment, 0) * INT32_BYTES
    output_gap_elements = max(metadata.run_length - shortest_segment, 0)
    if source_gap_bytes > DMA_GAP_LIMIT:
        rejections.append("source-gap-overflow")
    if output_gap_elements > DMA_GAP_LIMIT:
        rejections.append("output-gap-overflow")

    core_chunk_counts: list[int] = []
    core_singletons: list[int] = []
    core_fast_rows: list[int] = []
    core_fallback_rows: list[int] = []
    core_batch_counts: list[int] = []
    core_work_units: list[int] = []
    actual_batch_rows_min: int | None = None
    actual_batch_rows_max = 0
    full_batch_rows = 0
    partial_batch_rows = 0

    for block_index in range(max(policy.block_dim, 0)):
        row_begin, row_end = core_row_range(
            metadata.run_count, policy.block_dim, block_index
        )
        chunk_histogram = _period_chunk_histogram(
            row_begin, row_end, metadata.period_rows
        )
        core_chunk_counts.append(sum(chunk_histogram.values()))
        core_singleton_count = chunk_histogram.get(1, 0)
        core_fast = 0
        core_fallback = 0
        core_batches = 0
        for chunk_rows, chunk_frequency in chunk_histogram.items():
            if policy.executor == ROW_EXECUTOR:
                continue
            if chunk_rows == 1:
                core_fallback += chunk_frequency
                continue
            core_fast += chunk_rows * chunk_frequency
            full_batches, tail_rows = divmod(
                chunk_rows, policy.batch_rows
            )
            batches_per_chunk = full_batches + int(tail_rows != 0)
            core_batches += batches_per_chunk * chunk_frequency
            full_batch_rows += (
                full_batches
                * policy.batch_rows
                * chunk_frequency
            )
            partial_batch_rows += tail_rows * chunk_frequency
            if full_batches:
                actual_batch_rows_min = (
                    policy.batch_rows
                    if actual_batch_rows_min is None
                    else min(actual_batch_rows_min, policy.batch_rows)
                )
                actual_batch_rows_max = max(
                    actual_batch_rows_max, policy.batch_rows
                )
            if tail_rows:
                actual_batch_rows_min = (
                    tail_rows
                    if actual_batch_rows_min is None
                    else min(actual_batch_rows_min, tail_rows)
                )
                actual_batch_rows_max = max(
                    actual_batch_rows_max, tail_rows
                )
        core_singletons.append(core_singleton_count)
        core_fast_rows.append(core_fast)
        core_fallback_rows.append(core_fallback)
        core_batch_counts.append(core_batches)
        if policy.executor == ROW_EXECUTOR:
            core_units = row_end - row_begin
        else:
            core_units = core_batches + core_fallback
        core_work_units.append(core_units * segment_count)

    row_count = metadata.run_count
    chunk_count = sum(core_chunk_counts)
    singleton_chunk_count = sum(core_singletons)
    fast_rows = sum(core_fast_rows)
    fallback_rows = sum(core_fallback_rows)
    fast_batch_count = sum(core_batch_counts)
    if policy.executor == ROW_EXECUTOR:
        fast_rows = 0
        fallback_rows = 0
        rowwise_rows = row_count
        mte2_calls_per_segment = chunk_count + row_count
        mte3_calls_per_segment = row_count
        chain_calls_per_segment = row_count
        broadcast_calls_per_segment = 0
    else:
        if fast_rows + fallback_rows != row_count:
            raise AssertionError("shadow batch coverage does not cover rows")
        rowwise_rows = (
            row_count if policy.executor == ROW_BATCH_EXECUTOR
            else fallback_rows
        )
        mte2_calls_per_segment = (
            chunk_count + fast_batch_count + fallback_rows
        )
        mte3_calls_per_segment = fast_batch_count + fallback_rows
        chain_calls_per_segment = (
            row_count
            if policy.executor == ROW_BATCH_EXECUTOR
            else fast_batch_count + fallback_rows
        )
        broadcast_calls_per_segment = (
            fast_batch_count if policy.executor == UB_FLAT_EXECUTOR else 0
        )

    total_elements = row_count * metadata.run_length
    mte2_calls = mte2_calls_per_segment * segment_count
    mte3_calls = mte3_calls_per_segment * segment_count
    six_stage_chains = chain_calls_per_segment * segment_count
    ub_broadcast_calls = broadcast_calls_per_segment * segment_count
    mte2_bytes = (
        total_elements + chunk_count * metadata.run_length
    ) * INT32_BYTES
    mte3_bytes = total_elements
    broadcast_materialization_elements = (
        fast_rows * metadata.run_length
        if policy.executor == UB_FLAT_EXECUTOR
        else 0
    )
    average_work = (
        sum(core_work_units) / len(core_work_units)
        if core_work_units else 0.0
    )
    core_spread = (
        (max(core_work_units) - min(core_work_units)) / average_work
        if average_work else 0.0
    )
    batch_slot_utilization = (
        fast_rows / (fast_batch_count * policy.batch_rows)
        if fast_batch_count and policy.batch_rows > 0
        else 0.0
    )
    unused_batch_slots = (
        fast_batch_count * policy.batch_rows - fast_rows
        if policy.executor != ROW_EXECUTOR
        else 0
    )
    full_batch_row_ratio = (
        full_batch_rows / row_count if row_count else 0.0
    )
    fallback_row_ratio = (
        fallback_rows / row_count if row_count else 0.0
    )
    singleton_chunk_ratio = (
        singleton_chunk_count / chunk_count if chunk_count else 0.0
    )

    return {
        "policy_id": policy.policy_id,
        "executor": policy.executor,
        "tile_length": policy.tile_length,
        "batch_rows": policy.batch_rows,
        "block_dim": policy.block_dim,
        "legal": not rejections,
        "rejection_reasons": rejections,
        "resources": {
            "platform_ub_bytes": ub_bytes,
            "peak_ub_bytes": required_ub_bytes,
            "ub_headroom_bytes": ub_bytes - required_ub_bytes,
            "source_gap_bytes": source_gap_bytes,
            "output_gap_elements": output_gap_elements,
        },
        "coverage": {
            "row_count": row_count,
            "run_length": metadata.run_length,
            "segment_count": segment_count,
            "period_chunk_count": chunk_count,
            "singleton_chunk_count": singleton_chunk_count,
            "singleton_chunk_ratio": singleton_chunk_ratio,
            "fast_path_rows": fast_rows,
            "fallback_rows": fallback_rows,
            "fallback_output_elements": (
                fallback_rows * metadata.run_length
            ),
            "fallback_row_ratio": fallback_row_ratio,
            "rowwise_rows": rowwise_rows,
            "full_batch_rows": full_batch_rows,
            "partial_batch_rows": partial_batch_rows,
            "full_batch_row_ratio": full_batch_row_ratio,
            "batch_slot_utilization": batch_slot_utilization,
            "unused_batch_slots": unused_batch_slots,
            "unused_batch_slot_elements": (
                unused_batch_slots * metadata.run_length
            ),
            "actual_batch_rows_min": actual_batch_rows_min or 0,
            "actual_batch_rows_max": actual_batch_rows_max,
            "coverage_exact": (
                policy.executor == ROW_EXECUTOR
                or fast_rows + fallback_rows == row_count
            ),
        },
        "cost": {
            "mte2_bytes": mte2_bytes,
            "mte3_bytes": mte3_bytes,
            "mte2_calls": mte2_calls,
            "mte3_calls": mte3_calls,
            "six_stage_chains": six_stage_chains,
            "ub_broadcast_calls": ub_broadcast_calls,
            "ub_materialization_elements": (
                broadcast_materialization_elements
            ),
            "ub_materialization_bytes": (
                broadcast_materialization_elements * INT32_BYTES
            ),
            "six_stage_elements": total_elements,
            "rowwise_rows": rowwise_rows,
            "scalar_work_units": sum(core_work_units),
            "core_work_units_min": min(core_work_units, default=0),
            "core_work_units_max": max(core_work_units, default=0),
            "core_work_spread_over_mean": core_spread,
        },
        "estimate_scope": "source-level calls and bytes; not predicted time",
    }


def _dominates(left: dict[str, Any], right: dict[str, Any]) -> bool:
    left_cost = left["cost"]
    right_cost = right["cost"]
    no_worse = all(
        left_cost[field] <= right_cost[field]
        for field in PARETO_COST_FIELDS
    )
    strictly_better = any(
        left_cost[field] < right_cost[field]
        for field in PARETO_COST_FIELDS
    )
    return no_worse and strictly_better


def pareto_frontier(
    candidates: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    legal = [candidate for candidate in candidates if candidate["legal"]]
    frontier = [
        candidate
        for candidate in legal
        if not any(
            _dominates(other, candidate)
            for other in legal
            if other is not candidate
        )
    ]
    return sorted(
        frontier,
        key=lambda candidate: (
            candidate["cost"]["scalar_work_units"],
            candidate["cost"]["six_stage_chains"],
            candidate["cost"]["mte2_calls"],
            candidate["resources"]["peak_ub_bytes"],
            candidate["policy_id"],
        ),
    )


def _risk_flags(current: dict[str, Any]) -> list[str]:
    coverage = current["coverage"]
    cost = current["cost"]
    flags: list[str] = []
    if (
        coverage["fallback_row_ratio"] >= 0.05
        or coverage["fallback_output_elements"] >= 64 * 1024
    ):
        flags.append("high-fallback")
    if (
        coverage["singleton_chunk_ratio"] >= 0.05
        or coverage["singleton_chunk_count"]
        * coverage["run_length"] >= 64 * 1024
    ):
        flags.append("high-singleton")
    if coverage["segment_count"] >= 3:
        flags.append("multi-segment")
    if (
        current["executor"] != ROW_EXECUTOR
        and coverage["batch_slot_utilization"] < 0.75
    ):
        flags.append("low-batch-utilization")
    if cost["core_work_spread_over_mean"] >= 0.20:
        flags.append("core-imbalance")
    return flags


def _risk_order_key(current: dict[str, Any]) -> tuple[float, ...]:
    coverage = current["coverage"]
    cost = current["cost"]
    return (
        coverage["fallback_row_ratio"],
        coverage["singleton_chunk_ratio"],
        float(coverage["segment_count"]),
        1.0 - coverage["batch_slot_utilization"],
        cost["core_work_spread_over_mean"],
    )


def analyze_int32_shadow_layout(
    self_shape: tuple[int, ...],
    other_shape: tuple[int, ...],
    *,
    available_cores: int = 40,
    ub_bytes: int = 192 * 1024,
) -> dict[str, Any]:
    """Generate and rank finite shadow policies for one layout."""
    dtype = "int32"
    metadata = derive_inner_run(self_shape, other_shape)
    base_rejections = _base_legality(metadata, dtype)
    pattern_report = build_pattern_report(
        self_shape,
        other_shape,
        dtype,
        available_cores=available_cores,
        int32_reused_row_batch_enabled=True,
        int32_ub_broadcast_flat_enabled=True,
        platform_ub_bytes=ub_bytes,
    )
    if pattern_report["tiling_key"] != 9:
        base_rejections.append("current-key-not-9")
    result: dict[str, Any] = {
        "self_shape": self_shape,
        "other_shape": other_shape,
        "dtype": dtype,
        "raw_rank": pattern_report["raw_rank"],
        "normalized_runs": pattern_report["broadcast_runs"],
        "pattern": pattern_report["pattern"],
        "tiling_key": pattern_report["tiling_key"],
        "eligible": not base_rejections,
        "rejection_reasons": base_rejections,
        "candidate_count": 0,
        "legal_candidate_count": 0,
        "pareto_candidate_count": 0,
        "current_policy_id": None,
        "current_policy_pareto": False,
        "current_policy_dominated_by": [],
        "risk_flags": [],
        "risk_order_key": [],
        "candidates": [],
        "pareto_candidates": [],
    }
    if metadata is None or base_rejections:
        return result

    total_elements = metadata.run_count * metadata.run_length
    candidates: list[dict[str, Any]] = []
    for tile_length in shadow_tile_candidates(metadata.run_length):
        block_dim = choose_block_count(
            total_elements,
            tile_length,
            available_cores,
            metadata,
        )
        for executor in EXECUTORS:
            for batch_rows in _batch_candidates(
                metadata,
                tile_length,
                block_dim,
                ub_bytes,
                executor,
            ):
                policy = ShadowPolicy(
                    executor=executor,
                    tile_length=tile_length,
                    batch_rows=batch_rows,
                    block_dim=block_dim,
                )
                candidates.append(
                    evaluate_shadow_policy(
                        metadata, policy, ub_bytes=ub_bytes
                    )
                )

    current_analysis = analyze_int32_reused_row_batch(
        metadata,
        pattern_report["tile_length"],
        pattern_report["block_dim"],
        dtype,
        enabled=True,
        ub_bytes=ub_bytes,
        ub_broadcast_flat=True,
    )
    current_executor = (
        UB_FLAT_EXECUTOR
        if current_analysis["selected_batch_rows"] > 1
        else ROW_EXECUTOR
    )
    current_policy = ShadowPolicy(
        executor=current_executor,
        tile_length=pattern_report["tile_length"],
        batch_rows=current_analysis["selected_batch_rows"],
        block_dim=pattern_report["block_dim"],
    )
    current = next(
        (
            candidate for candidate in candidates
            if candidate["policy_id"] == current_policy.policy_id
        ),
        None,
    )
    if current is None:
        current = evaluate_shadow_policy(
            metadata, current_policy, ub_bytes=ub_bytes
        )
        candidates.append(current)

    frontier = pareto_frontier(candidates)
    dominated_by = [
        candidate["policy_id"]
        for candidate in candidates
        if candidate["legal"] and _dominates(candidate, current)
    ]
    current["is_current"] = True
    for candidate in candidates:
        candidate.setdefault("is_current", False)
        candidate["is_pareto"] = any(
            item["policy_id"] == candidate["policy_id"]
            for item in frontier
        )

    result.update(
        {
            "candidate_count": len(candidates),
            "legal_candidate_count": sum(
                candidate["legal"] for candidate in candidates
            ),
            "pareto_candidate_count": len(frontier),
            "current_policy_id": current["policy_id"],
            "current_policy_pareto": not dominated_by,
            "current_policy_dominated_by": sorted(dominated_by),
            "risk_flags": _risk_flags(current),
            "risk_order_key": list(_risk_order_key(current)),
            "current": current,
            "candidates": candidates,
            "pareto_candidates": frontier,
        }
    )
    return result
