"""Small, testable launch protocol used by the Greater profiling probe."""

from __future__ import annotations

import time
from collections.abc import Callable


def run_validated_single_launch(
    operation: Callable[[], object],
    synchronize: Callable[[], None],
    validate: Callable[[object], None],
) -> tuple[object, float]:
    """Launch the profiled operation exactly once, synchronize, and validate."""

    start_ns = time.perf_counter_ns()
    result = operation()
    synchronize()
    end_ns = time.perf_counter_ns()
    validate(result)
    return result, (end_ns - start_ns) / 1_000.0


def run_validated_timed_launches(
    operation: Callable[[], object],
    synchronize: Callable[[], None],
    validate: Callable[[object], None],
    warmup: int,
    iterations: int,
) -> tuple[object, float]:
    """Validate one launch, then execute the batched wall-time protocol."""

    correctness_result = operation()
    synchronize()
    validate(correctness_result)
    elapsed_us = run_timed_launches(
        operation,
        synchronize,
        warmup,
        iterations,
    )
    return correctness_result, elapsed_us


def run_timed_launches(
    operation: Callable[[], object],
    synchronize: Callable[[], None],
    warmup: int,
    iterations: int,
) -> float:
    """Run warmups, synchronize, and time a batch of launches."""

    if warmup < 0 or iterations <= 0:
        raise ValueError("warmup must be >= 0 and iterations must be > 0")
    for _ in range(warmup):
        operation()
    synchronize()

    start_ns = time.perf_counter_ns()
    for _ in range(iterations):
        operation()
    synchronize()
    end_ns = time.perf_counter_ns()
    return (end_ns - start_ns) / 1_000.0


def run_sampled_launches(
    operation: Callable[[], object],
    synchronize: Callable[[], None],
    warmup: int,
    iterations: int,
) -> list[float]:
    """Time individual steady-process launches with a sync after each one."""

    if warmup < 0 or iterations <= 0:
        raise ValueError("warmup must be >= 0 and iterations must be > 0")
    for _ in range(warmup):
        operation()
    synchronize()

    samples = []
    for _ in range(iterations):
        start_ns = time.perf_counter_ns()
        operation()
        synchronize()
        samples.append((time.perf_counter_ns() - start_ns) / 1_000.0)
    return samples
