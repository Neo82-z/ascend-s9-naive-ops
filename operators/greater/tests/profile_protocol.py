"""Small, testable launch protocol used by the Greater profiling probe."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Protocol, TypeVar


Result = TypeVar("Result")


class TimingEvent(Protocol):
    def record(self) -> None: ...

    def elapsed_time(self, end_event: "TimingEvent") -> float: ...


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


def run_task_event_samples(
    operation: Callable[[], Result],
    synchronize: Callable[[], None],
    event_factory: Callable[[], TimingEvent],
    warmup: int,
    iterations: int,
    precondition: Callable[[], object] | None = None,
) -> tuple[Result, list[float]]:
    """Measure the stream interval surrounding one host-side operation call.

    The start event is queued before ``operation`` submits its device work.
    Consequently the interval can include an idle stream gap while host-side
    tiling and dispatch run. It is useful as a launch/stream diagnostic, but
    it is not a substitute for profiler-reported kernel task duration.

    ``precondition`` is enqueued before the start event. Its result stays live
    through synchronization, so a preceding Mul can establish a repeatable
    cache state without entering the measured interval.
    """

    if warmup < 0 or iterations <= 0:
        raise ValueError("warmup must be >= 0 and iterations must be > 0")

    result: Result | None = None
    for _ in range(warmup):
        cache_guard = precondition() if precondition else None
        result = operation()
        del cache_guard
    synchronize()

    samples = []
    for _ in range(iterations):
        cache_guard = precondition() if precondition else None
        start, end = event_factory(), event_factory()
        start.record()
        result = operation()
        end.record()
        synchronize()
        samples.append(start.elapsed_time(end) * 1_000.0)
        del cache_guard
    if result is None:
        raise AssertionError("event protocol produced no result")
    return result, samples
