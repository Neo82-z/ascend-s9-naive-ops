"""Small, testable launch protocol used by the Greater profiling probe."""

from __future__ import annotations

import importlib
import time
from collections.abc import Callable
from types import ModuleType


def run_validated_timed_launches(
    operation: Callable[[], object],
    synchronize: Callable[[], None],
    validate: Callable[[object], None],
    warmup: int,
    iterations: int,
    profile_range: str | None = None,
    mstx_module: ModuleType | object | None = None,
) -> tuple[object, float]:
    """Validate one launch outside the range, then execute the timed protocol."""

    correctness_result = operation()
    synchronize()
    validate(correctness_result)
    elapsed_us = run_timed_launches(
        operation,
        synchronize,
        warmup,
        iterations,
        profile_range=profile_range,
        mstx_module=mstx_module,
    )
    return correctness_result, elapsed_us


def run_timed_launches(
    operation: Callable[[], object],
    synchronize: Callable[[], None],
    warmup: int,
    iterations: int,
    profile_range: str | None = None,
    mstx_module: ModuleType | object | None = None,
) -> float:
    """Run warmups, then time launches optionally enclosed by one MSTX range.

    The synchronization before ``range_start`` makes every warmup unambiguously
    outside the selected range.  The synchronization before ``range_end`` keeps
    the measured device work inside it.  ``range_end`` is still paired if the
    operation or synchronization raises.
    """

    if warmup < 0 or iterations <= 0:
        raise ValueError("warmup must be >= 0 and iterations must be > 0")
    if profile_range is not None and not profile_range:
        raise ValueError("profile_range must be non-empty when provided")

    for _ in range(warmup):
        operation()
    synchronize()

    range_id = None
    if profile_range is not None:
        if mstx_module is None:
            try:
                mstx_module = importlib.import_module("mstx")
            except ModuleNotFoundError as error:
                raise RuntimeError(
                    "MSTX profiling requested but the CANN mstx Python module "
                    "is unavailable"
                ) from error
        range_id = mstx_module.range_start(profile_range, None)
        if not range_id:
            raise RuntimeError(f"mstx.range_start failed for {profile_range}")

    start_ns = time.perf_counter_ns()
    try:
        for _ in range(iterations):
            operation()
        synchronize()
        end_ns = time.perf_counter_ns()
    finally:
        if range_id is not None:
            mstx_module.range_end(range_id)
    return (end_ns - start_ns) / 1_000.0
