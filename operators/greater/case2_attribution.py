"""Dependency-free probe catalog for Case2 physical-path attribution."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Case2Probe:
    label: str
    case: str
    self_shape: tuple[int, ...]
    other_shape: tuple[int, ...]
    dtype: str
    strategy_class: str


CASE2_ATTRIBUTION_PROBES = (
    Case2Probe(
        "int32-short-reuse-other",
        "middle-axis-2024x30x100",
        (2024, 30, 100),
        (2024, 1, 100),
        "int32",
        "9A-short-inner-many-rows",
    ),
    Case2Probe(
        "int32-short-reuse-self",
        "reverse-middle-axis-2024x30x100",
        (2024, 1, 100),
        (2024, 30, 100),
        "int32",
        "9A-short-inner-many-rows",
    ),
    Case2Probe(
        "int32-medium-reuse-other",
        "int32-joint-reuse-other-40x30x4097",
        (40, 30, 4097),
        (40, 1, 4097),
        "int32",
        "9B-long-inner-few-rows",
    ),
    Case2Probe(
        "int32-medium-reuse-self",
        "int32-joint-reuse-self-40x30x4097",
        (40, 1, 4097),
        (40, 30, 4097),
        "int32",
        "9B-long-inner-few-rows",
    ),
    Case2Probe(
        "int32-long-reuse-other",
        "int32-tile-batch-reuse-other-80x8x9001",
        (80, 8, 9001),
        (80, 1, 9001),
        "int32",
        "9B-long-inner-multi-segment",
    ),
    Case2Probe(
        "int32-long-reuse-self",
        "int32-tile-batch-reuse-self-80x8x9001",
        (80, 1, 9001),
        (80, 8, 9001),
        "int32",
        "9B-long-inner-multi-segment",
    ),
    Case2Probe(
        "int32-scalar-key9",
        "two-sided-2024x3000",
        (2024, 1),
        (1, 3000),
        "int32",
        "key9-scalar-control",
    ),
    Case2Probe(
        "fp16-short-inner",
        "middle-axis-2024x30x100",
        (2024, 30, 100),
        (2024, 1, 100),
        "float16",
        "dtype-coverage-control",
    ),
    Case2Probe(
        "fp32-short-inner",
        "middle-axis-2024x30x100",
        (2024, 30, 100),
        (2024, 1, 100),
        "float32",
        "dtype-coverage-control",
    ),
    Case2Probe(
        "fp16-row-repeat",
        "row-2024x3000",
        (2024, 3000),
        (3000,),
        "float16",
        "repeat-coverage-control",
    ),
    Case2Probe(
        "fp32-row-repeat",
        "row-2024x3000",
        (2024, 3000),
        (3000,),
        "float32",
        "repeat-coverage-control",
    ),
)


def validate_case2_attribution_probes() -> None:
    labels = [probe.label for probe in CASE2_ATTRIBUTION_PROBES]
    if len(labels) != len(set(labels)):
        raise ValueError("Case2 attribution labels must be unique")
    for probe in CASE2_ATTRIBUTION_PROBES:
        if probe.dtype not in {"float16", "float32", "int32"}:
            raise ValueError(f"unsupported attribution dtype: {probe.dtype}")
        if not probe.strategy_class:
            raise ValueError(f"missing strategy class: {probe.label}")


validate_case2_attribution_probes()
