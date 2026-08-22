#!/usr/bin/env python3
"""Architecture guards for the single-file Greater Host compiler pipeline."""

from __future__ import annotations

import pathlib
import unittest


REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
HOST_SOURCE = REPO_ROOT / "operators/greater/op_host/greater.cpp"


def function_body(source: str, signature: str) -> str:
    start = source.index(signature)
    opening = source.index("{", start)
    depth = 0
    for index in range(opening, len(source)):
        token = source[index]
        if token == "{":
            depth += 1
        elif token == "}":
            depth -= 1
            if depth == 0:
                return source[opening + 1 : index]
    raise AssertionError(f"unterminated function: {signature}")


class HostPipelineStructureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source = HOST_SOURCE.read_text(encoding="utf-8")

    def test_tiling_func_is_an_explicit_ordered_pipeline(self) -> None:
        body = function_body(
            self.source,
            "static ge::graphStatus TilingFunc(",
        )
        stages = (
            "BuildBroadcastAnalysis(",
            "BuildScheduleFacts(",
            "GetTargetInfo(",
            "SelectPlan(",
            "EmitSelectedPlan(",
        )
        positions = [body.index(stage) for stage in stages]
        self.assertEqual(positions, sorted(positions))
        self.assertNotIn("BuildBroadcastMetadata(", body)
        self.assertNotIn("ConfigureInnerRunMultiCoreTiling(", body)
        self.assertNotIn("SetTilingKey(", body)

    def test_analysis_and_scheduler_do_not_depend_on_cann_context(self) -> None:
        for signature in (
            "bool BuildScheduleFacts(",
            "SelectedPlan SelectPlan(",
        ):
            body = function_body(self.source, signature)
            self.assertNotIn("gert::TilingContext", body)
            self.assertNotIn("GetInputShape", body)
            self.assertNotIn("SetTilingKey", body)

    def test_backend_only_serializes_the_selected_contract(self) -> None:
        body = function_body(self.source, "void EmitSelectedPlan(")
        self.assertIn("*tiling = plan.tiling", body)
        self.assertIn("SetTilingKey(plan.tilingKey)", body)
        self.assertIn("SetBlockDim(plan.blockDim)", body)
        self.assertNotIn("Configure", body)
        self.assertNotIn("GetTilingKey", body)


if __name__ == "__main__":
    unittest.main()
