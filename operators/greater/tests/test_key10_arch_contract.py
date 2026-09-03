import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
KERNEL = REPO_ROOT / "operators/greater/op_kernel/greater.cpp"
CMAKE = REPO_ROOT / "CMakeLists.txt"
BUILD_SCRIPT = REPO_ROOT / "scripts/build-greater-experiment.sh"
PACKAGER = REPO_ROOT / "scripts/package-greater-submission.sh"


def current_schedule(row_count: int, batch_rows: int, row_step: int, run: int):
    events = []
    completed = 0
    current_rows = min(row_count, batch_rows)
    changing = 0
    events.append(("issue", changing, current_rows))
    changing += current_rows * row_step
    while completed < row_count:
        rows_after = row_count - completed - current_rows
        next_rows = min(rows_after, batch_rows)
        if rows_after:
            events.append(("issue", changing, next_rows))
            changing += next_rows * row_step
        events.append(("consume", completed * run, current_rows))
        completed += current_rows
        current_rows = next_rows
    return events


def fixed_schedule(row_count: int, batch_rows: int, row_step: int, run: int):
    events = []
    full_count, tail = divmod(row_count, batch_rows)
    full_changing_advance = batch_rows * row_step
    full_output_advance = batch_rows * run
    changing = 0
    output = 0
    if full_count == 0:
        events.append(("issue", changing, tail))
        events.append(("consume", output, tail))
        return events

    events.append(("issue", changing, batch_rows))
    next_changing = changing + full_changing_advance
    for _ in range(full_count - 1):
        events.append(("issue", next_changing, batch_rows))
        events.append(("consume", output, batch_rows))
        next_changing += full_changing_advance
        output += full_output_advance
    if tail:
        events.append(("issue", next_changing, tail))
        events.append(("consume", output, batch_rows))
        output += full_output_advance
        events.append(("consume", output, tail))
    else:
        events.append(("consume", output, batch_rows))
    return events


class Key10ArchitectureContractTest(unittest.TestCase):
    def test_fixed_state_machine_matches_current_order_and_addresses(self) -> None:
        for batch_rows in (1, 4, 8):
            for row_count in range(1, 65):
                for row_step in (17, 1024, 9001):
                    with self.subTest(
                        batch_rows=batch_rows,
                        row_count=row_count,
                        row_step=row_step,
                    ):
                        self.assertEqual(
                            fixed_schedule(row_count, batch_rows, row_step, 9001),
                            current_schedule(row_count, batch_rows, row_step, 9001),
                        )

    def test_variant_is_compile_time_and_probe_exclusive(self) -> None:
        cmake = CMAKE.read_text(encoding="utf-8")
        for value in ("CURRENT", "FIXED_CONTROL", "STATIC_EVENTS"):
            self.assertIn(value, cmake)
        self.assertIn(
            "key10 architecture variants require route-probe mask 0", cmake
        )
        self.assertIn(
            "key10 architecture variants do not combine with the full-period probe",
            cmake,
        )
        kernel_cmake = (
            REPO_ROOT / "operators/greater/op_kernel/CMakeLists.txt"
        ).read_text(encoding="utf-8")
        self.assertIn("CONFIG_KEY10_ARCH_VARIANT", kernel_cmake)

    def test_fixed_variant_targets_only_exact_int32_key10_multi(self) -> None:
        source = KERNEL.read_text(encoding="utf-8")
        start = source.index("#if CONFIG_KEY10_ARCH_VARIANT == 1")
        end = source.index("ProcessKey10MultiFixedControl(tile, reusedLocal);", start)
        guard = source[start:end]
        for predicate in (
            "ReusedSide == OperandSide::SELF",
            "Policy::PIPELINE == PipelineKind::REUSED_SELF",
            "!Policy::IS_COMPACT_GATHER",
            "!Policy::IS_RESIDENT_REUSE",
            "!Policy::IS_CROSS_OUTER_REUSE",
            "ComparePolicy<T>::USE_EXACT_INT32_VECTOR",
            "USE_INT32_UB_BROADCAST",
        ):
            self.assertIn(predicate, guard)
        self.assertIn("OUTPUT_QUEUE_DEPTH == SINGLE_BUFFER", guard)
        self.assertIn("USE_INT32_OUTPUT_SCRATCH_ALIAS", guard)

    def test_fixed_control_keeps_compute_and_queue_lifecycle(self) -> None:
        source = KERNEL.read_text(encoding="utf-8")
        start = source.index("__aicore__ inline void ConsumeKey10Batch(")
        end = source.index(
            "__aicore__ inline void ProcessKey10MultiFixedControl(", start
        )
        consume = source[start:end]
        for operation in (
            "DeQue<OperandSide::OTHER>",
            "outputTransport.Alloc()",
            "CompareReusedRows<OperandSide::SELF>",
            "materializer.BroadcastRows",
            "ComputeLoadedInputsOrderedTo<OperandSide::SELF>",
            "Free<OperandSide::OTHER>",
            "outputTransport.EnQue(outputLocal)",
            "CopyStridedRowsWithParams",
        ):
            self.assertIn(operation, consume)

    def test_copy_params_are_built_outside_the_full_batch_loop(self) -> None:
        source = KERNEL.read_text(encoding="utf-8")
        start = source.index("__aicore__ inline void ProcessKey10MultiFixedControl(")
        end = source.index(
            "template <OperandSide ReusedSide>\n"
            "    __aicore__ inline void ProcessPipelinedReusedInnerRunTilesWithLocal",
            start,
        )
        fixed = source[start:end]
        loop = fixed[fixed.index("for (uint64_t batch = 0;") :]
        self.assertIn("fullInputParams", loop)
        self.assertIn("fullOutputParams", loop)
        self.assertNotIn("BuildInnerRunRowsParams", loop.split("if (tailRows", 1)[0])
        self.assertNotIn("BuildStridedRowsParams", loop.split("if (tailRows", 1)[0])

    def test_static_events_target_only_key10_multi_and_keep_geometry(self) -> None:
        source = KERNEL.read_text(encoding="utf-8")
        resources_start = source.index(
            "struct Key10StaticEventResources<T, true>"
        )
        resources_end = source.index(
            "// CUTLASS-style single-file composition", resources_start
        )
        resources = source[resources_start:resources_end]
        for token in (
            "selfInputBuffer",
            "changingInputBuffer",
            "outputBuffer",
            "changingMte2ToVectorEvent[DOUBLE_BUFFER]",
            "changingVectorToMte2Event[DOUBLE_BUFFER]",
        ):
            self.assertIn(token, resources)

        static_start = source.index(
            "__aicore__ inline void ProcessKey10MultiStaticEvents("
        )
        static_end = source.index(
            "__aicore__ inline void IssueKey10ChangingBatch(", static_start
        )
        static_loop = source[static_start:static_end]
        for token in (
            "BuildKey10StaticInputRowsParams",
            "BuildKey10StaticOutputRowsParams",
            "IssueKey10StaticChangingBatch",
            "ConsumeKey10StaticBatch",
            "fullBatchCount",
            "tailRows",
        ):
            self.assertIn(token, static_loop)

        init_start = source.index("if constexpr (USE_KEY10_STATIC_EVENTS)")
        init_end = source.index("// Vector", init_start)
        init_gate = source[init_start:init_end]
        self.assertIn("tiling.segmentCount == 1", init_gate)
        self.assertIn("tiling.batchRows == tiling.periodRows", init_gate)
        self.assertIn("InitCurrentTransportResources", init_gate)

    def test_static_events_spell_out_queue_dependencies(self) -> None:
        source = KERNEL.read_text(encoding="utf-8")
        start = source.index("LoadKey10StaticReused(")
        end = source.index(
            "__aicore__ inline void IssueKey10ChangingBatch(", start
        )
        static = source[start:end]
        for event in (
            "HardEvent::MTE2_V",
            "HardEvent::V_MTE2",
            "HardEvent::V_MTE3",
            "HardEvent::MTE3_V",
        ):
            self.assertIn(event, static)
        self.assertIn("DataCopyPad", static)
        self.assertIn("CompareReusedRows<OperandSide::SELF>", static)
        self.assertIn("materializer.BroadcastRows", static)

    def test_scripts_record_variant_identity(self) -> None:
        for path in (BUILD_SCRIPT, PACKAGER):
            source = path.read_text(encoding="utf-8")
            self.assertIn("ASCEND_S9_GREATER_KEY10_ARCH", source)
            self.assertIn("key10_arch=", source)
        self.assertIn("--key10-arch", PACKAGER.read_text(encoding="utf-8"))

    def test_scripts_record_pipeline_l2_bypass_identity(self) -> None:
        option = "ASCEND_S9_GREATER_INT32_PIPELINE_CHANGING_L2_BYPASS"
        for path in (BUILD_SCRIPT, PACKAGER):
            source = path.read_text(encoding="utf-8")
            self.assertIn(option, source)
            self.assertIn("int32_pipeline_changing_l2_bypass=", source)
        self.assertIn(
            "--int32-pipeline-changing-l2-bypass",
            PACKAGER.read_text(encoding="utf-8"),
        )

    def test_key10_l2_bypass_targets_only_the_changing_operand(self) -> None:
        source = KERNEL.read_text(encoding="utf-8")
        start = source.index("INT32_PIPELINE_CHANGING_L2_BYPASS &&")
        end = source.index("if constexpr (USE_INT32_OUTPUT_SCRATCH_ALIAS)", start)
        gate = source[start:end]
        self.assertIn("IS_EXACT_INT32_KEY10 || IS_EXACT_INT32_KEY11", gate)
        self.assertIn("OPPOSITE_SIDE<Policy::SIDE>", gate)
        self.assertIn("CACHE_MODE_DISABLE", gate)
        self.assertNotIn("outputTransport", gate)

    def test_contiguous_changing_mte2_is_strict_and_input_only(self) -> None:
        option = "ASCEND_S9_GREATER_INT32_PIPELINE_CONTIGUOUS_CHANGING"
        cmake = CMAKE.read_text(encoding="utf-8")
        build_script = BUILD_SCRIPT.read_text(encoding="utf-8")
        kernel_cmake = (
            REPO_ROOT / "operators/greater/op_kernel/CMakeLists.txt"
        ).read_text(encoding="utf-8")
        for source in (cmake, build_script):
            self.assertIn(option, source)
        self.assertIn(
            "CONFIG_INT32_PIPELINE_CONTIGUOUS_CHANGING", kernel_cmake
        )
        self.assertIn("int32_pipeline_contiguous_changing=", build_script)

        source = KERNEL.read_text(encoding="utf-8")
        gate_start = source.index("INT32_PIPELINE_CONTIGUOUS_CHANGING &&")
        gate_end = source.index(
            "ProcessPipelinedReusedInnerRunTilesWithLocalImpl<\n"
            "            ReusedSide, false>",
            gate_start,
        )
        gate = source[gate_start:gate_end]
        for equality in (
            "tile.segmentOffset == 0",
            "tile.validLength == tileElements",
            "innerRunMetadata.runElements == tileElements",
            "changingRowStep == tileElements",
        ):
            self.assertIn(equality, gate)
        self.assertIn("IS_EXACT_INT32_KEY10 || IS_EXACT_INT32_KEY11", gate)

        impl_start = source.index(
            "ProcessPipelinedReusedInnerRunTilesWithLocalImpl("
        )
        impl_end = source.index(
            "__aicore__ inline void ProcessPerRowInnerRunSegment", impl_start
        )
        impl = source[impl_start:impl_end]
        self.assertEqual(impl.count("{"), impl.count("}"))
        self.assertIn("AllocCompactRows<ChangingSide>", impl)
        self.assertIn("AllocInnerRunRows<ChangingSide>", impl)
        self.assertIn("outputTransport.CopyStridedRows(", impl)
        self.assertNotIn("outputTransport.Copy(", impl)

    def test_grouped_cross_outer_is_compile_time_and_role_gated(self) -> None:
        option = "ASCEND_S9_GREATER_INT32_CROSS_OUTER_OUTPUT_GROUP"
        cmake = CMAKE.read_text(encoding="utf-8")
        build_script = BUILD_SCRIPT.read_text(encoding="utf-8")
        packager = PACKAGER.read_text(encoding="utf-8")
        kernel_cmake = (
            REPO_ROOT / "operators/greater/op_kernel/CMakeLists.txt"
        ).read_text(encoding="utf-8")
        host_cmake = (
            REPO_ROOT / "operators/greater/op_host/CMakeLists.txt"
        ).read_text(encoding="utf-8")
        for source in (cmake, build_script, packager):
            self.assertIn(option, source)
        self.assertIn("--int32-cross-outer-output-group", packager)
        self.assertIn("int32_cross_outer_output_group=", packager)
        self.assertIn(
            'echo "int32_cross_outer_output_group=${int32_cross_outer_output_group}"',
            build_script,
        )
        for source in (kernel_cmake, host_cmake):
            self.assertIn("CONFIG_INT32_CROSS_OUTER_OUTPUT_GROUP", source)
        self.assertIn(
            "grouped INT32 cross-outer requires the L2-bypass exact INT32 pipeline baseline",
            cmake,
        )

    def test_grouped_cross_outer_reduces_commands_and_preserves_output_order(self) -> None:
        host = (
            REPO_ROOT / "operators/greater/op_host/greater.cpp"
        ).read_text(encoding="utf-8")
        grouped_start = host.index(
            "if (INT32_CROSS_OUTER_OUTPUT_GROUP > 1)"
        )
        grouped_end = host.index(
            "if (batchesPerPeriod > CROSS_OUTER_MAX_BATCHES_PER_PERIOD)",
            grouped_start,
        )
        admission = host[grouped_start:grouped_end]
        for token in (
            "candidateBatches > baselineBatchesPerPeriod",
            "EstimateInt32GroupedCrossOuterUbBytes",
            "groupCount < blockDim",
            "candidateCommands * 4 > baselineCommands * 3",
            "tiling.runElements != tiling.tileElements",
            "changingRowStep != tiling.runElements",
        ):
            self.assertIn(token, admission)

        route_gate = host[host.index("const bool hasCrossOuterBaseKey =") :]
        self.assertIn(
            "INT32_CROSS_OUTER_OUTPUT_GROUP > 1 &&\n"
            "             plan.tilingKey == KeyValue(\n"
            "                 BroadcastKey::INNER_RUN_REUSED_OTHER_PIPELINE)",
            route_gate,
        )

        kernel = KERNEL.read_text(encoding="utf-8")
        start = kernel.index(
            "__aicore__ inline void ProcessGroupedInt32CrossOuter("
        )
        end = kernel.index(
            "template <OperandSide ReusedSide>\n"
            "    __aicore__ inline void ProcessCrossOuterReusedPeriods",
            start,
        )
        grouped = kernel[start:end]
        self.assertEqual(grouped.count("AllocInnerRunRows<ReusedSide>"), 1)
        # The G=2 complete-panel and G=4 batch-panel branches each issue one
        # changing load from their mutually exclusive steady loop.
        self.assertEqual(grouped.count("AllocCompactRows<ChangingSide>"), 2)
        self.assertIn("outputTransport.Alloc()", grouped)
        self.assertIn("outputTransport.CopyPackedPanel(", grouped)
        self.assertIn("outputTransport.CopyGroupedBatch(", grouped)
        self.assertIn(
            "if constexpr (INT32_CROSS_OUTER_OUTPUT_GROUP >= 4)",
            grouped,
        )
        self.assertIn("innerRunMetadata.periodRows +", grouped)
        self.assertIn("completedRows) * tileElements", grouped)
        self.assertNotIn("CopyStridedRows(", grouped)


if __name__ == "__main__":
    unittest.main()
