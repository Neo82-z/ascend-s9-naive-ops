"""Execute production scheduling excerpts on CPU, not a CANN/NPU substitute.

The queue/transfer doubles check addresses, values and ownership. They cannot
validate device lowering, cache hints, vector overlap rules or performance.
"""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
KERNEL = ROOT / "operators/greater/op_kernel/greater.cpp"


def extract_block(source, signature):
    start = source.index(signature)
    begin = source.index("{", start)
    depth = 1
    end = begin + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[start:end]


class StreamRequestOrderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="greater-request-order-")
        cls.addClassCleanup(cls.tmp.cleanup)
        source = KERNEL.read_text()
        fixture = Path(__file__).with_name("stream_request_order_cpu.cpp.in").read_text()
        signatures = {
            "CURSOR": "struct Key10BatchPhase",
            "GATE": "__aicore__ inline bool CanUseKey10BatchPhase(",
            "PHASED": "__aicore__ inline void ProcessKey10PhasedBatches(",
            "LOAD_PAIR": "__aicore__ inline void LoadPair(",
            "LOAD_OTHER_FIRST": "__aicore__ inline void LoadOtherFirstPair(",
            "FP32_LOOP": "__aicore__ inline void ProcessFp32OtherFirstDenseTiles(",
        }
        for name, signature in signatures.items():
            fixture = fixture.replace("@@" + name + "@@", extract_block(source, signature))
        cpp = Path(cls.tmp.name) / "request_order.cpp"
        cpp.write_text(fixture)
        cls.binary = cpp.with_suffix("")
        compiler = os.environ.get("CXX") or shutil.which("clang++") or shutil.which("g++")
        if not compiler:
            raise RuntimeError("A C++17 compiler is required for schedule verification")
        result = subprocess.run([
            compiler, "-std=c++17", "-O1", "-g", "-Wall", "-Wextra", "-Werror",
            "-fsanitize=address,undefined", str(cpp), "-o", str(cls.binary),
        ], capture_output=True, text=True)
        if result.returncode:
            raise AssertionError(result.stdout + result.stderr)

    def check_mode(self, mode):
        result = subprocess.run([str(self.binary), mode], text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PASS", result.stdout)

    def test_batch_coverage_wrap_tail_and_large_offsets(self):
        self.check_mode("cursor")

    def test_real_executor_addresses_values_and_queue_ownership(self):
        self.check_mode("key10")

    def test_admission_rejects_other_physical_layouts(self):
        self.check_mode("gate")

    def test_fp32_load_order_keeps_semantic_operands_and_exact_tail(self):
        self.check_mode("fp32")


class RequestOrderBuildTest(unittest.TestCase):
    def configure(self, changes):
        flags = {
            "ASCEND_S9_METADATA_ONLY": "ON",
            "ASCEND_S9_OPERATOR": "greater",
            "ASCEND_S9_GREATER_INNER_RUN_DOUBLE_BUFFER": "ON",
            "ASCEND_S9_GREATER_INT32_REUSED_ROW_BATCH": "ON",
            "ASCEND_S9_GREATER_INT32_MAX_EQ_COMPARE": "ON",
            "ASCEND_S9_GREATER_INT32_UB_BROADCAST_FLAT": "ON",
            "ASCEND_S9_GREATER_INT32_PIPELINE_CHANGING_L2_BYPASS": "ON",
            "ASCEND_S9_GREATER_FP32_DENSE_L2_BYPASS_MASK": "3",
            **changes,
        }
        with tempfile.TemporaryDirectory(prefix="greater-cmake-order-") as directory:
            return subprocess.run([
                "cmake", "-S", str(ROOT), "-B", directory,
                *(f"-D{key}={value}" for key, value in flags.items()),
            ], capture_output=True, text=True)

    def test_independent_configurations_and_conflicts(self):
        key10 = "ASCEND_S9_GREATER_KEY10_BATCH_PHASE"
        fp32 = "ASCEND_S9_GREATER_FP32_DENSE_INPUT_ORDER"
        for flags in ({}, {key10: "ON"}, {fp32: "ON"}):
            with self.subTest(flags=flags):
                result = self.configure(flags)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        failures = (
            ({key10: "ON", fp32: "ON"}, "separately"),
            ({key10: "ON", "ASCEND_S9_GREATER_INT32_PIPELINE_CHANGING_L2_BYPASS": "OFF"}, "L2-bypass pipeline"),
            ({key10: "ON", "ASCEND_S9_GREATER_INT32_PIPELINE_CONTIGUOUS_CHANGING": "ON"}, "L2-bypass pipeline"),
            ({key10: "ON", "ASCEND_S9_GREATER_KEY10_ARCH": "STATIC_EVENTS"}, "architecture variants"),
            ({fp32: "ON", "ASCEND_S9_GREATER_FP32_DENSE_L2_BYPASS_MASK": "1"}, "dual input bypass"),
            ({fp32: "ON", "ASCEND_S9_GREATER_FP32_DENSE_TILE_ELEMENTS": "8192"}, "tile4096"),
        )
        for flags, message in failures:
            with self.subTest(flags=flags):
                result = self.configure(flags)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stdout + result.stderr)

    def test_b4_recipe_pins_gold_with_off_or_one_experiment(self):
        settings = {}
        for variant in ("off", "key10", "fp32"):
            result = subprocess.run([
                "bash", str(ROOT / "scripts/build-greater-request-order.sh"),
                variant, "--print",
            ], check=True, capture_output=True, text=True)
            values = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
            settings[variant] = values
            self.assertEqual(values["ASCEND_S9_EXPECTED_PHYSICAL_SOC"], "Ascend910B4")
            self.assertEqual(values["ASCEND_S9_GREATER_INT32_PIPELINE_CHANGING_L2_BYPASS"], "ON")
            self.assertEqual(values["ASCEND_S9_GREATER_FP32_DENSE_L2_BYPASS_MASK"], "3")
            self.assertEqual(values["ASCEND_S9_GREATER_KEY10_BATCH_PHASE"], "ON" if variant == "key10" else "OFF")
            self.assertEqual(values["ASCEND_S9_GREATER_FP32_DENSE_INPUT_ORDER"], "ON" if variant == "fp32" else "OFF")
        for variant, changed_flag in (
            ("key10", "ASCEND_S9_GREATER_KEY10_BATCH_PHASE"),
            ("fp32", "ASCEND_S9_GREATER_FP32_DENSE_INPUT_ORDER"),
        ):
            self.assertEqual(settings[variant], {**settings["off"], changed_flag: "ON"})


if __name__ == "__main__":
    unittest.main()
