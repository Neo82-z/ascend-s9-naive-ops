import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
KERNEL = REPO_ROOT / "operators/greater/op_kernel/greater.cpp"
CMAKE = REPO_ROOT / "CMakeLists.txt"
KERNEL_CMAKE = REPO_ROOT / "operators/greater/op_kernel/CMakeLists.txt"
BUILD_SCRIPT = REPO_ROOT / "scripts/build-greater-experiment.sh"
PACKAGE_SCRIPT = REPO_ROOT / "scripts/package-greater-submission.sh"


class Fp32CacheRoleContractTest(unittest.TestCase):
    def test_mask_is_compile_time_and_defaults_off(self):
        cmake = CMAKE.read_text()
        kernel_cmake = KERNEL_CMAKE.read_text()
        kernel = KERNEL.read_text()

        self.assertIn("ASCEND_S9_GREATER_FP32_DENSE_L2_BYPASS_MASK", cmake)
        self.assertIn('"0"\n  CACHE STRING', cmake)
        self.assertIn("-DCONFIG_FP32_DENSE_L2_BYPASS_MASK=", kernel_cmake)
        self.assertIn("#define CONFIG_FP32_DENSE_L2_BYPASS_MASK 0", kernel)

    def test_only_dense_fp32_inputs_receive_the_hint(self):
        kernel = KERNEL.read_text()

        self.assertIn("AscendC::IsSameType<T, float>::value", kernel)
        self.assertIn("Policy::METADATA == MetadataKind::BASIC", kernel)
        self.assertIn("Policy::MAINLOOP == MainloopKind::DENSE_TILES", kernel)
        self.assertIn("Policy::LOADER == LoaderKind::CONTIGUOUS", kernel)
        self.assertIn("FP32_DENSE_L2_BYPASS_MASK & 1U", kernel)
        self.assertIn("FP32_DENSE_L2_BYPASS_MASK & 2U", kernel)
        self.assertNotIn("outputTransport.SetL2CacheHint", kernel)

    def test_build_identity_records_the_mask(self):
        script = BUILD_SCRIPT.read_text()

        self.assertIn("ASCEND_S9_GREATER_FP32_DENSE_L2_BYPASS_MASK", script)
        self.assertIn("fp32_dense_l2_bypass_mask=", script)

    def test_submission_package_records_and_forwards_the_mask(self):
        script = PACKAGE_SCRIPT.read_text()

        self.assertIn("ASCEND_S9_GREATER_FP32_DENSE_L2_BYPASS_MASK", script)
        self.assertIn(
            "fp32_dense_l2_bypass_mask=${submission_fp32_dense_l2_bypass_mask}",
            script,
        )


if __name__ == "__main__":
    unittest.main()
