"""Actual repeat-Select helper checked against independent addresses and truth bits.
CPU model only: real CANN mask state/synchronization still needs B4.
"""
from pathlib import Path
import subprocess
import tempfile
import unittest
from physical_probe_support import ROOT, block
SOURCE=(ROOT/'operators/greater/op_kernel/greater.cpp').read_text()

HARNESS = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>

#define __aicore__
using half = uint16_t;
constexpr uint32_t VECTOR_ALIGN_BYTES = 256;
constexpr uint32_t UB_ALIGN_BYTES = 32;
constexpr uint32_t DOUBLE_BUFFER = 2;
uint64_t AlignUp(uint64_t value, uint64_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

namespace AscendC {
enum class SELMODE { VSEL_TENSOR_SCALAR_MODE };
struct BinaryRepeatParams {
    uint8_t dstBlkStride, src0BlkStride, src1BlkStride;
    uint8_t dstRepStride, src0RepStride, src1RepStride;
};
template <typename T> struct LocalTensor {
    std::vector<T>* storage;
    uint32_t offset = 0;
    LocalTensor operator[](uint32_t index) const {
        return {storage, offset + index};
    }
};
uint32_t callCount;
template <typename T, typename U>
void Select(LocalTensor<T> dst, LocalTensor<U> sel, LocalTensor<T> src,
            T scalar, SELMODE mode, uint64_t active, uint8_t repeats,
            const BinaryRepeatParams& p) {
    static_assert(sizeof(T) == 2 && sizeof(U) == 1);
    assert(mode == SELMODE::VSEL_TENSOR_SCALAR_MODE);
    assert(active >= 1 && active <= 128);
    assert(repeats >= 1); // uint8_t already bounds repeat count by 255.
    assert(dst.offset * sizeof(T) % 32 == 0);
    assert(src.offset * sizeof(T) % 32 == 0);
    assert(sel.offset % 32 == 0);
    assert(p.dstBlkStride == 1 && p.src0BlkStride == 1);
    assert(p.dstRepStride == 8 && p.src0RepStride == 0);
    assert(p.src1BlkStride == 1 && p.src1RepStride == 8);
    assert(src.offset == 0 && src.storage->size() == 128);
    // A half mode-1 repeat consumes 128 consecutive mask bits regardless
    // of the active lane mask. The full mask read must be in the allocation.
    assert(sel.offset + static_cast<uint32_t>(repeats) * 16 <= sel.storage->size());
    for (uint32_t repeat = 0; repeat < repeats; ++repeat) {
        for (uint32_t lane = 0; lane < active; ++lane) {
            const uint32_t bit = repeat * 128 + lane;
            const bool predicate =
                ((*sel.storage)[sel.offset + bit / 8] >> (bit % 8)) & 1;
            const uint32_t output = dst.offset + repeat * 128 + lane;
            assert(output < dst.storage->size());
            (*dst.storage)[output] = predicate ? (*src.storage)[lane] : scalar;
        }
    }
    ++callCount;
}
} // namespace AscendC
"""

CHECKS = r"""void CheckSelect(uint32_t length, uint32_t pattern) {
    const uint32_t maskBytes = static_cast<uint32_t>(AlignUp((length + 7) / 8, 32));
    std::vector<uint8_t> mask(maskBytes, 0);
    for (uint32_t i = 0; i < length; ++i) {
        const bool value = pattern == 0 ? false : pattern == 1 ? true :
            (((i * 1664525U + 1013904223U) >> (i % 19)) & 1U);
        if (value) mask[i / 8] |= static_cast<uint8_t>(1U << (i % 8));
    }
    constexpr half sentinel = 0x5AA5;
    // Guard region detects accidental writes through masked tail lanes.
    std::vector<half> result(length + 256, sentinel);
    std::vector<half> zero(128, 0);
    AscendC::callCount = 0;
    SelectInt32NotGreaterWithRepeatedZero(
        {&result}, {&mask}, {&zero}, length);
    for (uint32_t i = 0; i < length; ++i) {
        const bool notGreater = (mask[i / 8] >> (i % 8)) & 1U;
        assert(result[i] == static_cast<half>(!notGreater));
    }
    for (uint32_t i = length; i < result.size(); ++i) {
        assert(result[i] == sentinel);
    }
    assert(std::all_of(zero.begin(), zero.end(), [](half x) { return x == 0; }));
    if (length == 0) assert(AscendC::callCount == 0);
    if (length == 12 * 1024 || length == 6 * 1024) {
        assert(AscendC::callCount == 1);
    }
}

int main() {
    uint32_t cases = 0;
    // Exhaustive small counts include every possible tail and odd/even
    // repeat boundary, including counts not used by the current direct leaf.
    for (uint32_t count = 0; count <= 513; ++count) {
        for (uint32_t pattern = 0; pattern < 3; ++pattern) {
            CheckSelect(count, pattern);
            ++cases;
        }
    }
    for (uint32_t full : {253U, 254U, 255U, 256U, 507U, 508U, 509U, 510U, 511U}) {
        for (uint32_t tail : {0U, 1U, 63U, 64U, 127U}) {
            for (uint32_t pattern = 0; pattern < 3; ++pattern) {
                CheckSelect(full * 128 + tail, pattern);
                ++cases;
            }
        }
    }
    for (uint32_t rows : {1U, 3U, 6U, 12U, 30U}) {
        for (uint32_t width : {64U, 512U, 1024U, 1984U}) {
            CheckSelect(rows * width, 2);
            ++cases;
        }
    }
    std::cout << "repeated-zero semantics: " << cases
              << " counts/patterns passed\n";
}
"""

class CompactZeroSelectTest(unittest.TestCase):
    def test_actual_helper_semantics_and_alignment(self):
        helper=block(SOURCE,'__aicore__ inline void SelectInt32NotGreaterWithRepeatedZero(')
        with tempfile.TemporaryDirectory() as tmp:
            cpp=Path(tmp)/'select.cpp';exe=cpp.with_suffix('')
            cpp.write_text(HARNESS+helper+CHECKS)
            p=subprocess.run(['c++','-std=c++17','-O1','-fsanitize=address,undefined',str(cpp),'-o',str(exe)],capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stderr)
            print(subprocess.check_output([str(exe)],text=True),end='')
