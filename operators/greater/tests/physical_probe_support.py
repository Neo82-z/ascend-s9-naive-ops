"""CPU evaluation of the ACTUAL Host planner and diagnostic predicate.

Only the CANN Shape/type/platform wrappers are replaced. Device execution,
runtime tiling capture, UB lowering, and performance still require B4.
"""
from pathlib import Path
import os
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[3]
FLAGS = {
    "CONFIG_CORE_CAP": 0, "CONFIG_BATCH_ROWS": 8, "CONFIG_DOUBLE_BUFFER": 1,
    "CONFIG_INT32_ROW_BATCH": 1, "CONFIG_INT32_MAX_EQ": 1,
    "CONFIG_INT32_UB_BROADCAST": 1, "CONFIG_INT32_TILE_CAP": 10752,
    "CONFIG_FP32_DENSE_TILE": 4096, "CONFIG_MATERIALIZED_PERIOD": 1,
    "CONFIG_CROSS_SCALAR_PERIOD": 1, "CONFIG_INT32_CROSS_OUTER_OUTPUT_GROUP": 1,
    "CONFIG_INT8_COMPACT_PRIORITY": 1,
}


def block(source, signature):
    start = source.index(signature)
    begin = source.index("{", start)
    depth, end = 1, begin + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[start:end]


def host_source():
    source = (ROOT / "operators/greater/op_host/greater.cpp").read_text()
    source = source[source.index("#ifndef CONFIG_CORE_CAP"):source.index("void EmitPlan(")]
    source = source.replace(block(source, "TargetInfo GetTargetInfo("), "")
    shim = r'''
#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>
#include <type_traits>
#include <iostream>
#include <cassert>
#include <string>
#include "greater_tiling.h"
namespace ge { enum DataType { DT_FLOAT16, DT_BF16, DT_FLOAT, DT_INT32, DT_INT8 }; }
namespace gert {
struct Shape {
    std::vector<int64_t> dims;
    size_t GetDimNum() const { return dims.size(); }
    int64_t GetDim(size_t i) const { return dims.at(i); }
};
}
'''
    return shim + source + "\n} // original anonymous namespace\n"


def predicate_source():
    source = (ROOT / "operators/greater/op_kernel/greater.cpp").read_text()
    return r'''
#define __aicore__
namespace AscendC { template<class T, class U> using IsSameType = std::is_same<T,U>; }
''' + block(source, "template <BroadcastKey Key, typename T>\n__aicore__ inline bool PhysicalProbeMatches(")


def compile_cpp(directory, body, *, mode=1, threshold=16777216, max_value=512):
    directory = Path(directory)
    source = directory / f"probe-{mode}-{threshold}-{max_value}.cpp"
    binary = source.with_suffix("")
    source.write_text(host_source() + predicate_source() + body)
    compiler = os.environ.get("CXX") or shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        raise RuntimeError("C++17 compiler required")
    subprocess.run([
        compiler, "-std=c++17", "-O1", "-fsanitize=address,undefined",
        "-I", str(ROOT / "operators/greater/op_host"),
        *(f"-D{k}={v}" for k,v in FLAGS.items()),
        f"-DCONFIG_GREATER_PHYSICAL_PROBE={mode}",
        f"-DCONFIG_GREATER_PHYSICAL_PROBE_MIN_ELEMENTS={threshold}",
        f"-DCONFIG_GREATER_PHYSICAL_PROBE_MAX_VALUE={max_value}",
        str(source), "-o", str(binary),
    ], check=True, capture_output=True, text=True)
    return binary
