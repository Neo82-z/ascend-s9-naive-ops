"""Run the real Process dispatch with CPU callbacks; no device emulation."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[3]


class SlabProbeTest(unittest.TestCase):
    def test_actual_host_selects_opposite_slab_branches_for_controls(self):
        from test_pitched_store_device_model import method
        host=(ROOT/'operators/transpose/op_host/transpose.cpp').read_text()
        helpers='\n'.join(method(host,x) for x in (
            'uint64_t CeilDiv(', 'uint64_t AlignUp(', 'uint64_t Gcd(',
            'bool CheckedMultiply(', 'bool ConfigureRectangle('))
        body=r'''
#include <algorithm>
#include <cstdint>
#include <limits>
#include <cassert>
#include "transpose_tiling.h"
#define CONFIG_RECTANGLE 0
#define CONFIG_GENERAL_RECTANGLES 1
HELPERS
int main(){
 for(uint64_t rows : {64ULL,65ULL}) {
  TransposeTiling t{};t.rank=3;t.totalElements=rows*257*128;
  t.genericInnerRunElements=1;
  t.outputShape[0]=128;t.outputShape[1]=257;t.outputShape[2]=rows;
  t.inputStrideForOutputAxis[0]=1;t.inputStrideForOutputAxis[1]=128;
  t.inputStrideForOutputAxis[2]=257*128;
  assert(ConfigureRectangle(40,2,192*1024,t));
  assert((t.rectangleSlabRows>0)==(rows==65));
 }
}
'''.replace('HELPERS',helpers)
        with tempfile.TemporaryDirectory() as directory:
            cpp=Path(directory)/'host.cpp';cpp.write_text(body);binary=cpp.with_suffix('')
            result=subprocess.run(['c++','-std=c++17','-fsanitize=address,undefined',
                '-I',str(ROOT/'operators/transpose/op_host'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            subprocess.run([str(binary)],check=True)

    def test_only_slab_repeats_and_off_keeps_single_execution(self):
        source=(ROOT/'operators/transpose/op_kernel/transpose.cpp').read_text()
        start=source.index('    __aicore__ inline void Process()',source.index('class KernelTransposeMatrix'))
        end=source.index('        constexpr uint32_t dataBlockElements',start)
        dispatch=source[start:end]+'    }\n'
        fixture=r'''
#include <cstdint>
#include <cassert>
#define __aicore__
template<bool Rectangle> struct Executor {
 struct { uint64_t rectangleSlabRows=0; } tiling_;
 int calls=0;
 void ProcessRectangles(){++calls;}
 DISPATCH
};
int main() {
 Executor<true> op;
 op.Process(); assert(op.calls==1);
 op.calls=0; op.tiling_.rectangleSlabRows=16;
 op.Process(); assert(op.calls==(CONFIG_KEY4_SLAB_PROBE ? 3 : 1));
 Executor<false> key2; key2.tiling_.rectangleSlabRows=16;
 key2.Process(); assert(key2.calls==0);
}
'''.replace('DISPATCH',dispatch)
        compiler=shutil.which('clang++') or shutil.which('g++')
        self.assertIsNotNone(compiler)
        with tempfile.TemporaryDirectory() as directory:
            cpp=Path(directory)/'dispatch.cpp';cpp.write_text(fixture)
            for flag in (0,1):
                binary=Path(directory)/str(flag)
                result=subprocess.run([compiler,'-std=c++17','-fsanitize=address,undefined',
                    f'-DCONFIG_KEY4_SLAB_PROBE={flag}','-DCONFIG_ROUTE_PROBE_MASK=0',
                    str(cpp),'-o',str(binary)],capture_output=True,text=True)
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
                subprocess.run([str(binary)],check=True)


if __name__=='__main__':unittest.main()
