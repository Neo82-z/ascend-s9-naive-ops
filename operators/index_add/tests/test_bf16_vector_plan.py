"""Run the actual Host planner and audit the extra BF16 UB reservation."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[3]

class Bf16VectorPlanTest(unittest.TestCase):
    def test_actual_host_budget_sweep(self):
        host=(ROOT/'operators/index_add/op_host/index_add.cpp').read_text()
        body=host[host.index('namespace {'):host.index('uint32_t TypeSize(')]+'}\n'
        src='''#include <algorithm>
#include <cstdint>
#include <limits>
#include <iostream>
#include <stdexcept>
#include "index_add_tiling.h"
#include "index_add_bf16_plan.h"
#define REQUIRE(x) do {if(!(x))throw std::runtime_error(#x);}while(0)
'''+body+r'''
int main() {
  uint64_t plans=0;
  for(uint64_t ub:{0ULL,1024ULL,8192ULL,16384ULL,65536ULL,163840ULL,196608ULL})
  for(uint64_t inner:{1ULL,7ULL,16ULL,127ULL,128ULL,257ULL,1024ULL,8192ULL,8193ULL})
  for(uint64_t q:{0ULL,1ULL,1023ULL,1024ULL,4095ULL,16384ULL,38000ULL,38500ULL,38900ULL,50000ULL})
  for(uint64_t axis:{1ULL,7ULL,128ULL,2048ULL})
  for(bool filter:{false,true})
  for(uint64_t limit:{16384ULL,0xffffffffffffffffULL}) {
    IndexAddTiling t{};t.indexElements=q;t.innerElements=inner;
    t.axisElements=axis;t.outerElements=3;t.sliceCount=3*axis;
    uint64_t budget=ub;
    if(!ConfigureFastTiles(budget,40,2,limit,filter,t))continue;
    uint64_t mask=(t.indexBufferBytes/4+7)/8;
    mask=(mask+31)/32*32;
    uint64_t filters=filter?t.indexBufferBytes+2*mask:0;
    uint64_t bytes=t.indexBufferBytes+filters
      +(uint64_t(t.tileAxisElements)+1)*t.tileRowPitchElements*2
      +(CONFIG_BF16_VECTOR_ACCUMULATE ? 6U*1024U : FAST_UB_RESERVE_BYTES);
    if(CONFIG_BF16_VECTOR_ACCUMULATE) bytes+=index_add_plan::BF16_VECTOR_WORK_BYTES;
    REQUIRE(bytes<=std::min<uint64_t>(ub?ub:163840,163840));
    REQUIRE(t.tileInnerElements<=t.tileRowPitchElements);
    REQUIRE((t.tileRowPitchElements*2)%32==0);
    ++plans;
  }
  std::cout<<"UB-safe plans="<<plans<<"\n";
}
'''
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'plan.cpp';path.write_text(src)
            for mode in (0,1):
                exe=Path(td)/f'plan-{mode}'
                subprocess.run([os.environ.get('CXX','c++'),'-std=c++17','-O2',
                    f'-DCONFIG_BF16_VECTOR_ACCUMULATE={mode}','-I',str(ROOT/'operators/index_add/op_host'),str(path),'-o',str(exe)],check=True)
                result=subprocess.run([str(exe)],check=True,capture_output=True,text=True)
                self.assertIn('UB-safe plans=',result.stdout)
                print(f'config={mode} {result.stdout.strip()}')

if __name__=='__main__':unittest.main()
