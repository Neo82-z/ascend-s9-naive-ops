"""Execute the actual Host group planner and Device ownership loop on CPU."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from test_pitched_store_device_model import method
ROOT=Path(__file__).resolve().parents[3]

class CoalescedGroupTest(unittest.TestCase):
    def test_actual_ownership_and_ub_bounds(self):
        host=(ROOT/'operators/transpose/op_host/transpose.cpp').read_text()
        device=(ROOT/'operators/transpose/op_kernel/transpose.cpp').read_text()
        helpers='\n'.join(method(host,x) for x in ('uint64_t CeilDiv(', 'uint64_t AlignUp(', 'uint64_t Gcd(', 'uint64_t CoalescedMatrixOutputRows('))
        loop=method(device,'__aicore__ inline void ProcessFlatOutputRowGroups(')
        source=r'''
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <vector>
#include <stdexcept>
#include <limits>
#include "transpose_tiling.h"
namespace AscendC {
struct TransDataTo5HDParams {STRIDE_TYPE srcRepStride;};
}
#define __aicore__
#define REQUIRE(x) do {if(!(x))throw std::runtime_error(#x);}while(0)
'''+helpers+r'''
template<class T> struct Kernel {
 static constexpr uint32_t UB_ALIGN_BYTES=32,MAX_HIGH_TILE=1024,MAX_TILE_BYTES=94*1024;
 TransposeTiling tiling_{};
 std::vector<int64_t> output;std::vector<int> owners;int block=0;uint64_t tiles=0;
 uint64_t MinU64(uint64_t a,uint64_t b){return std::min(a,b);}
 uint64_t GcdU64(uint64_t a,uint64_t b){return Gcd(a,b);}
 uint32_t AlignUpU32(uint32_t a,uint32_t b){return AlignUp(a,b);}
 void TransposeTile(uint64_t batch,uint64_t high,uint64_t low,uint32_t h,uint32_t l,uint32_t ph) {
  REQUIRE(uint64_t(ph)*AlignUp(l,32/sizeof(T))*sizeof(T)<=MAX_TILE_BYTES);
  if(ph>(sizeof(T)==1?32U:16U))
    REQUIRE(AlignUp(l,32/sizeof(T))*(sizeof(T)==4?2U:1U)<=std::numeric_limits<STRIDE_TYPE>::max());
  ++tiles;
  for(uint32_t i=0;i<h;++i)for(uint32_t j=0;j<l;++j) {
   uint64_t dst=(batch*tiling_.matrixColumns+low+j)*tiling_.matrixRows+high+i;
   uint64_t src=(batch*tiling_.matrixRows+high+i)*tiling_.matrixColumns+low+j;
   REQUIRE(dst<output.size()); REQUIRE(output[dst]==-1); output[dst]=src;
   uint64_t first=dst*sizeof(T)/32,last=((dst+1)*sizeof(T)-1)/32;
   for(uint64_t b=first;b<=last;++b){REQUIRE(owners[b]==-1||owners[b]==block);owners[b]=block;}
  }
 }
'''+loop+r'''
};
template<class T> uint64_t check(){
 uint64_t count=0;
 for(uint64_t m:{3ULL,17ULL,33ULL,257ULL,1025ULL})
 for(uint64_t n:{5ULL,31ULL,65ULL,129ULL})
 for(uint64_t batches:{2ULL,7ULL,40ULL}) {
  if(m*n*sizeof(T)%32==0)continue;
  Kernel<T> k;auto&t=k.tiling_;t.matrixRows=m;t.matrixColumns=n;t.matrixBatches=batches;
  uint64_t flat=batches*n,q=32/Gcd(32,m*sizeof(T));
  t.matrixFlatGroupRows=CoalescedMatrixOutputRows(m,flat,sizeof(T),40);
  REQUIRE(t.matrixFlatGroupRows%q==0);
  t.matrixTaskCount=CeilDiv(flat,t.matrixFlatGroupRows);
  t.matrixBlockDim=std::min<uint64_t>(40,t.matrixTaskCount);
  REQUIRE(t.matrixBlockDim==std::min<uint64_t>(40,CeilDiv(flat,q)));
  k.output.assign(batches*m*n,-1);k.owners.assign(CeilDiv(batches*m*n*sizeof(T),32),-1);
  for(k.block=0;k.block<int(t.matrixBlockDim);++k.block)
   k.ProcessFlatOutputRowGroups(k.block,sizeof(T)==1?32:16,32/sizeof(T));
  for(uint64_t b=0;b<batches;++b)for(uint64_t c=0;c<n;++c)for(uint64_t r=0;r<m;++r)
   REQUIRE(k.output[(b*n+c)*m+r]==int64_t((b*m+r)*n+c));
  ++count;
 }
 return count;
}
int main(){std::cout<<"ownership-safe matrices="<<check<uint8_t>()+check<uint16_t>()+check<uint32_t>()<<"\n";}
'''
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'model.cpp';p.write_text(source)
            for mode,stride_type in ((0,"uint8_t"),(1,"uint8_t"),(0,"uint16_t"),(1,"uint16_t")):
                exe=Path(td)/f'model-{mode}'
                subprocess.run([os.environ.get('CXX','c++'),'-std=c++17','-O2',f'-DCONFIG_KEY2_COALESCE_OUTPUT_GROUPS={mode}',f'-DSTRIDE_TYPE={stride_type}',
                                '-I',str(ROOT/'operators/transpose/op_host'),str(p),'-o',str(exe)],check=True)
                result=subprocess.run([str(exe)],check=True,text=True,capture_output=True)
                self.assertIn('ownership-safe matrices=',result.stdout)
                print(f'config={mode} stride={stride_type} {result.stdout.strip()}')

if __name__=='__main__':unittest.main()
