"""Actual Host slab planner + Device traversal/store, independent permutation oracle.

The unchanged 5HD primitive is represented by a perfect local transpose. Every
byte carries its unique input address as a token. This checks scheduling and
DMA descriptors, not CANN lowering, asynchronous ordering or device execution.
"""
from pathlib import Path
import subprocess
import tempfile
import unittest

from test_pitched_store_device_model import method, ROOT


class SlabTailOwnershipTest(unittest.TestCase):
    def test_actual_plan_traversal_output_and_shared_blocks(self):
        host=(ROOT/'operators/transpose/op_host/transpose.cpp').read_text()
        kernel=(ROOT/'operators/transpose/op_kernel/transpose.cpp').read_text()
        helpers='\n'.join(method(host,x) for x in (
            'uint64_t CeilDiv(', 'uint64_t AlignUp(', 'uint64_t Gcd(',
            'bool CheckedMultiply(', 'bool ConfigureRectangle('))
        device='\n'.join(method(kernel,x) for x in (
            '__aicore__ inline uint64_t MinU64(',
            '__aicore__ inline uint32_t AlignUpU32(',
            '__aicore__ inline void DecodeRectangleOuter(',
            '__aicore__ inline void ProcessSlabRectangles('))
        store=method(kernel,'__aicore__ inline void CopyOutput(')
        fixture=r'''
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <limits>
#include <vector>
#include <iostream>
#include "transpose_tiling.h"
#define __aicore__
#define CONFIG_RECTANGLE 0
#define CONFIG_GENERAL_RECTANGLES 1
#define CONFIG_KEY2_BATCHED_TAIL_STORE 1
HELPERS
namespace AscendC {
uint32_t core=0;
uint64_t commands=0;
uint32_t GetBlockIdx(){return core;}
struct DataCopyExtParams {uint16_t blockCount; uint32_t blockLen,srcStride,dstStride,rsv;};
template<class T> struct LocalTensor {
 std::vector<uint64_t>* data; uint64_t offset=0;
 LocalTensor operator[](uint64_t n) const {return {data,offset+n*sizeof(T)};}
};
template<class T> struct GlobalTensor {
 std::vector<uint64_t>* data; std::vector<int>* owners; uint64_t offset=0;
 GlobalTensor operator[](uint64_t n) const {return {data,owners,offset+n*sizeof(T)};}
};
template<class T> void DataCopyPad(GlobalTensor<T> d,LocalTensor<T> s,DataCopyExtParams p) {
 assert(s.offset%32==0 && p.blockCount>0 && p.blockCount<=4095);
 assert(p.blockLen>0 && p.blockLen<=2097151); ++commands;
 for(uint32_t row=0;row<p.blockCount;++row) {
  uint64_t src=s.offset+row*((p.blockLen+31ULL)/32*32+p.srcStride*32ULL);
  uint64_t dst=d.offset+row*(p.blockLen+uint64_t(p.dstStride));
  assert(src+p.blockLen<=s.data->size() && dst+p.blockLen<=d.data->size());
  for(uint32_t b=0;b<p.blockLen;++b) {
   assert(!d.data->at(dst+b));
   int& owner=d.owners->at((dst+b)/32);
   assert(owner==-1 || owner==int(core)); owner=core;
   d.data->at(dst+b)=s.data->at(src+b);
  }
 }
}
}
template<class T> struct Kernel {
 static constexpr bool Rectangle=true;
 static constexpr uint32_t UB_ALIGN_BYTES=32;
 TransposeTiling tiling_{};
 uint64_t inputBase_=0,outputBase_=0;
 AscendC::GlobalTensor<T> output_;
 DEVICE
 template<bool SlabTailStore=false>
 @STORE@
 template<bool SlabTailStore=false>
 void TransposeTile(uint64_t batch,uint64_t high,uint64_t low,
                    uint32_t rows,uint32_t cols,uint32_t pitch) {
   const uint32_t roundLow=AlignUpU32(cols,32/sizeof(T));
   assert(uint64_t(rows)*roundLow*sizeof(T)<=80*1024);
   assert(uint64_t(pitch)*roundLow*sizeof(T)<=80*1024);
   std::vector<uint64_t> ub(uint64_t(pitch)*roundLow*sizeof(T),~0ULL);
   for(uint32_t r=0;r<rows;++r)for(uint32_t c=0;c<cols;++c) {
     uint64_t input=inputBase_+(high+r)*tiling_.rectangleInputRowStride+low+c;
     assert(input<tiling_.totalElements);
     for(uint32_t b=0;b<sizeof(T);++b)
       ub[(uint64_t(c)*pitch+r)*sizeof(T)+b]=input*sizeof(T)+b+1;
   }
   CopyOutput<SlabTailStore>(batch,high,low,rows,cols,pitch,{&ub,0});
 }
};
template<class T> uint64_t run(std::vector<uint64_t> shape,std::vector<uint32_t> perm) {
 Kernel<T> k; auto& t=k.tiling_;
 t.rank=shape.size();t.totalElements=1;t.genericInnerRunElements=1;
 std::vector<uint64_t> stride(shape.size(),1);
 for(int i=int(shape.size())-1;i>=0;--i) {
   if(i+1<int(shape.size()))stride[i]=stride[i+1]*shape[i+1];
   t.totalElements*=shape[i];
 }
 for(uint32_t i=0;i<t.rank;++i){t.outputShape[i]=shape[perm[i]];t.inputStrideForOutputAxis[i]=stride[perm[i]];}
 assert(ConfigureRectangle(40,sizeof(T),192*1024,t));
 assert(t.rectangleSlabRows>0);
 std::vector<uint64_t> out(t.totalElements*sizeof(T),0);
 std::vector<int> owners((out.size()+31)/32,-1);
 k.output_={&out,&owners,0}; AscendC::commands=0;
 for(AscendC::core=0;AscendC::core<t.matrixBlockDim;++AscendC::core) k.ProcessSlabRectangles();
 for(uint64_t dest=0;dest<t.totalElements;++dest) {
   uint64_t rem=dest,input=0;
   for(int axis=int(t.rank)-1;axis>=0;--axis) {
     input+=(rem%shape[perm[axis]])*stride[perm[axis]];
     rem/=shape[perm[axis]];
   }
   for(uint32_t b=0;b<sizeof(T);++b)assert(out[dest*sizeof(T)+b]==input*sizeof(T)+b+1);
 }
 return AscendC::commands;
}
template<class T> uint64_t suite() {
 // Single high tile; multi-high + middle axes + prefix/slab boundaries.
 return run<T>({65,17,35},{2,1,0})+
        run<T>({2,3,257,5,65},{1,4,0,3,2});
}
int main(){std::cout<<suite<uint8_t>()+suite<uint16_t>()+suite<uint32_t>()<<"\n";}
'''.replace('HELPERS',helpers).replace('DEVICE',device).replace('@STORE@',store)
        counts=[]
        with tempfile.TemporaryDirectory() as directory:
            cpp=Path(directory)/'slab.cpp';cpp.write_text(fixture)
            for flag in (0,1):
                exe=Path(directory)/f'slab-{flag}'
                result=subprocess.run(['c++','-std=c++17','-O1','-fsanitize=address,undefined',
                    f'-DCONFIG_KEY4_SLAB_BATCHED_TAIL_STORE={flag}',
                    '-I',str(ROOT/'operators/transpose/op_host'),str(cpp),'-o',str(exe)],
                    capture_output=True,text=True)
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
                counts.append(int(subprocess.check_output([str(exe)],text=True)))
        self.assertLess(counts[1],counts[0])
        print(f'6 slab geometries exact; simulated MTE3 descriptors OFF/ON={counts}')


if __name__=='__main__':unittest.main()
