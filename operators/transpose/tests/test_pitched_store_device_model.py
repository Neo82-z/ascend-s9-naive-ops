"""Execute the checked-in CopyOutput body against a byte-addressed DMA model.

The DMA model follows CANN's implicit UB source rounding; the independent
oracle writes only the logical rows. This is not an NPU correctness result.
"""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]


def method(text, signature):
    start = text.index(signature)
    brace = text.index('{', start)
    depth = 1
    end = brace + 1
    while depth:
        depth += (text[end] == '{') - (text[end] == '}')
        end += 1
    return text[start:end]


class PitchedStoreTest(unittest.TestCase):
    def test_actual_device_store_in_both_configurations(self):
        body = method((ROOT / 'operators/transpose/op_kernel/transpose.cpp').read_text(),
                      '__aicore__ inline void CopyOutput(')
        preamble = r'''
#include <cstdint>
#include <vector>
#include <unordered_map>
#include <stdexcept>
#include <iostream>
#include "transpose_tiling.h"
#define __aicore__
#define REQUIRE(x) do {if (!(x)) throw std::runtime_error(#x);} while(0)
namespace AscendC {
struct DataCopyExtParams {uint16_t blockCount; uint32_t blockLen,srcStride,dstStride,rsv;};
template<class T> struct LocalTensor {
  std::vector<uint8_t>* data; uint64_t offset=0;
  LocalTensor operator[](uint64_t n) const {return {data,offset+n*sizeof(T)};}
};
template<class T> struct GlobalTensor {
  std::unordered_map<uint64_t,uint8_t>* data; uint64_t offset=0;
  GlobalTensor operator[](uint64_t n) const {return {data,offset+n*sizeof(T)};}
};
uint64_t commands=0;
template<class T> void DataCopyPad(GlobalTensor<T> dst,LocalTensor<T> src,DataCopyExtParams p) {
  REQUIRE(src.offset%32==0); ++commands;
  for(uint32_t row=0;row<p.blockCount;++row) {
    uint64_t s=src.offset+row*((p.blockLen+31U)/32U*32U+uint64_t(p.srcStride)*32U);
    uint64_t d=dst.offset+row*(uint64_t(p.blockLen)+p.dstStride);
    REQUIRE(s+p.blockLen<=src.data->size());
    for(uint32_t i=0;i<p.blockLen;++i) {
      REQUIRE(!dst.data->count(d+i)); (*dst.data)[d+i]=(*src.data)[s+i];
    }
  }
}
}
template<class T,bool Rectangle> struct Kernel {
 static constexpr uint32_t UB_ALIGN_BYTES=32;
 TransposeTiling tiling_{}; uint64_t inputBase_=0,outputBase_=0;
 AscendC::GlobalTensor<T> output_;
 uint32_t AlignUpU32(uint32_t x,uint32_t a) const {return (x+a-1)/a*a;}
'''
        preamble += 'template<bool SlabTailStore=false>\n'
        driver = r'''
};
template<class T,bool Rectangle,bool Slab=false> uint64_t sweep() {
 uint64_t count=0;
 for(uint32_t high:{1U,7U,8U,15U,16U,17U,31U,32U,33U,255U,256U,257U,1023U,1024U})
 for(uint32_t low:{1U,3U,17U,33U})
 for(uint64_t extra:{0ULL,5ULL,4096ULL,0x100000020ULL}) {
  uint32_t pitch=(high+(sizeof(T)==1?31:15))/(sizeof(T)==1?32:16)*(sizeof(T)==1?32:16);
  std::vector<uint8_t> ub(low*pitch*sizeof(T),0xe7);
  for(uint32_t r=0;r<low;++r)for(uint32_t c=0;c<high*sizeof(T);++c)
    ub[r*pitch*sizeof(T)+c]=(r*19+c*7+3)%256;
  std::unordered_map<uint64_t,uint8_t> actual,expected;
  Kernel<T,Rectangle> k; k.output_={&actual,0};
  k.tiling_.matrixRows=uint64_t(high)+extra; k.tiling_.matrixColumns=low+7;
  k.tiling_.rectangleOutputRowStride=k.tiling_.matrixRows; k.outputBase_=96;
  uint64_t batch=2,hi=32,lo=3;
  uint64_t base=(Rectangle?k.outputBase_:batch*k.tiling_.matrixRows*k.tiling_.matrixColumns)+lo*k.tiling_.matrixRows+hi;
  for(uint32_t r=0;r<low;++r)for(uint32_t c=0;c<high*sizeof(T);++c)
    expected[base*sizeof(T)+r*k.tiling_.matrixRows*sizeof(T)+c]=ub[r*pitch*sizeof(T)+c];
  AscendC::commands=0;
  k.template CopyOutput<Slab>(batch,hi,lo,high,low,pitch,{&ub,0});
  REQUIRE(actual==expected);
  bool eligible=extra*sizeof(T)<=0xffffffffULL;
  bool legacy=(pitch-high)%(32/sizeof(T))==0;
  bool batchStore=eligible&&(legacy||((CONFIG_KEY2_BATCHED_TAIL_STORE&&!Rectangle)||(CONFIG_KEY4_SLAB_BATCHED_TAIL_STORE&&Rectangle&&Slab)));
  REQUIRE(AscendC::commands==(batchStore?1U:low));
  ++count;
 }
 return count;
}
int main() {
 uint64_t n=sweep<uint8_t,false>()+sweep<uint16_t,false>()+sweep<uint32_t,false>()
  +sweep<uint8_t,true>()+sweep<uint16_t,true>()+sweep<uint32_t,true>()
  +sweep<uint8_t,true,true>()+sweep<uint16_t,true,true>()+sweep<uint32_t,true,true>();
 std::cout<<"byte-exact store geometries="<<n<<"\n";
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'test.cpp'
            source.write_text(preamble + body + driver)
            for enabled, slab in ((0,0), (1,0), (0,1), (1,1)):
                executable = Path(tmp) / f'test-{enabled}-{slab}'
                subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-O2',
                                f'-DCONFIG_KEY2_BATCHED_TAIL_STORE={enabled}',
                                f'-DCONFIG_KEY4_SLAB_BATCHED_TAIL_STORE={slab}',
                                '-fsanitize=address,undefined',
                                '-I', str(ROOT / 'operators/transpose/op_host'),
                                str(source), '-o', str(executable)], check=True)
                result = subprocess.run([str(executable)], check=True, capture_output=True, text=True)
                self.assertIn('geometries=2016', result.stdout)
                print(f'key2={enabled},slab={slab} {result.stdout.strip()}')

if __name__ == '__main__':
    unittest.main()
