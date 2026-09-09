"""Execute actual allocation bodies and check the expanded Host UB budget."""
from pathlib import Path
import subprocess
import tempfile
import unittest
from physical_probe_support import ROOT
SOURCE=(ROOT/'operators/greater/op_kernel/greater.cpp').read_text()
def definition(source, marker):
    start = source.index(marker)
    end = source.index("{", start) + 1
    depth = 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[start:end]


def cpp_run(source):
    with tempfile.TemporaryDirectory(prefix="current-zero-test-") as tmp:
        path = Path(tmp) / "test.cpp"
        path.write_text(source)
        build = subprocess.run(["c++", "-std=c++17", "-O1", "-fsanitize=address,undefined", "-I",
                                str(ROOT / "operators/greater/op_host"), str(path),
                                "-o", str(path.with_suffix(""))], capture_output=True, text=True)
        if build.returncode:
            raise AssertionError(build.stderr)
        return subprocess.check_output([str(path.with_suffix(""))], text=True)



class CompactZeroResourcesTest(unittest.TestCase):
    def test_actual_allocator_matches_host_budget(self):
        # Execute the actual ResourcePlan and all three actual Init bodies.
        # TPipe stub records aligned allocations; Duplicate checks its extent.
        prefix = r'''
#include <cassert>
#include <cstdint>
#include <iostream>
#include <type_traits>
#include "key10_current_zero_plan.h"
#define CONFIG_KEY10_CURRENT_ZERO 1
#define __aicore__
#define __gm__
using half=uint16_t; struct bfloat16_t{}; using GM_ADDR=void*;
constexpr uint32_t UB_ALIGN_BYTES=32,VECTOR_ALIGN_BYTES=256;
constexpr uint32_t INT32_MAX_REPEAT_ELEMENTS=64,MAX_BINARY_REPEAT_STRIDE_BLOCKS=255;
constexpr uint32_t INNER_RUN_SCALAR=0,INNER_RUN_CONTIGUOUS=1;
constexpr uint32_t INT32_CROSS_OUTER_OUTPUT_GROUP=1,CROSS_OUTER_MAX_BATCHES_PER_PERIOD=3;
constexpr bool USE_INT32_UB_BROADCAST=true,USE_INT32_MAX_EQ=true;
uint64_t AlignUp(uint64_t x,uint64_t a){return (x+a-1)/a*a;}
template<class T,class P> uint32_t CompactComputeAlignmentElements();
namespace AscendC {
enum class TPosition{VECCALC};
template<class T> struct LocalTensor{uint64_t bytes;};
template<TPosition P=TPosition::VECCALC> struct TBuf{
 uint64_t bytes=0;
 template<class T> LocalTensor<T> Get(){return {bytes};}
};
template<class T> struct GlobalTensor{void SetGlobalBuffer(T*,uint64_t){}};
template<class A,class B> using IsSameType=std::is_same<A,B>;
struct TPipe{
 uint64_t bytes=0;
 template<class B> void InitBuffer(B&b,uint32_t n){b.bytes=AlignUp(n,32);bytes+=b.bytes;}
 template<class B> void InitBuffer(B&b,uint32_t depth,uint32_t n){
   b.bytes=AlignUp(n,32);bytes+=depth*b.bytes;
 }
};
template<class T> void Duplicate(LocalTensor<T> t,T,uint32_t n){assert(n*sizeof(T)<=t.bytes);}
}
template<class T> struct ComparePolicy{
 static constexpr bool USE_EXACT_INT32_VECTOR=true,NEED_CAST=false;
 static constexpr bool USE_COMPARE_SCALAR=false,USE_CAST_COMPARE_SCALAR=false;
};
'''
        enums = "\n".join(definition(SOURCE, "enum class " + name) + ";" for name in
                          ("OperandSide", "MetadataKind", "PipelineKind", "MainloopKind"))
        policy = r'''
struct Key10Policy {
 static constexpr auto METADATA=MetadataKind::INNER_RUN, SIDE=OperandSide::SELF;
 static constexpr auto PIPELINE=PipelineKind::REUSED_SELF;
 static constexpr auto MAINLOOP=MainloopKind::SCALAR_BROADCAST;
 static constexpr bool IS_COMPACT_GATHER=false,IS_CROSS_OUTER_REUSE=false;
 static constexpr bool IS_CROSS_SCALAR_PERIOD=false,IS_RESIDENT_REUSE=false;
};
'''.replace("METADATA=MetadataKind::INNER_RUN, SIDE=OperandSide::SELF;",
            "METADATA=MetadataKind::INNER_RUN;\n static constexpr auto SIDE=OperandSide::SELF;")
        resource = definition(SOURCE, "struct ResourcePlan") + ";\n" + definition(
            SOURCE, "template <typename T, typename Policy>\n__aicore__ inline ResourcePlan BuildResourcePlan")
        input_init = definition(SOURCE[SOURCE.index("class InputTileIterator"):], "__aicore__ inline void Init(")
        output_init = definition(SOURCE[SOURCE.index("class OutputEpilogue"):], "__aicore__ inline void Init(")
        compute_init = definition(SOURCE[SOURCE.index("class CompareCompute"):], "__aicore__ inline void Init(")
        fields = SOURCE[SOURCE.index("    AscendC::TBuf<AscendC::TPosition::VECCALC> maskBuffer;"):]
        fields = fields.split("};", 1)[0]
        owners = r'''
struct Input {
 using T=int32_t;
 static constexpr uint32_t SelfQueueDepth=1,OtherQueueDepth=2;
 static constexpr bool PadSelfQueue=false,UseSeparateSelfPhaseSpacer=false;
 uint64_t selfElements,otherElements,tileElements;
 AscendC::GlobalTensor<T> selfGm,otherGm;
 AscendC::TBuf<> selfQueue,otherQueue,selfPhasePadding;
@@INPUT@@
};
struct Output {
 static constexpr bool AliasInt32Scratch=true;
 static constexpr uint32_t QueueDepth=1;
 uint32_t tileElements; AscendC::GlobalTensor<uint8_t> outputGm;
 AscendC::TBuf<> outputQueue;
@@OUTPUT@@
};
template<bool RepeatedInt32Zero> struct Compute {
 using Policy=ComparePolicy<int32_t>;using ComputeType=int32_t;
 static constexpr bool InPlaceInt32Max=false,AliasInt32ScratchToOutput=true,ReloadInt32SelectOne=false;
@@COMPUTE@@
@@FIELDS@@
};
'''.replace("@@INPUT@@", input_init).replace("@@OUTPUT@@", output_init).replace("@@COMPUTE@@", compute_init).replace("@@FIELDS@@", fields)
        checks = r'''
template<bool Compact> uint64_t Alloc(uint32_t tile,uint32_t rows){
 BroadcastTiling t{};t.tileElements=tile;t.batchRows=rows;t.selfRowStep=0;t.otherRowStep=tile;
 auto p=BuildResourcePlan<int32_t,Key10Policy>(t);
 assert(p.selfBatchRows==1 && p.otherBatchRows==rows && p.outputBatchRows==rows);
 assert(p.computeElements==tile*rows && p.materializedElements==0);
 AscendC::TPipe pipe;Input in;Output out;Compute<Compact> compute;
 in.Init(pipe,nullptr,nullptr,t,p);out.Init(pipe,nullptr,t,p);compute.Init(pipe,p.computeElements);
 return pipe.bytes;
}
int main(){
 uint32_t checked=0;
 for(uint32_t t=64;t<=1984;t+=64){
   BroadcastTiling x{};x.totalElements=100000000;x.segmentCount=1;
   x.selfMode=1;x.otherMode=1;x.runElements=t;x.tileElements=t;
   x.otherRowStep=t;x.batchRows=2;x.periodRows=10000;x.rowCount=400000;
   auto b=greater_current_zero::ChooseBatch(x,10,true,40,184*1024);
   assert(greater_current_zero::ResourceBytes(t,b)<=184*1024);
   assert(greater_current_zero::ResourceBytes(t,b+1)>184*1024);
   for(uint32_t rows=1;rows<=b;++rows){
     auto compact=Alloc<true>(t,rows),old=Alloc<false>(t,rows);
     assert(compact+32==greater_current_zero::ResourceBytes(t,rows));
     assert(old+256==compact+2*t*rows);++checked;
   }
   x.batchRows=b;x.periodRows=b+1;
   assert(greater_current_zero::ChooseBatch(x,10,true,40,184*1024)==b);
   for(auto budget:{0U,1024U,128U*1024}){
     x.batchRows=2;x.periodRows=10000;
     auto selected=greater_current_zero::ChooseBatch(x,10,true,40,budget);
     assert(selected==2 || greater_current_zero::ResourceBytes(t,selected)<=budget);
   }
 }
 std::cout<<checked<<" actual allocation plans matched the Host ledger\n";
}
'''
        print(cpp_run(prefix + enums + policy + resource + owners + checks), end="")
