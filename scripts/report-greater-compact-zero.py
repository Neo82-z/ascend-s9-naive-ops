#!/usr/bin/env python3
"""Execute real Host lowering and row iterator on CPU; never estimates NPU time."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'operators/greater/tests'))
from physical_probe_support import FLAGS, block, host_source

MODES = {'off': 0, 'fixed': 1, 'rebatch': 2}
DTYPES = {'int32': 'DT_INT32', 'float32': 'DT_FLOAT', 'float16': 'DT_FLOAT16',
          'bfloat16': 'DT_BF16', 'int8': 'DT_INT8'}
RECIPE = ROOT / 'operators/greater/tests/compact-zero-round.json'

CENSUS = r'''
namespace coverage {
enum class OperandSide { SELF, OTHER };
constexpr uint32_t INNER_RUN_CONTIGUOUS=1;
unsigned coreIndex=0,coreCount=40;
namespace AscendC {
unsigned GetBlockIdx(){return coreIndex;}
unsigned GetBlockNum(){return coreCount;}
}
#define __aicore__
@@ITERATOR@@
#undef __aicore__
struct Counts {uint64_t chunks=0,batches=0,outputs=0;};
uint64_t Offset(uint64_t out,const BroadcastTiling&t,const uint64_t* strides){
 uint64_t offset=0;
 for(uint32_t d=t.rank;d>0;--d){
   auto coord=out%t.outputShape[d-1];out/=t.outputShape[d-1];
   offset+=coord*strides[d-1];
 }
 return offset;
}
Counts Census(const BroadcastTiling&t,uint64_t key,unsigned blocks){
 Counts c{};
 // Full-period uses another executor. Its Host payload is compared, and it
 // has a dedicated device correctness case; do not pretend to trace it here.
 if(key!=10 || t.batchRows==t.periodRows)return c;
 BroadcastMetadata b;b.Load(t);InnerRunMetadata m;m.Load(t);coreCount=blocks;
 uint64_t covered=0;
 for(coreIndex=0;coreIndex<blocks;++coreIndex){
  InnerRunWorkIterator it;it.Init(b,m);InnerRunPeriodWork w{};
  while(it.Next(b,m,w)){
   assert(w.outputOffset==covered); // No missing or overlapping core/chunk rows.
   covered+=w.rowCount*t.runElements;++c.chunks;
   for(uint32_t segment=0;segment<t.segmentCount;++segment){
    uint64_t col=uint64_t(segment)*t.tileElements;
    auto valid=std::min(t.runElements-col,uint64_t(t.tileElements));
    for(uint64_t done=0;done<w.rowCount;){
     auto rows=std::min(w.rowCount-done,uint64_t(t.batchRows));
     assert(rows>0 && rows<=65535);++c.batches;c.outputs+=rows*valid;
     // First/last byte of each logical row against an independent ND decode.
     for(uint64_t row=done;row<done+rows;++row){
      uint64_t out=w.outputOffset+row*t.runElements+col;
      uint64_t a=w.selfBase+row*t.selfRowStep+col;
      uint64_t z=w.otherBase+row*t.otherRowStep+col;
      assert(out+valid<=t.totalElements && a+valid<=t.selfElements && z+valid<=t.otherElements);
      assert(a==Offset(out,t,t.selfStride) && z==Offset(out,t,t.otherStride));
      assert(a+valid-1==Offset(out+valid-1,t,t.selfStride));
      assert(z+valid-1==Offset(out+valid-1,t,t.otherStride));
     }
     done+=rows;
    }
   }
  }
 }
 assert(covered==t.totalElements && c.outputs==t.totalElements);
 return c;
}
}
'''


def report(cases=None, mode='off', aiv=40, ub_bytes=192*1024):
    if cases is None:
        cases=json.loads(RECIPE.read_text())['cases']
    if mode not in MODES or not 1<=aiv<=256 or ub_bytes<=0:
        raise ValueError('invalid mode/platform')
    source=(ROOT/'operators/greater/op_kernel/greater.cpp').read_text()
    names=('BroadcastMetadata','InnerRunMetadata','InnerRunPeriodWork',
           'InnerRunBroadcastCursor','InnerRunWorkIterator')
    census=CENSUS.replace('@@ITERATOR@@','\n'.join(block(source,'struct '+n)+';' for n in names))
    header=(ROOT/'operators/greater/op_host/greater_tiling.h').read_text()
    fields=re.findall(r'uint(?:32|64)_t\s+(\w+)(\[\w+\])?;',block(header,'struct BroadcastTiling'))
    dump=[]
    for name,array in fields:
        dump.append('std::cout<<'+json.dumps(',"'+name+'":')+';')
        if array:
            dump.append(f'std::cout<<"[";for(unsigned i=0;i<MAX_BROADCAST_DIMS;++i){{if(i)std::cout<<",";std::cout<<t.{name}[i];}}std::cout<<"]";')
        else: dump.append(f'std::cout<<t.{name};')
    body=r'''
void Print(const char* label,const gert::Shape&a,const gert::Shape&b,ge::DataType dtype){
 LayoutIR layout{};LoweredPlan plan{};
 assert(BuildLayoutIR(a,b,dtype,dtype,layout));
 assert(LowerLayout(layout,TargetInfo{@@AIV@@,@@UB@@},plan));
 const auto&t=plan.tiling;auto c=coverage::Census(t,plan.tilingKey,plan.blockDim);
 std::cout<<"{\"case\":\""<<label<<"\",\"key\":"<<plan.tilingKey<<",\"blockDim\":"<<plan.blockDim;
 @@DUMP@@
 bool eligible=greater_current_zero::IsEligible(t,plan.tilingKey,dtype==ge::DT_INT32);
 std::cout<<",\"eligible\":"<<eligible<<",\"compactUbBytes\":"<<(eligible?greater_current_zero::ResourceBytes(t.tileElements,t.batchRows):0)
 <<",\"batchCalls\":"<<c.batches<<",\"iteratorChunks\":"<<c.chunks<<",\"visitedElements\":"<<c.outputs<<"}\n";
}
int main(){
@@CASES@@
}
'''
    calls=[]
    for name,c in cases.items():
        if not re.fullmatch(r'[A-Za-z0-9_-]+',name):raise ValueError('unsafe case label')
        args=[json.dumps(name)]
        for shape in (c['self_shape'],c['other_shape']):
            if any(not isinstance(n,int) or n<0 for n in shape):raise ValueError('invalid shape')
            args.append('gert::Shape{{'+','.join(map(str,shape))+'}}')
        args.append('ge::'+DTYPES[c['dtype']]);calls.append('Print('+','.join(args)+');')
    for k,v in {'AIV':str(aiv),'UB':str(ub_bytes),'DUMP':'\n'.join(dump),'CASES':'\n'.join(calls)}.items():
        body=body.replace('@@'+k+'@@',v)
    cppbody=host_source()+'\n#include "key10_current_zero_plan.h"\n'+census+body
    with tempfile.TemporaryDirectory(prefix='compact-zero-host-') as tmp:
        cpp=Path(tmp)/'host.cpp';exe=cpp.with_suffix('');cpp.write_text(cppbody)
        command=['c++','-std=c++17','-O1','-fsanitize=address,undefined',
            '-I',str(ROOT/'operators/greater/op_host'),*(f'-D{k}={v}' for k,v in FLAGS.items()),
            f'-DCONFIG_KEY10_CURRENT_ZERO={MODES[mode]}','-DCONFIG_FP32_DENSE_HALF_CORES=0',str(cpp),'-o',str(exe)]
        p=subprocess.run(command,capture_output=True,text=True)
        if p.returncode:raise RuntimeError(p.stderr)
        output=subprocess.check_output([str(exe)],text=True)
    return {'mode':mode,'evidence_kind':'CPU real Host/iterator; no NPU validation',
            'target':{'aiv':aiv,'ub_bytes':ub_bytes},
            'kernel_sha256':hashlib.sha256(source.encode()).hexdigest(),
            'generated_source_sha256':hashlib.sha256(cppbody.encode()).hexdigest(),
            'plans':[json.loads(line) for line in output.splitlines()]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path);p.add_argument('--mode',choices=MODES)
    args=p.parse_args()
    data={mode:report(mode=mode) for mode in ([args.mode] if args.mode else MODES)}
    text=json.dumps(data,indent=2)+'\n'
    if args.output:args.output.write_text(text)
    else:print(text,end='')

if __name__=='__main__':main()
