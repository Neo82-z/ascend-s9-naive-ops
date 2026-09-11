"""Compile the real Host planner in OFF/ON modes; no timing emulation."""
import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

from physical_probe_support import ROOT, FLAGS, host_source, block


class DenseHalfCoresTest(unittest.TestCase):
    def test_actual_host_scope_partition_and_confirmed_proxies(self):
        header = (ROOT/'operators/greater/op_host/greater_tiling.h').read_text()
        fields = re.findall(r'uint(?:32|64)_t\s+(\w+)(\[\w+\])?;',
                            block(header, 'struct BroadcastTiling'))
        dump = []
        for name, array in fields:
            if array:
                dump.append(f'for(auto v:t.{name}) std::cout<<v<<",";')
            else:
                dump.append(f'std::cout<<t.{name}<<",";')
        body = r'''
void report(const char* label,const gert::Shape& a,const gert::Shape& b,
            ge::DataType dtype,uint32_t cores) {
 LayoutIR layout; LoweredPlan plan;
 assert(BuildLayoutIR(a,b,dtype,dtype,layout));
 assert(LowerLayout(layout,TargetInfo{cores,192*1024},plan));
 const auto& t=plan.tiling;
 if(plan.tilingKey==0 && t.totalElements) {
   assert(t.blockElements%32==0);
   uint64_t covered=0;
   for(uint32_t core=0;core<plan.blockDim;++core) {
     uint64_t start=uint64_t(core)*t.blockElements;
     assert(start==covered && start<t.totalElements);
     covered+=std::min(t.blockElements,t.totalElements-start);
   }
   assert(covered==t.totalElements);
 }
 std::cout<<label<<":"<<cores<<":"<<t.totalElements<<" "
          <<plan.tilingKey<<" "<<plan.blockDim<<" "<<t.tileElements<<" "
          <<t.blockElements<<" "<<t.batchRows<<" "<<t.periodRows<<" ";
 DUMP
 std::cout<<"\n";
}
int main() {
 for(uint32_t cores:{1U,3U,40U,48U}) {
   for(int64_t n:{4096LL,4097LL,1048575LL,1048576LL,1048577LL,
                  10485792LL,16777215LL,33554433LL}) {
     report("fp32",gert::Shape{{n}},gert::Shape{{n}},ge::DT_FLOAT,cores);
     for(auto dtype:{ge::DT_FLOAT16,ge::DT_BF16,ge::DT_INT8,ge::DT_INT32})
       report(("dtype"+std::to_string(dtype)).c_str(),gert::Shape{{n}},gert::Shape{{n}},dtype,cores);
   }
   report("scalar",gert::Shape{{1}},gert::Shape{{10485792}},ge::DT_FLOAT,cores);
   report("broadcast",gert::Shape{{512,1,1024}},gert::Shape{{1,32,1024}},ge::DT_FLOAT,cores);
 }
 // Both satisfy the updated Case2 constraints, but they are NOT recovered
 // hidden shapes. The first lies at B=7; the second covers a longer period.
 report("case2-b7",gert::Shape{{800,1,1792}},gert::Shape{{800,30,1792}},ge::DT_INT32,40);
 report("case2-b12",gert::Shape{{800,1,1024}},gert::Shape{{800,49,1024}},ge::DT_INT32,40);
}
'''.replace('DUMP', '\n'.join(dump))
        records = []
        with tempfile.TemporaryDirectory() as directory:
            for enabled in (0, 1):
                cpp = Path(directory)/f'host-{enabled}.cpp'
                cpp.write_text(host_source()+body)
                exe = cpp.with_suffix('')
                subprocess.run(['c++','-std=c++14','-O1','-fsanitize=address,undefined',
                    '-I',str(ROOT/'operators/greater/op_host'),
                    *(f'-D{k}={v}' for k,v in FLAGS.items()),
                    f'-DCONFIG_FP32_DENSE_HALF_CORES={enabled}',str(cpp),'-o',str(exe)],
                    check=True,capture_output=True,text=True)
                output=subprocess.check_output([str(exe)],text=True)
                records.append(dict(line.split(' ',1) for line in output.splitlines()))
        self.assertEqual(records[0].keys(),records[1].keys())
        changes=[]
        for identity,a in records[0].items():
            b=records[1][identity]
            label,cores,n=identity.split(':');cores=int(cores);n=int(n)
            av,bv=a.split(),b.split()
            eligible=label=='fp32' and n>=1048576 and cores>1
            if not eligible:
                self.assertEqual(a,b,identity)
            else:
                self.assertEqual((av[0],bv[0]),('0','0'))
                self.assertEqual((av[2],bv[2]),('4096','4096'))
                self.assertEqual(int(bv[1]),max(cores//2,1))
                # Compare every serialized tiling field except blockElements.
                old,new=av[6].split(','),bv[6].split(',')
                block_index=[name for name,_ in fields].index('blockElements')
                old[block_index]=new[block_index]
                self.assertEqual(old,new,identity)
                changes.append(identity)
            if label.startswith('case2-'):
                self.assertEqual(av[0:2],['10','40'])
                batch,period=int(av[4]),int(av[5])
                self.assertGreaterEqual(batch,7)
                self.assertGreater(period,4*batch)
                print(identity,'key/batch/period=',av[0],batch,period)
        self.assertEqual(len(changes),15)
        print(f'Host plans={len(records[0])}; changed plans={len(changes)}')

    def test_source_and_recipe_keep_all_device_objects_unchanged(self):
        recipe=json.loads((ROOT/'operators/greater/tests/optimization-round.json').read_text())
        self.assertEqual(recipe['variants']['half-cores']['allowed_object_changes'],[])
        kernel_cmake=(ROOT/'operators/greater/op_kernel/CMakeLists.txt').read_text()
        self.assertNotIn('HALF_CORES',kernel_cmake)
        # The kernel is exactly the already-built physical-probe OFF source.
        old=subprocess.check_output(['git','show','aa5ba84:operators/greater/op_kernel/greater.cpp'],cwd=ROOT)
        from compact_zero_support import tokens
        self.assertEqual(tokens(old.decode()),tokens((ROOT/'operators/greater/op_kernel/greater.cpp').read_text()))


if __name__=='__main__':unittest.main()
