"""Real lowering, exact field scope, C++14 Host, and input/output address checks."""
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from physical_probe_support import ROOT, FLAGS, block, host_source
from compact_zero_support import BASE, tokens

spec=importlib.util.spec_from_file_location('zero_report',ROOT/'scripts/report-greater-compact-zero.py')
REPORT=importlib.util.module_from_spec(spec);spec.loader.exec_module(REPORT)


class CompactZeroPlanTest(unittest.TestCase):
    def test_off_identity_and_same_fixed_rebatch_kernel(self):
        source=(ROOT/'operators/greater/op_kernel/greater.cpp').read_text()
        old=subprocess.check_output(['git','show',BASE+':operators/greater/op_kernel/greater.cpp'],cwd=ROOT,text=True)
        self.assertEqual(tokens(source),tokens(old))
        self.assertEqual(tokens(source,1),tokens(source,2))
        self.assertNotEqual(tokens(source,0),tokens(source,1))
        self.assertEqual(tokens(host_source(),0),tokens(host_source(),1))
        old_host=subprocess.check_output(['git','show',BASE+':operators/greater/op_host/greater.cpp'],cwd=ROOT,text=True)
        old_host=old_host[old_host.index('#ifndef CONFIG_CORE_CAP'):old_host.index('void EmitPlan(')]
        old_host=old_host.replace(block(old_host,'TargetInfo GetTargetInfo('),'')
        old_adapter=host_source().split('#ifndef CONFIG_CORE_CAP',1)[0]+old_host+'\n} // original anonymous namespace\n'
        self.assertEqual(tokens(host_source(),0),tokens(old_adapter,0))
        # The Host, including the new header, must build as strict C++14.
        with tempfile.TemporaryDirectory() as tmp:
            cpp=Path(tmp)/'host.cpp';cpp.write_text(host_source()+'\nint main(){return 0;}\n')
            p=subprocess.run(['c++','-std=c++14','-pedantic-errors','-O1',
                '-I',str(ROOT/'operators/greater/op_host'),*(f'-D{k}={v}' for k,v in FLAGS.items()),
                '-DCONFIG_KEY10_CURRENT_ZERO=2',str(cpp),'-o',str(cpp.with_suffix(''))],capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stderr)

    def test_real_host_scope_and_address_coverage(self):
        cases=json.loads(REPORT.RECIPE.read_text())['cases']
        # Local only. A small envelope catches partition and dtype changes;
        # this is not an NPU performance sweep.
        for r in (64,256,1000,1024,1792,1984,2048,4096):
            for p in (4,29,30,49,301):
                name=f'r{r}-p{p}'
                cases[name]={'dtype':'int32','self_shape':[43,1,r],'other_shape':[43,p,r]}
        for dtype in ('float16','bfloat16','float32','int8'):
            for r in (64,1000,1792):
                cases[f'{dtype}-r{r}']={'dtype':dtype,'self_shape':[43,1,r],'other_shape':[43,49,r]}
        cases['empty']={'dtype':'int32','self_shape':[0,1,1024],'other_shape':[0,49,1024]}
        cases['scalar']={'dtype':'int32','self_shape':[],'other_shape':[]}
        reports={mode:REPORT.report(cases,mode)['plans'] for mode in REPORT.MODES}
        self.assertEqual(reports['off'],reports['fixed'])
        changes=0
        changing={'batchRows','compactUbBytes','batchCalls'}
        for a,b in zip(reports['off'],reports['rebatch']):
            self.assertEqual({k:v for k,v in a.items() if k not in changing},
                             {k:v for k,v in b.items() if k not in changing},a['case'])
            if a['batchRows']!=b['batchRows']:
                changes+=1;self.assertTrue(a['eligible'])
                self.assertGreater(b['batchRows'],a['batchRows'])
                self.assertLess(b['batchRows'],b['periodRows'])
                self.assertLessEqual(b['compactUbBytes'],184*1024)
                self.assertLessEqual(b['batchCalls'],a['batchCalls'])
            if a['case'] in ('case2-b7','case2-b12'):
                self.assertGreaterEqual(a['batchRows'],7)
                self.assertGreater(a['periodRows'],4*a['batchRows'])
                self.assertEqual(a['batchCalls'],4000)
                self.assertEqual(b['batchCalls'],3200)
        self.assertGreater(changes,10)
        # One-/few-core partitions, empty/small targets, and alternate platform
        # capacities exercise admission without changing the actual B4 recipe.
        reduced={k:cases[k] for k in ('cut-tail','single-tail','full-period','key11','empty')}
        for cores,ub in ((1,192*1024),(3,192*1024),(48,192*1024),(40,128*1024)):
            for mode in REPORT.MODES:REPORT.report(reduced,mode,cores,ub)
        print(f'{len(cases)} real Host/iterator plans x3; {changes} rebatches; address checks passed')
