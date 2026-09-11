"""Build identity and release configuration gates for the local candidate."""
import copy
import json
from pathlib import Path
import runpy
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[3]
OP=Path(__file__).resolve().parents[1].name
PATH=ROOT/f'operators/{OP}/tests/compact-zero-round.json'
RECIPE=json.loads(PATH.read_text())

class CompactZeroRecipeTest(unittest.TestCase):
    def configure(self, flags):
        with tempfile.TemporaryDirectory() as directory:
            return subprocess.run(['cmake','-S',str(ROOT),'-B',directory,
                '-DASCEND_S9_METADATA_ONLY=ON',f'-DASCEND_S9_OPERATOR={OP}',
                *(f'-D{k}={v}' for k,v in flags.items())],capture_output=True,text=True)

    def test_off_on_metadata_and_conflict_rejection(self):
        for name,variant in RECIPE['variants'].items():
            flags={**RECIPE['common_flags'],**variant['flags']}
            result=self.configure(flags)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            self.assertNotIn('Manually-specified variables were not used',result.stderr)
        on={**RECIPE['common_flags'],**RECIPE['variants'][RECIPE['main_variants'][1]]['flags']}
        if OP=='greater':
            changes=[{'ASCEND_S9_GREATER_PHYSICAL_PROBE':'3'},
                     {'ASCEND_S9_GREATER_FP32_DENSE_L2_BYPASS_MASK':'0'},
                     {'ASCEND_S9_GREATER_FP32_DENSE_TILE_ELEMENTS':'8192'}]
        else:
            changes=[{'ASCEND_S9_TRANSPOSE_KEY4_SLAB_PROBE':'ON'},
                     {'ASCEND_S9_TRANSPOSE_ROUTE_PROBE_MASK':'16'},
                     {'ASCEND_S9_TRANSPOSE_GENERAL_RECTANGLES':'OFF'}]
        for change in changes:
            result=self.configure({**on,**change})
            self.assertNotEqual(result.returncode,0,change)

    def test_explicit_recipe_plans_only_off_and_candidate_and_never_emits_zip(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'absent'
            command=['python3',str(ROOT/'scripts/build-physical-probes.py'),
                     '--operator',OP,'--recipe',str(PATH),'--output-root',str(output)]
            result=subprocess.run(command,check=True,capture_output=True,text=True)
            plan=json.loads(result.stdout)
            self.assertEqual([v['variant'] for v in plan['variants']],RECIPE['main_variants'])
            self.assertFalse(output.exists())
            for item in plan['variants']:
                for flag,value in item['flags'].items():
                    if 'PROBE' in flag and 'MIN_ELEMENTS' not in flag:
                        self.assertIn(value,('0','OFF'))
            bad=copy.deepcopy(RECIPE)
            probe=('ASCEND_S9_GREATER_PHYSICAL_PROBE' if OP=='greater'
                   else 'ASCEND_S9_TRANSPOSE_KEY4_SLAB_PROBE')
            bad['common_flags'][probe]='1' if OP=='greater' else 'ON'
            path=Path(directory)/'bad.json';path.write_text(json.dumps(bad))
            command[command.index('--recipe')+1]=str(path)
            result=subprocess.run(command,capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('diagnostic repetition',result.stderr)

    def test_object_and_host_library_audits(self):
        audit=runpy.run_path(str(ROOT/'scripts/build-physical-probes.py'))['audit']
        off={'objects':{'float32':'a','int32':'b'},'host_libraries':{'host.so':'same'}}
        candidate=copy.deepcopy(off);name=RECIPE['main_variants'][1]
        audit(candidate,off,RECIPE,name)
        if OP=='greater':
            candidate['objects']['float32']='changed'
        else:
            candidate['host_libraries']['host.so']='changed'
        with self.assertRaises(RuntimeError):audit(candidate,off,RECIPE,name)


class CompactZeroPairAuditTest(unittest.TestCase):
    def test_exact_pairs_reject_missing_or_changed_binaries(self):
        pair=runpy.run_path(str(ROOT/'scripts/build-physical-probes.py'))['audit_pairs']
        libs={'op_api/lib/libcust_opapi.so':'api',
              'op_proto/lib/linux/aarch64/libcust_opsproto_rt2.0.so':'proto',
              'tiling.so':'host'}
        records={'off':{'objects':{'int32':'gold','float32':'fixed-f32'},'host_libraries':libs},
                 'fixed':{'objects':{'int32':'compact','float32':'fixed-f32'},'host_libraries':dict(libs)},
                 'rebatch':{'objects':{'int32':'compact','float32':'fixed-f32'},'host_libraries':{**libs,'tiling.so':'rebatch-host'}}}
        self.assertTrue(pair(records,RECIPE))
        for target in ('objects','host_libraries'):
            wrong=copy.deepcopy(records)
            if target=='objects':wrong['rebatch'][target]['int32']='different'
            else:wrong['fixed'][target]['tiling.so']='different'
            with self.assertRaises(RuntimeError):pair(wrong,RECIPE)
        with self.assertRaises(RuntimeError):pair({'off':records['off']},RECIPE)
        wrong=copy.deepcopy(records);wrong['rebatch']['host_libraries']['op_api/lib/libcust_opapi.so']='wrong'
        with self.assertRaises(RuntimeError):pair(wrong,RECIPE)

    def test_device_validation_is_dry_by_default(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'must-not-exist'
            p=subprocess.run(['python3',str(ROOT/'scripts/validate-greater-compact-zero.py'),
                '--build-root',str(Path(directory)/'missing-builds'),
                '--extension-dir',str(Path(directory)/'missing-bridge'),
                '--wrapper-identity',str(Path(directory)/'missing-identity'),
                '--output-root',str(output)],capture_output=True,text=True,check=True)
            plan=json.loads(p.stdout)
            self.assertEqual(plan['performance_applications'],16)
            self.assertEqual(plan['order'],['golden','off','fixed','rebatch','rebatch','fixed','off','golden'])
            self.assertFalse(output.exists())

if __name__=='__main__':unittest.main()
