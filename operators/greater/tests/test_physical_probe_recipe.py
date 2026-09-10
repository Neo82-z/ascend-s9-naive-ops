"""Check the build recipes and diagnostic configuration gates without CANN."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[3]
OP=Path(__file__).resolve().parents[1].name
RECIPE=json.loads((ROOT/f'operators/{OP}/tests/physical-probes.json').read_text())


class PhysicalRecipeTest(unittest.TestCase):
    def configure(self, changes):
        flags={**RECIPE['common_flags'],**changes}
        with tempfile.TemporaryDirectory() as directory:
            return subprocess.run(['cmake','-S',str(ROOT),'-B',directory,
                '-DASCEND_S9_METADATA_ONLY=ON',f'-DASCEND_S9_OPERATOR={OP}',
                *(f'-D{k}={v}' for k,v in flags.items())],capture_output=True,text=True)

    def test_every_prebuilt_variant_configures(self):
        for name,variant in RECIPE['variants'].items():
            with self.subTest(variant=name):
                r=self.configure(variant['flags'])
                self.assertEqual(r.returncode,0,r.stdout+r.stderr)
                self.assertNotIn('Manually-specified variables were not used',r.stderr)
                for case in variant['controls']:self.assertIn(case,RECIPE['cases'])
        self.assertEqual(RECIPE['main_variants'][0],'off')

    def test_conflicting_or_invalid_probes_are_rejected(self):
        if OP=='greater':
            key='ASCEND_S9_GREATER_PHYSICAL_PROBE'
            bad=[{key:'10'},{key:'-1'},
                 {key:'1','ASCEND_S9_GREATER_INT32_ROUTE_PROBE_MASK':'1024'},
                 {key:'1','ASCEND_S9_GREATER_KEY10_BATCH_PHASE':'ON'},
                 {key:'3','ASCEND_S9_GREATER_PHYSICAL_PROBE_MIN_ELEMENTS':'0'},
                 {key:'3','ASCEND_S9_GREATER_PHYSICAL_PROBE_MIN_ELEMENTS':'2147483648'}]
        else:
            key='ASCEND_S9_TRANSPOSE_KEY4_SLAB_PROBE'
            bad=[{key:'ON','ASCEND_S9_TRANSPOSE_ROUTE_PROBE_MASK':'16'},
                 {key:'ON','ASCEND_S9_TRANSPOSE_GENERAL_RECTANGLES':'OFF'}]
        for flags in bad:
            with self.subTest(flags=flags):
                self.assertNotEqual(self.configure(flags).returncode,0)

    def test_dry_run_builds_no_artifact_and_keeps_explicit_flags(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'uncreated'
            r=subprocess.run(['python3',str(ROOT/'scripts/build-physical-probes.py'),
                '--operator',OP,'--output-root',str(output)],capture_output=True,text=True,check=True)
            plan=json.loads(r.stdout)
            self.assertFalse(output.exists())
            self.assertEqual(len(plan['variants']),len(RECIPE['variants']))
            for item in plan['variants']:
                self.assertEqual(item['flags'],{**RECIPE['common_flags'],**RECIPE['variants'][item['variant']]['flags']})

    def test_tile_probe_recipe_keeps_golden_host_and_rejects_rebatch(self):
        recipe=json.loads((ROOT/'operators/greater/tests/tile-probe-round.json').read_text())
        for name,v in recipe['variants'].items():
            flags={**recipe['common_flags'],**v['flags']}
            result=self.configure(flags)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            self.assertEqual(flags['ASCEND_S9_GREATER_KEY10_CURRENT_ZERO'],'OFF')
            self.assertEqual(flags['ASCEND_S9_GREATER_INNER_RUN_CORE_CAP'],'0')
        flags={**recipe['common_flags'],**recipe['variants']['t1k']['flags'],
               'ASCEND_S9_GREATER_KEY10_CURRENT_ZERO':'REBATCH'}
        self.assertNotEqual(self.configure(flags).returncode,0)
        self.assertTrue(recipe['require_same_host_libraries'])



    def test_profile_aggregation_rejects_wrong_order_and_discards_warmup(self):
        import csv
        import runpy
        scope=runpy.run_path(str(ROOT/'scripts/check-physical-probe-device.py'))
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory);(output/'profile').mkdir()
            path=output/'profile/op_summary_test.csv'
            rows=[]
            for i in range(30):
                for j in (0,1):
                    rows.append({'Task Start Time(us)':str(2*i+j),
                        'OP Type':'Mul' if j==0 else OP.title(),
                        'Task Duration(us)':str(1 if j==0 else (999 if i<10 else i+10)),
                        'Block Dim':'40'})
            def write():
                with path.open('w') as f:
                    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(reversed(rows))
            write();scope['summarize'](output,['sample'],OP)
            record=json.loads((output/'performance.json').read_text())[0]
            self.assertEqual(record['median_us'],29.5)
            self.assertEqual(len(record['all_30_us']),30)
            rows[0]['OP Type']='Cast';write()
            with self.assertRaises(RuntimeError):scope['summarize'](output,['sample'],OP)

    def test_object_audit_rejects_unrelated_dtype_changes(self):
        import runpy
        audit=runpy.run_path(str(ROOT/'scripts/build-physical-probes.py'))['audit']
        recipe={'variants':{'probe':{'allowed_object_changes':['int32']}}}
        off={'objects':{'int32':'old','float32':'same'}}
        audit({'objects':{'int32':'new','float32':'same'}},off,recipe,'probe')
        with self.assertRaises(RuntimeError):
            audit({'objects':{'int32':'new','float32':'changed'}},off,recipe,'probe')

if __name__=='__main__':unittest.main()
