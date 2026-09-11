"""Validate the combined recipe without adding device workloads."""
import json
import subprocess
import tempfile
import unittest

from physical_probe_support import ROOT, compile_cpp
from case2_probe_support import RECIPE, host_body


class Case2ProbeRoundTest(unittest.TestCase):
    def test_actual_host_and_each_independent_predicate(self):
        for name in RECIPE['main_variants'][1:]:
            flags = {**RECIPE['common_flags'], **RECIPE['variants'][name]['flags']}
            with self.subTest(probe=name), tempfile.TemporaryDirectory() as d:
                try:
                    binary = compile_cpp(d, host_body(name),
                        mode=int(flags['ASCEND_S9_GREATER_PHYSICAL_PROBE']),
                        max_value=int(flags['ASCEND_S9_GREATER_PHYSICAL_PROBE_MAX_VALUE']),
                        threshold=int(flags['ASCEND_S9_GREATER_PHYSICAL_PROBE_MIN_ELEMENTS']))
                    result = subprocess.run([str(binary)], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
                except subprocess.CalledProcessError as error:
                    self.fail(error.stdout+error.stderr)

    def test_golden_flags_exact_thresholds_and_minimal_controls(self):
        original = json.loads((ROOT/'operators/greater/tests/row-layout-probe-round.json').read_text())
        self.assertEqual(RECIPE['common_flags'], original['common_flags'])
        self.assertEqual(RECIPE['golden_zip_sha256'], original['golden_zip_sha256'])
        expected = {'t768':('5','ASCEND_S9_GREATER_PHYSICAL_PROBE_MAX_VALUE','768'),
                    'p64':('6','ASCEND_S9_GREATER_PHYSICAL_PROBE_MAX_VALUE','64'),
                    'n64m':('7','ASCEND_S9_GREATER_PHYSICAL_PROBE_MIN_ELEMENTS','67108864')}
        for name,(mode,parameter,bound) in expected.items():
            self.assertEqual(RECIPE['variants'][name]['flags'],
                {'ASCEND_S9_GREATER_PHYSICAL_PROBE':mode,parameter:bound})
        performance_cases = {case for pair in RECIPE['signals'].values() for case in pair.values()}
        self.assertEqual(len(performance_cases),3)
        for probe,pair in RECIPE['signals'].items():
            self.assertIn(probe,RECIPE['expected_probe_hits'][pair['positive']])
            self.assertNotIn(probe,RECIPE['expected_probe_hits'][pair['negative']])
            self.assertTrue(set(pair.values()) <= set(RECIPE['variants'][probe]['controls']))
        for name,variant in RECIPE['variants'].items():
            flags = {**RECIPE['common_flags'], **variant['flags']}
            with self.subTest(probe=name), tempfile.TemporaryDirectory() as d:
                result = subprocess.run(['cmake','-S',str(ROOT),'-B',d,
                    '-DASCEND_S9_METADATA_ONLY=ON',
                    *(f'-D{k}={v}' for k,v in flags.items())],capture_output=True,text=True)
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
                self.assertNotIn('Manually-specified variables were not used',result.stderr)


if __name__ == '__main__':
    unittest.main()
