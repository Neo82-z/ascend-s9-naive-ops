"""Check row-layout coverage with the real Host and actual Device predicate."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from physical_probe_support import ROOT, compile_cpp

RECIPE = json.loads(Path(__file__).with_name('row-layout-probe-round.json').read_text())


def host_body():
    statements = []
    for label, case in RECIPE['cases'].items():
        a = ','.join(map(str, case['self_shape']))
        b = ','.join(map(str, case['other_shape']))
        dtype = 'DT_INT32' if case['dtype'] == 'int32' else 'DT_FLOAT'
        typename = 'int32_t' if case['dtype'] == 'int32' else 'float'
        key = case['expected_key']
        checks = ''
        for field, expected in [('tileElements', 'expected_tile_elements'),
                                ('runElements', 'expected_run_elements'),
                                ('periodRows', 'expected_period_rows'),
                                ('totalElements', 'expected_total_elements')]:
            if expected in case:
                checks += f'assert(t.{field}=={case[expected]}ULL);\n'
        if key == 10:
            checks += f'assert(t.batchRows=={case["expected_batch_rows"]["off"]});\n'
            checks += 'assert(t.segmentCount==1 && t.otherRowStep==t.runElements);\n'
            checks += 'assert(t.runElements>0 && t.runElements<=t.tileElements);\n'
            # Both layouts must give identical answers to the old probes.
            checks += 'assert(t.tileElements>512 && t.tileElements<=1024);\n'
            checks += 'assert(t.batchRows>6 && t.periodRows>4*t.batchRows);\n'
            checks += 'assert(t.periodRows<=128 && t.totalElements>=33554432);\n'
        eq = label == RECIPE['signals']['roweq']['positive']
        pad = label == RECIPE['signals']['rowpad']['positive']
        statements.append(f'''
{{
 LayoutIR layout{{}}; LoweredPlan plan{{}};
 assert(BuildLayoutIR(gert::Shape{{{{{a}}}}},gert::Shape{{{{{b}}}}},
                     ge::{dtype},ge::{dtype},layout));
 assert(LowerLayout(layout,TargetInfo{{40,192*1024}},plan));
 assert(plan.tilingKey=={key} && plan.blockDim==40);
 const auto&t=plan.tiling;
 {checks}
 constexpr bool expected[]={{ {str(eq).lower()}, {str(pad).lower()} }};
 bool hit=PhysicalProbeMatches<static_cast<BroadcastKey>({key}),{typename}>(t);
 assert(hit==expected[CONFIG_GREATER_PHYSICAL_PROBE-8]);
 std::cout<<"{label},"<<plan.tilingKey<<","<<t.tileElements<<","<<t.runElements
          <<","<<t.otherRowStep<<","<<t.segmentCount<<","<<t.periodRows
          <<","<<t.batchRows<<","<<t.totalElements<<","<<plan.blockDim
          <<","<<hit<<"\\n";
}}
''')
    return 'int main(){\n' + '\n'.join(statements) + '\n}\n'


class RowLayoutProbeTest(unittest.TestCase):
    def execute(self, mode, body):
        with tempfile.TemporaryDirectory() as d:
            try:
                binary = compile_cpp(d, body, mode=mode)
                result = subprocess.run([str(binary)], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            except subprocess.CalledProcessError as error:
                self.fail(error.stdout + error.stderr)

    def test_complement_boundaries_and_dtype_key_isolation(self):
        body = r'''
int main() {
 constexpr auto K=BroadcastKey::INNER_RUN_REUSED_SELF_PIPELINE;
 BroadcastTiling t{};
 t.totalElements=1; t.segmentCount=1;
 // Exercise every possible padding size in one 64-element aligned tile.
 for (uint32_t tile : {64U,1024U,2048U,4294967232U}) {
  t.tileElements=tile;
  for (uint64_t run=static_cast<uint64_t>(tile)-63;run<=tile;++run) {
   t.runElements=run;
   bool hit=PhysicalProbeMatches<K,int32_t>(t);
   assert(hit==(CONFIG_GREATER_PHYSICAL_PROBE==8 ? run==tile : run<tile));
   assert(!(PhysicalProbeMatches<K,float>(t)));
   assert(!(PhysicalProbeMatches<K,int8_t>(t)));
   assert(!(PhysicalProbeMatches<BroadcastKey::CONTIGUOUS,int32_t>(t)));
   assert(!(PhysicalProbeMatches<BroadcastKey::INNER_RUN_REUSED_OTHER_PIPELINE,int32_t>(t)));
  }
 }
 // Invalid/empty metadata must never become a padded-layout positive.
 t.runElements=UINT64_MAX;
 assert(!(PhysicalProbeMatches<K,int32_t>(t)));
 t.runElements=0;
 assert(!(PhysicalProbeMatches<K,int32_t>(t)));
 t.runElements=1; t.tileElements=0;
 assert(!(PhysicalProbeMatches<K,int32_t>(t)));
 // No hidden size, period, batch, tile-bound or changing-stride filter.
 t.runElements=CONFIG_GREATER_PHYSICAL_PROBE==8 ? 2048 : 2000;
 t.tileElements=2048; t.periodRows=1; t.batchRows=1;
 t.otherRowStep=UINT64_MAX;
 assert((PhysicalProbeMatches<K,int32_t>(t)));
 t.totalElements=0;
 assert(!(PhysicalProbeMatches<K,int32_t>(t)));
}
'''
        for mode in (8, 9):
            with self.subTest(mode=mode):
                self.execute(mode, body)

    def test_real_host_separates_same_geometry_probe_answers(self):
        for mode in (8, 9):
            with self.subTest(mode=mode):
                self.execute(mode, host_body())

    def test_recipe_preserves_golden_flags_and_two_performance_cases(self):
        previous = json.loads((ROOT/'operators/greater/tests/geometry-probe-round.json').read_text())
        self.assertEqual(RECIPE['common_flags'], previous['common_flags'])
        self.assertEqual(RECIPE['golden_zip_sha256'], previous['golden_zip_sha256'])
        for name, variant in RECIPE['variants'].items():
            self.assertEqual(set(variant['flags']), {'ASCEND_S9_GREATER_PHYSICAL_PROBE'})
            flags = {**RECIPE['common_flags'], **variant['flags']}
            with tempfile.TemporaryDirectory() as d:
                result = subprocess.run(['cmake','-S',str(ROOT),'-B',d,
                    '-DASCEND_S9_METADATA_ONLY=ON',
                    *(f'-D{k}={v}' for k,v in flags.items())], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
                self.assertNotIn('Manually-specified variables were not used', result.stderr)
        self.assertEqual(RECIPE['signals']['roweq']['positive'], RECIPE['signals']['rowpad']['negative'])
        self.assertEqual(RECIPE['signals']['roweq']['negative'], RECIPE['signals']['rowpad']['positive'])
        for mode in ('10', '-1', '8.0'):
            with tempfile.TemporaryDirectory() as d:
                result = subprocess.run(['cmake','-S',str(ROOT),'-B',d,
                    '-DASCEND_S9_METADATA_ONLY=ON',
                    f'-DASCEND_S9_GREATER_PHYSICAL_PROBE={mode}'], capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)


if __name__ == '__main__':
    unittest.main()
