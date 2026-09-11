"""Real Host planning and actual Device predicate, compiled with sanitizers."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from physical_probe_support import ROOT, compile_cpp

RECIPE = json.loads((Path(__file__).with_name('geometry-probe-round.json')).read_text())


def host_body():
    statements = []
    for label, c in RECIPE['cases'].items():
        a = ','.join(map(str, c['self_shape']))
        b = ','.join(map(str, c['other_shape']))
        dtype = 'DT_INT32' if c['dtype'] == 'int32' else 'DT_FLOAT'
        typename = 'int32_t' if c['dtype'] == 'int32' else 'float'
        key = c['expected_key']
        expected = [label == RECIPE['signals'][v]['positive']
                    for v in ('t512', 'p128', 'n32m')]
        # The third proxy is not a performance control for t512/p128, but
        # still has an unambiguous predicate answer.
        if c['dtype'] == 'int32' and key == 10:
            expected = [c['expected_tile_elements'] <= 512,
                        c['expected_period_rows'] <= 128,
                        c['expected_total_elements'] >= 33554432]
        checks = ''
        for field, expected_field in [('tileElements', 'expected_tile_elements'),
                                      ('runElements', 'expected_run_elements'),
                                      ('periodRows', 'expected_period_rows'),
                                      ('totalElements', 'expected_total_elements')]:
            if expected_field in c:
                checks += f'assert(t.{field}=={c[expected_field]}ULL);\n'
        if 'expected_batch_rows' in c:
            checks += f'assert(t.batchRows=={c["expected_batch_rows"]["off"]});\n'
            checks += 'assert(t.segmentCount==1 && t.otherRowStep==t.runElements);\n'
            checks += 'assert(t.batchRows>=7 && t.periodRows>4*t.batchRows);\n'
        statements.append(f'''
{{
 LayoutIR layout{{}}; LoweredPlan plan{{}};
 assert(BuildLayoutIR(gert::Shape{{{{{a}}}}},gert::Shape{{{{{b}}}}},
                      ge::{dtype},ge::{dtype},layout));
 assert(LowerLayout(layout,TargetInfo{{40,192*1024}},plan));
 assert(plan.tilingKey=={key} && plan.blockDim==40);
 const auto&t=plan.tiling;
 {checks}
 constexpr bool expected[]={{ {','.join(str(x).lower() for x in expected)} }};
 bool hit=PhysicalProbeMatches<static_cast<BroadcastKey>({key}),{typename}>(t);
 assert(hit==expected[CONFIG_GREATER_PHYSICAL_PROBE-5]);
 std::cout<<"{label},"<<t.tileElements<<","<<t.periodRows<<","<<t.batchRows
          <<","<<t.totalElements<<","<<plan.blockDim<<","<<hit<<"\\n";
}}
''')
    return 'int main(){\n' + '\n'.join(statements) + '\n}\n'


class GeometryProbeTest(unittest.TestCase):
    def execute(self, mode, body, *, threshold=33554432, max_value=512):
        with tempfile.TemporaryDirectory() as d:
            try:
                binary = compile_cpp(d, body, mode=mode, threshold=threshold,
                                     max_value=max_value)
                r = subprocess.run([str(binary)], capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            except subprocess.CalledProcessError as error:
                self.fail(error.stdout + error.stderr)

    def test_predicate_boundaries_and_isolation(self):
        body = r'''
int main() {
 BroadcastTiling t{};
 t.totalElements=40000000; t.tileElements=512; t.periodRows=128; t.batchRows=25;
 constexpr auto K=BroadcastKey::INNER_RUN_REUSED_SELF_PIPELINE;
 assert((PhysicalProbeMatches<K,int32_t>(t)));
 assert(!(PhysicalProbeMatches<K,float>(t)));
 assert(!(PhysicalProbeMatches<BroadcastKey::CONTIGUOUS,int32_t>(t)));
 assert(!(PhysicalProbeMatches<BroadcastKey::INNER_RUN_REUSED_OTHER_PIPELINE,int32_t>(t)));
#if CONFIG_GREATER_PHYSICAL_PROBE == 5
 t.tileElements=CONFIG_GREATER_PHYSICAL_PROBE_MAX_VALUE;
 assert((PhysicalProbeMatches<K,int32_t>(t)));
 ++t.tileElements; assert(!(PhysicalProbeMatches<K,int32_t>(t)));
 t.tileElements=0; assert(!(PhysicalProbeMatches<K,int32_t>(t)));
 t.tileElements=1; t.periodRows=UINT64_MAX; t.batchRows=0;
 assert((PhysicalProbeMatches<K,int32_t>(t))); // no extra period/batch gate
#elif CONFIG_GREATER_PHYSICAL_PROBE == 6
 t.periodRows=CONFIG_GREATER_PHYSICAL_PROBE_MAX_VALUE;
 assert((PhysicalProbeMatches<K,int32_t>(t)));
 ++t.periodRows; assert(!(PhysicalProbeMatches<K,int32_t>(t)));
 t.periodRows=UINT64_MAX; assert(!(PhysicalProbeMatches<K,int32_t>(t)));
 t.periodRows=0; assert(!(PhysicalProbeMatches<K,int32_t>(t)));
 t.periodRows=1; t.tileElements=4096; t.batchRows=0;
 assert((PhysicalProbeMatches<K,int32_t>(t))); // no t1k or K5 gate
#else
 t.totalElements=CONFIG_GREATER_PHYSICAL_PROBE_MIN_ELEMENTS-1;
 assert(!(PhysicalProbeMatches<K,int32_t>(t)));
 ++t.totalElements; assert((PhysicalProbeMatches<K,int32_t>(t)));
 t.totalElements=UINT64_MAX; t.tileElements=4096; t.periodRows=UINT64_MAX;
 assert((PhysicalProbeMatches<K,int32_t>(t))); // uint64 N; no tile/period gate
#endif
 t.totalElements=0; assert(!(PhysicalProbeMatches<K,int32_t>(t)));
}
'''
        for mode, bound in ((5, 512), (6, 128), (7, 512)):
            with self.subTest(mode=mode):
                self.execute(mode, body, max_value=bound)

    def test_real_host_plans_and_all_probe_answers(self):
        for mode, bound in ((5, 512), (6, 128), (7, 512)):
            with self.subTest(mode=mode):
                self.execute(mode, host_body(), max_value=bound)

    def test_recipe_configurations_and_conflicts(self):
        for name, variant in RECIPE['variants'].items():
            flags = {**RECIPE['common_flags'], **variant['flags']}
            with tempfile.TemporaryDirectory() as d:
                r = subprocess.run(['cmake', '-S', str(ROOT), '-B', d,
                    '-DASCEND_S9_METADATA_ONLY=ON',
                    *(f'-D{k}={v}' for k, v in flags.items())], capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stdout+r.stderr)
                self.assertNotIn('Manually-specified variables were not used', r.stderr)
            self.assertEqual(flags['ASCEND_S9_GREATER_KEY10_CURRENT_ZERO'], 'OFF')
            self.assertEqual(flags['ASCEND_S9_GREATER_INNER_RUN_CORE_CAP'], '0')
        for value in ('0', '-1', '2147483648', 'x'):
            with tempfile.TemporaryDirectory() as d:
                r = subprocess.run(['cmake', '-S', str(ROOT), '-B', d,
                    '-DASCEND_S9_METADATA_ONLY=ON',
                    f'-DASCEND_S9_GREATER_PHYSICAL_PROBE_MAX_VALUE={value}'],
                    capture_output=True, text=True)
                self.assertNotEqual(r.returncode, 0)


if __name__ == '__main__':
    unittest.main()
