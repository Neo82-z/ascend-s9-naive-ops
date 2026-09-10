"""Real Host plans and actual predicates for the five independent questions."""
import json
from pathlib import Path

RECIPE = json.loads(Path(__file__).with_name('case2-probe-round.json').read_text())


def host_body(probe):
    statements = []
    for label, case in RECIPE['cases'].items():
        a = ','.join(map(str, case['self_shape']))
        b = ','.join(map(str, case['other_shape']))
        dtype = 'DT_INT32' if case['dtype'] == 'int32' else 'DT_FLOAT'
        typename = 'int32_t' if case['dtype'] == 'int32' else 'float'
        checks = []
        for field, expected in [('tileElements','expected_tile_elements'),
                                ('runElements','expected_run_elements'),
                                ('periodRows','expected_period_rows'),
                                ('totalElements','expected_total_elements')]:
            if expected in case:
                checks.append(f'assert(t.{field}=={case[expected]}ULL);')
        if case['expected_key'] == 10:
            checks += [f'assert(t.batchRows=={case["expected_batch_rows"][probe]});',
                       'assert(t.segmentCount==1 && t.otherRowStep==t.runElements);']
        expected = str(probe in RECIPE['expected_probe_hits'][label]).lower()
        statements.append(f'''
{{
 LayoutIR layout{{}}; LoweredPlan plan{{}};
 assert(BuildLayoutIR(gert::Shape{{{{{a}}}}},gert::Shape{{{{{b}}}}},
                     ge::{dtype},ge::{dtype},layout));
 assert(LowerLayout(layout,TargetInfo{{40,192*1024}},plan));
 assert(plan.tilingKey=={case['expected_key']} && plan.blockDim=={case['expected_block_dim'][probe]});
 const auto&t=plan.tiling;
 {' '.join(checks)}
 bool hit=PhysicalProbeMatches<static_cast<BroadcastKey>({case['expected_key']}),{typename}>(t);
 assert(hit=={expected});
 std::cout<<"{label},"<<plan.tilingKey<<","<<t.tileElements<<","<<t.runElements
          <<","<<t.otherRowStep<<","<<t.segmentCount<<","<<t.periodRows
          <<","<<t.batchRows<<","<<t.totalElements<<","<<plan.blockDim<<","<<hit<<"\\n";
}}
''')
    return 'int main(){\n' + '\n'.join(statements) + '\n}\n'
