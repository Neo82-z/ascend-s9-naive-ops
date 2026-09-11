"""Real planner/kernel CPU checks, not NPU correctness or performance evidence."""
import json
import hashlib
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

from physical_probe_support import ROOT, FLAGS, block, host_source


def cpu_source():
    kernel = (ROOT / 'operators/greater/op_kernel/greater.cpp').read_text()
    names = ('BroadcastMetadata', 'InnerRunMetadata', 'InnerRunPeriodWork',
             'InnerRunBroadcastCursor', 'InnerRunWorkIterator')
    actual = '\n'.join(block(kernel, 'struct ' + name) + ';' for name in names)
    checks = (ROOT / 'operators/greater/tests/packed_owner_cpu_checks.cpp.in').read_text()
    recipe = json.loads((ROOT / 'operators/greater/tests/packed-owner-round.json').read_text())
    calls = []
    for label, case in recipe['cases'].items():
        shapes = ['{' + ','.join(map(str, case[key])) + '}' for key in ('self_shape', 'other_shape')]
        dtype = 'DT_INT32' if case['dtype'] == 'int32' else 'DT_FLOAT'
        expected = 'true' if case['expected_packed_admission'] else 'false'
        calls.append('{' + f'auto h=MakeHost({shapes[0]},{shapes[1]},40,ge::{dtype});'
            f'assert(h.tilingKey=={case["expected_key"]} && h.blockDim=={case["expected_block_dim"]["off"]});'
            'greater_packed_owner::Plan p;'
            f'assert(greater_packed_owner::MakePlan(h.tiling,h.tilingKey,ge::{dtype}==ge::DT_INT32,p)=={expected});'
            + (f'assert(h.tiling.batchRows=={case["expected_batch_rows"]["off"]});' if 'expected_batch_rows' in case else '')
            + 'std::cout<<' + json.dumps('{"check":"recipe","case":' + json.dumps(label) + '}\n') + ';}')
    return (host_source() + '\n#include "key10_packed_owner_plan.h"\n'
            '#include "packed_owner_cpu_runtime.h"\n' + checks.replace('@@ITERATOR@@', actual).replace('@@RECIPE@@', '\n'.join(calls)))


def preprocess(source, enabled):
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / 'kernel_operator.h').write_text('// preprocessing only\n')
        text = subprocess.check_output(['c++', '-E', '-P', '-x', 'c++', '-I', d,
            '-I', str(ROOT / 'operators/greater/op_kernel'),
            '-I', str(ROOT / 'operators/greater/op_host'),
            *(f'-D{k}={v}' for k, v in FLAGS.items()),
            '-DCONFIG_INT32_PIPELINE_CHANGING_L2_BYPASS=1',
            '-DCONFIG_KEY10_PACKED_PANEL=1', f'-DCONFIG_KEY10_PACKED_OWNER={int(enabled)}', '-'], input=source, text=True)
    return re.findall(r'"(?:\\.|[^"\\])*"|\w+|[^\s]', text)


class PackedOwnerTest(unittest.TestCase):
    def test_off_source_identity(self):
        current = (ROOT / 'operators/greater/op_kernel/greater.cpp').read_text()
        baseline = subprocess.check_output(['git', 'show',
            'a37d286:operators/greater/op_kernel/greater.cpp'], cwd=ROOT, text=True)
        self.assertEqual(preprocess(current, False), preprocess(baseline, False))
        self.assertNotEqual(preprocess(current, True), preprocess(baseline, False))
        for name in ('greater.cpp', 'greater_tiling.h'):
            old = subprocess.check_output(['git', 'show', f'74b2b2b:operators/greater/op_host/{name}'], cwd=ROOT)
            self.assertEqual((ROOT / 'operators/greater/op_host' / name).read_bytes(), old)

    def test_actual_kernel_and_host_under_sanitizers(self):
        with tempfile.TemporaryDirectory(prefix='greater-packed-owner-') as d:
            cpp = Path(d) / 'checks.cpp'; exe = cpp.with_suffix('')
            cpp.write_text(cpu_source())
            command = ['c++', '-std=c++17', '-O1', '-fsanitize=address,undefined',
                '-fno-omit-frame-pointer',
                *(f'-I{ROOT / "operators/greater" / folder}' for folder in ('op_host', 'op_kernel', 'tests')),
                *(f'-D{k}={v}' for k, v in FLAGS.items()), str(cpp), '-o', str(exe)]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            result = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            records = [json.loads(line) for line in result.stdout.splitlines()]
            self.assertEqual(sum(r['check'] == 'execute' for r in records), 64)
            self.assertEqual({r['group'] for r in records if r['check'] == 'geometry'}, {1, 2, 4, 8})
            if os.environ.get('GREATER_OWNER_CPU_REPORT'):
                Path(os.environ['GREATER_OWNER_CPU_REPORT']).write_text(json.dumps({
                    'kind': 'CPU semantics/address/event model; NOT CANN or NPU execution',
                    'compiler': subprocess.check_output(['c++', '--version'], text=True).splitlines()[0],
                    'sources': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in [ROOT / 'operators/greater/op_host/key10_packed_owner_plan.h',
                                  ROOT / 'operators/greater/op_kernel/key10_packed_owner.h',
                                  ROOT / 'operators/greater/op_kernel/greater.cpp',
                                  ROOT / 'operators/greater/op_host/greater.cpp',
                                  ROOT / 'operators/greater/op_host/greater_tiling.h',
                                  ROOT / 'operators/greater/tests/packed_owner_cpu_runtime.h',
                                  ROOT / 'operators/greater/tests/packed_owner_cpu_checks.cpp.in',
                                  ROOT / 'operators/greater/tests/packed-owner-round.json']},
                    'records': records}, indent=2) + '\n')
            print(result.stdout, end='')

    def test_missing_ownership_edges_are_detected(self):
        # Mutants exist only in temporary CPU source. No production fault flag
        # or OJ diagnostic path is compiled into the candidate.
        header=(ROOT/'operators/greater/op_kernel/key10_packed_owner.h').read_text()
        mutants={
            'refill-before-store': header.replace(
                '            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(inputFree[slot]);', '').replace(
                '        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(inputFree[slot]);', ''),
            'index-before-store': header.replace(
                '        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(periodFree);', '').replace(
                '        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(periodFree);', '')}
        with tempfile.TemporaryDirectory() as d:
            for name,mutant in mutants.items():
                self.assertNotEqual(mutant,header)
                source=cpu_source().replace('#include "key10_packed_owner.h"',mutant)
                cpp=Path(d)/(name+'.cpp');exe=cpp.with_suffix('');cpp.write_text(source)
                result=subprocess.run(['c++','-std=c++17','-O1',
                    *(f'-I{ROOT / "operators/greater" / f}' for f in ('op_host','op_kernel','tests')),
                    *(f'-D{k}={v}' for k,v in FLAGS.items()),str(cpp),'-o',str(exe)],capture_output=True,text=True)
                self.assertEqual(result.returncode,0,result.stderr)
                result=subprocess.run([str(exe)],capture_output=True,text=True,timeout=30)
                self.assertNotEqual(result.returncode,0,name+' was not detected')
                self.assertRegex(result.stderr,r'mismatch R=|event overwrite')
                print(name+': rejected by asynchronous execution model')

    def test_cpp14_planner_and_cmake_recipe(self):
        recipe = json.loads((ROOT / 'operators/greater/tests/packed-owner-round.json').read_text())
        with tempfile.TemporaryDirectory() as d:
            cpp = Path(d) / 'plan.cpp'
            cpp.write_text('#include "key10_packed_owner_plan.h"\nint main(){BroadcastTiling t{};greater_packed_owner::Plan p;return greater_packed_owner::MakePlan(t,10,true,p);}\n')
            p = subprocess.run(['c++', '-std=c++14', '-pedantic-errors',
                '-I', str(ROOT / 'operators/greater/op_host'), str(cpp), '-o', str(cpp.with_suffix(''))], capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            for name in ('off', 'owner'):
                flags = {**recipe['common_flags'], **recipe['variants'][name]['flags']}
                p = subprocess.run(['cmake', '-S', str(ROOT), '-B', str(Path(d)/name),
                    '-DASCEND_S9_METADATA_ONLY=ON', *(f'-D{k}={v}' for k,v in flags.items())], capture_output=True, text=True)
                self.assertEqual(p.returncode, 0, p.stdout+p.stderr)
            # The candidate must never silently run together with repetition.
            p = subprocess.run(['cmake', '-S', str(ROOT), '-B', str(Path(d)/'owner'),
                '-DASCEND_S9_GREATER_PHYSICAL_PROBE=9'], capture_output=True, text=True)
            self.assertNotEqual(p.returncode, 0)


if __name__ == '__main__':
    unittest.main()
