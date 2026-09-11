#!/usr/bin/env python3
"""Validate independent key10 geometry probes through the original wrapper."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / 'operators/greater/tests/geometry-probe-round.json'


def module(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / filename)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recipe', type=Path, default=RECIPE)
    parser.add_argument('--build-root', required=True, type=Path)
    parser.add_argument('--extension-dir', required=True, type=Path)
    parser.add_argument('--wrapper-identity', required=True, type=Path)
    parser.add_argument('--output-root', required=True, type=Path)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    recipe_path = args.recipe.resolve()
    recipe = json.loads(recipe_path.read_text())
    if recipe['operator'] != 'greater' or recipe['kind'] != 'diagnostic':
        raise RuntimeError('Requires a Greater diagnostic recipe')
    probes = recipe['main_variants'][1:]
    if recipe['main_variants'][0] != 'off' or set(recipe['signals']) != set(probes):
        raise RuntimeError('Requires OFF first and signals for every probe')
    if any(set(recipe['signals'][name]) != {'positive', 'negative'} for name in probes):
        raise RuntimeError('Each probe requires a positive and a negative case')
    orders = {name: ['off', name, name, 'off'] for name in probes}
    if not args.run:
        print(json.dumps({'kind': 'diagnostic', 'orders': orders,
            'signals': recipe['signals'],
            'accuracy_cases': {v: recipe['variants'][v]['controls'] for v in recipe['main_variants']},
            'profile_applications': 8 * len(probes)}, indent=2))
        return
    build = module('tile_build', 'build-physical-probes.py')
    audit = module('tile_runtime', 'validate-greater-compact-zero.py')
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip():
        raise RuntimeError('Source must be a clean commit')
    if '910B4' not in subprocess.check_output(['npu-smi', 'info'], text=True):
        raise RuntimeError('Requires physical 910B4')
    records = {}
    for name in recipe['main_variants']:
        m = json.loads((args.build_root / name / 'manifest.json').read_text())
        if m['commit'] != commit or m['flags'] != {**recipe['common_flags'], **recipe['variants'][name]['flags']}:
            raise RuntimeError('Source/recipe/build mismatch')
        if any(build.sha(ROOT / p) != h for p, h in m['sources'].items()):
            raise RuntimeError('Source changed since build')
        if build.sha(m['run']) != m['run_sha256'] or build.inventory(Path(m['vendor'])) != m['installed']:
            raise RuntimeError('Built or installed artifacts changed')
        records[name] = m
    golden = json.loads((args.build_root / 'golden/identity.json').read_text())
    if golden['objects'] != records['off']['objects']:
        raise RuntimeError('OFF is not the golden device control')
    if build.inventory(args.build_root / 'golden/installed-opp/vendors/customize') != golden['installed']:
        raise RuntimeError('Golden installation changed')
    pairs = build.audit_pairs(records, recipe)
    for name in probes:
        build.audit(records[name], records['off'], recipe, name)
    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / 'pair-audit.json').write_text(json.dumps(pairs, indent=2) + '\n')

    def application(label, variant, cases, profile):
        dest = output / label
        vendor = Path(records[variant]['vendor'])
        command = [sys.executable, str(ROOT / 'scripts/check-physical-probe-device.py'),
            '--operator', 'greater', '--recipe', str(recipe_path), '--variant', variant,
            '--cases', ','.join(cases), '--extension-dir', str(args.extension_dir.resolve()),
            '--wrapper-identity', str(args.wrapper_identity.resolve()), '--vendor', str(vendor),
            '--output-dir', str(dest)]
        if profile:
            command.append('--profile')
        env = os.environ.copy()
        env.update(ASCEND_GLOBAL_LOG_LEVEL='3' if profile else '0',
                   ASCEND_SLOG_PRINT_TO_STDOUT='0' if profile else '1')
        with (output / (label + '.log')).open('w') as log:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        if not profile:
            audit.runtime_audit(dest, vendor, recipe, cases)
        print(label + ': PASS', flush=True)
        return json.loads((dest / 'performance.json').read_text()) if profile else None

    for name in recipe['main_variants']:
        application('accuracy-' + name, name, recipe['variants'][name]['controls'], False)
    runs, summaries = [], []
    for name in probes:
        for expected, case in recipe['signals'][name].items():
            samples = {'off': [], name: []}
            for i, variant in enumerate(orders[name]):
                perf = application(f'{name}-{expected}-{i}-{variant}', variant, [case], True)
                samples[variant].append(perf[0]['median_us'])
                runs.append({'probe': name, 'case': case, 'variant': variant, 'performance': perf})
            means = {k: statistics.mean(v) for k, v in samples.items()}
            ratio = means[name] / means['off']
            drift = max(samples['off']) / min(samples['off'])
            limits = recipe['signal_gate']
            separated = (ratio >= limits['minimum_positive_ratio'] if expected == 'positive'
                         else ratio <= limits['maximum_negative_ratio'])
            passed = separated and drift <= limits['maximum_off_drift_ratio']
            summaries.append({'probe': name, 'case': case, 'expected': expected,
                              'samples_us': samples, 'means_us': means,
                              'on_over_off': ratio, 'off_drift_ratio': drift,
                              'signal_gate_pass': passed})
            print(json.dumps(summaries[-1]), flush=True)
    # Re-check immutable source and all installations after the complete run.
    if subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip() != commit:
        raise RuntimeError('Source commit changed during validation')
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip():
        raise RuntimeError('Source became dirty during validation')
    for name, record in records.items():
        if build.inventory(Path(record['vendor'])) != record['installed']:
            raise RuntimeError('Installation changed during validation: ' + name)
    result = {'kind': 'diagnostic_not_optimization',
        'status': 'validated' if all(x['signal_gate_pass'] for x in summaries) else 'signal_requires_review',
        'source_commit': commit, 'recipe_sha256': build.sha(recipe_path),
        'accuracy_combinations': sum(len(recipe['variants'][v]['controls']) for v in recipe['main_variants']),
        'build_manifest_sha256': {v: build.sha(args.build_root / v / 'manifest.json') for v in recipe['main_variants']},
        'summary': summaries, 'runs': runs}
    (output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(summaries, indent=2))


if __name__ == '__main__':
    main()
