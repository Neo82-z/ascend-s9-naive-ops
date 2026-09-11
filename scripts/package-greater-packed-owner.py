#!/usr/bin/env python3
"""Package the integrated candidate only after a complete, matching B4 validation.

Performance remains a review decision; this command prints the measured ratios
and enforces correctness, source identity and binary provenance, not a score claim.
"""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
import hashlib
from pathlib import Path
import shutil
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
spec = spec_from_file_location('build_owner', ROOT / 'scripts/build-physical-probes.py')
BUILD = module_from_spec(spec)
spec.loader.exec_module(BUILD)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-root', type=Path, required=True)
    parser.add_argument('--measurements', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    build = args.build_root.resolve()
    measurement = args.measurements.resolve()
    recipe_path = ROOT / 'operators/greater/tests/packed-owner-round.json'
    recipe = json.loads(recipe_path.read_text())
    report = json.loads((measurement / 'result.json').read_text())
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    require(not subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip(), 'Source is dirty')
    require(report['source_commit'] == commit and report['recipe_sha256'] == BUILD.sha(recipe_path), 'Wrong validation/source')
    require(report['status'] == 'measured_requires_review_before_packaging', 'Incomplete validation')
    require(report['reference_zip_sha256'] == recipe['reference_zip_sha256'], 'Wrong reference ZIP')
    require(len(report['accuracy']) == 2 and len(report['runs']) == 12, 'Missing validation applications')
    for run in report['accuracy'] + report['runs']:
        dest = Path(run['output'])
        require(dest.parent == measurement, 'Application outside measured session')
        worker = json.loads((dest / 'worker.json').read_text())
        expected = recipe['variants'][run['variant']]['controls'] if run in report['accuracy'] else None
        require(worker['cases'] and all(c['accuracy'] == 'exact' for c in worker['cases']), 'Accuracy failed')
        if expected is not None:
            require([c['case'] for c in worker['cases']] == expected, 'Missing accuracy cases')
            require(BUILD.sha(dest / 'worker.json') == run['worker_sha256'], 'Accuracy evidence modified')
            require(run['runtime_audit']['status'] == 'pass', 'Runtime selection audit failed')
        else:
            require(json.loads((dest / 'performance.json').read_text()) == run['performance'], 'Performance evidence modified')
    records = {}
    for name in recipe['main_variants']:
        path = build / name / 'manifest.json'
        require(BUILD.sha(path) == report['build_manifest_sha256'][name], 'Build manifest changed')
        m = json.loads(path.read_text())
        require(m['commit'] == commit, 'Wrong build commit')
        require(m['flags'] == {**recipe['common_flags'], **recipe['variants'][name]['flags']}, 'Wrong flags')
        for path, digest in m['sources'].items():
            require(BUILD.sha(ROOT / path) == digest, 'Source changed: ' + path)
        require(BUILD.sha(m['run']) == m['run_sha256'], 'RUN changed')
        require(BUILD.inventory(Path(m['vendor'])) == m['installed'], 'Installed binaries changed')
        records[name] = m
    BUILD.audit(records['owner'], records['off'], recipe, 'owner')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    candidate = records['owner']
    subprocess.run(['bash', str(ROOT / 'scripts/zip_op.sh'), 'greater', candidate['run']], cwd=ROOT, check=True)
    archive = ROOT / 'submissions/greater.zip'
    with zipfile.ZipFile(archive) as z:
        for path, digest in candidate['sources'].items():
            member = 'greater_zip/' + str(Path(path).relative_to('operators/greater'))
            require(hashlib.sha256(z.read(member)).hexdigest() == digest, 'ZIP source mismatch')
        runs = [n for n in z.namelist() if n.endswith('.run')]
        require(len(runs) == 1 and hashlib.sha256(z.read(runs[0])).hexdigest() == candidate['run_sha256'], 'ZIP RUN mismatch')
    shutil.copy2(archive, output / 'greater.zip')
    shutil.copy2(candidate['run'], output / Path(candidate['run']).name)
    result = {'source_commit': commit, 'zip_sha256': BUILD.sha(output / 'greater.zip'),
              'run_sha256': candidate['run_sha256'], 'sources': candidate['sources'],
              'recipe_sha256': BUILD.sha(recipe_path), 'objects': candidate['objects'],
              'validation_sha256': BUILD.sha(measurement / 'result.json'),
              'reference_zip_sha256': recipe['reference_zip_sha256'],
              'summary': report['summary'], 'status': 'B4_validated_OJ_unmeasured'}
    (output / 'manifest.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
