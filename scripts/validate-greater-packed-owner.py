#!/usr/bin/env python3
"""Focused B4 run after packed-owner builds; dry-run unless --run is given.

Does not compile, install, submit to OJ, or create a submission ZIP. Every
performance application uses the unmodified official 30-pair Mul/Greater bridge.
"""
import argparse
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys

from importlib.util import spec_from_file_location, module_from_spec
ROOT=Path(__file__).resolve().parents[1]
RECIPE=ROOT/'operators/greater/tests/packed-owner-round.json'
_spec=spec_from_file_location('build_probes',ROOT/'scripts/build-physical-probes.py')
BUILD=module_from_spec(_spec);_spec.loader.exec_module(BUILD)
ORDER=['reference','off','owner','owner','off','reference']


def runtime_audit(output,vendor,recipe,labels):
    lines=(output/'application.log').read_text(errors='replace').splitlines()
    launches=[s for s in lines if 'Launch dynamic kernel Greater task' in s]
    if len(launches)!=30*len(labels):raise RuntimeError('Unexpected Greater launch count')
    checks=[]
    for i,label in enumerate(labels):
        keys=set()
        for line in launches[30*i:30*(i+1)]:
            match=re.search(r'tilingKey is (\d+)',line)
            if not match:raise RuntimeError('Runtime key missing')
            keys.add(int(match.group(1)))
        if keys!={recipe['cases'][label]['expected_key']}:
            raise RuntimeError('Unexpected actual key '+label+str(keys))
        checks.append({'case':label,'keys':sorted(keys),'launches':30})
    kernel=vendor/'op_impl/ai_core/tbe/kernel'
    config=json.loads((kernel/'config/ascend910b/greater.json').read_text())['binList']
    dtypes={recipe['cases'][label]['dtype'] for label in labels}
    expected={(kernel/x['binInfo']['jsonFilePath']).with_suffix('.o').resolve()
              for x in config if x['inputs'][0]['dtype'] in dtypes}
    selected=set()
    for line in lines:
        if 'Op[Greater]' in line and 'bin path is ' in line:
            match=re.search(r'bin path is (.+\.o)\.',line)
            if not match:raise RuntimeError('Cannot parse selected object')
            selected.add(Path(match.group(1)).resolve())
    if selected!=expected:raise RuntimeError('Wrong/missing runtime object selection')
    result={'status':'pass','performance_valid':False,'checks':checks,
            'objects':{str(p):BUILD.sha(p) for p in expected}}
    (output/'runtime-audit.json').write_text(json.dumps(result,indent=2)+'\n')
    selection=[s for s in lines if 'Launch dynamic kernel Greater task' in s or
               ('Op[Greater]' in s and 'bin path is ' in s)]
    (output/'selection.log').write_text('\n'.join(selection)+'\n')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build-root',type=Path,required=True)
    p.add_argument('--extension-dir',type=Path,required=True)
    p.add_argument('--wrapper-identity',type=Path,required=True)
    p.add_argument('--output-root',type=Path,required=True)
    p.add_argument('--run',action='store_true')
    a=p.parse_args()
    recipe=json.loads(RECIPE.read_text())
    plan={'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
          'recipe_sha256':BUILD.sha(RECIPE),'order':ORDER,'performance_cases':recipe['performance_cases'],
          'accuracy_cases':recipe['variants']['off']['controls'],
          'performance_applications':len(ORDER)*len(recipe['performance_cases']),
          'status':'planned_not_executed','build_root':str(a.build_root.resolve())}
    if not a.run:
        print(json.dumps(plan,indent=2));return
    if '910B4' not in subprocess.check_output(['npu-smi','info'],text=True):
        raise RuntimeError('Requires physical Ascend910B4')
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip():
        raise RuntimeError('Commit the source before validation')
    build=a.build_root.resolve();records={};manifest_hashes={}
    for name in recipe['main_variants']:
        manifest_hashes[name]=BUILD.sha(build/name/'manifest.json')
        m=json.loads((build/name/'manifest.json').read_text())
        if m['commit']!=plan['source_commit']:raise RuntimeError('Build/source commit mismatch')
        if m['flags']!={**recipe['common_flags'],**recipe['variants'][name]['flags']}:
            raise RuntimeError('Build/recipe flags mismatch')
        for path,digest in m['sources'].items():
            if BUILD.sha(ROOT/path)!=digest:raise RuntimeError('Source/build mismatch: '+path)
        if BUILD.sha(m['run'])!=m['run_sha256']:raise RuntimeError('RUN modified')
        if BUILD.inventory(Path(m['vendor']))!=m['installed']:raise RuntimeError('Installed tree modified')
        records[name]=m
    pair_audit=BUILD.audit_pairs(records,recipe)
    gold=build/'golden'
    identity=json.loads((gold/'identity.json').read_text())
    if BUILD.inventory(gold/'installed-opp/vendors/customize')!=identity['installed']:
        raise RuntimeError('Golden tree modified')
    reference=build/'reference'
    ref=json.loads((reference/'identity.json').read_text())
    if ref['zip_sha256']!=recipe['reference_zip_sha256'] or BUILD.sha(reference/'original.run')!=ref['run_sha256']:
        raise RuntimeError('Immutable reference identity mismatch')
    if BUILD.inventory(reference/'installed-opp/vendors/customize')!=ref['installed']:
        raise RuntimeError('Reference tree modified')
    for name,m in records.items():
        for original,allow in ((identity,'allowed_golden_device_changes'),(ref,'allowed_reference_device_changes')):
            if m['objects'].keys()!=original['objects'].keys() or {
                    d for d,h in m['objects'].items() if h!=original['objects'][d]}-set(recipe[allow]):
                raise RuntimeError('Non-target object changed: '+name)
    BUILD.audit(records['owner'],records['off'],recipe,'owner')
    output=a.output_root.resolve();output.mkdir(parents=True,exist_ok=False)
    (output/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    (output/'pair-audit.json').write_text(json.dumps(pair_audit,indent=2)+'\n')

    def application(label,variant,cases,profile):
        current='off' if variant=='reference' else variant
        dest=output/label
        vendor=build/variant/'installed-opp/vendors/customize'
        command=[sys.executable,str(ROOT/'scripts/check-physical-probe-device.py'),
            '--operator','greater','--recipe',str(RECIPE),'--variant',current,
            '--cases',','.join(cases),'--extension-dir',str(a.extension_dir.resolve()),
            '--wrapper-identity',str(a.wrapper_identity.resolve()),'--vendor',str(vendor),
            '--output-dir',str(dest)]
        if profile:command.append('--profile')
        env=os.environ.copy()
        env.update(ASCEND_GLOBAL_LOG_LEVEL='3' if profile else '0',
                   ASCEND_SLOG_PRINT_TO_STDOUT='0' if profile else '1')
        with (output/(label+'.log')).open('w') as log:
            subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        checked=None if profile else runtime_audit(dest,vendor,recipe,cases)
        print(label+': PASS',flush=True)
        return {'variant':variant,'output':str(dest),
                'performance':json.loads((dest/'performance.json').read_text())} if profile else {
                    'variant':variant,'output':str(dest),'runtime_audit':checked,
                    'worker_sha256':BUILD.sha(dest/'worker.json')}

    accuracy=[]
    for variant in recipe['main_variants']:
        accuracy.append(application('accuracy-'+variant,variant,recipe['variants'][variant]['controls'],False))
    measured=[]
    for case in recipe['performance_cases']:
        for i,variant in enumerate(ORDER):
            measured.append(application(f'{case}-{i}-{variant}',variant,[case],True))
    summaries=[]
    for case in recipe['performance_cases']:
        by={v:[entry['median_us'] for run in measured if run['variant']==v
               for entry in run['performance'] if entry['case']==case] for v in dict.fromkeys(ORDER)}
        mean={v:statistics.mean(values) for v,values in by.items()}
        summaries.append({'case':case,'process_medians_us':by,'means_us':mean,
            'owner_over_reference':mean['owner']/mean['reference'],
            'owner_over_off':mean['owner']/mean['off'],
            'off_over_reference':mean['off']/mean['reference']})
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()!=plan['source_commit'] or subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip():
        raise RuntimeError('Source changed during validation')
    if any(BUILD.sha(build/name/'manifest.json')!=digest for name,digest in manifest_hashes.items()):
        raise RuntimeError('Build manifest changed during validation')
    report={'reference_zip_sha256':ref['zip_sha256'],
            'off_equals_reference_objects':records['off']['objects']==ref['objects'],
            'status':'measured_requires_review_before_packaging','runs':measured,'summary':summaries,
            'accuracy':accuracy,'build_manifest_sha256':manifest_hashes,
            'source_commit':plan['source_commit'],'recipe_sha256':plan['recipe_sha256']}
    (output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(summaries,indent=2))

if __name__=='__main__':main()
