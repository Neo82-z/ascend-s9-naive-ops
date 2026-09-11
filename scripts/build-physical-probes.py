#!/usr/bin/env python3
"""Plan/build isolated diagnostic or optimization RUNs; never emits an OJ ZIP before validation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import zipfile


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inventory(path):
    return {str(p.relative_to(path)):sha(p) for p in sorted(path.rglob('*')) if p.is_file()}


def run(argv, log, cwd):
    with log.open('w') as out:
        subprocess.run(argv,cwd=cwd,stdout=out,stderr=subprocess.STDOUT,check=True)


def objects(vendor, op):
    kernel=vendor/'op_impl/ai_core/tbe/kernel'
    entries=json.loads((kernel/f'config/ascend910b/{op}.json').read_text())['binList']
    result={}
    for item in entries:
        dtype=item['inputs'][0]['dtype']
        obj=(kernel/item['binInfo']['jsonFilePath']).with_suffix('.o')
        digest=sha(obj)
        if dtype in result and result[dtype]!=digest:
            raise RuntimeError(f'Multiple different objects for {dtype}')
        result[dtype]=digest
    return result


def audit(selected, control, recipe, name):
    allowed=set(recipe['variants'][name]['allowed_object_changes'])
    a,b=selected['objects'],control['objects']
    if a.keys()!=b.keys(): raise RuntimeError('Device dtype inventory changed')
    changes=[d for d in a if a[d]!=b[d]]
    report={'changed_device_dtypes':changes,'allowed':sorted(allowed)}
    if set(changes)-allowed: raise RuntimeError(f'Non-target object changed: {report}')
    if recipe.get('require_same_host_libraries'):
        if selected['host_libraries']!=control['host_libraries']:
            raise RuntimeError('Unexpected Host/API/proto library changes')
        report['host_libraries_equal']=True
    return report


def audit_pairs(records, recipe):
    """Separate primitive changes from Host batching with exact binary pairs."""
    checks=[]
    for field,setting in [('objects','required_equal_device_pairs'),
                          ('host_libraries','required_equal_host_pairs')]:
        for left,right in recipe.get(setting,[]):
            if left not in records or right not in records:
                raise RuntimeError(f'Missing required control pair: {left}/{right}')
            if records[left][field]!=records[right][field]:
                raise RuntimeError(f'{field} differ for required pair {left}/{right}')
            checks.append({'field':field,'pair':[left,right],'equal':True})
    for suffix in recipe.get('required_equal_library_suffixes',[]):
        reference=None
        for name,record in records.items():
            selected={k:v for k,v in record['host_libraries'].items() if k.endswith(suffix)}
            if len(selected)!=1:
                raise RuntimeError(f'Missing/ambiguous shared library {suffix} in {name}')
            if reference is None:reference=selected
            elif selected!=reference:raise RuntimeError(f'Unexpected shared library change: {suffix}')
        checks.append({'library_suffix':suffix,'all_variants_equal':True})
    return checks


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--operator',required=True,choices=['greater','transpose'])
    p.add_argument('--recipe',type=Path,help='explicit checked-in recipe; default physical-probes.json')
    p.add_argument('--variants',default='all',help='all, main, or comma-separated variant names')
    p.add_argument('--output-root',type=Path,required=True)
    p.add_argument('--golden-zip',type=Path)
    p.add_argument('--reference-zip',type=Path,help='Optional immutable incremental control required by recipe')
    p.add_argument('--build',action='store_true',help='default is a local JSON plan only')
    p.add_argument('--jobs',type=int,default=4)
    args=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    recipe_path=(args.recipe or root/f'operators/{args.operator}/tests/physical-probes.json').resolve()
    recipe=json.loads(recipe_path.read_text())
    if recipe['operator']!=args.operator:p.error('Recipe/operator mismatch')
    if recipe.get('kind')=='optimization':
        for variant in recipe['variants'].values():
            flags={**recipe['common_flags'],**variant['flags']}
            for key,value in flags.items():
                if 'PROBE' in key and 'MIN_ELEMENTS' not in key and value not in ('0','OFF'):
                    p.error('Optimization recipe contains diagnostic repetition: '+key)
    names=list(recipe['variants']) if args.variants=='all' else (
        recipe['main_variants'] if args.variants=='main' else args.variants.split(','))
    if not names or len(names)!=len(set(names)) or any(n not in recipe['variants'] for n in names):
        p.error('Unknown or duplicated variant')
    if args.jobs<1:p.error('jobs must be positive')
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
    dirty=subprocess.check_output(['git','status','--porcelain'],cwd=root,text=True).strip()
    output=args.output_root.resolve()
    plans=[]
    for name in names:
        flags={**recipe['common_flags'],**recipe['variants'][name]['flags']}
        directory=output/name
        configure=['cmake','-S',str(root),'-B',str(directory),
            '-DASCEND_S9_OPERATOR='+args.operator,'-DASCEND_COMPUTE_UNIT=ascend910b',
            '-Dvendor_name=customize',*(f'-D{k}={v}' for k,v in flags.items())]
        cann=os.environ.get('ASCEND_CANN_PACKAGE_PATH')
        if cann: configure+=['-DASCEND_CANN_PACKAGE_PATH='+cann]
        plans.append({'variant':name,'commit':commit,'flags':flags,'configure':configure,
                      'build_directory':str(directory)})
    plan={'operator':args.operator,'dirty':bool(dirty),'recipe_sha256':sha(recipe_path),
          'golden_zip_sha256':recipe['golden_zip_sha256'],'variants':plans,
          'status':'plan_only_not_compiled_or_device_validated'}
    if not args.build:
        print(json.dumps(plan,indent=2));return
    if dirty:p.error('Build requires a clean committed checkout')
    required={v for setting in ('required_equal_device_pairs','required_equal_host_pairs')
              for pair in recipe.get(setting,[]) for v in pair}
    if required-set(names):p.error('Include every required binary control: '+','.join(sorted(required)))
    if 'off' not in names:p.error('Include off in each build session for same-commit audit')
    if names[0]!='off':p.error('Build off first')
    if not args.golden_zip or sha(args.golden_zip)!=recipe['golden_zip_sha256']:
        p.error('Pass the original golden ZIP matching the recipe SHA256')
    if recipe.get('reference_zip_sha256') and (not args.reference_zip or
            sha(args.reference_zip)!=recipe['reference_zip_sha256']):
        p.error('Pass the immutable incremental reference ZIP matching the recipe SHA256')
    output.mkdir(parents=True,exist_ok=False)
    (output/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    device=subprocess.check_output(['npu-smi','info'],text=True)
    (output/'device.txt').write_text(device)
    if '910B4' not in device:raise RuntimeError('Expected physical Ascend910B4')
    for tool in ('cmake','c++','python3'):
        run([tool,'--version'],output/(tool.replace('+','p')+'-version.txt'),root)
    gold=output/'golden';gold.mkdir()
    with zipfile.ZipFile(args.golden_zip) as archive:
        runs=[n for n in archive.namelist() if n.endswith('.run')]
        if len(runs)!=1:raise RuntimeError('Expected one original RUN')
        package=gold/'original.run';package.write_bytes(archive.read(runs[0]))
    run(['bash',str(package),'--quiet','--install-path='+str(gold/'installed-opp')],gold/'install.log',root)
    gold_vendor=gold/'installed-opp/vendors/customize'
    gold_record={'objects':objects(gold_vendor,args.operator),'installed':inventory(gold_vendor)}
    (gold/'identity.json').write_text(json.dumps(gold_record,indent=2)+'\n')
    reference_record=None
    if recipe.get('reference_zip_sha256'):
        reference=output/'reference';reference.mkdir()
        with zipfile.ZipFile(args.reference_zip) as archive:
            runs=[n for n in archive.namelist() if n.endswith('.run')]
            if len(runs)!=1:raise RuntimeError('Expected one immutable reference RUN')
            package=reference/'original.run';package.write_bytes(archive.read(runs[0]))
        run(['bash',str(package),'--quiet','--install-path='+str(reference/'installed-opp')],
            reference/'install.log',root)
        vendor=reference/'installed-opp/vendors/customize'
        reference_record={'zip_sha256':sha(args.reference_zip),'run_sha256':sha(package),
            'objects':objects(vendor,args.operator),'installed':inventory(vendor)}
        (reference/'identity.json').write_text(json.dumps(reference_record,indent=2)+'\n')
    source_hashes={}
    for folder in ('op_host','op_kernel'):
        for file in (root/f'operators/{args.operator}/{folder}').rglob('*'):
            if file.is_file():source_hashes[str(file.relative_to(root))]=sha(file)
    control=None
    records={}
    for item in plans:
        name=item['variant'];directory=Path(item['build_directory']);directory.mkdir()
        item['sources']=source_hashes
        (directory/'manifest.json').write_text(json.dumps(item,indent=2)+'\n')
        run(item['configure'],directory/'configure.log',root)
        cache=(directory/'CMakeCache.txt').read_text().splitlines()
        parsed={line.split(':',1)[0]:line.split('=',1)[1] for line in cache if ':' in line and '=' in line and not line.startswith('//')}
        for k,v in item['flags'].items():
            if parsed.get(k)!=v:raise RuntimeError(f'CMake flag mismatch: {k}')
        for target in ('binary','package'):
            run(['cmake','--build',str(directory),'--target',target,'--parallel',str(args.jobs)],directory/(target+'.log'),root)
        packages=list(directory.glob('custom_*.run'))
        if len(packages)!=1:raise RuntimeError('Expected one built RUN')
        install=directory/'installed-opp'
        run(['bash',str(packages[0]),'--quiet','--install-path='+str(install)],directory/'install.log',root)
        vendor=install/'vendors/customize'
        embedded=vendor/f'op_impl/ai_core/tbe/customize_impl/dynamic/{args.operator}.cpp'
        if sha(embedded)!=source_hashes[f'operators/{args.operator}/op_kernel/{args.operator}.cpp']:
            raise RuntimeError('RUN embedded kernel source differs')
        item['host_libraries']={k:v for k,v in inventory(vendor).items()
            if k.endswith('.so') and '/kernel/' not in k}
        item.update(run=str(packages[0]),run_sha256=sha(packages[0]),vendor=str(vendor),
                    objects=objects(vendor,args.operator),installed=inventory(vendor),
                    status='built_not_device_validated_not_for_oj')
        if name=='off':
            control=item
            item['golden_object_equal']={d:h==gold_record['objects'].get(d) for d,h in item['objects'].items()}
            if recipe.get('require_golden_device_objects') and item['objects']!=gold_record['objects']:
                raise RuntimeError('OFF device objects differ from immutable golden RUN')
        else:
            item['object_audit']=audit(item,control,recipe,name)
        if 'allowed_golden_device_changes' in recipe:
            changed={d for d,h in item['objects'].items() if h!=gold_record['objects'].get(d)}
            if item['objects'].keys()!=gold_record['objects'].keys() or changed-set(recipe['allowed_golden_device_changes']):
                raise RuntimeError('Non-target objects changed from original golden')
        if reference_record is not None:
            item['reference_object_equal']={d:h==reference_record['objects'].get(d) for d,h in item['objects'].items()}
            if item['objects'].keys()!=reference_record['objects'].keys() or {
                    d for d,equal in item['reference_object_equal'].items() if not equal
                    }-set(recipe['allowed_reference_device_changes']):
                raise RuntimeError('Non-target objects changed from immutable reference')
        (directory/'manifest.json').write_text(json.dumps(item,indent=2)+'\n')
        records[name]=item
        print(name+': built and installed; B4 correctness/signal checks still required',flush=True)
    (output/'pair-audit.json').write_text(json.dumps(audit_pairs(records,recipe),indent=2)+'\n')
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()!=commit or subprocess.check_output(['git','status','--porcelain'],cwd=root,text=True).strip():
        raise RuntimeError('Checkout changed during build')


if __name__=='__main__':main()
