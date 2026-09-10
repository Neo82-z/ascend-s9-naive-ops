#!/usr/bin/env python3
"""Package same-commit, B4-validated diagnostics using the official ZIP layout."""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / 'operators/greater/tests/geometry-probe-round.json'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recipe', type=Path, default=RECIPE)
    p.add_argument('--build-root', required=True, type=Path)
    p.add_argument('--measurements', required=True, type=Path)
    p.add_argument('--output-root', required=True, type=Path)
    args = p.parse_args()
    spec = importlib.util.spec_from_file_location('build', ROOT / 'scripts/build-physical-probes.py')
    build = importlib.util.module_from_spec(spec); spec.loader.exec_module(build)
    commit = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip():
        raise RuntimeError('Requires clean tested source commit')
    recipe_path = args.recipe.resolve()
    recipe = json.loads(recipe_path.read_text())
    if recipe['operator'] != 'greater' or recipe['kind'] != 'diagnostic':
        raise RuntimeError('Requires a Greater diagnostic recipe')
    probes = recipe['main_variants'][1:]
    if recipe['main_variants'][0] != 'off' or set(recipe['signals']) != set(probes):
        raise RuntimeError('Requires OFF first and signals for every probe')
    result = json.loads((args.measurements/'result.json').read_text())
    if result['source_commit'] != commit or result['recipe_sha256'] != build.sha(recipe_path):
        raise RuntimeError('Validation source/recipe mismatch')
    expected_signals = {(name, side, case) for name, cases in recipe['signals'].items()
                        for side, case in cases.items()}
    actual_signals = {(r['probe'], r['expected'], r['case']) for r in result['summary']}
    if (result['status'] != 'validated' or actual_signals != expected_signals or
        len(result['summary']) != len(expected_signals) or
        not all(r['signal_gate_pass'] for r in result['summary'])):
        raise RuntimeError('Requires every declared positive/negative signal check')
    records = {}
    for name in recipe['main_variants']:
        path = args.build_root/name/'manifest.json'
        if build.sha(path) != result['build_manifest_sha256'][name]:
            raise RuntimeError('Build manifest changed since validation')
        record = json.loads(path.read_text())
        if record['commit'] != commit or build.sha(record['run']) != record['run_sha256']:
            raise RuntimeError('RUN or source identity mismatch')
        if any(build.sha(ROOT/f) != h for f,h in record['sources'].items()):
            raise RuntimeError('Host/kernel sources differ from tested RUN')
        if build.inventory(Path(record['vendor'])) != record['installed']:
            raise RuntimeError('Vendor changed since validation')
        records[name] = record
    build.audit_pairs(records, recipe)
    args.output_root.mkdir(parents=True, exist_ok=False)
    for name in recipe['main_variants'][1:]:
        record = records[name]
        build.audit(record, records['off'], recipe, name)
        subprocess.run(['bash',str(ROOT/'scripts/zip_op.sh'),'greater',record['run']],check=True)
        dest = args.output_root/name; dest.mkdir()
        archive = dest/'greater.zip'
        shutil.copy2(ROOT/'submissions/greater.zip', archive)
        expected = {'greater_zip/'+f.split('operators/greater/',1)[1]:h
                    for f,h in record['sources'].items()}
        expected['greater_zip/'+Path(record['run']).name] = record['run_sha256']
        import hashlib
        with zipfile.ZipFile(archive) as z:
            actual = {f:hashlib.sha256(z.read(f)).hexdigest() for f in z.namelist() if not f.endswith('/')}
        if actual != expected:
            raise RuntimeError('ZIP file set/content mismatch')
        signals = [r for r in result['summary'] if r['probe']==name]
        if {r['expected'] for r in signals} != {'positive','negative'} or not all(r['signal_gate_pass'] for r in signals):
            raise RuntimeError('Missing/failed signal checks')
        manifest = {'kind':'diagnostic_not_optimization', 'name':name, 'source_commit':commit,
            'question':recipe['variants'][name]['question'], 'flags':record['flags'],
            'zip_sha256':build.sha(archive), 'run_sha256':record['run_sha256'],
            'files':actual, 'signals':signals, 'validation_sha256':build.sha(args.measurements/'result.json'),
            'golden_zip_sha256':recipe['golden_zip_sha256']}
        (dest/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        interpretation = recipe.get('oj_interpretation',
            '各包独立回答一个物理范围问题；不能仅凭分数恢复完整shape。')
        (dest/'README.md').write_text(f'''# Greater {name} 诊断包

判定条件：{manifest['question']}，且输出非空。
命中时在同一次launch内执行三遍原executor；其余路径一遍。默认编译关闭。
这是故意放大耗时的独立诊断包，不能替换e143黄金成绩。

源码/RUN提交：`{commit}`。
ZIP SHA256：`{manifest['zip_sha256']}`。
本地B4正负信号、包内源码及RUN身份见manifest.json。

OJ请分别提交{'、'.join(probes)}并记录包名及五个Case分数。
Case2大幅放大支持对应条件；无响应需原控制稳定才能判阴性。
{interpretation}
''')
        print(name+': '+manifest['zip_sha256'],flush=True)


if __name__=='__main__':
    main()
