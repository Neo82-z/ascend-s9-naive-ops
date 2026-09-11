"""Offline B4 session: frozen packed ZIP -> same-commit OFF / integrated owner."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

p = Path(os.environ['OWNER_PAYLOAD']).resolve()
w = Path(os.environ['OWNER_WORK']).resolve()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def run(command, logfile=None, **kwargs):
    if logfile:
        with logfile.open('w') as stream:
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True, **kwargs)
    else:
        subprocess.run(command, check=True, **kwargs)


handoff = json.loads((p/'handoff-manifest.json').read_text())
for name, digest in handoff['files'].items():
    require(sha(p/name) == digest, 'Payload identity mismatch: '+name)
device = subprocess.check_output(['npu-smi','info'], text=True)
(w/'device-before.txt').write_text(device)
require('910B4' in device, 'Expected physical Ascend910B4')
identity = json.loads((p/'source-ref.json').read_text())
require(identity['commit'] == handoff['source_commit'], 'Source identity mismatch')
src = w/'greater-source'
run(['git','clone','--branch',identity['branch'],str(p/'source.bundle'),str(src)])
require(subprocess.check_output(['git','rev-parse','HEAD'],cwd=src,text=True).strip()
        == identity['commit'], 'Bundle checkout mismatch')
recipe = src/'operators/greater/tests/packed-owner-round.json'
require(sha(recipe) == handoff['recipe_sha256'], 'Recipe identity mismatch')
recipe_data = json.loads(recipe.read_text())

run(['bash',str(src/'scripts/doctor.sh'),'--device'],w/'logs/doctor.log',cwd=src)
print('Building '+', '.join(recipe_data['main_variants'])+' from the same committed source',flush=True)
run([sys.executable,str(src/'scripts/build-physical-probes.py'),
    '--operator','greater','--recipe',str(recipe),
    '--output-root',str(w/'greater-build'),
    '--golden-zip',str(p/'golden-greater.zip'),
    '--reference-zip',str(p/'reference-greater.zip'),'--variants','main','--build','--jobs','4'],
    w/'logs/build.log')

bridges = w/'bridges'
bridges.mkdir()
with tarfile.open(p/'bridge-source.tar.gz') as archive:
    for member in archive:
        target = (bridges/member.name).resolve()
        require(member.isfile() and bridges in target.parents, 'Invalid bridge archive entry')
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(archive.extractfile(member).read())
bridge = bridges/'greater'
wrapper = json.loads((bridge/'previous-identity.json').read_text())
for name,digest in wrapper['sources'].items():
    require(sha(bridge/name) == digest, 'Wrapper source mismatch: '+name)
run([sys.executable,'setup.py','build_ext','--inplace'],w/'logs/bridge-build.log',cwd=bridge)
extensions = list(bridge.glob('custom_ops_lib*.so'))
require(len(extensions) == 1, 'Expected one rebuilt extension')
wrapper.update(extension=str(extensions[0]),extension_sha256=sha(extensions[0]))
(bridge/'identity.json').write_text(json.dumps(wrapper,indent=2)+'\n')

print('Validating 20 accuracy combinations and 12 profile applications',flush=True)
run([sys.executable,str(src/'scripts/validate-greater-packed-owner.py'),
    '--build-root',str(w/'greater-build'),'--extension-dir',str(bridge),
    '--wrapper-identity',str(bridge/'identity.json'),
    '--output-root',str(w/'measurements'),'--run'])
(w/'device-after.txt').write_text(subprocess.check_output(['npu-smi','info'],text=True))
print('MEASUREMENTS COMPLETE; review result before packaging',flush=True)
