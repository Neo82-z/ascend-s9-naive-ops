#!/usr/bin/env python3
"""Create a local, self-contained B4 handoff. Does not connect or build an NPU RUN."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / 'operators/greater/tests/packed-owner-round.json'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous-delivery', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip():
        raise RuntimeError('Commit the source before preparing the handoff')
    previous = args.previous_delivery.resolve()
    source = previous / 'payload'
    recipe = json.loads(RECIPE.read_text())
    originals = {'golden-greater.zip': source / 'golden-greater.zip',
                 'reference-greater.zip': previous / 'release/greater.zip'}
    for name, field in [('golden-greater.zip', 'golden_zip_sha256'),
                        ('reference-greater.zip', 'reference_zip_sha256')]:
        if sha(originals[name]) != recipe[field]:
            raise RuntimeError('Wrong immutable control: ' + name)
    old_handoff = json.loads((source / 'handoff-manifest.json').read_text())
    for name in ('bridge-source.tar.gz', 'env-b4.sh', 'select-strict-cann-environment.sh'):
        if sha(source / name) != old_handoff['files'][name]:
            raise RuntimeError('Prior handoff modified: ' + name)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    branch = subprocess.check_output(['git', 'branch', '--show-current'], cwd=ROOT, text=True).strip()
    if not branch:
        raise RuntimeError('Handoff requires a named branch')
    subprocess.run(['git', 'bundle', 'create', str(output / 'source.bundle'), branch], cwd=ROOT, check=True)
    subprocess.run(['git', 'bundle', 'verify', str(output / 'source.bundle')], cwd=ROOT, check=True)
    (output / 'source-ref.json').write_text(json.dumps({'branch': branch, 'commit': commit}, indent=2) + '\n')
    for name, path in originals.items():
        shutil.copy2(path, output / name)
    for name in ('bridge-source.tar.gz', 'env-b4.sh', 'select-strict-cann-environment.sh'):
        shutil.copy2(source / name, output / name)
    shutil.copy2(ROOT / 'scripts/run-greater-packed-owner-b4.py', output / 'build-validate.py')
    # env-b4.sh is the already-used B4/CANN environment; its two task-specific
    # variable names remain compatible with that exact, hash-checked script.
    (output / 'run-b4.sh').write_text('''#!/usr/bin/env bash
set -euo pipefail
row_layout_payload="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
row_layout_work="${1:-/cache/greater-packed-owner-20260911}"
if [[ -e "$row_layout_work" ]]; then
  echo "Work directory already exists; choose a fresh path: $row_layout_work" >&2
  exit 1
fi
mkdir -p "$row_layout_work/logs" "$row_layout_work/tmp"
export OWNER_PAYLOAD="$row_layout_payload" OWNER_WORK="$row_layout_work"
source "$row_layout_payload/env-b4.sh"
python3 "$row_layout_payload/build-validate.py"
''')
    manifest = {'source_commit': commit, 'recipe_sha256': sha(RECIPE),
                'status': 'local_handoff_only_not_NPU_validated',
                'files': {p.name: sha(p) for p in sorted(output.iterdir()) if p.is_file()}}
    (output / 'handoff-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(output)


if __name__ == '__main__':
    main()
