#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
case_dir=""
quick=0

usage() {
  echo "usage: $0 --case-dir PATH [--quick]" >&2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --case-dir)
      case_dir="${2:-}"
      shift 2
      ;;
    --quick)
      quick=1
      shift
      ;;
    *)
      usage
      exit 2
      ;;
  esac
done

if [[ -z "${case_dir}" || ! -d "${case_dir}" ]]; then
  usage
  exit 2
fi

if [[ ! -f "${case_dir}/setup.py" ]]; then
  echo "Greater case extension not found: ${case_dir}/setup.py" >&2
  exit 1
fi

"${repo_root}/scripts/doctor.sh" --device

args=()
if [[ ${quick} -eq 1 ]]; then
  args+=(--quick)
fi

(
  cd "${case_dir}"
  echo "Greater case-local extensions:"
  find "${case_dir}" -maxdepth 4 -type f -name 'custom_ops_lib*.so' -print
  python3 "${repo_root}/operators/greater/tests/test_correctness_matrix.py" "${args[@]}"
)
