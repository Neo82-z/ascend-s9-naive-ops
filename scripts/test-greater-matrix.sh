#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
case_dir=""
quick=0
large=0

usage() {
  echo "usage: $0 --case-dir PATH [--quick] [--large]" >&2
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
    --large)
      large=1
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

custom_opp_env="${repo_root}/.local-opp/vendors/customize/bin/set_env.bash"
if [[ ! -f "${custom_opp_env}" ]]; then
  echo "Greater custom OPP is not installed: ${custom_opp_env}" >&2
  echo "Build and install the latest custom_*.run package before testing." >&2
  exit 1
fi

# Generated set_env scripts may read ASCEND_CUSTOM_OPP_PATH before defining it.
set +u
# shellcheck disable=SC1090
source "${custom_opp_env}"
set -u

custom_opapi=$(find "${repo_root}/.local-opp" -type f \
  -path '*/op_api/lib/libcust_opapi.so' -print -quit)
if [[ -z "${custom_opapi}" ]]; then
  echo "libcust_opapi.so not found under ${repo_root}/.local-opp" >&2
  exit 1
fi

echo "ASCEND_CUSTOM_OPP_PATH=${ASCEND_CUSTOM_OPP_PATH:-}"
echo "Greater custom op-api: ${custom_opapi}"
export ASCEND_S9_CUSTOM_OPAPI="${custom_opapi}"

args=()
if [[ ${quick} -eq 1 ]]; then
  args+=(--quick)
fi
if [[ ${large} -eq 1 ]]; then
  args+=(--large)
fi

(
  cd "${case_dir}"
  echo "Greater case-local extensions:"
  find "${case_dir}" -maxdepth 4 -type f -name 'custom_ops_lib*.so' -print
  python3 "${repo_root}/operators/greater/tests/test_correctness_matrix.py" "${args[@]}"
)
