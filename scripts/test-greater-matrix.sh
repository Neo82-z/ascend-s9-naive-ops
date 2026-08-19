#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
artifact_root="${ASCEND_S9_GREATER_ARTIFACT_ROOT:-${repo_root}}"
mkdir -p "${artifact_root}"
artifact_root="$(realpath "${artifact_root}")"
case_dir=""
quick=0
large=0
case_filters=()
dtype_filters=()

usage() {
  echo "usage: $0 --case-dir PATH [--quick] [--large]" \
    "[--case NAME] [--dtype NAME]" >&2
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
    --case)
      case_filters+=("${2:-}")
      shift 2
      ;;
    --dtype)
      dtype_filters+=("${2:-}")
      shift 2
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

local_opp_root="${ASCEND_S9_LOCAL_OPP_ROOT:-${repo_root}/.local-opp}"
custom_opp_env="${local_opp_root}/vendors/customize/bin/set_env.bash"
if [[ ! -f "${custom_opp_env}" ]]; then
  echo "Greater custom OPP is not installed: ${custom_opp_env}" >&2
  echo "Build and install the latest custom_*.run package before testing." >&2
  exit 1
fi

# Do not let a previously sourced candidate win lookup precedence. The selected
# experiment owns the entire custom OPP search path for this process.
filtered_ld_library_path=""
IFS=':' read -r -a ld_entries <<< "${LD_LIBRARY_PATH:-}"
for ld_entry in "${ld_entries[@]}"; do
  if [[ -z "${ld_entry}" || "${ld_entry}" == *'/vendors/customize'* ]]; then
    continue
  fi
  filtered_ld_library_path="${filtered_ld_library_path:+${filtered_ld_library_path}:}${ld_entry}"
done
export LD_LIBRARY_PATH="${filtered_ld_library_path}"
export ASCEND_CUSTOM_OPP_PATH=""
set +u
# shellcheck disable=SC1090
source "${custom_opp_env}"
set -u
export ASCEND_CUSTOM_OPP_PATH="${local_opp_root}/vendors/customize"

custom_opapi=$(find "${local_opp_root}" -type f \
  -path '*/op_api/lib/libcust_opapi.so' -print -quit)
if [[ -z "${custom_opapi}" ]]; then
  echo "libcust_opapi.so not found under ${local_opp_root}" >&2
  exit 1
fi

echo "ASCEND_CUSTOM_OPP_PATH=${ASCEND_CUSTOM_OPP_PATH:-}"
echo "Greater custom op-api: ${custom_opapi}"
export ASCEND_S9_CUSTOM_OPAPI="${custom_opapi}"

timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
experiment_label="${ASCEND_S9_EXPERIMENT_LABEL:-manual-${timestamp}-p$$}"
if [[ ! "${experiment_label}" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "ASCEND_S9_EXPERIMENT_LABEL contains unsafe path characters" >&2
  exit 2
fi
correctness_root="${artifact_root}/profiles/greater/review-input/${experiment_label}/correctness-${timestamp}"
mkdir -p "${correctness_root}"
git -C "${repo_root}" status --short --untracked-files=all \
  > "${correctness_root}/git-status.txt"
git -C "${repo_root}" diff --binary HEAD \
  > "${correctness_root}/dirty.patch"
"${repo_root}/scripts/capture-safe-environment.sh" \
  > "${correctness_root}/environment.txt"
{
  echo "experiment=${experiment_label}"
  echo "artifact_root=${artifact_root}"
  echo "commit=$(git -C "${repo_root}" rev-parse --verify HEAD 2>/dev/null || echo uncommitted)"
  echo "case_dir=${case_dir}"
  echo "local_opp_root=${local_opp_root}"
  echo "custom_opapi=${custom_opapi}"
  echo "ASCEND_CUSTOM_OPP_PATH=${ASCEND_CUSTOM_OPP_PATH}"
  echo "quick=${quick}"
  echo "large=${large}"
  echo "case_filters=${case_filters[*]:-}"
  echo "dtype_filters=${dtype_filters[*]:-}"
} > "${correctness_root}/correctness-identity.txt"
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum "${custom_opapi}" > "${correctness_root}/custom-opapi.sha256"
fi

args=()
if [[ ${quick} -eq 1 ]]; then
  args+=(--quick)
fi
if [[ ${large} -eq 1 ]]; then
  args+=(--large)
fi
for case_filter in "${case_filters[@]}"; do
  args+=(--case "${case_filter}")
done
for dtype_filter in "${dtype_filters[@]}"; do
  args+=(--dtype "${dtype_filter}")
done

(
  cd "${case_dir}"
  echo "Greater case-local extensions:"
  find "${case_dir}" -maxdepth 4 -type f -name 'custom_ops_lib*.so' -print
  python3 "${repo_root}/operators/greater/tests/test_correctness_matrix.py" "${args[@]}"
) 2>&1 | tee "${correctness_root}/correctness.log"

loaded_opapi=$(awk -F': ' \
  '/^custom op-api loaded:/ {value=$2} END {print value}' \
  "${correctness_root}/correctness.log")
if [[ -z "${loaded_opapi}" || \
      "$(realpath "${loaded_opapi}")" != "$(realpath "${custom_opapi}")" ]]; then
  echo "correctness run loaded an unexpected custom op-api: ${loaded_opapi:-missing}" >&2
  exit 1
fi

echo "Correctness evidence: ${correctness_root}"
