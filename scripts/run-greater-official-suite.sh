#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
case_dir=""
timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
experiment_label="${ASCEND_S9_EXPERIMENT_LABEL:-manual-${timestamp}-p$$}"

usage() {
  echo "usage: $0 --case-dir PATH" >&2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --case-dir) case_dir="${2:-}"; shift 2 ;;
    *) usage; exit 2 ;;
  esac
done
if [[ -z "${case_dir}" || ! -f "${case_dir}/run.sh" ]]; then
  usage
  exit 2
fi
if [[ ! "${experiment_label}" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "ASCEND_S9_EXPERIMENT_LABEL contains unsafe path characters" >&2
  exit 2
fi

"${repo_root}/scripts/doctor.sh" --device
local_opp_root="${ASCEND_S9_LOCAL_OPP_ROOT:-${repo_root}/.local-opp}"
custom_opp_env="${local_opp_root}/vendors/customize/bin/set_env.bash"
if [[ ! -f "${custom_opp_env}" ]]; then
  echo "Greater custom OPP is not installed: ${custom_opp_env}" >&2
  exit 1
fi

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

suite_root="${repo_root}/profiles/greater/review-input/${experiment_label}/official-${timestamp}"
mkdir -p "${suite_root}"
git -C "${repo_root}" status --short --untracked-files=all \
  > "${suite_root}/git-status.txt"
git -C "${repo_root}" diff --binary HEAD > "${suite_root}/dirty.patch"
env | LC_ALL=C sort | awk -F= '
  $1 ~ /^ASCEND_/ ||
  $1 == "PATH" || $1 == "LD_LIBRARY_PATH" || $1 == "PYTHONPATH"
' > "${suite_root}/environment.txt"
if command -v npu-smi >/dev/null 2>&1; then
  npu-smi info > "${suite_root}/npu-smi-info.txt" 2>&1 || true
  npu-smi info -t common -i "${ASCEND_S9_DEVICE_ID:-0}" \
    > "${suite_root}/npu-smi-common.txt" 2>&1 || true
  npu-smi info -t board -i "${ASCEND_S9_DEVICE_ID:-0}" \
    > "${suite_root}/npu-smi-board.txt" 2>&1 || true
fi
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum "${custom_opapi}" > "${suite_root}/custom-opapi.sha256"
fi
{
  echo "experiment=${experiment_label}"
  echo "commit=$(git -C "${repo_root}" rev-parse --verify HEAD 2>/dev/null || echo uncommitted)"
  echo "case_dir=${case_dir}"
  echo "local_opp_root=${local_opp_root}"
  echo "custom_opapi=${custom_opapi}"
  echo "ASCEND_CUSTOM_OPP_PATH=${ASCEND_CUSTOM_OPP_PATH}"
} > "${suite_root}/official-identity.txt"

summary_csv="${suite_root}/official-summary.csv"
echo "case,status,time_use_raw,time_us" > "${summary_csv}"
for case_number in 1 2 3 4 5; do
  log_path="${suite_root}/case-${case_number}.log"
  (
    cd "${case_dir}"
    bash run.sh "${case_number}"
  ) 2>&1 | tee "${log_path}"
  if ! grep -q "case${case_number} verify result pass" "${log_path}"; then
    echo "official case ${case_number} accuracy marker is missing" >&2
    exit 1
  fi
  if ! grep -q "Operator performance and accuracy have passed" "${log_path}"; then
    echo "official case ${case_number} acceptance marker is missing" >&2
    exit 1
  fi
  time_use=$(sed -n 's/.*time_use = \([0-9.][0-9.]*\).*/\1/p' \
    "${log_path}" | tail -n 1)
  if [[ -z "${time_use}" ]]; then
    echo "official case ${case_number} has no time_use" >&2
    exit 1
  fi
  time_us=$(awk -v value="${time_use}" 'BEGIN {printf "%.6f", value / 1000000.0}')
  echo "${case_number},pass,${time_use},${time_us}" >> "${summary_csv}"
done

total_us=$(awk -F, 'NR > 1 {sum += $4} END {printf "%.6f", sum}' \
  "${summary_csv}")
echo "total_us=${total_us}" | tee "${suite_root}/official-total.txt"
case_extension=$(find "${case_dir}" -maxdepth 5 -type f \
  -name 'custom_ops_lib*.so' -print -quit)
if [[ -n "${case_extension}" ]] && command -v ldd >/dev/null 2>&1; then
  ldd "${case_extension}" > "${suite_root}/case-extension-ldd.txt" 2>&1 || true
fi
echo "Official suite evidence: ${suite_root}"
