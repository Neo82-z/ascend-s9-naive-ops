#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
case_dir=""
benchmark_case="two-sided-2024x3000"
dtype="float16"
soc_version="${ASCENDC_NPU_SOC:-Ascend910B1}"
timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
experiment_label="${ASCEND_S9_EXPERIMENT_LABEL:-manual-${timestamp}-p$$}"
build_commit="${ASCEND_S9_TRACE_BUILD_COMMIT:-}"

usage() {
  echo "usage: $0 --case-dir PATH [--case NAME] [--dtype NAME] [--soc-version SOC]" >&2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --case-dir) case_dir="${2:-}"; shift 2 ;;
    --case) benchmark_case="${2:-}"; shift 2 ;;
    --dtype) dtype="${2:-}"; shift 2 ;;
    --soc-version) soc_version="${2:-}"; shift 2 ;;
    *) usage; exit 2 ;;
  esac
done

if [[ -z "${case_dir}" || ! -f "${case_dir}/setup.py" ]]; then
  usage
  exit 2
fi
if [[ ! "${experiment_label}" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "ASCEND_S9_EXPERIMENT_LABEL contains unsafe path characters" >&2
  exit 2
fi

"${repo_root}/scripts/doctor.sh" --device
if ! command -v msprof >/dev/null 2>&1; then
  echo "msprof was not found in PATH" >&2
  exit 1
fi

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
export ASCEND_S9_CUSTOM_OPAPI="${custom_opapi}"

trace_root="${repo_root}/profiles/greater/review-input/${experiment_label}/trace-${benchmark_case}-${timestamp}"
mkdir -p "${trace_root}"
application="python3 ${repo_root}/operators/greater/tests/benchmark_large_shapes.py --case ${benchmark_case} --dtype ${dtype} --warmup 0 --iterations 1"
tooling_commit="$(git -C "${repo_root}" rev-parse --verify HEAD 2>/dev/null || echo uncommitted)"
resolved_build_commit="${build_commit:-${tooling_commit}}"
{
  echo "experiment=${experiment_label}"
  echo "commit=${tooling_commit}"
  echo "tooling_commit=${tooling_commit}"
  echo "build_commit=${resolved_build_commit}"
  echo "case=${benchmark_case}"
  echo "dtype=${dtype}"
  echo "soc_version=${soc_version}"
  echo "local_opp_root=${local_opp_root}"
  echo "custom_opapi=${custom_opapi}"
  echo "ASCEND_CUSTOM_OPP_PATH=${ASCEND_CUSTOM_OPP_PATH}"
  echo "application=${application}"
} > "${trace_root}/trace-identity.txt"
git -C "${repo_root}" diff --binary HEAD > "${trace_root}/dirty.patch"

(
  cd "${case_dir}"
  msprof op simulator \
    --application="${application}" \
    --kernel-name=Greater \
    --launch-count=1 \
    --soc-version="${soc_version}" \
    --output="${trace_root}/raw"
) 2>&1 | tee "${trace_root}/trace.log"

loaded_opapi=$(awk -F= '/^custom_opapi=/ {value=$2} END {print value}' \
  "${trace_root}/trace.log")
if [[ -z "${loaded_opapi}" || \
      "$(realpath "${loaded_opapi}")" != "$(realpath "${custom_opapi}")" ]]; then
  echo "trace loaded an unexpected custom op-api: ${loaded_opapi:-missing}" >&2
  exit 1
fi

kernel_name=$(awk -F': *' \
  '/^[[:space:]]*Op Name:/ {value=$2} END {print value}' \
  "${trace_root}/trace.log")
if [[ -z "${kernel_name}" ]]; then
  kernel_name=$(grep -Eo 'Greater_[0-9]+' "${trace_root}/trace.log" \
    | tail -1 || true)
fi
if [[ -z "${kernel_name}" ]]; then
  kernel_name=$(find "${trace_root}/raw" -print \
    | grep -Eo 'Greater_[0-9]+' | tail -1 || true)
fi
tiling_key=""
if [[ "${kernel_name}" =~ _([0-9]+)$ ]]; then
  tiling_key="${BASH_REMATCH[1]}"
fi
{
  echo "kernel_name=${kernel_name:-unknown}"
  echo "tiling_key=${tiling_key:-unknown}"
} >> "${trace_root}/trace-identity.txt"

find "${trace_root}/raw" -type f -name trace.json -print | LC_ALL=C sort \
  > "${trace_root}/trace-files.txt"
if [[ ! -s "${trace_root}/trace-files.txt" ]]; then
  echo "simulator completed without a trace.json" >&2
  exit 1
fi
while IFS= read -r trace_file; do
  trace_name=$(basename "$(dirname "${trace_file}")")
  python3 "${repo_root}/scripts/analyze-msprof-trace.py" "${trace_file}" \
    > "${trace_root}/${trace_name}-summary.md"
  python3 "${repo_root}/scripts/analyze-msprof-trace.py" "${trace_file}" \
    --format json > "${trace_root}/${trace_name}-summary.json"
done < "${trace_root}/trace-files.txt"

echo "trace_kernel_name=${kernel_name:-unknown}"
echo "trace_tiling_key=${tiling_key:-unknown}"
echo "Instruction trace evidence: ${trace_root}"
