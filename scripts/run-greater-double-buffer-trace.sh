#!/usr/bin/env bash
set -euo pipefail

# Collect four matched simulator traces from a completed double-buffer A/B
# controller and compare key 9 against key 11/key 10 core by core.  Reusing the
# controller's experiment.env files guarantees that trace and hardware profile
# load the same independently built OPP installations.

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
case_dir=""
controller_root=""
soc_version="${ASCENDC_NPU_SOC:-Ascend910B1}"

usage() {
  cat >&2 <<'EOF'
usage: run-greater-double-buffer-trace.sh \
  --case-dir PATH --controller PATH [--soc-version SOC]

The controller must be a completed run-greater-double-buffer-ab.sh output and
contain experiment-envs.txt plus an evaluation that retained one key-9 OFF
build and one key-10/11 ON build.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --case-dir)
      case_dir="${2:-}"
      shift 2
      ;;
    --controller)
      controller_root="${2:-}"
      shift 2
      ;;
    --soc-version)
      soc_version="${2:-}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      usage
      exit 2
      ;;
  esac
done

if [[ -z "${case_dir}" || ! -f "${case_dir}/setup.py" ]]; then
  echo "Greater official case directory is invalid: ${case_dir:-missing}" >&2
  exit 2
fi
if [[ -z "${controller_root}" || \
      ! -f "${controller_root}/experiment-envs.txt" || \
      ! -f "${controller_root}/evaluation.txt" ]]; then
  echo "completed double-buffer controller is invalid: ${controller_root:-missing}" >&2
  exit 2
fi
if ! grep -Fx 'retain_double_buffer=true' \
  "${controller_root}/evaluation.txt" >/dev/null; then
  echo "controller did not retain the double-buffer candidate" >&2
  exit 1
fi

case_dir="$(cd "${case_dir}" && pwd)"
controller_root="$(cd "${controller_root}" && pwd)"
timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
comparison_root="${controller_root}/instruction-trace-${timestamp}-p$$"
mkdir -p "${comparison_root}"
trace_manifest="${comparison_root}/trace-manifest.txt"
: > "${trace_manifest}"

experiment_envs=()
while IFS= read -r experiment_env; do
  if [[ -n "${experiment_env}" ]]; then
    experiment_envs+=("${experiment_env}")
  fi
done < "${controller_root}/experiment-envs.txt"
if [[ "${#experiment_envs[@]}" -ne 2 ]]; then
  echo "controller must contain exactly two experiment environments" >&2
  exit 1
fi

cases=(
  "middle-axis-2024x30x100"
  "reverse-middle-axis-2024x30x100"
)

for experiment_env in "${experiment_envs[@]}"; do
  if [[ ! -f "${experiment_env}" ]]; then
    echo "experiment environment no longer exists: ${experiment_env}" >&2
    exit 1
  fi

  metadata="$(
    set -euo pipefail
    # shellcheck disable=SC1090
    source "${experiment_env}"
    cache="${ASCEND_S9_EXPERIMENT_BUILD_DIR}/CMakeCache.txt"
    if grep -Eq \
      '^ASCEND_S9_GREATER_INNER_RUN_DOUBLE_BUFFER:BOOL=ON$' "${cache}"; then
      mode=ON
    elif grep -Eq \
      '^ASCEND_S9_GREATER_INNER_RUN_DOUBLE_BUFFER:BOOL=OFF$' "${cache}"; then
      mode=OFF
    else
      echo "double-buffer CMake setting is missing" >&2
      exit 1
    fi
    printf '%s|%s|%s\n' \
      "${mode}" \
      "${ASCEND_S9_EXPERIMENT_LABEL}" \
      "${ASCEND_S9_EXPERIMENT_BUILD_DIR}"
  )"
  IFS='|' read -r mode experiment_label experiment_build_dir <<< "${metadata}"

  for benchmark_case in "${cases[@]}"; do
    trace_log="${comparison_root}/${mode}-${benchmark_case}.log"
    (
      set -euo pipefail
      # shellcheck disable=SC1090
      source "${experiment_env}"
      cd "${repo_root}"
      ./scripts/trace-greater-experiment.sh \
        --case-dir "${case_dir}" \
        --case "${benchmark_case}" \
        --dtype float16 \
        --soc-version "${soc_version}"
    ) 2>&1 | tee "${trace_log}"

    trace_root="$({
      sed -n 's/^Instruction trace evidence: //p' "${trace_log}" || true
    } | tail -1)"
    tiling_key="$({
      sed -n 's/^trace_tiling_key=//p' "${trace_log}" || true
    } | tail -1)"
    if [[ -z "${trace_root}" || ! -d "${trace_root}" ]]; then
      echo "instruction trace evidence is missing for ${mode}/${benchmark_case}" >&2
      exit 1
    fi

    expected_key=9
    if [[ "${mode}" == "ON" && \
          "${benchmark_case}" == "middle-axis-2024x30x100" ]]; then
      expected_key=11
    elif [[ "${mode}" == "ON" && \
            "${benchmark_case}" == "reverse-middle-axis-2024x30x100" ]]; then
      expected_key=10
    fi
    if [[ "${tiling_key}" != "${expected_key}" ]]; then
      echo "unexpected trace tiling key for ${mode}/${benchmark_case}: " \
        "expected ${expected_key}, got ${tiling_key:-missing}" >&2
      exit 1
    fi

    printf '%s|%s|%s|%s|%s|%s\n' \
      "${mode}" \
      "${benchmark_case}" \
      "${tiling_key}" \
      "${experiment_label}" \
      "${experiment_build_dir}" \
      "${trace_root}" >> "${trace_manifest}"
  done
done

trace_root_for() {
  local wanted_mode=$1
  local wanted_case=$2
  awk -F'|' \
    -v mode="${wanted_mode}" -v benchmark_case="${wanted_case}" \
    '$1 == mode && $2 == benchmark_case {print $6}' \
    "${trace_manifest}"
}

for benchmark_case in "${cases[@]}"; do
  baseline_root="$(trace_root_for OFF "${benchmark_case}")"
  candidate_root="$(trace_root_for ON "${benchmark_case}")"
  if [[ -z "${baseline_root}" || -z "${candidate_root}" ]]; then
    echo "trace pair is incomplete for ${benchmark_case}" >&2
    exit 1
  fi
  if [[ "${benchmark_case}" == "middle-axis-2024x30x100" ]]; then
    candidate_key=11
  else
    candidate_key=10
  fi
  python3 "${repo_root}/scripts/compare-greater-traces.py" \
    "${baseline_root}" \
    "${candidate_root}" \
    --baseline-label key9/OFF \
    --candidate-label "key${candidate_key}/ON" \
    --output "${comparison_root}/${benchmark_case}-comparison.md" \
    | tee "${comparison_root}/${benchmark_case}-comparison.stdout.md"
done

{
  echo "commit=$(git -C "${repo_root}" rev-parse --verify HEAD)"
  echo "controller=${controller_root}"
  echo "case_dir=${case_dir}"
  echo "soc_version=${soc_version}"
  echo "trace_manifest=${trace_manifest}"
} > "${comparison_root}/comparison-identity.txt"

echo "Double-buffer instruction comparison: ${comparison_root}"
