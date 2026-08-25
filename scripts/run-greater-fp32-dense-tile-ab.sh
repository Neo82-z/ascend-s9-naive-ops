#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
artifact_root="${ASCEND_S9_GREATER_ARTIFACT_ROOT:-${repo_root}}"
case_dir=""
order="baseline,candidate"
resume_controller=""
experiment="tile"

usage() {
  echo "usage: $0 --case-dir PATH [--order baseline,candidate|candidate,baseline]" \
    "[--experiment tile|double-buffer] [--resume-controller PATH]" >&2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --case-dir) case_dir="${2:-}"; shift 2 ;;
    --order) order="${2:-}"; shift 2 ;;
    --experiment) experiment="${2:-}"; shift 2 ;;
    --resume-controller) resume_controller="${2:-}"; shift 2 ;;
    *) usage; exit 2 ;;
  esac
done
if [[ -z "${case_dir}" || ! -f "${case_dir}/setup.py" ||
      ( "${order}" != "baseline,candidate" &&
        "${order}" != "candidate,baseline" ) ||
      ( "${experiment}" != "tile" &&
        "${experiment}" != "double-buffer" ) ]]; then
  usage
  exit 2
fi
if [[ -z "${ASCEND_S9_EXPECTED_PHYSICAL_SOC:-}" ]]; then
  echo "set ASCEND_S9_EXPECTED_PHYSICAL_SOC explicitly" >&2
  exit 2
fi

mkdir -p "${artifact_root}"
artifact_root="$(realpath "${artifact_root}")"
available_kib=$(df -Pk "${artifact_root}" | awk 'NR == 2 {print $4}')
if [[ ! "${available_kib}" =~ ^[0-9]+$ || "${available_kib}" -lt 3145728 ]]; then
  echo "FP32 dense tile A/B requires at least 3 GiB free under ${artifact_root}" >&2
  echo "available_kib=${available_kib:-unknown}" >&2
  exit 1
fi

cd "${repo_root}"
python3 -m unittest \
  operators/greater/tests/test_dense_tile_model.py \
  operators/greater/tests/test_profile_protocol.py

timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
declare -A experiment_envs
declare -A median_summaries

build_variant() {
  local role="$1"
  local tile_elements="$2"
  local dense_double_buffer="$3"
  local build_log="${controller}/build-${role}.log"
  echo "===== BUILD ${role} fp32_tile=${tile_elements} dense_db=${dense_double_buffer} ====="
  ASCEND_S9_EXPERIMENT_LABEL="fp32-dense-${experiment}-${role}" \
  ASCEND_S9_GREATER_FP32_DENSE_TILE_ELEMENTS="${tile_elements}" \
  ASCEND_S9_GREATER_FP32_DENSE_DOUBLE_BUFFER="${dense_double_buffer}" \
  ASCEND_S9_GREATER_INT32_REUSED_ROW_BATCH=ON \
  ASCEND_S9_GREATER_INT32_MAX_EQ_COMPARE=ON \
  ASCEND_S9_GREATER_INT32_UB_BROADCAST_FLAT=ON \
  ASCEND_S9_SAVE_KERNEL_TEMPS=OFF \
    ./scripts/build-greater-experiment.sh 0 8 ON ON ON \
    2>&1 | tee "${build_log}"

  local experiment_env
  experiment_env=$(sed -n 's/^experiment_env=//p' "${build_log}" | tail -1)
  if [[ -z "${experiment_env}" || ! -f "${experiment_env}" ]]; then
    echo "missing experiment.env for ${role}" >&2
    exit 1
  fi
  experiment_envs["${role}"]="${experiment_env}"
  printf '%s\n' "${experiment_env}" > "${controller}/experiment-env-${role}.txt"
}

if [[ -n "${resume_controller}" ]]; then
  controller="$(realpath "${resume_controller}")"
  if [[ ! -f "${controller}/order.txt" ]]; then
    echo "invalid resume controller: ${controller}" >&2
    exit 1
  fi
  order="$(cat "${controller}/order.txt")"
  if [[ -f "${controller}/experiment.txt" ]]; then
    experiment="$(cat "${controller}/experiment.txt")"
  fi
  for role in baseline candidate; do
    env_file="${controller}/experiment-env-${role}.txt"
    if [[ ! -f "${env_file}" ]]; then
      echo "missing ${role} experiment identity: ${env_file}" >&2
      exit 1
    fi
    experiment_envs["${role}"]="$(cat "${env_file}")"
    if [[ ! -f "${experiment_envs[$role]}" ]]; then
      echo "missing ${role} experiment.env: ${experiment_envs[$role]}" >&2
      exit 1
    fi
  done
  echo "resuming_controller=${controller}"
else
  controller="${artifact_root}/profiles/greater/controllers/fp32-dense-${experiment}-${timestamp}-p$$"
  mkdir -p "${controller}"
  printf '%s\n' "${order}" > "${controller}/order.txt"
  printf '%s\n' "${experiment}" > "${controller}/experiment.txt"
  printf '%s\n' "$(git rev-parse HEAD)" > "${controller}/commit.txt"
  python3 scripts/report-greater-fp32-dense-tiles.py \
    --output-dir "${controller}/coverage" \
    --cores 40 | tee "${controller}/coverage.log"
  if [[ "${experiment}" == "tile" ]]; then
    build_variant baseline 4096 OFF
    build_variant candidate 8192 OFF
  else
    build_variant baseline 4096 OFF
    build_variant candidate 4096 ON
  fi
fi

echo "===== BASELINE TARGETED CORRECTNESS ====="
(
  # shellcheck disable=SC1090
  source "${experiment_envs[baseline]}"
  ./scripts/test-greater-matrix.sh \
    --case-dir "${case_dir}" \
    --quick \
    --large \
    --dtype float32 \
    --case fp32-tile-tail \
    --case large-same-2024x3000
) 2>&1 | tee "${controller}/correctness-baseline.log"

echo "===== CANDIDATE FULL CORRECTNESS ====="
(
  # shellcheck disable=SC1090
  source "${experiment_envs[candidate]}"
  ./scripts/test-greater-matrix.sh --case-dir "${case_dir}" --large
) 2>&1 | tee "${controller}/correctness-candidate.log"

echo "===== CANDIDATE FP32 TILE-TAIL CORRECTNESS ====="
(
  # shellcheck disable=SC1090
  source "${experiment_envs[candidate]}"
  ./scripts/test-greater-matrix.sh \
    --case-dir "${case_dir}" \
    --quick \
    --dtype float32 \
    --case fp32-tile-tail
) 2>&1 | tee "${controller}/correctness-candidate-tail.log"

IFS=',' read -r first_role second_role <<< "${order}"
for role in "${first_role}" "${second_role}"; do
  profile_log="${controller}/profile-${role}.log"
  echo "===== PROFILE ${role} ====="
  (
    # shellcheck disable=SC1090
    source "${experiment_envs[$role]}"
    ASCEND_S9_PROFILE_REPEATS=5 \
      ./scripts/profile-greater-case2.sh \
        --case-dir "${case_dir}" \
        --suite fp32-dense
  ) 2>&1 | tee "${profile_log}"
  median_summary=$(sed -n \
    's/^fp32-dense median profile summary: //p' \
    "${profile_log}" | tail -1)
  if [[ -z "${median_summary}" || ! -f "${median_summary}" ]]; then
    echo "missing median summary for ${role}" >&2
    exit 1
  fi
  median_summaries["${role}"]="${median_summary}"
  printf '%s\n' "${median_summary}" > "${controller}/median-summary-${role}.txt"
done

python3 - \
  "${median_summaries[baseline]}" "${median_summaries[candidate]}" \
  "${controller}/evaluation.json" "${experiment}" <<'PY' | tee "${controller}/evaluation.txt"
import csv
import json
import sys
from pathlib import Path

baseline_path, candidate_path, output_path = map(Path, sys.argv[1:4])
experiment = sys.argv[4]

def load(path):
    with path.open(newline="", encoding="utf-8") as source:
        return {row["label"]: row for row in csv.DictReader(source)}

baseline = load(baseline_path)
candidate = load(candidate_path)
changes = {}
for label in sorted(baseline.keys() & candidate.keys()):
    before = float(baseline[label]["task_duration_us"])
    after = float(candidate[label]["task_duration_us"])
    changes[label] = {
        "baseline_task_us": before,
        "candidate_task_us": after,
        "task_change": (after - before) / before,
        "candidate_core_spread": float(
            candidate[label]["aiv_core_spread_over_mean"] or 0
        ),
    }

targets = (
    "fp32-dense-key0-large",
    "fp32-dense-key0-large-tail",
)
controls = ("fp32-dense-key1-control",)
target_gate = all(changes[label]["task_change"] <= -0.08 for label in targets)
control_gate = all(changes[label]["task_change"] <= 0.05 for label in controls)
spread_gate = all(changes[label]["candidate_core_spread"] <= 0.2 for label in targets)
report = {
    "schema_version": 1,
    "experiment": experiment,
    "baseline_tile_elements": 4096,
    "candidate_tile_elements": 8192 if experiment == "tile" else 4096,
    "candidate_dense_double_buffer": experiment == "double-buffer",
    "changes": changes,
    "minimum_target_improvement": 0.08,
    "maximum_control_regression": 0.05,
    "maximum_core_spread": 0.2,
    "local_candidate_promising": target_gate and control_gate and spread_gate,
}
output_path.write_text(
    json.dumps(report, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
for label, change in changes.items():
    print(
        f"{label:36s} {change['baseline_task_us']:9.3f} -> "
        f"{change['candidate_task_us']:9.3f} "
        f"{change['task_change']:+8.2%}"
    )
print(f"local_candidate_promising={str(report['local_candidate_promising']).lower()}")
PY

echo "FP32_DENSE_TILE_CONTROLLER=${controller}"
echo "FP32_DENSE_CONTROLLER=${controller}"
echo "FP32_DENSE_EXPERIMENT=${experiment}"
echo "BASELINE_EXPERIMENT_ENV=${experiment_envs[baseline]}"
echo "CANDIDATE_EXPERIMENT_ENV=${experiment_envs[candidate]}"
