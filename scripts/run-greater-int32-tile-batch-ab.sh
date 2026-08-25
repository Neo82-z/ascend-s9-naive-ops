#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
artifact_root="${ASCEND_S9_GREATER_ARTIFACT_ROOT:-${repo_root}}"
case_dir=""
order="baseline,candidate"

usage() {
  echo "usage: $0 --case-dir PATH [--order baseline,candidate|candidate,baseline]" >&2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --case-dir)
      case_dir="${2:-}"
      shift 2
      ;;
    --order)
      order="${2:-}"
      shift 2
      ;;
    *)
      usage
      exit 2
      ;;
  esac
done

if [[ -z "${case_dir}" || ! -f "${case_dir}/setup.py" ]]; then
  usage
  exit 2
fi
if [[ "${order}" != "baseline,candidate" && \
      "${order}" != "candidate,baseline" ]]; then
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
  echo "tile×batch A/B requires at least 3 GiB free under ${artifact_root}" >&2
  echo "available_kib=${available_kib:-unknown}" >&2
  exit 1
fi

cd "${repo_root}"
python3 -m unittest \
  operators/greater/tests/test_inner_run_model.py \
  operators/greater/tests/test_int32_tile_batch_evaluator.py

timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
controller="${artifact_root}/profiles/greater/controllers/int32-tile-batch-${timestamp}-p$$"
mkdir -p "${controller}"
printf '%s\n' "${order}" > "${controller}/order.txt"
printf '%s\n' "$(git rev-parse HEAD)" > "${controller}/commit.txt"

declare -A experiment_envs
declare -A build_identities
declare -A median_summaries

build_variant() {
  local role="$1"
  local tile_cap="$2"
  local build_log="${controller}/build-${role}.log"
  echo "===== BUILD ${role} tile_cap=${tile_cap} ====="
  ASCEND_S9_EXPERIMENT_LABEL="int32-tile-batch-${role}" \
  ASCEND_S9_GREATER_INT32_REUSED_ROW_BATCH=ON \
  ASCEND_S9_GREATER_INT32_MAX_EQ_COMPARE=ON \
  ASCEND_S9_GREATER_INT32_UB_BROADCAST_FLAT=ON \
  ASCEND_S9_GREATER_INT32_MAX_TILE_ELEMENTS="${tile_cap}" \
  ASCEND_S9_SAVE_KERNEL_TEMPS=OFF \
    ./scripts/build-greater-experiment.sh 40 8 OFF OFF OFF \
    2>&1 | tee "${build_log}"

  local experiment_env
  experiment_env=$(sed -n 's/^experiment_env=//p' "${build_log}" | tail -1)
  if [[ -z "${experiment_env}" || ! -f "${experiment_env}" ]]; then
    echo "missing experiment.env for ${role}" >&2
    exit 1
  fi
  experiment_envs["${role}"]="${experiment_env}"
  # shellcheck disable=SC1090
  source "${experiment_env}"
  build_identities["${role}"]="${ASCEND_S9_BUILD_IDENTITY}"
  printf '%s\n' "${experiment_env}" > "${controller}/experiment-env-${role}.txt"
  printf '%s\n' "${ASCEND_S9_BUILD_IDENTITY}" > "${controller}/build-identity-${role}.txt"
}

build_variant baseline 4096
build_variant candidate 0

echo "===== BASELINE TARGETED CORRECTNESS ====="
(
  # shellcheck disable=SC1090
  source "${experiment_envs[baseline]}"
  ./scripts/test-greater-matrix.sh \
    --case-dir "${case_dir}" \
    --large \
    --dtype int32 \
    --case int32-tile-batch-reuse-other-80x8x9001 \
    --case int32-tile-batch-reuse-self-80x8x9001
) 2>&1 | tee "${controller}/correctness-baseline.log"

echo "===== CANDIDATE FULL CORRECTNESS ====="
(
  # shellcheck disable=SC1090
  source "${experiment_envs[candidate]}"
  ./scripts/test-greater-matrix.sh \
    --case-dir "${case_dir}" \
    --large
) 2>&1 | tee "${controller}/correctness-candidate.log"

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
        --suite int32-tile-batch
  ) 2>&1 | tee "${profile_log}"
  median_summary=$(sed -n \
    's/^int32-tile-batch median profile summary: //p' \
    "${profile_log}" | tail -1)
  if [[ -z "${median_summary}" || ! -f "${median_summary}" ]]; then
    echo "missing median summary for ${role}" >&2
    exit 1
  fi
  median_summaries["${role}"]="${median_summary}"
  printf '%s\n' "${median_summary}" > "${controller}/median-summary-${role}.txt"
done

python3 ./scripts/evaluate-greater-int32-tile-batch.py \
  --baseline-summary "${median_summaries[baseline]}" \
  --candidate-summary "${median_summaries[candidate]}" \
  --baseline-build-identity "${build_identities[baseline]}" \
  --candidate-build-identity "${build_identities[candidate]}" \
  --output-json "${controller}/evaluation.json" \
  | tee "${controller}/evaluation.txt"

echo "INT32_TILE_BATCH_CONTROLLER=${controller}"
echo "BASELINE_EXPERIMENT_ENV=${experiment_envs[baseline]}"
echo "CANDIDATE_EXPERIMENT_ENV=${experiment_envs[candidate]}"
