#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
operator_name=""
case_dir=""
case_number=""

usage() {
  echo "usage: $0 --op {greater|square_sum_v1} --case-dir PATH --case NUMBER" >&2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --op)
      operator_name="${2:-}"
      shift 2
      ;;
    --case-dir)
      case_dir="${2:-}"
      shift 2
      ;;
    --case)
      case_number="${2:-}"
      shift 2
      ;;
    *)
      usage
      exit 2
      ;;
  esac
done

case "${operator_name}" in
  greater|square_sum_v1)
    ;;
  *)
    usage
    exit 2
    ;;
esac

if [[ -z "${case_dir}" || -z "${case_number}" ]]; then
  usage
  exit 2
fi

if [[ ! -f "${case_dir}/run.sh" ]]; then
  echo "official runner not found: ${case_dir}/run.sh" >&2
  exit 1
fi

"${repo_root}/scripts/doctor.sh" --device

timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
commit="$(git -C "${repo_root}" rev-parse --verify HEAD 2>/dev/null || echo uncommitted)"
state="clean"
if [[ -n "$(git -C "${repo_root}" status --porcelain --untracked-files=all)" ]]; then
  state="dirty"
fi

result_dir="${repo_root}/results/${operator_name}"
log_path="${result_dir}/${timestamp}-case${case_number}.log"
mkdir -p "${result_dir}"

{
  echo "timestamp_utc=${timestamp}"
  echo "commit=${commit}"
  echo "worktree=${state}"
  echo "operator=${operator_name}"
  echo "case=${case_number}"
  echo "runner=${case_dir}/run.sh"
  if command -v npu-smi >/dev/null 2>&1; then
    npu-smi info
  fi
  (
    cd "${case_dir}"
    bash run.sh "${case_number}"
  )
} 2>&1 | tee "${log_path}"

if grep -Eq '\[ERROR\] result error|verify result failed' "${log_path}"; then
  echo "accuracy failed; see ${log_path}" >&2
  exit 1
fi

if ! grep -q 'verify result pass' "${log_path}"; then
  echo "accuracy result marker is missing; see ${log_path}" >&2
  exit 1
fi

echo "benchmark log: ${log_path}"
