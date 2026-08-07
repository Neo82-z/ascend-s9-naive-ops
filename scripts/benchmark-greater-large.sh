#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
case_dir=""
benchmark_case="same-2024x3000"
dtype="float16"
warmup=5
iterations=30

usage() {
  echo "usage: $0 --case-dir PATH [--case NAME|all|case2-diagnostic] [--dtype DTYPE|case2-diagnostic] [--warmup N] [--iterations N]" >&2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --case-dir)
      case_dir="${2:-}"
      shift 2
      ;;
    --case)
      benchmark_case="${2:-}"
      shift 2
      ;;
    --dtype)
      dtype="${2:-}"
      shift 2
      ;;
    --warmup)
      warmup="${2:-}"
      shift 2
      ;;
    --iterations)
      iterations="${2:-}"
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

"${repo_root}/scripts/doctor.sh" --device

custom_opp_env="${repo_root}/.local-opp/vendors/customize/bin/set_env.bash"
if [[ ! -f "${custom_opp_env}" ]]; then
  echo "Greater custom OPP is not installed: ${custom_opp_env}" >&2
  exit 1
fi

# Some generated set_env scripts read an unset variable; temporarily disable
# nounset while sourcing, then restore the script's strict mode.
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
export ASCEND_S9_CUSTOM_OPAPI="${custom_opapi}"

timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
log_dir="${repo_root}/results/greater"
log_path="${log_dir}/${timestamp}-large-${benchmark_case}-${dtype}.log"
mkdir -p "${log_dir}"

{
  echo "timestamp_utc=${timestamp}"
  echo "commit=$(git -C "${repo_root}" rev-parse --verify HEAD 2>/dev/null || echo uncommitted)"
  if [[ -n "$(git -C "${repo_root}" status --porcelain --untracked-files=all)" ]]; then
    echo "worktree=dirty"
  else
    echo "worktree=clean"
  fi
  echo "case=${benchmark_case}"
  echo "dtype=${dtype}"
  if command -v npu-smi >/dev/null 2>&1; then
    npu-smi info
  fi
  (
    cd "${case_dir}"
    python3 "${repo_root}/operators/greater/tests/benchmark_large_shapes.py" \
      --case "${benchmark_case}" \
      --dtype "${dtype}" \
      --warmup "${warmup}" \
      --iterations "${iterations}"
  )
} 2>&1 | tee "${log_path}"

echo "large-shape benchmark log: ${log_path}"
