#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
operator_name=""
run_file=""
allow_dirty=0

usage() {
  echo "usage: $0 --op greater --run PATH [--allow-dirty]" >&2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --op)
      operator_name="${2:-}"
      shift 2
      ;;
    --run)
      run_file="${2:-}"
      shift 2
      ;;
    --allow-dirty)
      allow_dirty=1
      shift
      ;;
    *)
      usage
      exit 2
      ;;
  esac
done

if [[ "${operator_name}" != "greater" || -z "${run_file}" ]]; then
  usage
  exit 2
fi

if [[ ! -f "${run_file}" || "${run_file}" != *.run ]]; then
  echo "run package does not exist or does not end in .run: ${run_file}" >&2
  exit 1
fi

state="clean"
if [[ -n "$(git -C "${repo_root}" status --porcelain --untracked-files=all)" ]]; then
  state="dirty"
fi

if [[ "${allow_dirty}" -eq 0 && "${state}" == "dirty" ]]; then
  echo "refusing to stage a dirty worktree; commit first or pass --allow-dirty" >&2
  exit 1
fi

commit="$(git -C "${repo_root}" rev-parse --verify HEAD)"
short_commit="$(git -C "${repo_root}" rev-parse --short=12 HEAD)"
timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
stage_dir="${repo_root}/submissions/${operator_name}-${timestamp}-${short_commit}"

mkdir -p "${stage_dir}"
cp -R "${repo_root}/operators/${operator_name}/op_host" "${stage_dir}/op_host"
cp -R "${repo_root}/operators/${operator_name}/op_kernel" "${stage_dir}/op_kernel"
cp "${run_file}" "${stage_dir}/"

if command -v sha256sum >/dev/null 2>&1; then
  run_hash="$(sha256sum "${run_file}" | awk '{print $1}')"
else
  run_hash="$(shasum -a 256 "${run_file}" | awk '{print $1}')"
fi

run_name="$(basename "${run_file}")"

hash_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

{
  echo "operator=${operator_name}"
  echo "commit=${commit}"
  echo "worktree=${state}"
  echo "created_utc=${timestamp}"
  echo "run_file=${run_name}"
  echo "run_sha256=${run_hash}"
  echo "source_sha256_begin"
  (
    cd "${stage_dir}"
    find op_host op_kernel -type f -print | LC_ALL=C sort | while IFS= read -r source_file; do
      echo "$(hash_file "${source_file}")  ${source_file}"
    done
  )
  echo "source_sha256_end"
  echo "final_zip=use organizer-provided packaging script"
} > "${stage_dir}/MANIFEST.txt"

echo "submission staged: ${stage_dir}"
echo "next: inspect MANIFEST.txt, then run:"
echo "  ${repo_root}/scripts/zip_op.sh ${operator_name} ${run_file}"
