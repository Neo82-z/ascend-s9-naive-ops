#!/usr/bin/env bash
set -Eeuo pipefail

# Build and verify a Greater submission from an exact Git commit in an
# isolated worktree.  Final artifacts are copied back to the checkout that
# owns this script, so an old local OPP or untracked profiling log cannot
# contaminate the package.

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
case_dir=""
commit_ref="HEAD"
destination_root="${repo_root}/submissions"
keep_worktree=0

usage() {
  cat >&2 <<'EOF'
usage: package-greater-submission.sh --case-dir PATH [options]

Options:
  --commit REF       exact commit to package (default: HEAD)
  --destination DIR  final archive/evidence directory
                     (default: <repo>/submissions)
  --keep-worktree    preserve the isolated worktree after success
  -h, --help         show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --case-dir)
      case_dir="${2:-}"
      shift 2
      ;;
    --commit)
      commit_ref="${2:-}"
      shift 2
      ;;
    --destination)
      destination_root="${2:-}"
      shift 2
      ;;
    --keep-worktree)
      keep_worktree=1
      shift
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

if [[ -z "${case_dir}" || ! -f "${case_dir}/setup.py" || \
      ! -f "${case_dir}/run.sh" ]]; then
  echo "Greater official case directory is invalid: ${case_dir:-missing}" >&2
  exit 2
fi

for required_command in git cmake python3 sha256sum unzip diff cmp realpath; do
  if ! command -v "${required_command}" >/dev/null 2>&1; then
    echo "required command was not found: ${required_command}" >&2
    exit 1
  fi
done

case_dir="$(realpath "${case_dir}")"
mkdir -p "${destination_root}"
destination_root="$(realpath "${destination_root}")"

resolved_commit="$(
  git -C "${repo_root}" rev-parse --verify "${commit_ref}^{commit}"
)"
short_commit="$(
  git -C "${repo_root}" rev-parse --short=12 "${resolved_commit}"
)"
timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
run_id="${timestamp}-p$$"

work_base="${ASCEND_S9_SUBMISSION_WORK_ROOT:-$(dirname "${repo_root}")}"
workspace_parent="$(
  mktemp -d "${work_base}/.ascend-s9-greater-submit-${short_commit}.XXXXXX"
)"
clean_repo="${workspace_parent}/repo"
worktree_added=0
completed=0

finish() {
  local rc=$?
  trap - EXIT
  set +e
  if [[ "${completed}" -eq 1 && "${keep_worktree}" -eq 0 && \
        "${worktree_added}" -eq 1 ]]; then
    cd "${repo_root}" || true
    git -C "${repo_root}" worktree remove --force "${clean_repo}"
    rmdir "${workspace_parent}" 2>/dev/null || true
  elif [[ "${worktree_added}" -eq 1 ]]; then
    echo "isolated worktree preserved: ${clean_repo}" >&2
  else
    rmdir "${workspace_parent}" 2>/dev/null || true
  fi
  exit "${rc}"
}
trap finish EXIT

echo "source_repo=${repo_root}"
echo "commit=${resolved_commit}"
echo "case_dir=${case_dir}"
echo "destination=${destination_root}"
echo "isolated_worktree=${clean_repo}"

git -C "${repo_root}" worktree add --detach "${clean_repo}" "${resolved_commit}"
worktree_added=1

if [[ -n "$(
  git -C "${clean_repo}" status --porcelain --untracked-files=all
)" ]]; then
  echo "isolated worktree is unexpectedly dirty" >&2
  exit 1
fi

grep -qx '#define ASCEND_S9_GREATER_MTE3_BATCH_ROWS 8' \
  "${clean_repo}/operators/greater/op_host/greater.cpp"

controller_root="${clean_repo}/profiles/greater/clean-submission-${run_id}"
mkdir -p "${controller_root}"
build_log="${controller_root}/build.log"

(
  cd "${clean_repo}"
  ASCEND_S9_EXPERIMENT_LABEL="core0-mte3r8-submission-${short_commit}" \
  ASCEND_S9_SAVE_KERNEL_TEMPS=ON \
    ./scripts/build-greater-experiment.sh 0 8
) 2>&1 | tee "${build_log}"

experiment_env="$(
  sed -n 's/^experiment_env=//p' "${build_log}" | tail -1
)"
build_evidence="$(
  sed -n 's/^evidence_dir=//p' "${build_log}" | tail -1
)"

if [[ -z "${experiment_env}" || ! -f "${experiment_env}" ]]; then
  echo "experiment.env was not produced" >&2
  exit 1
fi
if [[ -z "${build_evidence}" || ! -d "${build_evidence}" ]]; then
  echo "build evidence directory was not produced" >&2
  exit 1
fi

# shellcheck disable=SC1090
source "${experiment_env}"

cache="${ASCEND_S9_EXPERIMENT_BUILD_DIR}/CMakeCache.txt"
grep -Eq '^ASCEND_S9_GREATER_INNER_RUN_CORE_CAP:[^=]+=0$' "${cache}"
grep -Eq '^ASCEND_S9_GREATER_MTE3_BATCH_ROWS:[^=]+=8$' "${cache}"
grep -Fx "commit=${resolved_commit}" "${build_evidence}/build-identity.txt"
test -s "${build_evidence}/run.sha256"
test -s "${build_evidence}/source-files.sha256"
test -s "${build_evidence}/compiler-temps.tar.gz"
test -s "${ASCEND_S9_EXPERIMENT_RUN_FILE}"

correctness_log="${controller_root}/correctness.log"
(
  cd "${clean_repo}"
  ./scripts/test-greater-matrix.sh --case-dir "${case_dir}" --large
) 2>&1 | tee "${correctness_log}"
correctness_summary="$(
  sed -n \
    's/^Greater correctness matrix passed: \([0-9][0-9]*\)\/\([0-9][0-9]*\)$/\1\/\2/p' \
    "${correctness_log}" | tail -1
)"
if [[ -z "${correctness_summary}" || \
      "${correctness_summary%%/*}" != "${correctness_summary##*/}" ]]; then
  echo "full correctness matrix did not pass completely" >&2
  exit 1
fi
correctness_evidence="$(
  sed -n 's/^Correctness evidence: //p' "${correctness_log}" | tail -1
)"
test -d "${correctness_evidence}"

official_log="${controller_root}/official-suite.log"
(
  cd "${clean_repo}"
  ./scripts/run-greater-official-suite.sh --case-dir "${case_dir}"
) 2>&1 | tee "${official_log}"
official_evidence="$(
  sed -n 's/^Official suite evidence: //p' "${official_log}" | tail -1
)"
official_total_us="$(
  sed -n 's/^total_us=//p' "${official_log}" | tail -1
)"
test -d "${official_evidence}"
test -n "${official_total_us}"

if [[ -n "$(
  git -C "${clean_repo}" status --porcelain --untracked-files=all
)" ]]; then
  echo "isolated worktree became dirty before staging" >&2
  exit 1
fi

stage_log="${controller_root}/stage.log"
(
  cd "${clean_repo}"
  ./scripts/stage-submission.sh \
    --op greater \
    --run "${ASCEND_S9_EXPERIMENT_RUN_FILE}"
) 2>&1 | tee "${stage_log}"
stage_dir="$(
  sed -n 's/^submission staged: //p' "${stage_log}" | tail -1
)"
test -f "${stage_dir}/MANIFEST.txt"
grep -Fx "commit=${resolved_commit}" "${stage_dir}/MANIFEST.txt"

(
  cd "${clean_repo}"
  ./scripts/zip_op.sh greater "${ASCEND_S9_EXPERIMENT_RUN_FILE}"
)
clean_archive="${clean_repo}/submissions/greater.zip"
test -f "${clean_archive}"

# Verify that the organizer-layout archive contains exactly the staged source
# and RUN. MANIFEST.txt deliberately remains outside the official ZIP.
verify_dir="${clean_repo}/submissions/verify-${run_id}"
mkdir -p "${verify_dir}"
unzip -q "${clean_archive}" -d "${verify_dir}"
run_name="$(basename "${ASCEND_S9_EXPERIMENT_RUN_FILE}")"

diff -qr "${stage_dir}/op_host" "${verify_dir}/greater_zip/op_host"
diff -qr "${stage_dir}/op_kernel" "${verify_dir}/greater_zip/op_kernel"
cmp \
  "${ASCEND_S9_EXPERIMENT_RUN_FILE}" \
  "${verify_dir}/greater_zip/${run_name}"
test ! -e "${verify_dir}/greater_zip/MANIFEST.txt"

actual_top_entries="$(
  find "${verify_dir}/greater_zip" -mindepth 1 -maxdepth 1 \
    -printf '%f\n' | LC_ALL=C sort
)"
expected_top_entries="$(
  printf '%s\n' "${run_name}" op_host op_kernel | LC_ALL=C sort
)"
if [[ "${actual_top_entries}" != "${expected_top_entries}" ]]; then
  echo "unexpected archive entries:" >&2
  printf '%s\n' "${actual_top_entries}" >&2
  exit 1
fi

manifest_run_hash="$(
  sed -n 's/^run_sha256=//p' "${stage_dir}/MANIFEST.txt"
)"
actual_run_hash="$(
  sha256sum "${ASCEND_S9_EXPERIMENT_RUN_FILE}" | awk '{print $1}'
)"
if [[ "${manifest_run_hash}" != "${actual_run_hash}" ]]; then
  echo "RUN hash does not match MANIFEST.txt" >&2
  exit 1
fi

stage_name="$(basename "${stage_dir}")"
destination_stage="${destination_root}/${stage_name}"
destination_evidence="${destination_stage}/evidence"
versioned_archive="${destination_root}/${stage_name}.zip"
latest_archive="${destination_root}/greater.zip"

if [[ -e "${destination_stage}" || -e "${versioned_archive}" ]]; then
  echo "refusing to overwrite versioned submission: ${stage_name}" >&2
  exit 1
fi

mkdir -p "${destination_stage}"
cp -R "${stage_dir}/." "${destination_stage}/"
mkdir -p "${destination_evidence}"
cp -R "${build_evidence}" "${destination_evidence}/build"
cp -R "${correctness_evidence}" "${destination_evidence}/correctness"
cp -R "${official_evidence}" "${destination_evidence}/official"
cp "${build_log}" "${correctness_log}" "${official_log}" "${stage_log}" \
  "${destination_evidence}/"

cp "${clean_archive}" "${versioned_archive}"
latest_tmp="${destination_root}/.greater.zip.${run_id}.tmp"
cp "${clean_archive}" "${latest_tmp}"
mv -f "${latest_tmp}" "${latest_archive}"

cmp "${clean_archive}" "${versioned_archive}"
cmp "${versioned_archive}" "${latest_archive}"
archive_hash="$(sha256sum "${versioned_archive}" | awk '{print $1}')"

cat > "${destination_stage}/PACKAGE_INFO.txt" <<EOF
operator=greater
commit=${resolved_commit}
configuration=core0-mte3r8
correctness=${correctness_summary}
official_total_us=${official_total_us}
run_file=${run_name}
run_sha256=${actual_run_hash}
archive_file=$(basename "${versioned_archive}")
archive_sha256=${archive_hash}
official_archive_root=greater_zip
EOF

sha256sum "${versioned_archive}" "${latest_archive}" \
  > "${destination_stage}/ARCHIVE_SHA256.txt"

if [[ -n "$(
  git -C "${clean_repo}" status --porcelain --untracked-files=all
)" ]]; then
  echo "isolated worktree became dirty after packaging" >&2
  exit 1
fi

completed=1

echo
echo "CLEAN GREATER SUBMISSION READY"
echo "commit=${resolved_commit}"
echo "configuration=core0-mte3r8"
echo "correctness=${correctness_summary}"
echo "official_total_us=${official_total_us}"
echo "versioned_archive=${versioned_archive}"
echo "latest_archive=${latest_archive}"
echo "stage_and_evidence=${destination_stage}"
echo "archive_sha256=${archive_hash}"
if [[ "${keep_worktree}" -eq 1 ]]; then
  echo "isolated_worktree=${clean_repo}"
fi
