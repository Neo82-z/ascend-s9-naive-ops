#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
core_cap="${1:-0}"
mte3_batch_rows="${2:-1}"
inner_run_double_buffer="${3:-OFF}"
scalar_row_batch="${4:-OFF}"
scalar_row_batch_rows="${5:-8}"
scalar_row_pipeline="${6:-OFF}"
save_kernel_temps="${ASCEND_S9_SAVE_KERNEL_TEMPS:-ON}"

if [[ ! "${core_cap}" =~ ^[0-9]+$ ]]; then
  echo "core cap must be a non-negative integer" >&2
  exit 2
fi
if [[ "${mte3_batch_rows}" != "1" && \
      "${mte3_batch_rows}" != "4" && \
      "${mte3_batch_rows}" != "8" ]]; then
  echo "MTE3 batch rows must be 1, 4, or 8" >&2
  exit 2
fi
if [[ "${inner_run_double_buffer}" != "ON" && \
      "${inner_run_double_buffer}" != "OFF" ]]; then
  echo "INNER_RUN double buffer must be ON or OFF" >&2
  exit 2
fi
if [[ "${scalar_row_batch}" != "ON" && \
      "${scalar_row_batch}" != "OFF" ]]; then
  echo "INNER_RUN scalar row batch must be ON or OFF" >&2
  exit 2
fi
if [[ "${scalar_row_batch_rows}" != "4" && \
      "${scalar_row_batch_rows}" != "8" ]]; then
  echo "INNER_RUN scalar row batch rows must be 4 or 8" >&2
  exit 2
fi
if [[ "${scalar_row_pipeline}" != "ON" && \
      "${scalar_row_pipeline}" != "OFF" ]]; then
  echo "INNER_RUN scalar row pipeline must be ON or OFF" >&2
  exit 2
fi
if [[ "${scalar_row_pipeline}" == "ON" && \
      "${scalar_row_batch_rows}" != "8" ]]; then
  echo "INNER_RUN scalar row pipeline requires logical batch rows 8" >&2
  exit 2
fi
if [[ "${save_kernel_temps}" != "ON" && "${save_kernel_temps}" != "OFF" ]]; then
  echo "ASCEND_S9_SAVE_KERNEL_TEMPS must be ON or OFF" >&2
  exit 2
fi

"${repo_root}/scripts/doctor.sh" --device

cann_root="${ASCEND_CANN_PACKAGE_PATH:-${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:-}}}"
if [[ -z "${cann_root}" ]]; then
  for candidate in \
    /home/ma-user/Ascend/cann-8.5.0 \
    /usr/local/Ascend/ascend-toolkit/latest \
    /usr/local/Ascend/cann \
    /usr/local/Ascend/latest; do
    if [[ -d "${candidate}" ]]; then
      cann_root="${candidate}"
      break
    fi
  done
fi
if [[ -z "${cann_root}" ]]; then
  echo "CANN root was not found" >&2
  exit 1
fi

cmake_bin="$(command -v cmake)"
if [[ -x /home/ma-user/cmake-3.28.3-linux-aarch64/bin/cmake ]]; then
  cmake_bin=/home/ma-user/cmake-3.28.3-linux-aarch64/bin/cmake
fi

if command -v nproc >/dev/null 2>&1; then
  jobs="$(nproc)"
else
  jobs=4
fi

if [[ "${inner_run_double_buffer}" == "ON" ]]; then
  double_buffer_label=1
else
  double_buffer_label=0
fi
config_label="core${core_cap}-mte3r${mte3_batch_rows}-db${double_buffer_label}"
if [[ "${scalar_row_batch}" == "ON" ]]; then
  config_label="${config_label}-rb1-r${scalar_row_batch_rows}"
  if [[ "${scalar_row_pipeline}" == "ON" ]]; then
    config_label="${config_label}-pipe2x4"
  fi
fi
experiment_base="${ASCEND_S9_EXPERIMENT_LABEL:-${config_label}}"
if [[ ! "${experiment_base}" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "ASCEND_S9_EXPERIMENT_LABEL contains unsafe path characters" >&2
  exit 2
fi
timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
run_id="${timestamp}-p$$"
experiment_id="${experiment_base}-${run_id}"
build_dir="${repo_root}/build/greater-910b-${experiment_id}"
evidence_dir="${repo_root}/profiles/greater/review-input/${experiment_id}/build"
if [[ -e "${build_dir}" ]]; then
  echo "refusing to reuse experiment build directory: ${build_dir}" >&2
  exit 1
fi
mkdir -p "${evidence_dir}"

commit="$(git -C "${repo_root}" rev-parse --verify HEAD 2>/dev/null || echo uncommitted)"
git -C "${repo_root}" status --short --untracked-files=all \
  > "${evidence_dir}/git-status.txt"
git -C "${repo_root}" diff --binary HEAD \
  > "${evidence_dir}/dirty.patch"
(
  cd "${repo_root}"
  tar -czf "${evidence_dir}/source-snapshot.tar.gz" \
    CMakeLists.txt \
    operators/greater/CMakeLists.txt \
    operators/greater/op_host \
    operators/greater/op_kernel
)
"${repo_root}/scripts/capture-safe-environment.sh" \
  > "${evidence_dir}/environment.txt"
if command -v npu-smi >/dev/null 2>&1; then
  npu-smi info > "${evidence_dir}/npu-smi-info.txt" 2>&1 || true
  npu-smi info -l > "${evidence_dir}/npu-smi-list.txt" 2>&1 || true
  npu-smi info -t common -i "${ASCEND_S9_DEVICE_ID:-0}" \
    > "${evidence_dir}/npu-smi-common.txt" 2>&1 || true
  npu-smi info -t board -i "${ASCEND_S9_DEVICE_ID:-0}" \
    > "${evidence_dir}/npu-smi-board.txt" 2>&1 || true
fi

toolkit_info=$(find "${cann_root}" -type f \
  -name ascend_toolkit_install.info -print -quit 2>/dev/null || true)
if [[ -n "${toolkit_info}" ]]; then
  cp "${toolkit_info}" "${evidence_dir}/ascend_toolkit_install.info"
fi
{
  echo "commit=${commit}"
  echo "experiment_base=${experiment_base}"
  echo "experiment=${experiment_id}"
  echo "run_id=${run_id}"
  echo "configuration=${config_label}"
  echo "cann_root=${cann_root}"
  echo "cmake=${cmake_bin}"
  echo "build_dir=${build_dir}"
  echo "core_cap=${core_cap}"
  echo "mte3_batch_rows=${mte3_batch_rows}"
  echo "inner_run_double_buffer=${inner_run_double_buffer}"
  echo "scalar_row_batch=${scalar_row_batch}"
  echo "scalar_row_batch_rows=${scalar_row_batch_rows}"
  echo "scalar_row_pipeline=${scalar_row_pipeline}"
  echo "save_kernel_temps=${save_kernel_temps}"
  echo "jobs=${jobs}"
} > "${evidence_dir}/build-identity.txt"
{
  echo "${cmake_bin} --preset 910b-release -B ${build_dir}"
  echo "  -DASCEND_CANN_PACKAGE_PATH=${cann_root}"
  echo "  -DASCEND_S9_GREATER_INNER_RUN_CORE_CAP=${core_cap}"
  echo "  -DASCEND_S9_GREATER_MTE3_BATCH_ROWS=${mte3_batch_rows}"
  echo "  -DASCEND_S9_GREATER_INNER_RUN_DOUBLE_BUFFER=${inner_run_double_buffer}"
  echo "  -DASCEND_S9_GREATER_SCALAR_ROW_BATCH=${scalar_row_batch}"
  echo "  -DASCEND_S9_GREATER_SCALAR_ROW_BATCH_ROWS=${scalar_row_batch_rows}"
  echo "  -DASCEND_S9_GREATER_SCALAR_ROW_PIPELINE=${scalar_row_pipeline}"
  echo "  -DASCEND_S9_SAVE_KERNEL_TEMPS=${save_kernel_temps}"
} > "${evidence_dir}/cmake-arguments.txt"

{
  "${cmake_bin}" \
    --preset 910b-release \
    -B "${build_dir}" \
    -DASCEND_CANN_PACKAGE_PATH="${cann_root}" \
    -DASCEND_S9_GREATER_INNER_RUN_CORE_CAP="${core_cap}" \
    -DASCEND_S9_GREATER_MTE3_BATCH_ROWS="${mte3_batch_rows}" \
    -DASCEND_S9_GREATER_INNER_RUN_DOUBLE_BUFFER="${inner_run_double_buffer}" \
    -DASCEND_S9_GREATER_SCALAR_ROW_BATCH="${scalar_row_batch}" \
    -DASCEND_S9_GREATER_SCALAR_ROW_BATCH_ROWS="${scalar_row_batch_rows}" \
    -DASCEND_S9_GREATER_SCALAR_ROW_PIPELINE="${scalar_row_pipeline}" \
    -DASCEND_S9_SAVE_KERNEL_TEMPS="${save_kernel_temps}"
  "${cmake_bin}" --build "${build_dir}" --target binary --parallel "${jobs}"
  "${cmake_bin}" --build "${build_dir}" --target package --parallel "${jobs}"
} 2>&1 | tee "${evidence_dir}/build.log"

cp "${build_dir}/CMakeCache.txt" "${evidence_dir}/CMakeCache.txt"

echo "experiment=${experiment_id}"
echo "build_dir=${build_dir}"
find "${build_dir}" -maxdepth 2 -type f -name 'custom_*.run' -print

run_file=$(find "${build_dir}" -maxdepth 2 \
  -type f -name 'custom_*.run' -print -quit)
if [[ -z "${run_file}" ]]; then
  echo "experiment RUN package was not generated" >&2
  exit 1
fi

if command -v sha256sum >/dev/null 2>&1; then
  sha256sum "${run_file}" > "${evidence_dir}/run.sha256"
else
  shasum -a 256 "${run_file}" > "${evidence_dir}/run.sha256"
fi
(
  cd "${repo_root}"
  find operators/greater/op_host operators/greater/op_kernel \
    -type f -print | LC_ALL=C sort | while IFS= read -r source_file; do
      if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "${source_file}"
      else
        shasum -a 256 "${source_file}"
      fi
    done
) > "${evidence_dir}/source-files.sha256"

# Keep every variant isolated. Profiling scripts can select this installation
# through ASCEND_S9_LOCAL_OPP_ROOT without overwriting the regular .local-opp.
install_root="${build_dir}/installed-opp"
{
  echo "run_file=${run_file}"
  echo "install_root=${install_root}"
} >> "${evidence_dir}/build-identity.txt"

"${run_file}" --install-path="${install_root}" \
  2>&1 | tee "${evidence_dir}/install.log"

experiment_env="${build_dir}/experiment.env"
{
  printf 'export ASCEND_S9_EXPERIMENT_LABEL=%q\n' "${experiment_id}"
  printf 'export ASCEND_S9_LOCAL_OPP_ROOT=%q\n' "${install_root}"
  printf 'export ASCEND_S9_EXPERIMENT_BUILD_DIR=%q\n' "${build_dir}"
  printf 'export ASCEND_S9_EXPERIMENT_RUN_FILE=%q\n' "${run_file}"
} > "${experiment_env}"
cp "${experiment_env}" "${evidence_dir}/experiment.env"
echo "experiment_env=${experiment_env}" \
  >> "${evidence_dir}/build-identity.txt"
find "${install_root}" -type f -print | LC_ALL=C sort \
  > "${evidence_dir}/installed-files.txt"
if command -v sha256sum >/dev/null 2>&1; then
  while IFS= read -r installed_file; do
    sha256sum "${installed_file}"
  done < "${evidence_dir}/installed-files.txt" \
    > "${evidence_dir}/installed-files.sha256"
fi
find "${install_root}" -type f \( \
  -name '*.cpp' -o -name '*.h' -o -name '*.asc' \
\) -print | LC_ALL=C sort > "${evidence_dir}/installed-source-files.txt"
if [[ -s "${evidence_dir}/installed-source-files.txt" ]]; then
  while IFS= read -r installed_source; do
    source_basename="$(basename "${installed_source}")"
    source_match=""
    while IFS= read -r candidate_source; do
      if cmp -s "${candidate_source}" "${installed_source}"; then
        source_match="${candidate_source}"
        break
      fi
    done < <(find "${repo_root}/operators/greater" -type f \
      -name "${source_basename}" -print)
    if [[ -n "${source_match}" ]]; then
      echo "MATCH ${installed_source} ${source_match}"
    else
      echo "UNVERIFIED ${installed_source}"
    fi
  done < "${evidence_dir}/installed-source-files.txt" \
    > "${evidence_dir}/installed-source-audit.txt"
fi
if [[ "${save_kernel_temps}" == "ON" ]]; then
  (
    cd "${build_dir}"
    find . -type f \( \
      -name '*.cce' -o -name '*.ll' -o -name '*.s' -o \
      -name '*.o' -o -name '*.json' -o -name '*.log' \
    \) -print | LC_ALL=C sort > "${evidence_dir}/compiler-temp-files.txt"
    tar -czf "${evidence_dir}/compiler-temps.tar.gz" \
      -T "${evidence_dir}/compiler-temp-files.txt"
  )
fi
echo "install_root=${install_root}"
echo "evidence_dir=${evidence_dir}"
echo "experiment_env=${experiment_env}"
printf 'next: source %q\n' "${experiment_env}"
