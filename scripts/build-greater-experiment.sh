#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
artifact_root="${ASCEND_S9_GREATER_ARTIFACT_ROOT:-${repo_root}}"
mkdir -p "${artifact_root}"
artifact_root="$(realpath "${artifact_root}")"
if (( $# > 5 )); then
  echo "usage: $0 [core_cap] [batch_rows]" \
    "[inner_run_double_buffer] [materialized_period]" \
    "[cross_scalar_period]" >&2
  exit 2
fi
core_cap="${1:-0}"
mte3_batch_rows="${2:-1}"
inner_run_double_buffer="${3:-OFF}"
materialized_period="${4:-OFF}"
cross_scalar_period="${5:-OFF}"
int32_reused_row_batch="${ASCEND_S9_GREATER_INT32_REUSED_ROW_BATCH:-OFF}"
int32_max_eq_compare="${ASCEND_S9_GREATER_INT32_MAX_EQ_COMPARE:-OFF}"
int32_ub_broadcast_flat="${ASCEND_S9_GREATER_INT32_UB_BROADCAST_FLAT:-OFF}"
int32_max_tile_elements="${ASCEND_S9_GREATER_INT32_MAX_TILE_ELEMENTS:-0}"
int32_route_probe_mask="${ASCEND_S9_GREATER_INT32_ROUTE_PROBE_MASK:-0}"
int32_key10_full_period_probe="${ASCEND_S9_GREATER_INT32_KEY10_FULL_PERIOD_PROBE:-OFF}"
key10_arch="${ASCEND_S9_GREATER_KEY10_ARCH:-CURRENT}"
int32_pipeline_changing_l2_bypass="${ASCEND_S9_GREATER_INT32_PIPELINE_CHANGING_L2_BYPASS:-OFF}"
int32_pipeline_contiguous_changing="${ASCEND_S9_GREATER_INT32_PIPELINE_CONTIGUOUS_CHANGING:-OFF}"
int32_cross_outer_output_group="${ASCEND_S9_GREATER_INT32_CROSS_OUTER_OUTPUT_GROUP:-1}"
fp32_dense_tile_elements="${ASCEND_S9_GREATER_FP32_DENSE_TILE_ELEMENTS:-4096}"
fp32_dense_l2_bypass_mask="${ASCEND_S9_GREATER_FP32_DENSE_L2_BYPASS_MASK:-0}"
key10_batch_phase="${ASCEND_S9_GREATER_KEY10_BATCH_PHASE:-OFF}"
fp32_dense_input_order="${ASCEND_S9_GREATER_FP32_DENSE_INPUT_ORDER:-OFF}"
int8_compact_priority="${ASCEND_S9_GREATER_INT8_COMPACT_PRIORITY:-OFF}"
save_kernel_temps="${ASCEND_S9_SAVE_KERNEL_TEMPS:-ON}"
expected_physical_soc="${ASCEND_S9_EXPECTED_PHYSICAL_SOC:-}"

for request_order_flag in "${key10_batch_phase}" "${fp32_dense_input_order}"; do
  if [[ "${request_order_flag}" != "ON" && "${request_order_flag}" != "OFF" ]]; then
    echo "request-order flags must be ON or OFF" >&2
    exit 2
  fi
done
if [[ "${key10_batch_phase}" == "ON" && "${fp32_dense_input_order}" == "ON" ]]; then
  echo "build the two request-order experiments separately" >&2
  exit 2
fi
if [[ "${key10_batch_phase}" == "ON" &&
      ( "${int32_pipeline_changing_l2_bypass}" != "ON" ||
        "${int32_pipeline_contiguous_changing}" != "OFF" ||
        "${int32_cross_outer_output_group}" != "1" ) ]]; then
  echo "key10 batch phase requires the original L2-bypass pipeline" >&2
  exit 2
fi
if [[ "${fp32_dense_input_order}" == "ON" &&
      ( "${fp32_dense_l2_bypass_mask}" != "3" ||
        "${fp32_dense_tile_elements}" != "4096" ) ]]; then
  echo "FP32 input order requires dual input bypass and tile4096" >&2
  exit 2
fi

if [[ ! "${core_cap}" =~ ^[0-9]+$ ]]; then
  echo "core cap must be a non-negative integer" >&2
  exit 2
fi
if [[ "${mte3_batch_rows}" != "1" && \
      "${mte3_batch_rows}" != "4" && \
      "${mte3_batch_rows}" != "8" ]]; then
  echo "INNER_RUN batch rows must be 1, 4, or 8" >&2
  exit 2
fi
if [[ "${inner_run_double_buffer}" != "ON" && \
      "${inner_run_double_buffer}" != "OFF" ]]; then
  echo "INNER_RUN double buffer must be ON or OFF" >&2
  exit 2
fi
if [[ "${materialized_period}" != "ON" && \
      "${materialized_period}" != "OFF" ]]; then
  echo "materialized period must be ON or OFF" >&2
  exit 2
fi
if [[ "${cross_scalar_period}" != "ON" && \
      "${cross_scalar_period}" != "OFF" ]]; then
  echo "cross scalar period must be ON or OFF" >&2
  exit 2
fi
if [[ "${int32_reused_row_batch}" != "ON" && \
      "${int32_reused_row_batch}" != "OFF" ]]; then
  echo "INT32 reused row batch must be ON or OFF" >&2
  exit 2
fi
if [[ "${int32_max_eq_compare}" != "ON" && \
      "${int32_max_eq_compare}" != "OFF" ]]; then
  echo "INT32 Max/EQ compare must be ON or OFF" >&2
  exit 2
fi
if [[ "${int32_ub_broadcast_flat}" != "ON" && \
      "${int32_ub_broadcast_flat}" != "OFF" ]]; then
  echo "INT32 UB-broadcast flat mode must be ON or OFF" >&2
  exit 2
fi
if [[ "${int32_ub_broadcast_flat}" == "ON" && \
      ( "${int32_reused_row_batch}" != "ON" || \
        "${int32_max_eq_compare}" != "ON" ) ]]; then
  echo "INT32 UB-broadcast flat mode requires row batching and Max/EQ" >&2
  exit 2
fi
if [[ ! "${int32_max_tile_elements}" =~ ^[0-9]+$ ]]; then
  echo "ASCEND_S9_GREATER_INT32_MAX_TILE_ELEMENTS must be a non-negative integer" >&2
  exit 2
fi
if [[ ! "${int32_route_probe_mask}" =~ ^(0|1024|144704000|170917888|180355072)$ ]]; then
  echo "ASCEND_S9_GREATER_INT32_ROUTE_PROBE_MASK must be 0 or an audited A/B/C/key10 mask" >&2
  exit 2
fi
if [[ "${int32_key10_full_period_probe}" != "ON" && \
      "${int32_key10_full_period_probe}" != "OFF" ]]; then
  echo "ASCEND_S9_GREATER_INT32_KEY10_FULL_PERIOD_PROBE must be ON or OFF" >&2
  exit 2
fi
if [[ "${int32_key10_full_period_probe}" == "ON" && \
      "${int32_route_probe_mask}" != "0" ]]; then
  echo "key10 full-period probe requires route-probe mask 0" >&2
  exit 2
fi
if [[ "${key10_arch}" != "CURRENT" && \
      "${key10_arch}" != "FIXED_CONTROL" && \
      "${key10_arch}" != "STATIC_EVENTS" ]]; then
  echo "ASCEND_S9_GREATER_KEY10_ARCH must be CURRENT, FIXED_CONTROL, or STATIC_EVENTS" >&2
  exit 2
fi
if [[ "${int32_pipeline_changing_l2_bypass}" != "ON" && \
      "${int32_pipeline_changing_l2_bypass}" != "OFF" ]]; then
  echo "ASCEND_S9_GREATER_INT32_PIPELINE_CHANGING_L2_BYPASS must be ON or OFF" >&2
  exit 2
fi
if [[ "${int32_pipeline_changing_l2_bypass}" == "ON" && \
      ( "${inner_run_double_buffer}" != "ON" || \
        "${int32_reused_row_batch}" != "ON" || \
        "${int32_max_eq_compare}" != "ON" || \
        "${int32_ub_broadcast_flat}" != "ON" ) ]]; then
  echo "INT32 pipeline changing-input L2 bypass requires the audited exact INT32 pipeline configuration" >&2
  exit 2
fi
if [[ "${int32_pipeline_changing_l2_bypass}" == "ON" && \
      ( "${int32_route_probe_mask}" != "0" || \
        "${int32_key10_full_period_probe}" != "OFF" || \
        "${key10_arch}" != "CURRENT" ) ]]; then
  echo "INT32 pipeline changing-input L2 bypass cannot be combined with key10 probes or architecture variants" >&2
  exit 2
fi
if [[ "${int32_pipeline_contiguous_changing}" != "ON" && \
      "${int32_pipeline_contiguous_changing}" != "OFF" ]]; then
  echo "ASCEND_S9_GREATER_INT32_PIPELINE_CONTIGUOUS_CHANGING must be ON or OFF" >&2
  exit 2
fi
if [[ "${int32_pipeline_contiguous_changing}" == "ON" && \
      ( "${int32_pipeline_changing_l2_bypass}" != "ON" || \
        "${inner_run_double_buffer}" != "ON" || \
        "${int32_reused_row_batch}" != "ON" || \
        "${int32_max_eq_compare}" != "ON" || \
        "${int32_ub_broadcast_flat}" != "ON" ) ]]; then
  echo "INT32 pipeline contiguous changing MTE2 requires the L2-bypass exact INT32 pipeline baseline" >&2
  exit 2
fi
if [[ ! "${int32_cross_outer_output_group}" =~ ^(1|2|4)$ ]]; then
  echo "ASCEND_S9_GREATER_INT32_CROSS_OUTER_OUTPUT_GROUP must be 1, 2, or 4" >&2
  exit 2
fi
if [[ "${int32_cross_outer_output_group}" != "1" && \
      ( "${int32_pipeline_changing_l2_bypass}" != "ON" || \
        "${int32_pipeline_contiguous_changing}" != "OFF" || \
        "${inner_run_double_buffer}" != "ON" || \
        "${int32_reused_row_batch}" != "ON" || \
        "${int32_max_eq_compare}" != "ON" || \
        "${int32_ub_broadcast_flat}" != "ON" || \
        "${int32_route_probe_mask}" != "0" || \
        "${int32_key10_full_period_probe}" != "OFF" || \
        "${key10_arch}" != "CURRENT" ) ]]; then
  echo "grouped INT32 cross-outer requires the unprobed L2-bypass exact INT32 pipeline baseline and packed-MTE2 OFF" >&2
  exit 2
fi
if [[ "${int32_pipeline_contiguous_changing}" == "ON" && \
      ( "${int32_route_probe_mask}" != "0" || \
        "${int32_key10_full_period_probe}" != "OFF" || \
        "${key10_arch}" != "CURRENT" ) ]]; then
  echo "INT32 pipeline contiguous changing MTE2 cannot be combined with key10 probes or architecture variants" >&2
  exit 2
fi
if [[ "${key10_arch}" != "CURRENT" && \
      "${int32_route_probe_mask}" != "0" ]]; then
  echo "key10 architecture variants require route-probe mask 0" >&2
  exit 2
fi
if [[ "${key10_arch}" != "CURRENT" && \
      "${int32_key10_full_period_probe}" != "OFF" ]]; then
  echo "key10 architecture variants do not combine with the full-period probe" >&2
  exit 2
fi
if [[ "${key10_arch}" != "CURRENT" && \
      ( "${inner_run_double_buffer}" != "ON" || \
        "${int32_reused_row_batch}" != "ON" || \
        "${int32_max_eq_compare}" != "ON" || \
        "${int32_ub_broadcast_flat}" != "ON" ) ]]; then
  echo "key10 architecture variants require the audited exact INT32 pipeline configuration" >&2
  exit 2
fi
if [[ "${fp32_dense_tile_elements}" != "4096" && \
      "${fp32_dense_tile_elements}" != "8192" ]]; then
  echo "ASCEND_S9_GREATER_FP32_DENSE_TILE_ELEMENTS must be 4096 or 8192" >&2
  exit 2
fi
if [[ ! "${fp32_dense_l2_bypass_mask}" =~ ^(0|1|2|3)$ ]]; then
  echo "ASCEND_S9_GREATER_FP32_DENSE_L2_BYPASS_MASK must be 0, 1, 2, or 3" >&2
  exit 2
fi
if [[ "${int8_compact_priority}" != "ON" && \
      "${int8_compact_priority}" != "OFF" ]]; then
  echo "ASCEND_S9_GREATER_INT8_COMPACT_PRIORITY must be ON or OFF" >&2
  exit 2
fi
if [[ "${int32_max_tile_elements}" -gt 10752 || \
      ( "${int32_max_tile_elements}" -ne 0 && \
        $((int32_max_tile_elements % 64)) -ne 0 ) ]]; then
  echo "ASCEND_S9_GREATER_INT32_MAX_TILE_ELEMENTS must be 0 or a 64-element-aligned value in [64, 10752]" >&2
  exit 2
fi
if [[ "${int32_max_tile_elements}" != "0" && \
      ( "${int32_reused_row_batch}" != "ON" || \
        "${int32_max_eq_compare}" != "ON" || \
        "${int32_ub_broadcast_flat}" != "ON" ) ]]; then
  echo "INT32 tile cap requires row batching, Max/EQ and UB-broadcast flat mode" >&2
  exit 2
fi
if [[ "${save_kernel_temps}" != "ON" && "${save_kernel_temps}" != "OFF" ]]; then
  echo "ASCEND_S9_SAVE_KERNEL_TEMPS must be ON or OFF" >&2
  exit 2
fi
if [[ -z "${expected_physical_soc}" ]]; then
  echo "set ASCEND_S9_EXPECTED_PHYSICAL_SOC explicitly (for example Ascend910B4)" >&2
  exit 2
fi

commit="$(git -C "${repo_root}" rev-parse --verify HEAD 2>/dev/null || true)"
if [[ -z "${commit}" ]]; then
  echo "a committed Git revision is required for an evidence build" >&2
  exit 1
fi
if [[ -n "$(git -C "${repo_root}" status --porcelain --untracked-files=no)" ]]; then
  echo "tracked worktree changes would make the build provenance ambiguous; commit them first" >&2
  exit 1
fi
if [[ -n "$(git -C "${repo_root}" status --porcelain --untracked-files=all -- \
  CMakeLists.txt CMakePresets.json \
  operators/greater/CMakeLists.txt \
  operators/greater/op_host operators/greater/op_kernel)" ]]; then
  echo "untracked Greater build inputs would make the provenance ambiguous" >&2
  exit 1
fi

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
# shellcheck disable=SC1091
source "${repo_root}/scripts/select-strict-cann-environment.sh" "${cann_root}"
"${repo_root}/scripts/doctor.sh" --device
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
if [[ "${materialized_period}" == "ON" ]]; then
  materialized_period_label=1
else
  materialized_period_label=0
fi
config_label="core${core_cap}-mte3r${mte3_batch_rows}"
config_label+="-db${double_buffer_label}"
if [[ "${materialized_period_label}" == "1" ]]; then
  config_label+="-mp1"
fi
if [[ "${cross_scalar_period}" == "ON" ]]; then
  config_label+="-cp1"
fi
if [[ "${int32_reused_row_batch}" == "ON" ]]; then
  config_label+="-i32rb1"
fi
if [[ "${int32_max_eq_compare}" == "ON" ]]; then
  config_label+="-i32maxeq1"
fi
if [[ "${int32_ub_broadcast_flat}" == "ON" ]]; then
  config_label+="-i32ubflat1"
fi
if [[ "${int32_max_tile_elements}" != "0" ]]; then
  config_label+="-i32tile${int32_max_tile_elements}"
fi
if [[ "${int32_route_probe_mask}" != "0" ]]; then
  config_label+="-routepm${int32_route_probe_mask}"
fi
if [[ "${int32_key10_full_period_probe}" == "ON" ]]; then
  config_label+="-k10fullp1"
fi
if [[ "${key10_arch}" == "FIXED_CONTROL" ]]; then
  config_label+="-k10arch-fixed"
elif [[ "${key10_arch}" == "STATIC_EVENTS" ]]; then
  config_label+="-k10arch-static-events"
fi
if [[ "${int32_pipeline_changing_l2_bypass}" == "ON" ]]; then
  config_label+="-i32pipel2bypass"
fi
if [[ "${int32_pipeline_contiguous_changing}" == "ON" ]]; then
  config_label+="-i32pipecontigmte2"
fi
if [[ "${int32_cross_outer_output_group}" != "1" ]]; then
  config_label+="-i32crossgroup${int32_cross_outer_output_group}"
fi
if [[ "${fp32_dense_tile_elements}" != "4096" ]]; then
  config_label+="-f32tile${fp32_dense_tile_elements}"
fi
if [[ "${fp32_dense_l2_bypass_mask}" != "0" ]]; then
  config_label+="-f32l2b${fp32_dense_l2_bypass_mask}"
fi
if [[ "${int8_compact_priority}" == "ON" ]]; then
  config_label+="-i8compact1"
fi
if [[ "${key10_batch_phase}" == "ON" ]]; then
  config_label+="-k10batchphase"
fi
if [[ "${fp32_dense_input_order}" == "ON" ]]; then
  config_label+="-f32inputorder"
fi
experiment_base="${ASCEND_S9_EXPERIMENT_LABEL:-${config_label}}"
if [[ ! "${experiment_base}" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "ASCEND_S9_EXPERIMENT_LABEL contains unsafe path characters" >&2
  exit 2
fi
timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
run_id="${timestamp}-p$$"
experiment_id="${experiment_base}-${run_id}"
build_dir="${artifact_root}/build/greater-910b-${experiment_id}"
evidence_dir="${artifact_root}/profiles/greater/review-input/${experiment_id}/build"
if [[ -e "${build_dir}" ]]; then
  echo "refusing to reuse experiment build directory: ${build_dir}" >&2
  exit 1
fi
mkdir -p "${evidence_dir}"

python3 "${repo_root}/scripts/capture_ascend_identity.py" \
  --output-dir "${evidence_dir}" \
  --cann-root "${cann_root}" | tee "${evidence_dir}/device-identity.log"
# Generated by capture_ascend_identity.py from validated, shell-quoted values.
# shellcheck disable=SC1091
source "${evidence_dir}/device-identity.env"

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
toolkit_info=$(find "${cann_root}" -type f \
  -name ascend_toolkit_install.info -print -quit 2>/dev/null || true)
if [[ -n "${toolkit_info}" ]]; then
  cp "${toolkit_info}" "${evidence_dir}/ascend_toolkit_install.info"
fi
ops_info=$(find "${cann_root}" -type f \
  -name ascend_ops_install.info -print -quit 2>/dev/null || true)
if [[ -n "${ops_info}" ]]; then
  cp "${ops_info}" "${evidence_dir}/ascend_ops_install.info"
fi
{
  echo "${cmake_bin} --preset 910b-release -B ${build_dir}"
  echo "  -DASCEND_CANN_PACKAGE_PATH=${cann_root}"
  echo "  -DASCEND_S9_GREATER_INNER_RUN_CORE_CAP=${core_cap}"
  echo "  -DASCEND_S9_GREATER_MTE3_BATCH_ROWS=${mte3_batch_rows}"
  echo "  -DASCEND_S9_GREATER_INNER_RUN_DOUBLE_BUFFER=${inner_run_double_buffer}"
  echo "  -DASCEND_S9_GREATER_INT32_REUSED_ROW_BATCH=${int32_reused_row_batch}"
  echo "  -DASCEND_S9_GREATER_INT32_MAX_EQ_COMPARE=${int32_max_eq_compare}"
  echo "  -DASCEND_S9_GREATER_INT32_UB_BROADCAST_FLAT=${int32_ub_broadcast_flat}"
  echo "  -DASCEND_S9_GREATER_INT32_MAX_TILE_ELEMENTS=${int32_max_tile_elements}"
  echo "  -DASCEND_S9_GREATER_INT32_ROUTE_PROBE_MASK=${int32_route_probe_mask}"
  echo "  -DASCEND_S9_GREATER_INT32_KEY10_FULL_PERIOD_PROBE=${int32_key10_full_period_probe}"
  echo "  -DASCEND_S9_GREATER_KEY10_ARCH=${key10_arch}"
  echo "  -DASCEND_S9_GREATER_INT32_PIPELINE_CHANGING_L2_BYPASS=${int32_pipeline_changing_l2_bypass}"
  echo "  -DASCEND_S9_GREATER_INT32_PIPELINE_CONTIGUOUS_CHANGING=${int32_pipeline_contiguous_changing}"
  echo "  -DASCEND_S9_GREATER_INT32_CROSS_OUTER_OUTPUT_GROUP=${int32_cross_outer_output_group}"
  echo "  -DASCEND_S9_GREATER_FP32_DENSE_TILE_ELEMENTS=${fp32_dense_tile_elements}"
  echo "  -DASCEND_S9_GREATER_FP32_DENSE_L2_BYPASS_MASK=${fp32_dense_l2_bypass_mask}"
  echo "  -DASCEND_S9_GREATER_KEY10_BATCH_PHASE=${key10_batch_phase}"
  echo "  -DASCEND_S9_GREATER_FP32_DENSE_INPUT_ORDER=${fp32_dense_input_order}"
  echo "  -DASCEND_S9_GREATER_INT8_COMPACT_PRIORITY=${int8_compact_priority}"
  echo "  -DASCEND_S9_GREATER_MATERIALIZED_PERIOD=${materialized_period}"
  echo "  -DASCEND_S9_GREATER_CROSS_SCALAR_PERIOD=${cross_scalar_period}"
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
    -DASCEND_S9_GREATER_INT32_REUSED_ROW_BATCH="${int32_reused_row_batch}" \
    -DASCEND_S9_GREATER_INT32_MAX_EQ_COMPARE="${int32_max_eq_compare}" \
    -DASCEND_S9_GREATER_INT32_UB_BROADCAST_FLAT="${int32_ub_broadcast_flat}" \
    -DASCEND_S9_GREATER_INT32_MAX_TILE_ELEMENTS="${int32_max_tile_elements}" \
    -DASCEND_S9_GREATER_INT32_ROUTE_PROBE_MASK="${int32_route_probe_mask}" \
    -DASCEND_S9_GREATER_INT32_KEY10_FULL_PERIOD_PROBE="${int32_key10_full_period_probe}" \
    -DASCEND_S9_GREATER_KEY10_ARCH="${key10_arch}" \
    -DASCEND_S9_GREATER_INT32_PIPELINE_CHANGING_L2_BYPASS="${int32_pipeline_changing_l2_bypass}" \
    -DASCEND_S9_GREATER_INT32_PIPELINE_CONTIGUOUS_CHANGING="${int32_pipeline_contiguous_changing}" \
    -DASCEND_S9_GREATER_INT32_CROSS_OUTER_OUTPUT_GROUP="${int32_cross_outer_output_group}" \
    -DASCEND_S9_GREATER_FP32_DENSE_TILE_ELEMENTS="${fp32_dense_tile_elements}" \
    -DASCEND_S9_GREATER_FP32_DENSE_L2_BYPASS_MASK="${fp32_dense_l2_bypass_mask}" \
    -DASCEND_S9_GREATER_KEY10_BATCH_PHASE="${key10_batch_phase}" \
    -DASCEND_S9_GREATER_FP32_DENSE_INPUT_ORDER="${fp32_dense_input_order}" \
    -DASCEND_S9_GREATER_INT8_COMPACT_PRIORITY="${int8_compact_priority}" \
    -DASCEND_S9_GREATER_MATERIALIZED_PERIOD="${materialized_period}" \
    -DASCEND_S9_GREATER_CROSS_SCALAR_PERIOD="${cross_scalar_period}" \
    -DASCEND_S9_SAVE_KERNEL_TEMPS="${save_kernel_temps}"
  "${cmake_bin}" --build "${build_dir}" --target binary --parallel "${jobs}"
} 2>&1 | tee "${evidence_dir}/build.log"

# Some CANN packaging paths remove compiler intermediates after producing the
# final kernel objects. Capture genuine IR/assembly immediately after the
# binary target, before package/install can clean or relocate them.
compiler_prepackage_intermediate_count=0
if [[ "${save_kernel_temps}" == "ON" ]]; then
  compiler_prepackage_manifest="${evidence_dir}/compiler-intermediate-files-pre-package.txt"
  compiler_prepackage_archive="${evidence_dir}/compiler-intermediates-pre-package.tar.gz"
  (
    cd "${build_dir}"
    find . -type f \( \
      -name '*.cce' -o -name '*.ll' -o -name '*.s' -o \
      -name '*.bc' \
    \) -print | LC_ALL=C sort > "${compiler_prepackage_manifest}"
  )
  compiler_prepackage_intermediate_count=$(wc -l \
    < "${compiler_prepackage_manifest}")
  compiler_prepackage_intermediate_count=${compiler_prepackage_intermediate_count//[[:space:]]/}
  if (( compiler_prepackage_intermediate_count > 0 )); then
    tar -C "${build_dir}" -czf "${compiler_prepackage_archive}.partial" \
      -T "${compiler_prepackage_manifest}"
    mv "${compiler_prepackage_archive}.partial" \
      "${compiler_prepackage_archive}"
    if command -v sha256sum >/dev/null 2>&1; then
      sha256sum "${compiler_prepackage_archive}" \
        > "${compiler_prepackage_archive}.sha256"
    else
      shasum -a 256 "${compiler_prepackage_archive}" \
        > "${compiler_prepackage_archive}.sha256"
    fi
  fi
fi

"${cmake_bin}" --build "${build_dir}" --target package --parallel "${jobs}" \
  2>&1 | tee -a "${evidence_dir}/build.log"

# Re-capture after configure so the manifest binds the resolved CMake target,
# ASC package path, and CMakeCache hash to the same physical/toolchain identity.
python3 "${repo_root}/scripts/capture_ascend_identity.py" \
  --output-dir "${evidence_dir}" \
  --cann-root "${cann_root}" \
  --build-dir "${build_dir}" | tee "${evidence_dir}/device-identity.log"
# shellcheck disable=SC1091
source "${evidence_dir}/device-identity.env"

cp "${build_dir}/CMakeCache.txt" "${evidence_dir}/CMakeCache.txt"
cache_compile_target=$(sed -n \
  's/^ASCEND_COMPUTE_UNIT:[^=]*=//p' "${build_dir}/CMakeCache.txt" | head -n 1)
if [[ -z "${cache_compile_target}" || \
      "${cache_compile_target}" != "${ASCEND_S9_CAPTURED_COMPILE_TARGET}" ]]; then
  echo "compile target identity mismatch: captured=" \
    "${ASCEND_S9_CAPTURED_COMPILE_TARGET} cache=${cache_compile_target:-missing}" >&2
  exit 1
fi
if [[ -n "$(git -C "${repo_root}" status --porcelain --untracked-files=no)" || \
      "$(git -C "${repo_root}" rev-parse --verify HEAD)" != "${commit}" ]]; then
  echo "tracked source or HEAD changed while the experiment was building" >&2
  exit 1
fi
if [[ -n "$(git -C "${repo_root}" status --porcelain --untracked-files=all -- \
  CMakeLists.txt CMakePresets.json \
  operators/greater/CMakeLists.txt \
  operators/greater/op_host operators/greater/op_kernel)" ]]; then
  echo "Greater build inputs changed while the experiment was building" >&2
  exit 1
fi

{
  echo "commit=${commit}"
  echo "worktree=clean"
  echo "experiment_base=${experiment_base}"
  echo "experiment=${experiment_id}"
  echo "artifact_root=${artifact_root}"
  echo "run_id=${run_id}"
  echo "configuration=${config_label}"
  echo "cann_root=${ASCEND_S9_CAPTURED_CANN_ROOT}"
  echo "cann_version=${ASCEND_S9_CAPTURED_CANN_VERSION}"
  echo "ops_version=${ASCEND_S9_CAPTURED_OPS_VERSION}"
  echo "ops_package_name=${ASCEND_S9_CAPTURED_OPS_PACKAGE}"
  echo "ascend_opp_path=${ASCEND_S9_CAPTURED_OPP_PATH}"
  echo "removed_stale_cann_paths=${ASCEND_S9_CAPTURED_REMOVED_CANN_PATHS}"
  echo "driver_version=${ASCEND_S9_CAPTURED_DRIVER_VERSION}"
  echo "physical_soc=${ASCEND_S9_CAPTURED_PHYSICAL_SOC}"
  echo "physical_chip_version=${ASCEND_S9_CAPTURED_CHIP_VERSION}"
  echo "pcie_bus_id=${ASCEND_S9_CAPTURED_PCIE_BUS_ID}"
  echo "npu_device_id=${ASCEND_S9_CAPTURED_DEVICE_ID}"
  echo "npu_chip_id=${ASCEND_S9_CAPTURED_CHIP_ID}"
  echo "device_mapping_status=${ASCEND_S9_CAPTURED_DEVICE_MAPPING_STATUS}"
  echo "compile_target=${ASCEND_S9_CAPTURED_COMPILE_TARGET}"
  echo "compile_target_source=CMakeCache.txt"
  echo "simulator_target=none"
  echo "device_identity=${ASCEND_S9_CAPTURED_IDENTITY_JSON}"
  echo "cann_install_info_sha256=${ASCEND_S9_CAPTURED_CANN_INFO_SHA256}"
  echo "ops_install_info_sha256=${ASCEND_S9_CAPTURED_OPS_INFO_SHA256}"
  echo "ccec_realpath=${ASCEND_S9_CAPTURED_CCEC_REALPATH}"
  echo "msprof_realpath=${ASCEND_S9_CAPTURED_MSPROF_REALPATH}"
  echo "hardware_fingerprint=${ASCEND_S9_CAPTURED_HARDWARE_FINGERPRINT}"
  echo "toolchain_fingerprint=${ASCEND_S9_CAPTURED_TOOLCHAIN_FINGERPRINT}"
  echo "cmake=${cmake_bin}"
  echo "build_dir=${build_dir}"
  echo "core_cap=${core_cap}"
  echo "mte3_batch_rows=${mte3_batch_rows}"
  echo "inner_run_double_buffer=${inner_run_double_buffer}"
  echo "int32_reused_row_batch=${int32_reused_row_batch}"
  echo "int32_max_eq_compare=${int32_max_eq_compare}"
  echo "int32_ub_broadcast_flat=${int32_ub_broadcast_flat}"
  echo "int32_max_tile_elements=${int32_max_tile_elements}"
  echo "int32_route_probe_mask=${int32_route_probe_mask}"
  echo "int32_key10_full_period_probe=${int32_key10_full_period_probe}"
  echo "key10_arch=${key10_arch}"
  echo "int32_pipeline_changing_l2_bypass=${int32_pipeline_changing_l2_bypass}"
  echo "int32_pipeline_contiguous_changing=${int32_pipeline_contiguous_changing}"
  echo "int32_cross_outer_output_group=${int32_cross_outer_output_group}"
  echo "fp32_dense_tile_elements=${fp32_dense_tile_elements}"
  echo "fp32_dense_l2_bypass_mask=${fp32_dense_l2_bypass_mask}"
  echo "key10_batch_phase=${key10_batch_phase}"
  echo "fp32_dense_input_order=${fp32_dense_input_order}"
  echo "int8_compact_priority=${int8_compact_priority}"
  echo "materialized_period=${materialized_period}"
  echo "cross_scalar_period=${cross_scalar_period}"
  echo "save_kernel_temps=${save_kernel_temps}"
  echo "jobs=${jobs}"
} > "${evidence_dir}/build-identity.txt"

echo "experiment=${experiment_id}"
echo "build_dir=${build_dir}"
mapfile -t run_files < <(find "${build_dir}" -maxdepth 2 \
  -type f -name 'custom_*.run' -print | LC_ALL=C sort)
if [[ "${#run_files[@]}" -ne 1 ]]; then
  echo "expected exactly one experiment RUN package; found ${#run_files[@]}" >&2
  exit 1
fi
run_file="${run_files[0]}"
echo "run_file=${run_file}"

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
if [[ -e "${install_root}" ]]; then
  echo "refusing to merge the RUN package into an existing install root" >&2
  exit 1
fi
{
  echo "run_file=${run_file}"
  echo "install_root=${install_root}"
} >> "${evidence_dir}/build-identity.txt"

"${run_file}" --install-path="${install_root}" \
  2>&1 | tee "${evidence_dir}/install.log"

find "${install_root}" -type f -print | LC_ALL=C sort \
  > "${evidence_dir}/installed-files.txt"
installed_inventory_output=$(python3 \
  "${repo_root}/scripts/verify-installed-artifacts.py" write \
  "${install_root}" "${evidence_dir}/installed-files.sha256")
echo "${installed_inventory_output}" \
  > "${evidence_dir}/installed-inventory.txt"
installed_file_count=$(sed -n 's/^installed_file_count=//p' \
  "${evidence_dir}/installed-inventory.txt")
installed_tree_fingerprint=$(sed -n 's/^installed_tree_fingerprint=//p' \
  "${evidence_dir}/installed-inventory.txt")

experiment_env="${build_dir}/experiment.env"
read -r run_file_sha256 device_identity_sha256 installed_hashes_sha256 < <(
  python3 - \
    "${run_file}" \
    "${evidence_dir}/device-identity.json" \
    "${evidence_dir}/installed-files.sha256" <<'PY'
import hashlib
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


print(*(sha256_file(Path(value)) for value in sys.argv[1:]))
PY
)
{
  echo "installed_hashes=${evidence_dir}/installed-files.sha256"
  echo "installed_file_count=${installed_file_count}"
  echo "installed_tree_fingerprint=${installed_tree_fingerprint}"
  echo "run_file_sha256=${run_file_sha256}"
  echo "device_identity_sha256=${device_identity_sha256}"
  echo "installed_hashes_sha256=${installed_hashes_sha256}"
  echo "experiment_env=${experiment_env}"
} >> "${evidence_dir}/build-identity.txt"
build_identity_sha256=$(python3 - \
  "${evidence_dir}/build-identity.txt" <<'PY'
import hashlib
import sys
from pathlib import Path

print(hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest())
PY
)
{
  printf 'export ASCEND_S9_GREATER_ARTIFACT_ROOT=%q\n' "${artifact_root}"
  printf 'export ASCEND_S9_EXPERIMENT_LABEL=%q\n' "${experiment_id}"
  printf 'export ASCEND_S9_LOCAL_OPP_ROOT=%q\n' "${install_root}"
  printf 'export ASCEND_S9_EXPERIMENT_BUILD_DIR=%q\n' "${build_dir}"
  printf 'export ASCEND_S9_EXPERIMENT_RUN_FILE=%q\n' "${run_file}"
  printf 'export ASCEND_S9_BUILD_IDENTITY=%q\n' \
    "${evidence_dir}/build-identity.txt"
  printf 'export ASCEND_S9_BUILD_DEVICE_IDENTITY=%q\n' \
    "${evidence_dir}/device-identity.json"
  printf 'export ASCEND_S9_BUILD_COMMIT=%q\n' "${commit}"
  printf 'export ASCEND_S9_BUILD_INSTALLED_HASHES=%q\n' \
    "${evidence_dir}/installed-files.sha256"
  printf 'export ASCEND_S9_BUILD_IDENTITY_SHA256=%q\n' \
    "${build_identity_sha256}"
  printf 'export ASCEND_S9_BUILD_DEVICE_IDENTITY_SHA256=%q\n' \
    "${device_identity_sha256}"
  printf 'export ASCEND_S9_BUILD_INSTALLED_HASHES_SHA256=%q\n' \
    "${installed_hashes_sha256}"
  printf 'export ASCEND_S9_EXPERIMENT_RUN_SHA256=%q\n' \
    "${run_file_sha256}"
  printf 'export ASCEND_S9_BUILD_INSTALLED_FILE_COUNT=%q\n' \
    "${installed_file_count}"
  printf 'export ASCEND_S9_BUILD_INSTALLED_TREE_FINGERPRINT=%q\n' \
    "${installed_tree_fingerprint}"
} > "${experiment_env}"
cp "${experiment_env}" "${evidence_dir}/experiment.env"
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
  compiler_temp_manifest="${evidence_dir}/compiler-temp-files.txt"
  compiler_intermediate_manifest="${evidence_dir}/compiler-intermediate-files.txt"
  compiler_temp_status="${evidence_dir}/compiler-temp-status.txt"
  compiler_temp_archive="${evidence_dir}/compiler-temps.tar.gz"
  compiler_temp_archive_partial="${compiler_temp_archive}.partial"
  (
    cd "${build_dir}"
    find . -type f \( \
      -name '*.cce' -o -name '*.ll' -o -name '*.s' -o \
      -name '*.bc' -o -name '*.o' -o -name '*.json' -o \
      -name '*.log' \
    \) -print | LC_ALL=C sort > "${compiler_temp_manifest}"
  )
  if [[ ! -s "${compiler_temp_manifest}" ]]; then
    echo "kernel temp saving was enabled, but no compiler artifacts were found" >&2
    echo "build_dir=${build_dir}" >&2
    exit 1
  fi
  grep -E '\.(cce|ll|s|bc)$' "${compiler_temp_manifest}" \
    > "${compiler_intermediate_manifest}" || true
  compiler_intermediate_count=$(wc -l < "${compiler_intermediate_manifest}")
  compiler_intermediate_count=${compiler_intermediate_count//[[:space:]]/}
  {
    echo "save_kernel_temps=${save_kernel_temps}"
    echo "compiler_artifact_count=$(wc -l < "${compiler_temp_manifest}")"
    echo "compiler_prepackage_intermediate_count=${compiler_prepackage_intermediate_count}"
    echo "compiler_intermediate_count=${compiler_intermediate_count}"
    if (( compiler_prepackage_intermediate_count > 0 || \
          compiler_intermediate_count > 0 )); then
      echo "compiler_intermediates_present=true"
    else
      echo "compiler_intermediates_present=false"
    fi
  } > "${compiler_temp_status}"
  if (( compiler_prepackage_intermediate_count == 0 && \
        compiler_intermediate_count == 0 )); then
    echo "warning: --save-temp-files produced no retained IR/assembly files" >&2
    echo "compiler_temp_status=${compiler_temp_status}" >&2
  fi
  tar -C "${build_dir}" -czf "${compiler_temp_archive_partial}" \
    -T "${compiler_temp_manifest}"
  mv "${compiler_temp_archive_partial}" "${compiler_temp_archive}"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "${compiler_temp_archive}" \
      > "${compiler_temp_archive}.sha256"
  else
    shasum -a 256 "${compiler_temp_archive}" \
      > "${compiler_temp_archive}.sha256"
  fi
  echo "compiler_temps=${compiler_temp_archive}"
  echo "compiler_temps_sha256=${compiler_temp_archive}.sha256"
  echo "compiler_temp_status=${compiler_temp_status}"
  if (( compiler_prepackage_intermediate_count > 0 )); then
    echo "compiler_intermediates=${compiler_prepackage_archive}"
    echo "compiler_intermediates_sha256=${compiler_prepackage_archive}.sha256"
  fi
fi
echo "install_root=${install_root}"
echo "evidence_dir=${evidence_dir}"
echo "experiment_env=${experiment_env}"
printf 'next: source %q\n' "${experiment_env}"
