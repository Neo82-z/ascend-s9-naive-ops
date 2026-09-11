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
official_cases="auto"
keep_worktree=0
expected_physical_soc="${ASCEND_S9_EXPECTED_PHYSICAL_SOC:-}"
submission_save_kernel_temps="${ASCEND_S9_SUBMISSION_SAVE_KERNEL_TEMPS:-OFF}"
# These three switches are the audited production configuration. Experiments
# may still override them through the environment, but a clean submission must
# not silently fall back to the pre-optimization INT32 path.
submission_int32_reused_row_batch="${ASCEND_S9_GREATER_INT32_REUSED_ROW_BATCH:-ON}"
submission_int32_max_eq_compare="${ASCEND_S9_GREATER_INT32_MAX_EQ_COMPARE:-ON}"
submission_int32_ub_broadcast_flat="${ASCEND_S9_GREATER_INT32_UB_BROADCAST_FLAT:-ON}"
# The cap exposes every UB-safe tier to the Host cost model. It does not force
# a 10752-element tile: 4864/4096/2560/2048 remain candidates and the selected
# schedule must Pareto-reduce exact-Vector, MTE2 and MTE3 issue counts.
submission_int32_max_tile_elements="${ASCEND_S9_GREATER_INT32_MAX_TILE_ELEMENTS:-10752}"
submission_int32_route_probe_mask="${ASCEND_S9_GREATER_INT32_ROUTE_PROBE_MASK:-0}"
submission_int32_key10_full_period_probe="${ASCEND_S9_GREATER_INT32_KEY10_FULL_PERIOD_PROBE:-OFF}"
submission_key10_arch="${ASCEND_S9_GREATER_KEY10_ARCH:-CURRENT}"
submission_int32_pipeline_changing_l2_bypass="${ASCEND_S9_GREATER_INT32_PIPELINE_CHANGING_L2_BYPASS:-OFF}"
submission_int32_cross_outer_output_group="${ASCEND_S9_GREATER_INT32_CROSS_OUTER_OUTPUT_GROUP:-1}"
submission_fp32_dense_tile="${ASCEND_S9_GREATER_FP32_DENSE_TILE_ELEMENTS:-4096}"
submission_fp32_dense_l2_bypass_mask="${ASCEND_S9_GREATER_FP32_DENSE_L2_BYPASS_MASK:-0}"
submission_key10_batch_phase="${ASCEND_S9_GREATER_KEY10_BATCH_PHASE:-OFF}"
submission_fp32_dense_input_order="${ASCEND_S9_GREATER_FP32_DENSE_INPUT_ORDER:-OFF}"
submission_int8_compact_priority="${ASCEND_S9_GREATER_INT8_COMPACT_PRIORITY:-OFF}"
expected_int32_kernel_sha256="${ASCEND_S9_EXPECTED_GREATER_INT32_KERNEL_SHA256:-}"
submission_work_root="${ASCEND_S9_SUBMISSION_WORK_ROOT:-${TMPDIR:-/tmp}}"

# The official runner starts msprof during the package acceptance check.  On
# CANN 8.5, msprof's storage limit must be at least 200 MB.  Keep enough
# headroom for both the isolated build and the profiler instead of allowing a
# nearly-full work filesystem to surface later as an aclInit failure.
initial_free_kib_required=$((2 * 1024 * 1024))
official_free_kib_required=$((1 * 1024 * 1024))

require_free_space() {
  local phase="$1"
  local path="$2"
  local required_kib="$3"
  local available_kib

  available_kib="$(df -Pk "${path}" | awk 'NR == 2 {print $4}')"
  if [[ ! "${available_kib}" =~ ^[0-9]+$ ]]; then
    echo "could not determine free space for ${path}" >&2
    exit 1
  fi
  if (( available_kib < required_kib )); then
    echo "Greater submission ${phase} requires at least $((required_kib / 1024)) MiB free under ${path}" >&2
    echo "available_kib=${available_kib}" >&2
    echo "Remove or quarantine old build/profile/failed-worktree artifacts, then retry." >&2
    exit 1
  fi
}

usage() {
  cat >&2 <<'EOF'
usage: package-greater-submission.sh --case-dir PATH [options]

Options:
  --commit REF       exact commit to package (default: HEAD)
  --destination DIR  final archive/evidence directory
                     (default: <repo>/submissions)
  --official-cases SPEC
                     official runner cases: auto or comma-separated numbers
                     (default: auto-detect cases in test_op.py)
  --expected-soc SOC physical SoC identity required by the device gate
                     (for example: Ascend910B4)
  --work-root DIR    isolated build work root (default: $TMPDIR or /tmp)
  --int32-tile-elements N
                     INT32 reused-row search cap; production evaluates all
                     UB-safe tiers through 10752 (default: 10752)
  --route-probe-mask MASK
                     repeat the audited INT32 physical-key set encoded by
                     MASK; 0 disables the probe (default: 0)
  --key10-full-period-probe
                     Probe E: repeat only key10's full-period leaf; requires
                     route-probe mask 0
  --key10-arch VARIANT
                     key10 architecture A/B/C: CURRENT, FIXED_CONTROL, or
                     STATIC_EVENTS
  --int32-pipeline-changing-l2-bypass
                     bypass L2 only for the no-reuse changing input of exact
                     INT32 key10/key11; requires production pipeline settings
  --int32-cross-outer-output-group N
                     group 1, 2, or 4 outer rows in the bounded key27/key28
                     output-local schedule (default: 1)
  --int8-compact-priority
                     let padded INT8 materialized-period plans yield to an
                     already-legal compact-gather plan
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
    --official-cases)
      official_cases="${2:-}"
      shift 2
      ;;
    --expected-soc)
      expected_physical_soc="${2:-}"
      shift 2
      ;;
    --work-root)
      submission_work_root="${2:-}"
      shift 2
      ;;
    --int32-tile-elements)
      submission_int32_max_tile_elements="${2:-}"
      shift 2
      ;;
    --route-probe-mask)
      submission_int32_route_probe_mask="${2:-}"
      shift 2
      ;;
    --key10-full-period-probe)
      submission_int32_key10_full_period_probe=ON
      shift
      ;;
    --key10-arch)
      submission_key10_arch="${2:-}"
      shift 2
      ;;
    --int32-pipeline-changing-l2-bypass)
      submission_int32_pipeline_changing_l2_bypass=ON
      shift
      ;;
    --int32-cross-outer-output-group)
      submission_int32_cross_outer_output_group="${2:-}"
      shift 2
      ;;
    --int8-compact-priority)
      submission_int8_compact_priority=ON
      shift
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
      ! -f "${case_dir}/run.sh" || ! -f "${case_dir}/test_op.py" ]]; then
  echo "Greater official case directory is invalid: ${case_dir:-missing}" >&2
  exit 2
fi
if [[ -z "${expected_physical_soc}" ]]; then
  echo "set ASCEND_S9_EXPECTED_PHYSICAL_SOC explicitly (for example Ascend910B4)" >&2
  exit 2
fi
if [[ "${official_cases}" != "auto" && \
      ! "${official_cases}" =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ ]]; then
  echo "official case list is invalid: ${official_cases:-missing}" >&2
  exit 2
fi
if [[ "${official_cases}" != "auto" ]]; then
  IFS=',' read -r -a requested_case_numbers <<< "${official_cases}"
  seen_requested_cases=','
  for case_number in "${requested_case_numbers[@]}"; do
    if [[ "${seen_requested_cases}" == *",${case_number},"* ]]; then
      echo "official case list contains a duplicate: ${case_number}" >&2
      exit 2
    fi
    seen_requested_cases+="${case_number},"
  done
fi

for required_command in \
  git cmake python3 sha256sum unzip diff cmp realpath tar zip awk sed grep tee df; do
  if ! command -v "${required_command}" >/dev/null 2>&1; then
    echo "required command was not found: ${required_command}" >&2
    exit 1
  fi
done

if [[ "${submission_save_kernel_temps}" != "ON" && \
      "${submission_save_kernel_temps}" != "OFF" ]]; then
  echo "ASCEND_S9_SUBMISSION_SAVE_KERNEL_TEMPS must be ON or OFF" >&2
  exit 2
fi
if [[ "${submission_int32_reused_row_batch}" != "ON" && \
      "${submission_int32_reused_row_batch}" != "OFF" ]]; then
  echo "ASCEND_S9_GREATER_INT32_REUSED_ROW_BATCH must be ON or OFF" >&2
  exit 2
fi
if [[ "${submission_int32_max_eq_compare}" != "ON" && \
      "${submission_int32_max_eq_compare}" != "OFF" ]]; then
  echo "ASCEND_S9_GREATER_INT32_MAX_EQ_COMPARE must be ON or OFF" >&2
  exit 2
fi
if [[ "${submission_int32_ub_broadcast_flat}" != "ON" && \
      "${submission_int32_ub_broadcast_flat}" != "OFF" ]]; then
  echo "ASCEND_S9_GREATER_INT32_UB_BROADCAST_FLAT must be ON or OFF" >&2
  exit 2
fi
if [[ "${submission_int32_ub_broadcast_flat}" == "ON" && \
      ( "${submission_int32_reused_row_batch}" != "ON" || \
        "${submission_int32_max_eq_compare}" != "ON" ) ]]; then
  echo "INT32 UB-broadcast flat mode requires row batching and Max/EQ" >&2
  exit 2
fi
if [[ "${submission_fp32_dense_tile}" != "4096" && \
      "${submission_fp32_dense_tile}" != "8192" ]]; then
  echo "ASCEND_S9_GREATER_FP32_DENSE_TILE_ELEMENTS must be 4096 or 8192" >&2
  exit 2
fi
if [[ ! "${submission_fp32_dense_l2_bypass_mask}" =~ ^(0|1|2|3)$ ]]; then
  echo "ASCEND_S9_GREATER_FP32_DENSE_L2_BYPASS_MASK must be 0, 1, 2, or 3" >&2
  exit 2
fi
if [[ "${submission_int8_compact_priority}" != "ON" && \
      "${submission_int8_compact_priority}" != "OFF" ]]; then
  echo "ASCEND_S9_GREATER_INT8_COMPACT_PRIORITY must be ON or OFF" >&2
  exit 2
fi
for request_order_flag in "${submission_key10_batch_phase}" "${submission_fp32_dense_input_order}"; do
  if [[ "${request_order_flag}" != "ON" && "${request_order_flag}" != "OFF" ]]; then
    echo "request-order flags must be ON or OFF" >&2
    exit 2
  fi
done
if [[ "${submission_key10_batch_phase}" == "ON" &&
      "${submission_fp32_dense_input_order}" == "ON" ]]; then
  echo "build the two request-order experiments separately" >&2
  exit 2
fi
if [[ ! "${submission_int32_max_tile_elements}" =~ ^[0-9]+$ || \
      "${submission_int32_max_tile_elements}" -gt 10752 || \
      ( "${submission_int32_max_tile_elements}" -ne 0 && \
        $((submission_int32_max_tile_elements % 64)) -ne 0 ) ]]; then
  echo "INT32 tile elements must be 0 or a 64-element-aligned value in [64, 10752]" >&2
  exit 2
fi
if [[ ! "${submission_int32_route_probe_mask}" =~ ^(0|1024|144704000|170917888|180355072)$ ]]; then
  echo "route probe mask must be 0 or an audited A/B/C/key10 mask" >&2
  exit 2
fi
if [[ "${submission_int32_key10_full_period_probe}" != "ON" && \
      "${submission_int32_key10_full_period_probe}" != "OFF" ]]; then
  echo "key10 full-period probe must be ON or OFF" >&2
  exit 2
fi
if [[ "${submission_int32_key10_full_period_probe}" == "ON" && \
      "${submission_int32_route_probe_mask}" != "0" ]]; then
  echo "key10 full-period probe requires route-probe mask 0" >&2
  exit 2
fi
if [[ "${submission_key10_arch}" != "CURRENT" && \
      "${submission_key10_arch}" != "FIXED_CONTROL" && \
      "${submission_key10_arch}" != "STATIC_EVENTS" ]]; then
  echo "key10 architecture must be CURRENT, FIXED_CONTROL, or STATIC_EVENTS" >&2
  exit 2
fi
if [[ "${submission_key10_arch}" != "CURRENT" && \
      "${submission_int32_route_probe_mask}" != "0" ]]; then
  echo "key10 architecture variants require route-probe mask 0" >&2
  exit 2
fi
if [[ "${submission_key10_arch}" != "CURRENT" && \
      "${submission_int32_key10_full_period_probe}" != "OFF" ]]; then
  echo "key10 architecture variants do not combine with the full-period probe" >&2
  exit 2
fi
if [[ "${submission_key10_arch}" != "CURRENT" && \
      ( "${submission_int32_reused_row_batch}" != "ON" || \
        "${submission_int32_max_eq_compare}" != "ON" || \
        "${submission_int32_ub_broadcast_flat}" != "ON" ) ]]; then
  echo "key10 architecture variants require the audited exact INT32 pipeline configuration" >&2
  exit 2
fi
if [[ "${submission_int32_pipeline_changing_l2_bypass}" != "ON" && \
      "${submission_int32_pipeline_changing_l2_bypass}" != "OFF" ]]; then
  echo "INT32 pipeline changing-input L2 bypass must be ON or OFF" >&2
  exit 2
fi
if [[ "${submission_int32_pipeline_changing_l2_bypass}" == "ON" && \
      ( "${submission_int32_reused_row_batch}" != "ON" || \
        "${submission_int32_max_eq_compare}" != "ON" || \
        "${submission_int32_ub_broadcast_flat}" != "ON" ) ]]; then
  echo "INT32 pipeline changing-input L2 bypass requires the audited exact INT32 pipeline configuration" >&2
  exit 2
fi
if [[ "${submission_int32_pipeline_changing_l2_bypass}" == "ON" && \
      ( "${submission_int32_route_probe_mask}" != "0" || \
        "${submission_int32_key10_full_period_probe}" != "OFF" || \
        "${submission_key10_arch}" != "CURRENT" ) ]]; then
  echo "INT32 pipeline changing-input L2 bypass cannot be combined with key10 probes or architecture variants" >&2
  exit 2
fi
if [[ ! "${submission_int32_cross_outer_output_group}" =~ ^(1|2|4)$ ]]; then
  echo "INT32 cross-outer output group must be 1, 2, or 4" >&2
  exit 2
fi
if [[ "${submission_int32_cross_outer_output_group}" != "1" && \
      ( "${submission_int32_pipeline_changing_l2_bypass}" != "ON" || \
        "${submission_int32_reused_row_batch}" != "ON" || \
        "${submission_int32_max_eq_compare}" != "ON" || \
        "${submission_int32_ub_broadcast_flat}" != "ON" || \
        "${submission_int32_route_probe_mask}" != "0" || \
        "${submission_int32_key10_full_period_probe}" != "OFF" || \
        "${submission_key10_arch}" != "CURRENT" ) ]]; then
  echo "grouped INT32 cross-outer submission requires the unprobed L2-bypass exact INT32 pipeline" >&2
  exit 2
fi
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

work_base="${submission_work_root}"
if [[ ! -d "${work_base}" || ! -w "${work_base}" ]]; then
  echo "submission work root is not a writable directory: ${work_base}" >&2
  exit 1
fi
require_free_space "build" "${work_base}" "${initial_free_kib_required}"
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
    # CANN installers may leave read-only uninstall scripts in the isolated
    # build.  They are disposable after the verified artifacts have been
    # copied back, so make only this temporary worktree writable for cleanup.
    chmod -R u+w "${clean_repo}/build" "${clean_repo}/profiles" \
      2>/dev/null || true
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
echo "official_cases=${official_cases}"
echo "submission_save_kernel_temps=${submission_save_kernel_temps}"
echo "submission_int32_reused_row_batch=${submission_int32_reused_row_batch}"
echo "submission_int32_max_eq_compare=${submission_int32_max_eq_compare}"
echo "submission_int32_ub_broadcast_flat=${submission_int32_ub_broadcast_flat}"
echo "submission_int32_max_tile_elements=${submission_int32_max_tile_elements}"
echo "submission_key10_arch=${submission_key10_arch}"
echo "submission_int32_pipeline_changing_l2_bypass=${submission_int32_pipeline_changing_l2_bypass}"
echo "submission_int32_cross_outer_output_group=${submission_int32_cross_outer_output_group}"
echo "submission_fp32_dense_tile=${submission_fp32_dense_tile}"
echo "submission_fp32_dense_l2_bypass_mask=${submission_fp32_dense_l2_bypass_mask}"
echo "submission_key10_batch_phase=${submission_key10_batch_phase}"
echo "submission_fp32_dense_input_order=${submission_fp32_dense_input_order}"
echo "submission_int8_compact_priority=${submission_int8_compact_priority}"
echo "isolated_worktree=${clean_repo}"

git -C "${repo_root}" worktree add --detach "${clean_repo}" "${resolved_commit}"
worktree_added=1

if [[ -n "$(
  git -C "${clean_repo}" status --porcelain --untracked-files=all
)" ]]; then
  echo "isolated worktree is unexpectedly dirty" >&2
  exit 1
fi

grep -qx '#define CONFIG_BATCH_ROWS 8' \
  "${clean_repo}/operators/greater/op_host/greater.cpp"

controller_root="${clean_repo}/profiles/greater/clean-submission-${run_id}"
mkdir -p "${controller_root}"
build_log="${controller_root}/build.log"
submission_configuration="core0-mte3r8-db1-mp1-cp1"
if [[ "${submission_int32_reused_row_batch}" == "ON" ]]; then
  submission_configuration+="-i32rb1"
fi
if [[ "${submission_int32_max_eq_compare}" == "ON" ]]; then
  submission_configuration+="-i32maxeq1"
fi
if [[ "${submission_int32_ub_broadcast_flat}" == "ON" ]]; then
  submission_configuration+="-i32ubflat1"
fi
if [[ "${submission_int32_max_tile_elements}" != "0" ]]; then
  submission_configuration+="-i32tile${submission_int32_max_tile_elements}"
fi
if [[ "${submission_int32_route_probe_mask}" != "0" ]]; then
  submission_configuration+="-routepm${submission_int32_route_probe_mask}"
fi
if [[ "${submission_int32_key10_full_period_probe}" == "ON" ]]; then
  submission_configuration+="-k10fullp1"
fi
if [[ "${submission_key10_arch}" == "FIXED_CONTROL" ]]; then
  submission_configuration+="-k10arch-fixed"
elif [[ "${submission_key10_arch}" == "STATIC_EVENTS" ]]; then
  submission_configuration+="-k10arch-static-events"
fi
if [[ "${submission_int32_pipeline_changing_l2_bypass}" == "ON" ]]; then
  submission_configuration+="-i32pipel2bypass"
fi
if [[ "${submission_int32_cross_outer_output_group}" != "1" ]]; then
  submission_configuration+="-i32crossgroup${submission_int32_cross_outer_output_group}"
fi
if [[ "${submission_fp32_dense_tile}" != "4096" ]]; then
  submission_configuration+="-f32tile${submission_fp32_dense_tile}"
fi
if [[ "${submission_fp32_dense_l2_bypass_mask}" != "0" ]]; then
  submission_configuration+="-f32l2b${submission_fp32_dense_l2_bypass_mask}"
fi
if [[ "${submission_int8_compact_priority}" == "ON" ]]; then
  submission_configuration+="-i8compact1"
fi
if [[ "${submission_key10_batch_phase}" == "ON" ]]; then
  submission_configuration+="-k10batchphase"
fi
if [[ "${submission_fp32_dense_input_order}" == "ON" ]]; then
  submission_configuration+="-f32inputorder"
fi

(
  cd "${clean_repo}"
  ASCEND_S9_EXPECTED_PHYSICAL_SOC="${expected_physical_soc}" \
  ASCEND_S9_EXPERIMENT_LABEL="${submission_configuration}-submission-${short_commit}" \
  ASCEND_S9_GREATER_ARTIFACT_ROOT="${clean_repo}" \
  ASCEND_S9_SAVE_KERNEL_TEMPS="${submission_save_kernel_temps}" \
  ASCEND_S9_GREATER_INT32_REUSED_ROW_BATCH="${submission_int32_reused_row_batch}" \
  ASCEND_S9_GREATER_INT32_MAX_EQ_COMPARE="${submission_int32_max_eq_compare}" \
  ASCEND_S9_GREATER_INT32_UB_BROADCAST_FLAT="${submission_int32_ub_broadcast_flat}" \
  ASCEND_S9_GREATER_INT32_MAX_TILE_ELEMENTS="${submission_int32_max_tile_elements}" \
  ASCEND_S9_GREATER_INT32_ROUTE_PROBE_MASK="${submission_int32_route_probe_mask}" \
  ASCEND_S9_GREATER_INT32_KEY10_FULL_PERIOD_PROBE="${submission_int32_key10_full_period_probe}" \
  ASCEND_S9_GREATER_KEY10_ARCH="${submission_key10_arch}" \
  ASCEND_S9_GREATER_INT32_PIPELINE_CHANGING_L2_BYPASS="${submission_int32_pipeline_changing_l2_bypass}" \
  ASCEND_S9_GREATER_INT32_CROSS_OUTER_OUTPUT_GROUP="${submission_int32_cross_outer_output_group}" \
  ASCEND_S9_GREATER_FP32_DENSE_TILE_ELEMENTS="${submission_fp32_dense_tile}" \
  ASCEND_S9_GREATER_FP32_DENSE_L2_BYPASS_MASK="${submission_fp32_dense_l2_bypass_mask}" \
  ASCEND_S9_GREATER_KEY10_BATCH_PHASE="${submission_key10_batch_phase}" \
  ASCEND_S9_GREATER_FP32_DENSE_INPUT_ORDER="${submission_fp32_dense_input_order}" \
  ASCEND_S9_GREATER_INT8_COMPACT_PRIORITY="${submission_int8_compact_priority}" \
    ./scripts/build-greater-experiment.sh 0 8 ON ON ON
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
grep -Eq \
  '^ASCEND_S9_GREATER_INNER_RUN_DOUBLE_BUFFER:[^=]+=ON$' \
  "${cache}"
grep -Eq \
  '^ASCEND_S9_GREATER_MATERIALIZED_PERIOD:[^=]+=ON$' \
  "${cache}"
grep -Eq \
  '^ASCEND_S9_GREATER_CROSS_SCALAR_PERIOD:[^=]+=ON$' \
  "${cache}"
grep -Eq \
  "^ASCEND_S9_GREATER_INT32_REUSED_ROW_BATCH:[^=]+=${submission_int32_reused_row_batch}$" \
  "${cache}"
grep -Eq \
  "^ASCEND_S9_GREATER_INT32_MAX_EQ_COMPARE:[^=]+=${submission_int32_max_eq_compare}$" \
  "${cache}"
grep -Eq \
  "^ASCEND_S9_GREATER_INT32_UB_BROADCAST_FLAT:[^=]+=${submission_int32_ub_broadcast_flat}$" \
  "${cache}"
grep -Eq \
  "^ASCEND_S9_GREATER_INT32_MAX_TILE_ELEMENTS:[^=]+=${submission_int32_max_tile_elements}$" \
  "${cache}"
grep -Eq \
  "^ASCEND_S9_GREATER_INT32_ROUTE_PROBE_MASK:[^=]+=${submission_int32_route_probe_mask}$" \
  "${cache}"
grep -Eq \
  "^ASCEND_S9_GREATER_INT32_KEY10_FULL_PERIOD_PROBE:[^=]+=${submission_int32_key10_full_period_probe}$" \
  "${cache}"
grep -Eq \
  "^ASCEND_S9_GREATER_KEY10_ARCH:[^=]+=${submission_key10_arch}$" \
  "${cache}"
grep -Eq \
  "^ASCEND_S9_GREATER_INT32_PIPELINE_CHANGING_L2_BYPASS:[^=]+=${submission_int32_pipeline_changing_l2_bypass}$" \
  "${cache}"
grep -Eq \
  "^ASCEND_S9_GREATER_INT32_CROSS_OUTER_OUTPUT_GROUP:[^=]+=${submission_int32_cross_outer_output_group}$" \
  "${cache}"
grep -Eq \
  "^ASCEND_S9_GREATER_FP32_DENSE_TILE_ELEMENTS:[^=]+=${submission_fp32_dense_tile}$" \
  "${cache}"
grep -Eq \
  "^ASCEND_S9_GREATER_FP32_DENSE_L2_BYPASS_MASK:[^=]+=${submission_fp32_dense_l2_bypass_mask}$" \
  "${cache}"
grep -Eq \
  "^ASCEND_S9_GREATER_INT8_COMPACT_PRIORITY:[^=]+=${submission_int8_compact_priority}$" \
  "${cache}"
grep -Fx "commit=${resolved_commit}" "${build_evidence}/build-identity.txt"
grep -Fx "configuration=${submission_configuration}" \
  "${build_evidence}/build-identity.txt"
grep -Fx 'inner_run_double_buffer=ON' \
  "${build_evidence}/build-identity.txt"
grep -Fx 'materialized_period=ON' \
  "${build_evidence}/build-identity.txt"
grep -Fx 'cross_scalar_period=ON' \
  "${build_evidence}/build-identity.txt"
grep -Fx "int32_reused_row_batch=${submission_int32_reused_row_batch}" \
  "${build_evidence}/build-identity.txt"
grep -Fx "int32_max_eq_compare=${submission_int32_max_eq_compare}" \
  "${build_evidence}/build-identity.txt"
grep -Fx "int32_ub_broadcast_flat=${submission_int32_ub_broadcast_flat}" \
  "${build_evidence}/build-identity.txt"
grep -Fx "int32_max_tile_elements=${submission_int32_max_tile_elements}" \
  "${build_evidence}/build-identity.txt"
grep -Fx "int32_route_probe_mask=${submission_int32_route_probe_mask}" \
  "${build_evidence}/build-identity.txt"
grep -Fx "int32_key10_full_period_probe=${submission_int32_key10_full_period_probe}" \
  "${build_evidence}/build-identity.txt"
grep -Fx "key10_arch=${submission_key10_arch}" \
  "${build_evidence}/build-identity.txt"
grep -Fx "int32_pipeline_changing_l2_bypass=${submission_int32_pipeline_changing_l2_bypass}" \
  "${build_evidence}/build-identity.txt"
grep -Fx "int32_cross_outer_output_group=${submission_int32_cross_outer_output_group}" \
  "${build_evidence}/build-identity.txt"
grep -Fx "fp32_dense_tile_elements=${submission_fp32_dense_tile}" \
  "${build_evidence}/build-identity.txt"
grep -Fx "fp32_dense_l2_bypass_mask=${submission_fp32_dense_l2_bypass_mask}" \
  "${build_evidence}/build-identity.txt"
grep -Fx "key10_batch_phase=${submission_key10_batch_phase}" \
  "${build_evidence}/build-identity.txt"
grep -Fx "fp32_dense_input_order=${submission_fp32_dense_input_order}" \
  "${build_evidence}/build-identity.txt"
grep -E "^ASCEND_S9_GREATER_KEY10_BATCH_PHASE:[^=]+=${submission_key10_batch_phase}$" \
  "${build_evidence}/CMakeCache.txt"
grep -E "^ASCEND_S9_GREATER_FP32_DENSE_INPUT_ORDER:[^=]+=${submission_fp32_dense_input_order}$" \
  "${build_evidence}/CMakeCache.txt"
grep -Fx "int8_compact_priority=${submission_int8_compact_priority}" \
  "${build_evidence}/build-identity.txt"
test -s "${build_evidence}/run.sha256"
test -s "${build_evidence}/source-files.sha256"
if [[ "${submission_save_kernel_temps}" == "ON" ]]; then
  test -s "${build_evidence}/compiler-temps.tar.gz"
else
  grep -Fx 'save_kernel_temps=OFF' \
    "${build_evidence}/build-identity.txt"
  test ! -e "${build_evidence}/compiler-temps.tar.gz"
fi
test -s "${ASCEND_S9_EXPERIMENT_RUN_FILE}"

# Inspect the source embedded in the self-extracting RUN. A clean build
# directory makes stale reuse unlikely; this explicit comparison turns that
# assumption into a checked package invariant.
run_list="${controller_root}/run-list.txt"
run_kernel_raw="${controller_root}/greater-from-run.raw"
run_kernel="${controller_root}/greater-from-run.cpp"
run_source_audit="${controller_root}/run-source-audit.txt"
run_kernel_hashes="${controller_root}/kernel-objects.sha256"
run_extract_dir="${controller_root}/run-extracted"
run_extract_log="${controller_root}/run-extract.log"
embedded_kernel='./packages/vendors/customize/op_impl/ai_core/tbe/customize_impl/dynamic/greater.cpp'
embedded_int32_object='./packages/vendors/customize/op_impl/ai_core/tbe/kernel/ascend910b/greater/Greater_2cec37622a47709f5b48a10a51f94f27.o'
embedded_fp32_object='./packages/vendors/customize/op_impl/ai_core/tbe/kernel/ascend910b/greater/Greater_56b04f7ea5e989ffce72088a3879e561.o'

bash "${ASCEND_S9_EXPERIMENT_RUN_FILE}" --list > "${run_list}"
bash "${ASCEND_S9_EXPERIMENT_RUN_FILE}" --tar xOf "${embedded_kernel}" \
  > "${run_kernel_raw}"
awk '
  started || /^#include "kernel_operator.h"/ {started = 1; print}
  END {if (!started) exit 1}
' \
  "${run_kernel_raw}" > "${run_kernel}"

cmp "${clean_repo}/operators/greater/op_kernel/greater.cpp" "${run_kernel}"
mkdir -p "${run_extract_dir}"
bash "${ASCEND_S9_EXPERIMENT_RUN_FILE}" \
  --noexec --extract="${run_extract_dir}" > "${run_extract_log}"
run_int32_object="${run_extract_dir}/${embedded_int32_object#./}"
run_fp32_object="${run_extract_dir}/${embedded_fp32_object#./}"
test -s "${run_int32_object}"
test -s "${run_fp32_object}"
int32_kernel_sha256="$(
  sha256sum "${run_int32_object}" | awk '{print $1}'
)"
fp32_kernel_sha256="$(
  sha256sum "${run_fp32_object}" | awk '{print $1}'
)"
{
  echo "${int32_kernel_sha256}  ${embedded_int32_object}"
  echo "${fp32_kernel_sha256}  ${embedded_fp32_object}"
} > "${run_kernel_hashes}"
if [[ -n "${expected_int32_kernel_sha256}" && \
      "${int32_kernel_sha256}" != "${expected_int32_kernel_sha256}" ]]; then
  echo "packaged INT32 kernel does not match the required known-good object" >&2
  echo "expected=${expected_int32_kernel_sha256}" >&2
  echo "actual=${int32_kernel_sha256}" >&2
  exit 1
fi
grep -q 'batchRows' "${run_kernel}"
grep -q 'CanUseBatchedMte3FastPath' "${run_kernel}"
if grep -Eq \
  'innerRunWorkUnitCount|innerRunRowsPerTile|innerRunRowTileCount' \
  "${run_kernel}"; then
  echo "RUN contains the retired INNER_RUN work-unit implementation" >&2
  exit 1
fi

read -r embedded_source_count kernel_json_count kernel_object_count <<< "$(
  awk '
    /customize_impl\/dynamic\/greater.cpp$/ {source++}
    /kernel\/ascend910b\/greater\/Greater_.*\.json$/ {json++}
    /kernel\/ascend910b\/greater\/Greater_.*\.o$/ {object++}
    END {printf "%d %d %d\n", source, json, object}
  ' "${run_list}"
)"
if [[ "${embedded_source_count}" -ne 1 || \
      "${kernel_json_count}" -ne 5 || \
      "${kernel_object_count}" -ne 5 ]]; then
  echo "RUN contains an unexpected Greater kernel set" >&2
  exit 1
fi

installed_source_audit="${build_evidence}/installed-source-audit.txt"
test -s "${installed_source_audit}"
if ! grep -Eq \
  '^MATCH .*/customize_impl/dynamic/greater\.cpp .*/operators/greater/op_kernel/greater\.cpp$' \
  "${installed_source_audit}"; then
  echo "installed OPP Greater kernel does not match the commit" >&2
  exit 1
fi
{
  echo "embedded_kernel=${embedded_kernel}"
  echo "embedded_source_count=${embedded_source_count}"
  echo "kernel_json_count=${kernel_json_count}"
  echo "kernel_object_count=${kernel_object_count}"
  echo "repository_kernel_sha256=$(sha256sum "${clean_repo}/operators/greater/op_kernel/greater.cpp" | awk '{print $1}')"
  echo "embedded_kernel_sha256=$(sha256sum "${run_kernel}" | awk '{print $1}')"
  echo "comparison=match"
  echo "mte3_fast_path=present"
  echo "retired_work_unit_markers=absent"
} > "${run_source_audit}"

# The organizer case directory is mutable: setup.py creates a wrapper and
# run.sh emits build/PROF output. Copy only source inputs into this worktree and
# rebuild the wrapper so stale or concurrent case artifacts cannot win lookup.
runtime_case_dir="${clean_repo}/build/submission-case-${run_id}/Greater"
mkdir -p "${runtime_case_dir}"
(
  cd "${case_dir}"
  tar \
    --exclude='./build' \
    --exclude='./dist' \
    --exclude='./PROF_*' \
    --exclude='./msprof_*' \
    --exclude='./__pycache__' \
    --exclude='./*.egg-info' \
    --exclude='./*.whl' \
    --exclude='./custom_ops_lib*.so' \
    -cf - .
) | (
  cd "${runtime_case_dir}"
  tar -xf -
)

case_setup_log="${controller_root}/case-extension-build.log"
(
  cd "${runtime_case_dir}"
  python3 setup.py build_ext --inplace
) 2>&1 | tee "${case_setup_log}"
case_extension="$(find "${runtime_case_dir}" -maxdepth 5 -type f \
  -name 'custom_ops_lib*.so' -print -quit)"
if [[ -z "${case_extension}" || ! -s "${case_extension}" ]]; then
  echo "fresh Greater case extension was not generated" >&2
  exit 1
fi
case_extension_hash="$(sha256sum "${case_extension}" | awk '{print $1}')"
echo "${case_extension_hash}  ${case_extension}" \
  > "${controller_root}/case-extension.sha256"
{
  echo "source_case_dir=${case_dir}"
  echo "runtime_case_dir=${runtime_case_dir}"
  echo "case_extension=${case_extension}"
  echo "case_extension_sha256=${case_extension_hash}"
} > "${controller_root}/case-identity.txt"

correctness_log="${controller_root}/correctness.log"
(
  cd "${clean_repo}"
  ./scripts/test-greater-matrix.sh --case-dir "${runtime_case_dir}" --large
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

require_free_space \
  "official profiling" "${work_base}" "${official_free_kib_required}"

official_log="${controller_root}/official-suite.log"
(
  cd "${clean_repo}"
  ./scripts/run-greater-official-suite.sh \
    --case-dir "${runtime_case_dir}" \
    --cases "${official_cases}"
) 2>&1 | tee "${official_log}"
official_evidence="$(
  sed -n 's/^Official suite evidence: //p' "${official_log}" | tail -1
)"
official_total_us="$(
  sed -n 's/^total_us=//p' "${official_log}" | tail -1
)"
official_cases_resolved="$(
  sed -n 's/^official_cases=//p' "${official_log}" | tail -1
)"
test -d "${official_evidence}"
test -n "${official_total_us}"
test -n "${official_cases_resolved}"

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
cp \
  "${build_log}" \
  "${correctness_log}" \
  "${official_log}" \
  "${stage_log}" \
  "${case_setup_log}" \
  "${controller_root}/case-extension.sha256" \
  "${controller_root}/case-identity.txt" \
  "${run_list}" \
  "${run_source_audit}" \
  "${run_extract_log}" \
  "${run_kernel_hashes}" \
  "${destination_evidence}/"

if grep -ER --include='environment.txt' \
  '(^|_)(AK|SK|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIALS?|PRIVATE_KEY|ACCESS_KEY|SECRET_KEY)=' \
  "${destination_evidence}"; then
  echo "sensitive environment variable name leaked into evidence" >&2
  exit 1
fi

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
configuration=${submission_configuration}
submission_save_kernel_temps=${submission_save_kernel_temps}
int32_reused_row_batch=${submission_int32_reused_row_batch}
int32_max_eq_compare=${submission_int32_max_eq_compare}
int32_ub_broadcast_flat=${submission_int32_ub_broadcast_flat}
int32_max_tile_elements=${submission_int32_max_tile_elements}
int32_route_probe_mask=${submission_int32_route_probe_mask}
int32_key10_full_period_probe=${submission_int32_key10_full_period_probe}
key10_arch=${submission_key10_arch}
int32_pipeline_changing_l2_bypass=${submission_int32_pipeline_changing_l2_bypass}
int32_cross_outer_output_group=${submission_int32_cross_outer_output_group}
fp32_dense_tile_elements=${submission_fp32_dense_tile}
fp32_dense_l2_bypass_mask=${submission_fp32_dense_l2_bypass_mask}
key10_batch_phase=${submission_key10_batch_phase}
fp32_dense_input_order=${submission_fp32_dense_input_order}
int8_compact_priority=${submission_int8_compact_priority}
int32_kernel_object_sha256=${int32_kernel_sha256}
fp32_kernel_object_sha256=${fp32_kernel_sha256}
correctness=${correctness_summary}
official_total_us=${official_total_us}
official_cases=${official_cases_resolved}
case_extension_sha256=${case_extension_hash}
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
echo "configuration=${submission_configuration}"
echo "correctness=${correctness_summary}"
echo "official_cases=${official_cases_resolved}"
echo "official_total_us=${official_total_us}"
echo "versioned_archive=${versioned_archive}"
echo "latest_archive=${latest_archive}"
echo "stage_and_evidence=${destination_stage}"
echo "archive_sha256=${archive_hash}"
if [[ "${keep_worktree}" -eq 1 ]]; then
  echo "isolated_worktree=${clean_repo}"
fi
