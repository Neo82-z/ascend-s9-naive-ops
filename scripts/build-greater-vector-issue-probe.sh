#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
probe_source="${repo_root}/operators/greater/vector_issue_probe"
npu_soc="${ASCENDC_NPU_SOC:-Ascend910B2C}"

if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
  for setup_script in \
    /usr/local/Ascend/cann-8.5.0/set_env.sh \
    /usr/local/Ascend/ascend-toolkit/set_env.sh; do
    if [[ -f "${setup_script}" ]]; then
      # shellcheck disable=SC1090
      source "${setup_script}"
      break
    fi
  done
fi

if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
  echo "ASCEND_HOME_PATH is unset; source the CANN 8.5.0 set_env.sh" >&2
  exit 1
fi

toolkit_info=""
for candidate in "${ASCEND_HOME_PATH}"/*-linux/ascend_toolkit_install.info; do
  if [[ -f "${candidate}" ]]; then
    toolkit_info="${candidate}"
    break
  fi
done

if [[ -z "${toolkit_info}" ]]; then
  echo "cannot find ascend_toolkit_install.info under ${ASCEND_HOME_PATH}" >&2
  exit 1
fi

cann_version="$(sed -n 's/^version=//p' "${toolkit_info}" | head -n 1)"
if [[ "${cann_version}" != "8.5.0" ]]; then
  echo "vector issue probe requires CANN 8.5.0; found ${cann_version:-unknown}" >&2
  exit 1
fi

artifact_root="${ASCEND_S9_GREATER_ARTIFACT_ROOT:-${repo_root}}"
build_dir="${artifact_root}/build/greater-vector-issue-probe-${npu_soc}"

mkdir -p "${artifact_root}"
available_kib="$(df -Pk "${artifact_root}" | awk 'NR == 2 {print $4}')"
if [[ -z "${available_kib}" || "${available_kib}" -lt 262144 ]]; then
  echo "vector issue probe requires at least 256 MiB free" >&2
  echo "artifact_root=${artifact_root}" >&2
  echo "available_kib=${available_kib:-unknown}" >&2
  exit 1
fi

cmake \
  -S "${probe_source}" \
  -B "${build_dir}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="${build_dir}/out" \
  -DASCENDC_NPU_SOC="${npu_soc}"
cmake --build "${build_dir}" --verbose

variants=(
  row_loop
  repeat_stride
  flat_count
  int32_row_loop
  int32_flat_materialized
  int32_ub_broadcast_flat
  int32_row_padded_batch
  int32_compact_batch
  int32_gather_compact_batch
  int32_gather_reciprocal_compact_batch
  int32_gather_lut_compact_batch
  compact_run300_mte2_roofline
  dense_transport_full
  dense_fp32_count
  dense_fp32_repeat
  key10_rect_mte2
  key10_contig_mte2
  key10_rect_mte3
  key10_contig_mte3
  key10_rect_duplex
  key10_contig_duplex
  key10_rect_duplex_independent
  key10_contig_duplex_independent
  key10_rect_duplex_input_bypass
  key10_rect_duplex_output_bypass
  key10_rect_duplex_both_bypass
  window_quotient40
  window_bidirectional40
  window_round_robin40
  window_domain_same
  window_stagger1
  window_colour2
)
for variant in "${variants[@]}"; do
  target="greater_vector_issue_${variant}"
  artifact="${build_dir}/out/fatbin/${target}/${target}.o"
  if [[ ! -f "${artifact}" ]]; then
    echo "compiler returned success but probe artifact is missing: ${artifact}" >&2
    exit 1
  fi
  echo "${variant}_object=${artifact}"
done

for sync_log in "${build_dir}"/*.sync.log; do
  if [[ -f "${sync_log}" ]]; then
    echo "sync_log=${sync_log}"
  fi
done

runner="${build_dir}/out/bin/greater_vector_issue_runner"
if [[ ! -x "${runner}" ]]; then
  echo "probe runner is missing: ${runner}" >&2
  exit 1
fi
echo "vector_issue_runner=${runner}"

echo "VECTOR_ISSUE_PROBE_BUILD=${build_dir}"
