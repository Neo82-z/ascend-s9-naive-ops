#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
npu_soc="${ASCENDC_NPU_SOC:-Ascend910B2C}"
artifact_root="${ASCEND_S9_GREATER_ARTIFACT_ROOT:-${repo_root}}"
build_dir=""
trace=false
warmup=0
iterations=1
output_root=""
suite="all"

usage() {
  echo "usage: $0 [--build-dir PATH] [--soc-version SOC] [--suite all|compact-batch|window|dense-transport|key10-roofline] [--trace] [--warmup N] [--iterations N] [--output-dir PATH]" >&2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build-dir) build_dir="${2:-}"; shift 2 ;;
    --soc-version) npu_soc="${2:-}"; shift 2 ;;
    --suite) suite="${2:-}"; shift 2 ;;
    --trace) trace=true; shift ;;
    --warmup) warmup="${2:-}"; shift 2 ;;
    --iterations) iterations="${2:-}"; shift 2 ;;
    --output-dir) output_root="${2:-}"; shift 2 ;;
    *) usage; exit 2 ;;
  esac
done

if [[ -z "${build_dir}" ]]; then
  build_dir="${artifact_root}/build/greater-vector-issue-probe-${npu_soc}"
fi

if [[ ! "${warmup}" =~ ^[0-9]+$ || ! "${iterations}" =~ ^[1-9][0-9]*$ ]]; then
  usage
  exit 2
fi
if [[ "${suite}" != "all" && "${suite}" != "compact-batch" &&
      "${suite}" != "window" && "${suite}" != "dense-transport" &&
      "${suite}" != "key10-roofline" ]]; then
  usage
  exit 2
fi

runner="${build_dir}/out/bin/greater_vector_issue_runner"
if [[ ! -x "${runner}" ]]; then
  echo "probe runner is missing: ${runner}" >&2
  echo "build it first with scripts/build-greater-vector-issue-probe.sh" >&2
  exit 1
fi

if [[ "${suite}" == "compact-batch" ]]; then
  variants=(
    int32_row_padded_batch
    int32_compact_batch
    int32_gather_compact_batch
    int32_gather_reciprocal_compact_batch
    int32_gather_lut_compact_batch
  )
elif [[ "${suite}" == "window" ]]; then
  variants=(
    window_quotient40
    window_bidirectional40
    window_round_robin40
    window_domain_same
    window_stagger1
    window_colour2
  )
elif [[ "${suite}" == "dense-transport" ]]; then
  variants=(
    dense_transport_full
    dense_fp32_count
    dense_fp32_repeat
  )
elif [[ "${suite}" == "key10-roofline" ]]; then
  variants=(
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
  )
else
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
fi
for variant in "${variants[@]}"; do
  target="greater_vector_issue_${variant}"
  object="${build_dir}/out/fatbin/${target}/${target}.o"
  if [[ ! -f "${object}" ]]; then
    echo "probe object is missing: ${object}" >&2
    exit 1
  fi
  "${runner}" "${variant}" "${object}" "${warmup}" "${iterations}"
done

if [[ "${trace}" != true ]]; then
  exit 0
fi
if ! command -v msprof >/dev/null 2>&1; then
  echo "msprof was not found in PATH" >&2
  exit 1
fi

if [[ -z "${output_root}" ]]; then
  stamp="$(date -u +%Y%m%dT%H%M%SZ)"
  output_root="${artifact_root}/profiles/greater/vector-issue-probe-${stamp}"
fi
mkdir -p "${output_root}"

for variant in "${variants[@]}"; do
  target="greater_vector_issue_${variant}"
  object="${build_dir}/out/fatbin/${target}/${target}.o"
  variant_root="${output_root}/${variant}"
  mkdir -p "${variant_root}"
  application="${runner} ${variant} ${object} 0 1"
  msprof op simulator \
    --application="${application}" \
    --kernel-name="${target}" \
    --launch-count=1 \
    --soc-version="${npu_soc}" \
    --output="${variant_root}/raw" \
    2>&1 | tee "${variant_root}/trace.log"

  trace_json="$(find "${variant_root}/raw" -type f \
    -path '*/core0.veccore0/trace.json' -print -quit)"
  if [[ -z "${trace_json}" ]]; then
    echo "simulator trace.json is missing for ${variant}" >&2
    exit 1
  fi
  python3 "${repo_root}/scripts/analyze-msprof-trace.py" \
    "${trace_json}" --format json > "${variant_root}/analysis.json"
done

analysis_paths=()
for variant in "${variants[@]}"; do
  analysis_paths+=("${output_root}/${variant}/analysis.json")
done
python3 "${repo_root}/scripts/summarize-greater-vector-issue-probe.py" \
  "${analysis_paths[@]}" | tee "${output_root}/comparison.txt"

echo "VECTOR_ISSUE_PROBE_TRACE=${output_root}"
