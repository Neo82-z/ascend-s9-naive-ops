#!/usr/bin/env bash
set -euo pipefail

# e143 is the immutable performance anchor. "off" builds a same-commit
# diagnostic control; it must not be relabeled as the original golden package.
# Artifact location and CANN/device environment are supplied by the caller.
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
variant="${1:-}"
mode="${2:-build}"
if [[ ( "${variant}" != "off" && "${variant}" != "key10" && "${variant}" != "fp32" ) ||
      ( "${mode}" != "build" && "${mode}" != "--print" && "${mode}" != "--package" ) ||
      ( "${mode}" != "--package" && $# -gt 2 ) ]]; then
  echo "usage: $0 off|key10|fp32 [--print | --package <package-greater-submission.sh arguments>]" >&2
  exit 2
fi
settings=(
  ASCEND_S9_EXPECTED_PHYSICAL_SOC=Ascend910B4
  ASCEND_S9_SAVE_KERNEL_TEMPS=OFF
  ASCEND_S9_SUBMISSION_SAVE_KERNEL_TEMPS=OFF
  ASCEND_S9_GREATER_INT32_REUSED_ROW_BATCH=ON
  ASCEND_S9_GREATER_INT32_MAX_EQ_COMPARE=ON
  ASCEND_S9_GREATER_INT32_UB_BROADCAST_FLAT=ON
  ASCEND_S9_GREATER_INT32_MAX_TILE_ELEMENTS=10752
  ASCEND_S9_GREATER_INT32_ROUTE_PROBE_MASK=0
  ASCEND_S9_GREATER_INT32_KEY10_FULL_PERIOD_PROBE=OFF
  ASCEND_S9_GREATER_KEY10_ARCH=CURRENT
  ASCEND_S9_GREATER_INT32_PIPELINE_CHANGING_L2_BYPASS=ON
  ASCEND_S9_GREATER_INT32_PIPELINE_CONTIGUOUS_CHANGING=OFF
  ASCEND_S9_GREATER_INT32_CROSS_OUTER_OUTPUT_GROUP=1
  ASCEND_S9_GREATER_FP32_DENSE_TILE_ELEMENTS=4096
  ASCEND_S9_GREATER_FP32_DENSE_L2_BYPASS_MASK=3
  ASCEND_S9_GREATER_INT8_COMPACT_PRIORITY=ON
)
if [[ "${variant}" == "key10" ]]; then
  settings+=(ASCEND_S9_GREATER_KEY10_BATCH_PHASE=ON ASCEND_S9_GREATER_FP32_DENSE_INPUT_ORDER=OFF)
elif [[ "${variant}" == "fp32" ]]; then
  settings+=(ASCEND_S9_GREATER_KEY10_BATCH_PHASE=OFF ASCEND_S9_GREATER_FP32_DENSE_INPUT_ORDER=ON)
else
  settings+=(ASCEND_S9_GREATER_KEY10_BATCH_PHASE=OFF ASCEND_S9_GREATER_FP32_DENSE_INPUT_ORDER=OFF)
fi
if [[ "${mode}" == "--print" ]]; then
  printf '%s\n' "${settings[@]}"
  echo "build-greater-experiment.sh arguments: 0 8 ON ON ON"
  exit 0
fi
if [[ "${mode}" == "--package" ]]; then
  shift 2
  exec env "${settings[@]}" bash "${repo_root}/scripts/package-greater-submission.sh" "$@"
fi
exec env "${settings[@]}" bash "${repo_root}/scripts/build-greater-experiment.sh" 0 8 ON ON ON
