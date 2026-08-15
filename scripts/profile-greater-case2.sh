#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
case_dir=""
profile_suite="case2"
timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
experiment_label="${ASCEND_S9_EXPERIMENT_LABEL:-default-${timestamp}-p$$}"
profile_repeats="${ASCEND_S9_PROFILE_REPEATS:-5}"

usage() {
  echo "usage: $0 --case-dir PATH [--suite case2|inner-run|pipeline|balance|core|mte3|double-buffer|scalar-row-batch]" \
    >&2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --case-dir)
      case_dir="${2:-}"
      shift 2
      ;;
    --suite)
      profile_suite="${2:-}"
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
if [[ ! "${experiment_label}" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "ASCEND_S9_EXPERIMENT_LABEL contains unsafe path characters" >&2
  exit 2
fi
if [[ ! "${profile_repeats}" =~ ^[1-9][0-9]*$ || \
      "${profile_repeats}" -gt 20 ]]; then
  echo "ASCEND_S9_PROFILE_REPEATS must be in [1, 20]" >&2
  exit 2
fi
case "${profile_suite}" in
  case2|inner-run|pipeline|balance|core|mte3|double-buffer|scalar-row-batch) ;;
  *)
    usage
    exit 2
    ;;
esac

"${repo_root}/scripts/doctor.sh" --device

if ! command -v msprof >/dev/null 2>&1; then
  echo "msprof was not found in PATH" >&2
  exit 1
fi

local_opp_root="${ASCEND_S9_LOCAL_OPP_ROOT:-${repo_root}/.local-opp}"
custom_opp_env="${local_opp_root}/vendors/customize/bin/set_env.bash"
if [[ ! -f "${custom_opp_env}" ]]; then
  echo "Greater custom OPP is not installed: ${custom_opp_env}" >&2
  exit 1
fi

# Isolate this candidate from any previously sourced custom OPP.
# A custom OPP dynamic-library directory has higher lookup priority than the
# package path, so remove stale customize entries before sourcing this variant.
filtered_ld_library_path=""
IFS=':' read -r -a ld_entries <<< "${LD_LIBRARY_PATH:-}"
for ld_entry in "${ld_entries[@]}"; do
  if [[ -z "${ld_entry}" || "${ld_entry}" == *'/vendors/customize'* ]]; then
    continue
  fi
  filtered_ld_library_path="${filtered_ld_library_path:+${filtered_ld_library_path}:}${ld_entry}"
done
export LD_LIBRARY_PATH="${filtered_ld_library_path}"
export ASCEND_CUSTOM_OPP_PATH=""
set +u
# shellcheck disable=SC1090
source "${custom_opp_env}"
set -u
export ASCEND_CUSTOM_OPP_PATH="${local_opp_root}/vendors/customize"

custom_opapi=$(find "${local_opp_root}" -type f \
  -path '*/op_api/lib/libcust_opapi.so' -print -quit)
if [[ -z "${custom_opapi}" ]]; then
  echo "libcust_opapi.so not found under ${local_opp_root}" >&2
  exit 1
fi
export ASCEND_S9_CUSTOM_OPAPI="${custom_opapi}"

profile_root="${repo_root}/profiles/greater/review-input/${experiment_label}/${profile_suite}-${timestamp}"
summary_csv="${profile_root}/profile-summary.csv"
mkdir -p "${profile_root}"

commit="$(git -C "${repo_root}" rev-parse --verify HEAD 2>/dev/null || echo uncommitted)"
state="clean"
# Profile/build artifacts and old logs may legitimately be untracked.  The
# identity gate cares whether the tracked source tree differs from commit.
if [[ -n "$(git -C "${repo_root}" status --porcelain --untracked-files=no)" ]]; then
  state="dirty"
fi

git -C "${repo_root}" status --short --untracked-files=all \
  > "${profile_root}/git-status.txt"
git -C "${repo_root}" diff --binary HEAD \
  > "${profile_root}/dirty.patch"
env | LC_ALL=C sort | awk -F= '
  $1 ~ /^ASCEND_/ ||
  $1 == "PATH" || $1 == "LD_LIBRARY_PATH" || $1 == "PYTHONPATH"
' > "${profile_root}/environment.txt"
{
  echo "commit=${commit}"
  echo "worktree=${state}"
  echo "experiment=${experiment_label}"
  echo "suite=${profile_suite}"
  echo "profile_repeats=${profile_repeats}"
  echo "local_opp_root=${local_opp_root}"
  echo "custom_opapi=${custom_opapi}"
  echo "ASCEND_CUSTOM_OPP_PATH=${ASCEND_CUSTOM_OPP_PATH}"
} > "${profile_root}/profile-identity.txt"
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum "${custom_opapi}" > "${profile_root}/custom-opapi.sha256"
fi
if command -v npu-smi >/dev/null 2>&1; then
  npu-smi info > "${profile_root}/npu-smi-info.txt" 2>&1 || true
  npu-smi info -t common -i "${ASCEND_S9_DEVICE_ID:-0}" \
    > "${profile_root}/npu-smi-common.txt" 2>&1 || true
  npu-smi info -t board -i "${ASCEND_S9_DEVICE_ID:-0}" \
    > "${profile_root}/npu-smi-board.txt" 2>&1 || true
fi

specs=(
  "fp16-row-3000-candidate|row-2024x3000|float16"
  "fp16-row-3008-flat|row-aligned-2024x3008|float16"
  "int32-same-3000|same-2024x3000|int32"
)
if [[ "${profile_suite}" == "inner-run" ]]; then
  specs=(
    "fp16-self-scalar-3000|two-sided-2024x3000|float16"
    "fp16-other-scalar-3000|reverse-two-sided-2024x3000|float16"
  )
elif [[ "${profile_suite}" == "pipeline" ]]; then
  # The local labels describe our synthetic probes, not the hidden official
  # Case2.  Keep dtype fixed so that shape/pipeline effects remain comparable.
  specs=(
    "fp16-same-2024x3000|same-2024x3000|float16"
    "fp16-global-other-scalar|scalar-2024x3000|float16"
    "fp16-global-self-scalar|reverse-scalar-2024x3000|float16"
    "fp16-inner-run-nonscalar|middle-axis-2024x30x100|float16"
    "fp16-two-sided-1row-core|two-sided-40x3072|float16"
    "fp16-two-sided-2rows-core|two-sided-80x3072|float16"
    "fp16-two-sided-51rows-core|two-sided-2024x3072|float16"
    "fp16-two-sided-3000-padding|two-sided-2024x3000|float16"
    "fp16-reverse-two-sided-51rows-core|reverse-two-sided-2024x3000|float16"
    "fp16-two-sided-8192-one-segment|two-sided-760x8192|float16"
    "fp16-two-sided-8193-two-segments|two-sided-760x8193|float16"
    "fp16-two-sided-10000-two-segments|two-sided-608x10000|float16"
    "fp16-multi-period-two-segments|multi-period-3x100x9001|float16"
  )
elif [[ "${profile_suite}" == "balance" ]]; then
  # Boundary probes for the 2D scheduler.  8193 is the important transition:
  # every logical row changes from one segment to one full segment plus tail.
  specs=(
    "fp16-two-sided-8192-one-segment|two-sided-760x8192|float16"
    "fp16-two-sided-8193-two-segments|two-sided-760x8193|float16"
    "fp16-two-sided-10000-two-segments|two-sided-608x10000|float16"
    "fp16-multi-period-two-segments|multi-period-3x100x9001|float16"
  )
elif [[ "${profile_suite}" == "core" ]]; then
  # Compile this suite with different INNER_RUN core caps.  The first two
  # probes expose launch/scheduling overhead; the latter two represent enough
  # rows and bytes to benefit from wider core parallelism.
  specs=(
    "fp16-two-sided-1row-core|two-sided-40x3072|float16"
    "fp16-two-sided-2rows-core|two-sided-80x3072|float16"
    "fp16-two-sided-51rows-core|two-sided-2024x3072|float16"
    "fp16-two-sided-3000-padding|two-sided-2024x3000|float16"
  )
elif [[ "${profile_suite}" == "mte3" ]]; then
  # Compile this suite with MTE3 batch rows 1/4/8.  Include an aligned control
  # and both scalar-contiguous orientations of the non-aligned 3000 path.
  specs=(
    "fp16-two-sided-3000-padding|two-sided-2024x3000|float16"
    "fp16-reverse-two-sided-3000-padding|reverse-two-sided-2024x3000|float16"
    "fp16-two-sided-3072-control|two-sided-2024x3072|float16"
  )
elif [[ "${profile_suite}" == "double-buffer" ]]; then
  # Compare the path-local key 10/11 candidate with the exact same build using
  # the feature OFF.  The first two probes must change from key 9 to 11/10;
  # scalar r8 controls must remain on key 9 and within normal variation.
  specs=(
    "fp16-middle-axis-reuse-other|middle-axis-2024x30x100|float16"
    "fp16-middle-axis-reuse-self|reverse-middle-axis-2024x30x100|float16"
    "fp16-db-control-two-sided-3000|two-sided-2024x3000|float16"
    "fp16-db-control-reverse-3000|reverse-two-sided-2024x3000|float16"
    "fp16-db-control-3072|two-sided-2024x3072|float16"
  )
elif [[ "${profile_suite}" == "scalar-row-batch" ]]; then
  # key 9 -> 12/13 at short and long run lengths.  Both inputs change each
  # row; controls stay on the existing reused-scalar and key 10/11 paths.
  specs=(
    "fp16-scalar-row-batch-self|scalar-row-middle-2024x30x100|float16"
    "fp16-scalar-row-batch-other|reverse-scalar-row-middle-2024x30x100|float16"
    "fp16-scalar-row-batch-self-long|scalar-row-long-256x8x3000|float16"
    "fp16-scalar-row-batch-other-long|reverse-scalar-row-long-256x8x3000|float16"
    "fp16-rb-control-two-sided-3000|two-sided-2024x3000|float16"
    "fp16-rb-control-reverse-3000|reverse-two-sided-2024x3000|float16"
    "fp16-rb-control-db-reuse-other|middle-axis-2024x30x100|float16"
  )
fi

for spec in "${specs[@]}"; do
  IFS='|' read -r label benchmark_case dtype <<<"${spec}"
  application="python3 ${repo_root}/operators/greater/tests/benchmark_large_shapes.py --case ${benchmark_case} --dtype ${dtype} --warmup 0 --iterations 1"

  for repeat in $(seq 1 "${profile_repeats}"); do
    profile_out="${profile_root}/${label}/repeat-${repeat}"
    profile_log="${profile_root}/${label}/repeat-${repeat}.log"
    mkdir -p "$(dirname "${profile_log}")"
    echo "profiling ${label}: case=${benchmark_case} dtype=${dtype} repeat=${repeat}/${profile_repeats}"
    (
      cd "${case_dir}"
      msprof op \
        --application="${application}" \
        --kernel-name=Greater \
        --launch-count=1 \
        --aic-metrics=PipeUtilization \
        --output="${profile_out}"
    ) 2>&1 | tee "${profile_log}"

    loaded_opapi=$(awk -F= '/^custom_opapi=/ {value=$2} END {print value}' \
      "${profile_log}")
    if [[ -z "${loaded_opapi}" || \
          "$(realpath "${loaded_opapi}")" != "$(realpath "${custom_opapi}")" ]]; then
      echo "profile loaded an unexpected custom op-api: ${loaded_opapi:-missing}" >&2
      exit 1
    fi

  task_duration=$(awk -F': *' \
    '/^[[:space:]]*Task Duration\(us\):/ {value=$2} END {print value}' \
    "${profile_log}")
  block_dim=$(awk -F': *' \
    '/^[[:space:]]*Block Dim:/ {value=$2} END {print value}' \
    "${profile_log}")
  kernel_name=$(awk -F': *' \
    '/^[[:space:]]*Op Name:/ {value=$2} END {print value}' \
    "${profile_log}")
  output_elements=$(awk '
    /case=.*output_elements=/ {
      for (i = 1; i <= NF; ++i) {
        if ($i ~ /^output_elements=/) {
          split($i, pair, "="); value=pair[2]
        }
      }
    }
    END {print value}
  ' "${profile_log}")
  tiling_key=""
  if [[ "${kernel_name}" =~ _([0-9]+)$ ]]; then
    tiling_key="${BASH_REMATCH[1]}"
  fi
  pipe_csv=$(find "${profile_out}" -type f \
    -iname 'PipeUtilization.csv' -print -quit)

  if [[ -z "${task_duration}" || -z "${block_dim}" || \
        -z "${kernel_name}" || -z "${output_elements}" || \
        -z "${pipe_csv}" ]]; then
    echo "profile output is incomplete for ${label}; see ${profile_log}" >&2
    exit 1
  fi

    python3 - \
    "${pipe_csv}" "${summary_csv}" "${label}" "${benchmark_case}" \
    "${dtype}" "${task_duration}" "${block_dim}" "${timestamp}" \
    "${commit}" "${state}" "${experiment_label}" \
    "${kernel_name}" "${tiling_key}" \
    "${output_elements}" "${repeat}" <<'PY'
import csv
import statistics
import sys
from pathlib import Path

(
    pipe_path,
    summary_path,
    label,
    benchmark_case,
    dtype,
    task_duration,
    block_dim,
    timestamp,
    commit,
    state,
    experiment,
    kernel_name,
    tiling_key,
    output_elements,
    repeat,
) = sys.argv[1:]

with Path(pipe_path).open(newline="", encoding="utf-8-sig") as file:
    rows = list(csv.DictReader(file))


def numbers(field: str) -> list[float]:
    result = []
    for row in rows:
        value = row.get(field, "")
        if value not in ("", "NA", None):
            result.append(float(value))
    return result


def mean(field: str) -> str:
    values = numbers(field)
    return f"{statistics.mean(values):.6f}" if values else ""


def numeric_mean(field: str):
    values = numbers(field)
    return statistics.mean(values) if values else None


aiv_times = numbers("aiv_time(us)")
scalar_mean = numeric_mean("aiv_scalar_time(us)")
mte2_mean = numeric_mean("aiv_mte2_time(us)")
vector_mean = numeric_mean("aiv_vec_time(us)")
mte3_mean = numeric_mean("aiv_mte3_time(us)")
aiv_mean = statistics.mean(aiv_times) if aiv_times else None
task_duration_value = float(task_duration)
output_element_count = int(output_elements)
task_ns_per_element = (
    task_duration_value * 1_000.0 / output_element_count
    if output_element_count
    else None
)
data_stage_sum = (
    mte2_mean + vector_mean + mte3_mean
    if None not in (mte2_mean, vector_mean, mte3_mean)
    else None
)
fieldnames = [
    "timestamp_utc",
    "commit",
    "worktree",
    "experiment",
    "repeat",
    "label",
    "case",
    "dtype",
    "kernel_name",
    "tiling_key",
    "output_elements",
    "task_duration_us",
    "task_ns_per_element",
    "block_dim",
    "profiled_core_count",
    "aiv_time_min_us",
    "aiv_time_median_us",
    "aiv_time_mean_us",
    "aiv_time_max_us",
    "aiv_core_spread_over_mean",
    "aiv_scalar_time_mean_us",
    "aiv_scalar_ratio_mean",
    "aiv_mte2_time_mean_us",
    "aiv_mte2_ratio_mean",
    "aiv_mte2_active_bw_mean_gb_s",
    "aiv_vec_time_mean_us",
    "aiv_vec_ratio_mean",
    "aiv_mte3_time_mean_us",
    "aiv_mte3_ratio_mean",
    "data_stage_sum_mean_us",
    "data_stage_sum_over_aiv_mean",
    "pipe_csv",
]

summary = Path(summary_path)
write_header = not summary.exists()
with summary.open("a", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    if write_header:
        writer.writeheader()
    writer.writerow(
        {
            "timestamp_utc": timestamp,
            "commit": commit,
            "worktree": state,
            "experiment": experiment,
            "repeat": repeat,
            "label": label,
            "case": benchmark_case,
            "dtype": dtype,
            "kernel_name": kernel_name,
            "tiling_key": tiling_key,
            "output_elements": output_elements,
            "task_duration_us": task_duration,
            "task_ns_per_element": (
                f"{task_ns_per_element:.9f}"
                if task_ns_per_element is not None
                else ""
            ),
            "block_dim": block_dim,
            "profiled_core_count": len(rows),
            "aiv_time_min_us": f"{min(aiv_times):.6f}" if aiv_times else "",
            "aiv_time_median_us": (
                f"{statistics.median(aiv_times):.6f}" if aiv_times else ""
            ),
            "aiv_time_mean_us": (
                f"{statistics.mean(aiv_times):.6f}" if aiv_times else ""
            ),
            "aiv_time_max_us": f"{max(aiv_times):.6f}" if aiv_times else "",
            "aiv_core_spread_over_mean": (
                f"{(max(aiv_times) - min(aiv_times)) / aiv_mean:.6f}"
                if aiv_times and aiv_mean
                else ""
            ),
            "aiv_scalar_time_mean_us": (
                f"{scalar_mean:.6f}" if scalar_mean is not None else ""
            ),
            "aiv_scalar_ratio_mean": mean("aiv_scalar_ratio"),
            "aiv_mte2_time_mean_us": (
                f"{mte2_mean:.6f}" if mte2_mean is not None else ""
            ),
            "aiv_mte2_ratio_mean": mean("aiv_mte2_ratio"),
            "aiv_mte2_active_bw_mean_gb_s": mean(
                "aiv_mte2_active_bw(GB/s)"
            ),
            "aiv_vec_time_mean_us": (
                f"{vector_mean:.6f}" if vector_mean is not None else ""
            ),
            "aiv_vec_ratio_mean": mean("aiv_vec_ratio"),
            "aiv_mte3_time_mean_us": (
                f"{mte3_mean:.6f}" if mte3_mean is not None else ""
            ),
            "aiv_mte3_ratio_mean": mean("aiv_mte3_ratio"),
            "data_stage_sum_mean_us": (
                f"{data_stage_sum:.6f}" if data_stage_sum is not None else ""
            ),
            "data_stage_sum_over_aiv_mean": (
                f"{data_stage_sum / aiv_mean:.6f}"
                if data_stage_sum is not None and aiv_mean
                else ""
            ),
            "pipe_csv": pipe_path,
        }
    )
PY
  done
done

median_summary_csv="${profile_root}/profile-summary-medians.csv"
python3 "${repo_root}/scripts/summarize-greater-repeats.py" \
  "${summary_csv}" "${median_summary_csv}" "${profile_repeats}"

echo
echo "${profile_suite} raw profile summary: ${summary_csv}"
echo "${profile_suite} median profile summary: ${median_summary_csv}"
if [[ "${profile_suite}" == "pipeline" ]]; then
  python3 "${repo_root}/scripts/summarize-greater-pipeline.py" \
    "${median_summary_csv}" | tee "${median_summary_csv%.csv}.md"
fi
python3 - "${median_summary_csv}" <<'PY'
import csv
import sys

with open(sys.argv[1], newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

print(
    f"{'label':24s} {'task_us':>12s} {'block':>6s} "
    f"{'spread':>9s} {'scalar_mean':>12s} {'mte2_mean':>11s} "
    f"{'vec_mean':>10s} {'mte3_mean':>10s}"
)
for row in rows:
    print(
        f"{row['label']:24s} "
        f"{float(row['task_duration_us']):12.3f} "
        f"{row['block_dim']:>6s} "
        f"{float(row['aiv_core_spread_over_mean'] or 0):9.3f} "
        f"{float(row['aiv_scalar_time_mean_us'] or 0):12.3f} "
        f"{float(row['aiv_mte2_time_mean_us'] or 0):11.3f} "
        f"{float(row['aiv_vec_time_mean_us'] or 0):10.3f} "
        f"{float(row['aiv_mte3_time_mean_us'] or 0):10.3f}"
    )
PY

echo "Raw profile root: ${profile_root}"
