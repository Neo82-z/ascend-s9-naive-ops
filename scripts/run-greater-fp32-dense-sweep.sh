#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
artifact_root="${ASCEND_S9_GREATER_ARTIFACT_ROOT:-${repo_root}}"
case_dir=""
benchmark_case="same-2024x3000"
samples=50

usage() {
  echo "usage: $0 --case-dir PATH [--case NAME] [--samples N]" >&2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --case) benchmark_case="${2:-}"; shift 2 ;;
    --case-dir) case_dir="${2:-}"; shift 2 ;;
    --samples) samples="${2:-}"; shift 2 ;;
    *) usage; exit 2 ;;
  esac
done

if [[ -z "${case_dir}" || ! -f "${case_dir}/setup.py" ||
      ! "${samples}" =~ ^[1-9][0-9]*$ ]]; then
  usage
  exit 2
fi
for required_var in \
  ASCEND_S9_EXPERIMENT_LABEL \
  ASCEND_S9_EXPERIMENT_BUILD_DIR \
  ASCEND_S9_LOCAL_OPP_ROOT \
  ASCEND_S9_BUILD_COMMIT; do
  if [[ -z "${!required_var:-}" ]]; then
    echo "${required_var} is missing; source experiment.env first" >&2
    exit 1
  fi
done

mkdir -p "${artifact_root}"
artifact_root="$(realpath "${artifact_root}")"
source "${repo_root}/scripts/select-case-extension.sh" "${case_dir}"

custom_opp_env="${ASCEND_S9_LOCAL_OPP_ROOT}/vendors/customize/bin/set_env.bash"
if [[ ! -f "${custom_opp_env}" ]]; then
  echo "custom OPP environment is missing: ${custom_opp_env}" >&2
  exit 1
fi
set +u
# shellcheck disable=SC1090
source "${custom_opp_env}"
set -u
export ASCEND_CUSTOM_OPP_PATH="${ASCEND_S9_LOCAL_OPP_ROOT}/vendors/customize"
custom_opapi=$(find "${ASCEND_S9_LOCAL_OPP_ROOT}" -type f \
  -path '*/op_api/lib/libcust_opapi.so' -print -quit)
if [[ -z "${custom_opapi}" ]]; then
  echo "libcust_opapi.so is missing under ${ASCEND_S9_LOCAL_OPP_ROOT}" >&2
  exit 1
fi
export ASCEND_S9_CUSTOM_OPAPI="${custom_opapi}"

timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
output_dir="${artifact_root}/profiles/greater/review-input/${ASCEND_S9_EXPERIMENT_LABEL}/fp32-dense-sweep-${timestamp}"
mkdir -p "${output_dir}/fresh-process-first-launch"
benchmark="${repo_root}/operators/greater/tests/benchmark_large_shapes.py"

steady_log="${output_dir}/steady-process.log"
(
  cd "${case_dir}"
  python3 "${benchmark}" \
    --case "${benchmark_case}" \
    --dtype float32 \
    --warmup "${samples}" \
    --iterations "${samples}" \
    --sample-each-launch
) 2>&1 | tee "${steady_log}"

for repeat in $(seq 1 "${samples}"); do
  fresh_log="${output_dir}/fresh-process-first-launch/repeat-${repeat}.log"
  echo "fresh-process-first-launch sample ${repeat}/${samples}"
  (
    cd "${case_dir}"
    python3 "${benchmark}" \
      --case "${benchmark_case}" \
      --dtype float32 \
      --warmup 0 \
      --iterations 1 \
      --single-launch-profile
  ) > "${fresh_log}" 2>&1
  grep 'batched_wall_mean_us=' "${fresh_log}"
done

python3 - \
  "${steady_log}" "${output_dir}/fresh-process-first-launch" \
  "${output_dir}/fp32-dense-wall-sweep.csv" \
  "${output_dir}/fp32-dense-wall-sweep-summary.json" \
  "${benchmark_case}" "${samples}" <<'PY'
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path

steady_log, fresh_root, csv_value, summary_value, case_name, expected = sys.argv[1:]
expected_count = int(expected)
steady_lines = Path(steady_log).read_text(encoding="utf-8").splitlines()
sample_lines = [line for line in steady_lines if line.startswith("wall_samples_us=")]
if len(sample_lines) != 1:
    raise SystemExit("steady-process output has no unique wall_samples_us record")
steady = json.loads(sample_lines[0].split("=", 1)[1])

pattern = re.compile(r"batched_wall_mean_us=([0-9]+(?:\.[0-9]+)?)")
fresh = []
for path in sorted(Path(fresh_root).glob("repeat-*.log")):
    match = pattern.search(path.read_text(encoding="utf-8"))
    if not match:
        raise SystemExit(f"fresh-process timing missing from {path}")
    fresh.append(float(match.group(1)))
if len(steady) != expected_count or len(fresh) != expected_count:
    raise SystemExit(
        f"sample count mismatch: steady={len(steady)} fresh={len(fresh)} "
        f"expected={expected_count}"
    )

rows = [
    {"mode": mode, "sample": index, "wall_us": value}
    for mode, values in (
        ("steady-process", steady),
        ("fresh-process-first-launch", fresh),
    )
    for index, value in enumerate(values, 1)
]
with Path(csv_value).open("w", newline="", encoding="utf-8") as output:
    writer = csv.DictWriter(output, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

def percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)

summary = {"schema_version": 1, "case": case_name, "samples_per_mode": expected_count}
for mode, values in (("steady_process", steady), ("fresh_process", fresh)):
    mean = statistics.fmean(values)
    summary[mode] = {
        "min_us": min(values),
        "p50_us": statistics.median(values),
        "mean_us": mean,
        "p95_us": percentile(values, 0.95),
        "max_us": max(values),
        "cv": statistics.pstdev(values) / mean if mean else 0,
    }
Path(summary_value).write_text(
    json.dumps(summary, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
print(json.dumps(summary, indent=2, sort_keys=True))
PY

echo "FP32_DENSE_SWEEP=${output_dir}"
