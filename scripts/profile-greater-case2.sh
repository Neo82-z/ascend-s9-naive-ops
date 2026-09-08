#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
artifact_root="${ASCEND_S9_GREATER_ARTIFACT_ROOT:-${repo_root}}"
mkdir -p "${artifact_root}"
artifact_root="$(realpath "${artifact_root}")"
case_dir=""
profile_suite="case2"
timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
experiment_label="${ASCEND_S9_EXPERIMENT_LABEL:-default-${timestamp}-p$$}"
profile_repeats="${ASCEND_S9_PROFILE_REPEATS:-5}"
profile_warmup="${ASCEND_S9_PROFILE_WARMUP:-5}"
profile_metrics="${ASCEND_S9_PROFILE_METRICS:-PipeUtilization}"
profile_labels="${ASCEND_S9_PROFILE_LABELS:-}"
application_warmup=0
profile_iterations=1
profile_range="none"
profile_protocol="greater-msprof-single-launch-v2"
expected_physical_soc="${ASCEND_S9_EXPECTED_PHYSICAL_SOC:-}"

usage() {
  echo "usage: $0 --case-dir PATH [--suite smoke|case2|case2-attribution|fp32-dense|inner-run|pipeline|balance|core|mte3|double-buffer|narrow-dtype-atlas|narrow-cross-outer-multiperiod|int8-route-priority|int32-row-batch|int32-tile-batch|int32-joint-tile-batch|key10-arch|cross-outer-group|materialized-period|cross-scalar-period]" \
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
if [[ ! "${profile_warmup}" =~ ^[1-9][0-9]*$ || \
      "${profile_warmup}" -gt 100 ]]; then
  echo "ASCEND_S9_PROFILE_WARMUP must be in [1, 100]" >&2
  exit 2
fi
if [[ ! "${profile_metrics}" =~ ^(PipeUtilization|Memory|MemoryUB|L2Cache|ResourceConflictRatio)(,(PipeUtilization|Memory|MemoryUB|L2Cache|ResourceConflictRatio))*$ ||
      ",${profile_metrics}," != *,PipeUtilization,* ]]; then
  echo "ASCEND_S9_PROFILE_METRICS must include PipeUtilization and may add Memory,MemoryUB,L2Cache,ResourceConflictRatio" >&2
  exit 2
fi
if [[ -z "${expected_physical_soc}" ]]; then
  echo "set ASCEND_S9_EXPECTED_PHYSICAL_SOC explicitly (for example Ascend910B4)" >&2
  exit 2
fi
case "${profile_suite}" in
  smoke|case2|case2-attribution|fp32-dense|inner-run|pipeline|balance|core|mte3|double-buffer|narrow-dtype-atlas|narrow-cross-outer-multiperiod|int8-route-priority|int32-row-batch|int32-tile-batch|int32-joint-tile-batch|key10-arch|cross-outer-group|materialized-period|cross-scalar-period) ;;
  *)
    usage
    exit 2
    ;;
esac

# shellcheck disable=SC1091
source "${repo_root}/scripts/select-case-extension.sh" "${case_dir}"

required_build_vars=(
  ASCEND_S9_EXPERIMENT_LABEL
  ASCEND_S9_EXPERIMENT_BUILD_DIR
  ASCEND_S9_EXPERIMENT_RUN_FILE
  ASCEND_S9_LOCAL_OPP_ROOT
  ASCEND_S9_BUILD_IDENTITY
  ASCEND_S9_BUILD_DEVICE_IDENTITY
  ASCEND_S9_BUILD_COMMIT
  ASCEND_S9_BUILD_INSTALLED_HASHES
  ASCEND_S9_BUILD_IDENTITY_SHA256
  ASCEND_S9_BUILD_DEVICE_IDENTITY_SHA256
  ASCEND_S9_BUILD_INSTALLED_HASHES_SHA256
  ASCEND_S9_EXPERIMENT_RUN_SHA256
  ASCEND_S9_BUILD_INSTALLED_FILE_COUNT
  ASCEND_S9_BUILD_INSTALLED_TREE_FINGERPRINT
)
for required_var in "${required_build_vars[@]}"; do
  if [[ -z "${!required_var:-}" ]]; then
    echo "${required_var} is missing; source a newly generated experiment.env" >&2
    exit 1
  fi
done
for required_file in \
  "${ASCEND_S9_EXPERIMENT_RUN_FILE}" \
  "${ASCEND_S9_BUILD_IDENTITY}" \
  "${ASCEND_S9_BUILD_DEVICE_IDENTITY}" \
  "${ASCEND_S9_BUILD_INSTALLED_HASHES}"; do
  if [[ ! -f "${required_file}" ]]; then
    echo "build provenance file is missing: ${required_file}" >&2
    exit 1
  fi
done
if [[ ! -d "${ASCEND_S9_EXPERIMENT_BUILD_DIR}" || \
      ! -d "${ASCEND_S9_LOCAL_OPP_ROOT}" ]]; then
  echo "experiment build or installed OPP directory is missing" >&2
  exit 1
fi
python3 - \
  "${ASCEND_S9_BUILD_IDENTITY}" \
  "${ASCEND_S9_BUILD_IDENTITY_SHA256}" \
  "${ASCEND_S9_BUILD_DEVICE_IDENTITY}" \
  "${ASCEND_S9_BUILD_DEVICE_IDENTITY_SHA256}" \
  "${ASCEND_S9_BUILD_INSTALLED_HASHES}" \
  "${ASCEND_S9_BUILD_INSTALLED_HASHES_SHA256}" \
  "${ASCEND_S9_EXPERIMENT_RUN_FILE}" \
  "${ASCEND_S9_EXPERIMENT_RUN_SHA256}" <<'PY'
import hashlib
import re
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


for path_value, expected in zip(sys.argv[1::2], sys.argv[2::2]):
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise SystemExit(f"invalid recorded SHA-256 for {path_value}: {expected!r}")
    actual = sha256_file(Path(path_value))
    if actual != expected:
        raise SystemExit(
            f"build provenance hash mismatch for {path_value}: "
            f"{actual} != {expected}"
        )
print("build_provenance_hashes=match")
PY
expected_local_opp="${ASCEND_S9_EXPERIMENT_BUILD_DIR}/installed-opp"
if [[ "$(realpath "${ASCEND_S9_LOCAL_OPP_ROOT}")" != \
      "$(realpath "${expected_local_opp}")" ]]; then
  echo "ASCEND_S9_LOCAL_OPP_ROOT is not the OPP installed by this build" >&2
  exit 1
fi
current_commit="$(git -C "${repo_root}" rev-parse --verify HEAD 2>/dev/null || true)"
if [[ -z "${current_commit}" ]] || ! git -C "${repo_root}" cat-file -e \
    "${ASCEND_S9_BUILD_COMMIT}^{commit}" 2>/dev/null; then
  echo "current or experiment build commit is unavailable" >&2
  exit 1
fi
if [[ -n "$(git -C "${repo_root}" status --porcelain --untracked-files=no)" ]]; then
  echo "tracked worktree must be clean for a verified profile" >&2
  exit 1
fi
if ! git -C "${repo_root}" diff --quiet \
    "${ASCEND_S9_BUILD_COMMIT}" "${current_commit}" -- \
    CMakeLists.txt CMakePresets.json cmake \
    operators/greater/CMakeLists.txt \
    operators/greater/op_host operators/greater/op_kernel; then
  echo "Greater build inputs differ from the experiment build commit" >&2
  exit 1
fi
if [[ -n "$(git -C "${repo_root}" status --porcelain --untracked-files=all -- \
  CMakeLists.txt CMakePresets.json cmake \
  operators/greater/CMakeLists.txt \
  operators/greater/op_host operators/greater/op_kernel)" ]]; then
  echo "untracked Greater build inputs invalidate the build/profile binding" >&2
  exit 1
fi
echo "build_source_binding=match"
python3 - \
  "${ASCEND_S9_BUILD_IDENTITY}" \
  "${ASCEND_S9_BUILD_COMMIT}" \
  "${ASCEND_S9_EXPERIMENT_LABEL}" \
  "${ASCEND_S9_EXPERIMENT_BUILD_DIR}" \
  "${ASCEND_S9_EXPERIMENT_RUN_FILE}" \
  "${ASCEND_S9_LOCAL_OPP_ROOT}" \
  "${ASCEND_S9_BUILD_DEVICE_IDENTITY}" \
  "${ASCEND_S9_BUILD_INSTALLED_HASHES}" \
  "${ASCEND_S9_EXPERIMENT_RUN_SHA256}" \
  "${ASCEND_S9_BUILD_DEVICE_IDENTITY_SHA256}" \
  "${ASCEND_S9_BUILD_INSTALLED_HASHES_SHA256}" \
  "${ASCEND_S9_BUILD_INSTALLED_FILE_COUNT}" \
  "${ASCEND_S9_BUILD_INSTALLED_TREE_FINGERPRINT}" <<'PY'
import sys
from pathlib import Path

identity_path = Path(sys.argv[1])
expected = {
    "commit": sys.argv[2],
    "experiment": sys.argv[3],
    "build_dir": str(Path(sys.argv[4]).resolve()),
    "run_file": str(Path(sys.argv[5]).resolve()),
    "install_root": str(Path(sys.argv[6]).resolve()),
    "device_identity": str(Path(sys.argv[7]).resolve()),
    "installed_hashes": str(Path(sys.argv[8]).resolve()),
    "run_file_sha256": sys.argv[9],
    "device_identity_sha256": sys.argv[10],
    "installed_hashes_sha256": sys.argv[11],
    "installed_file_count": sys.argv[12],
    "installed_tree_fingerprint": sys.argv[13],
}
values: dict[str, list[str]] = {}
for line in identity_path.read_text(encoding="utf-8").splitlines():
    if "=" not in line:
        continue
    key, value = line.split("=", 1)
    values.setdefault(key, []).append(value)
for key, expected_value in expected.items():
    observed = values.get(key, [])
    if len(observed) != 1:
        raise SystemExit(
            f"build identity must contain exactly one {key}: {observed}"
        )
    actual_value = observed[0]
    if key in {
        "build_dir",
        "run_file",
        "install_root",
        "device_identity",
        "installed_hashes",
    }:
        actual_value = str(Path(actual_value).resolve())
    if actual_value != expected_value:
        raise SystemExit(
            f"build identity {key} mismatch: {actual_value!r} != {expected_value!r}"
        )
print("experiment_env_binding=match")
PY

selected_build_cann_root=$(python3 - \
  "${ASCEND_S9_BUILD_DEVICE_IDENTITY}" <<'PY'
import json
import sys
from pathlib import Path

identity = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(identity["cann_root"])
PY
)
# shellcheck disable=SC1091
source "${repo_root}/scripts/select-strict-cann-environment.sh" \
  "${selected_build_cann_root}"
"${repo_root}/scripts/doctor.sh" --device

if ! command -v msprof >/dev/null 2>&1; then
  echo "msprof was not found in PATH" >&2
  exit 1
fi
msprof_help="$(msprof op --help 2>&1 || true)"
if ! grep -q -- '--warm-up' <<< "${msprof_help}"; then
  echo "this msprof op does not expose --warm-up; refusing a drifting protocol" >&2
  exit 1
fi

local_opp_root="${ASCEND_S9_LOCAL_OPP_ROOT}"
installed_inventory_output=$(python3 \
  "${repo_root}/scripts/verify-installed-artifacts.py" verify \
  "${local_opp_root}" "${ASCEND_S9_BUILD_INSTALLED_HASHES}")
echo "${installed_inventory_output}"
installed_file_count=$(sed -n 's/^installed_file_count=//p' \
  <<< "${installed_inventory_output}")
installed_tree_fingerprint=$(sed -n 's/^installed_tree_fingerprint=//p' \
  <<< "${installed_inventory_output}")
if [[ "${installed_file_count}" != \
        "${ASCEND_S9_BUILD_INSTALLED_FILE_COUNT}" || \
      "${installed_tree_fingerprint}" != \
        "${ASCEND_S9_BUILD_INSTALLED_TREE_FINGERPRINT}" ]]; then
  echo "installed OPP inventory summary does not match experiment.env" >&2
  exit 1
fi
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

mapfile -t custom_opapis < <(find "${local_opp_root}" -type f \
  -path '*/op_api/lib/libcust_opapi.so' -print | LC_ALL=C sort)
if [[ "${#custom_opapis[@]}" -ne 1 ]]; then
  echo "expected exactly one libcust_opapi.so under ${local_opp_root}; " \
    "found ${#custom_opapis[@]}" >&2
  exit 1
fi
custom_opapi="${custom_opapis[0]}"
export ASCEND_S9_CUSTOM_OPAPI="${custom_opapi}"
custom_opapi_sha256=$(python3 - "${custom_opapi}" <<'PY'
import hashlib
import sys
from pathlib import Path

artifact = Path(sys.argv[1]).resolve()
digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
print(digest)
PY
)

profile_root="${artifact_root}/profiles/greater/review-input/${experiment_label}/${profile_suite}-${timestamp}"
summary_csv="${profile_root}/profile-summary.csv"
if [[ -e "${profile_root}" ]]; then
  echo "refusing to reuse profile output directory: ${profile_root}" >&2
  exit 1
fi
mkdir -p "${profile_root}"

identity_args=(
  --output-dir "${profile_root}"
  --build-dir "${ASCEND_S9_EXPERIMENT_BUILD_DIR}"
)
python3 "${repo_root}/scripts/capture_ascend_identity.py" \
  "${identity_args[@]}" | tee "${profile_root}/device-identity.log"
# Generated by capture_ascend_identity.py from validated, shell-quoted values.
# shellcheck disable=SC1091
source "${profile_root}/device-identity.env"

capability_json="${profile_root}/device-capabilities.json"
python3 "${repo_root}/scripts/capture-ascend-capabilities.py" \
  --output "${capability_json}" \
  --device-id "${ASCEND_S9_CAPTURED_DEVICE_ID}" \
  --expected-soc "${ASCEND_S9_CAPTURED_PHYSICAL_SOC}" \
  --allow-unavailable

python3 - \
    "${ASCEND_S9_BUILD_DEVICE_IDENTITY}" \
    "${ASCEND_S9_CAPTURED_IDENTITY_JSON}" <<'PY'
import json
import sys
from pathlib import Path

build_path, profile_path = map(Path, sys.argv[1:])
build = json.loads(build_path.read_text(encoding="utf-8"))
profile = json.loads(profile_path.read_text(encoding="utf-8"))
fields = (
    "device_mapping_status",
    "physical_soc",
    "physical_chip_version",
    "pcie_bus_id",
    "compile_target",
    "cann_root",
    "cann_version",
    "cann_install_info_sha256",
    "ops_version",
    "ops_package_name",
    "ops_install_info_sha256",
    "ascend_opp_path",
    "ccec_realpath",
    "msprof_realpath",
    "cmake_cache_sha256",
    "asc_cmake_dir",
    "driver_version",
    "hardware_fingerprint",
    "toolchain_fingerprint",
)
differences = {
    field: (build.get(field), profile.get(field))
    for field in fields
    if build.get(field) != profile.get(field)
}
if differences:
    raise SystemExit(f"build/profile identity mismatch: {differences}")
print("build_profile_identity=match")
PY

commit="${current_commit}"
state="clean"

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
  echo "artifact_root=${artifact_root}"
  echo "suite=${profile_suite}"
  echo "profile_repeats=${profile_repeats}"
  echo "profile_protocol=${profile_protocol}"
  echo "profile_scope=single-launch"
  echo "profile_range=${profile_range}"
  echo "application_warmup=${application_warmup}"
  echo "application_iterations=${profile_iterations}"
  echo "msprof_replay_mode=kernel"
  echo "msprof_warmup=${profile_warmup}"
  echo "aic_metrics=${profile_metrics}"
  echo "selected_op_count=1"
  echo "physical_soc=${ASCEND_S9_CAPTURED_PHYSICAL_SOC}"
  echo "physical_chip_version=${ASCEND_S9_CAPTURED_CHIP_VERSION}"
  echo "pcie_bus_id=${ASCEND_S9_CAPTURED_PCIE_BUS_ID}"
  echo "npu_device_id=${ASCEND_S9_CAPTURED_DEVICE_ID}"
  echo "npu_chip_id=${ASCEND_S9_CAPTURED_CHIP_ID}"
  echo "device_mapping_status=${ASCEND_S9_CAPTURED_DEVICE_MAPPING_STATUS}"
  echo "compile_target=${ASCEND_S9_CAPTURED_COMPILE_TARGET}"
  echo "simulator_target=none"
  echo "cann_version=${ASCEND_S9_CAPTURED_CANN_VERSION}"
  echo "ops_version=${ASCEND_S9_CAPTURED_OPS_VERSION}"
  echo "ops_package_name=${ASCEND_S9_CAPTURED_OPS_PACKAGE}"
  echo "cann_root=${ASCEND_S9_CAPTURED_CANN_ROOT}"
  echo "ascend_opp_path=${ASCEND_S9_CAPTURED_OPP_PATH}"
  echo "removed_stale_cann_paths=${ASCEND_S9_CAPTURED_REMOVED_CANN_PATHS}"
  echo "cann_install_info_sha256=${ASCEND_S9_CAPTURED_CANN_INFO_SHA256}"
  echo "ops_install_info_sha256=${ASCEND_S9_CAPTURED_OPS_INFO_SHA256}"
  echo "ccec_realpath=${ASCEND_S9_CAPTURED_CCEC_REALPATH}"
  echo "msprof_realpath=${ASCEND_S9_CAPTURED_MSPROF_REALPATH}"
  echo "driver_version=${ASCEND_S9_CAPTURED_DRIVER_VERSION}"
  echo "hardware_fingerprint=${ASCEND_S9_CAPTURED_HARDWARE_FINGERPRINT}"
  echo "toolchain_fingerprint=${ASCEND_S9_CAPTURED_TOOLCHAIN_FINGERPRINT}"
  echo "device_identity=${ASCEND_S9_CAPTURED_IDENTITY_JSON}"
  echo "local_opp_root=${local_opp_root}"
  echo "custom_opapi=${custom_opapi}"
  echo "custom_opapi_sha256=${custom_opapi_sha256}"
  echo "installed_file_count=${installed_file_count}"
  echo "installed_tree_fingerprint=${installed_tree_fingerprint}"
  echo "case_extension=${ASCEND_S9_CASE_EXTENSION}"
  echo "case_extension_sha256=${ASCEND_S9_CASE_EXTENSION_SHA256}"
  echo "case_source_fingerprint=${ASCEND_S9_CASE_SOURCE_FINGERPRINT}"
  echo "case_source_file_count=${ASCEND_S9_CASE_SOURCE_FILE_COUNT}"
  echo "build_commit=${ASCEND_S9_BUILD_COMMIT}"
  echo "build_identity=${ASCEND_S9_BUILD_IDENTITY}"
  echo "build_device_identity=${ASCEND_S9_BUILD_DEVICE_IDENTITY}"
  echo "build_installed_hashes=${ASCEND_S9_BUILD_INSTALLED_HASHES}"
  echo "build_identity_sha256=${ASCEND_S9_BUILD_IDENTITY_SHA256}"
  echo "build_device_identity_sha256=${ASCEND_S9_BUILD_DEVICE_IDENTITY_SHA256}"
  echo "build_installed_hashes_sha256=${ASCEND_S9_BUILD_INSTALLED_HASHES_SHA256}"
  echo "experiment_run_sha256=${ASCEND_S9_EXPERIMENT_RUN_SHA256}"
  echo "ASCEND_CUSTOM_OPP_PATH=${ASCEND_CUSTOM_OPP_PATH}"
} > "${profile_root}/profile-identity.txt"
printf '%s  %s\n' "${custom_opapi_sha256}" "${custom_opapi}" \
  > "${profile_root}/custom-opapi.sha256"
mkdir -p "${profile_root}/build-provenance"
cp "${ASCEND_S9_BUILD_IDENTITY}" \
  "${profile_root}/build-provenance/build-identity.txt"
cp "${ASCEND_S9_BUILD_DEVICE_IDENTITY}" \
  "${profile_root}/build-provenance/device-identity.json"
cp "${ASCEND_S9_BUILD_INSTALLED_HASHES}" \
  "${profile_root}/build-provenance/installed-files.sha256"
specs=(
  "fp16-row-3000-candidate|row-2024x3000|float16"
  "fp16-row-3008-flat|row-aligned-2024x3008|float16"
  "int32-same-3000|same-2024x3000|int32"
)
if [[ "${profile_suite}" == "smoke" ]]; then
  specs=(
    "fp16-profile-gate-smoke|two-sided-40x3072|float16"
  )
elif [[ "${profile_suite}" == "case2-attribution" ]]; then
  mapfile -t specs < <(python3 - "${repo_root}" <<'PY'
import sys

sys.path.insert(0, sys.argv[1])
from operators.greater.case2_attribution import CASE2_ATTRIBUTION_PROBES

for probe in CASE2_ATTRIBUTION_PROBES:
    print(f"{probe.label}|{probe.case}|{probe.dtype}")
PY
  )
elif [[ "${profile_suite}" == "fp32-dense" ]]; then
  # Case5 is confirmed as FP32 key0. These controls separate launch/tail,
  # steady-state issue count and large-shape throughput. The 80/160-tile
  # cases retain 40 active cores for both 4096- and 8192-element tiles.
  specs=(
    "fp32-dense-key1-control|fp32-dense-key1-4096|float32"
    "fp32-dense-key0-tail|fp32-dense-key0-tail-4097|float32"
    "fp32-dense-key0-80tiles|fp32-dense-key0-80tiles|float32"
    "fp32-dense-key0-160tiles|fp32-dense-key0-160tiles|float32"
    "fp32-dense-key0-large|same-2024x3000|float32"
    "fp32-dense-key0-large-tail|fp32-dense-key0-large-tail|float32"
    "fp32-dense-key0-capacity|fp32-dense-key0-l2-capacity|float32"
  )
elif [[ "${profile_suite}" == "inner-run" ]]; then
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
elif [[ "${profile_suite}" == "narrow-dtype-atlas" ]]; then
  # Profile the five major physical layouts for BF16 and INT8 without changing
  # production routing. This identifies whether transport or the mandatory
  # Cast/Compare/Select/Cast chain owns each dtype's critical path.
  specs=(
    "bf16-dense|same-2024x3000|bfloat16"
    "bf16-row-repeat|row-2024x3000|bfloat16"
    "bf16-scalar|scalar-2024x3000|bfloat16"
    "bf16-reuse-other|middle-axis-2024x30x100|bfloat16"
    "bf16-reuse-self|reverse-middle-axis-2024x30x100|bfloat16"
    "bf16-cross-outer-self|int32-single-period-cross-outer-self-2024x30x100|bfloat16"
    "bf16-cross-outer-other|int32-single-period-cross-outer-other-2024x30x100|bfloat16"
    "int8-dense|same-2024x3000|int8"
    "int8-row-repeat|row-2024x3000|int8"
    "int8-scalar|scalar-2024x3000|int8"
    "int8-reuse-other|middle-axis-2024x30x100|int8"
    "int8-reuse-self|reverse-middle-axis-2024x30x100|int8"
    "int8-cross-outer-self|int32-single-period-cross-outer-self-2024x30x100|int8"
    "int8-cross-outer-other|int32-single-period-cross-outer-other-2024x30x100|int8"
  )
elif [[ "${profile_suite}" == "narrow-cross-outer-multiperiod" ]]; then
  # Hold total output work near the accepted single-period proxy while
  # proving that one compact lookup can serve four changing GM period bases.
  specs=(
    "bf16-multiperiod-cross-outer-self|narrow-multiperiod-cross-outer-self-512x4x30x100|bfloat16"
    "bf16-multiperiod-cross-outer-other|narrow-multiperiod-cross-outer-other-512x4x30x100|bfloat16"
    "int8-multiperiod-cross-outer-self|narrow-multiperiod-cross-outer-self-512x4x30x100|int8"
    "int8-multiperiod-cross-outer-other|narrow-multiperiod-cross-outer-other-512x4x30x100|int8"
  )
elif [[ "${profile_suite}" == "int8-route-priority" ]]; then
  # run=64 is a strict negative control: materialized-period is legal while
  # compact gather is not.  run=96 and run=100 cover aligned and padded
  # repeats where both executors are legal.  The remaining logical runs form
  # a padding-inflation envelope from 3.76x down to 1.02x.  Every point is
  # mirrored across operand orientation.
  specs=(
    "int8-run64-other-control|middle-axis-aligned-2024x30x64|int8"
    "int8-run64-self-control|reverse-middle-axis-aligned-2024x30x64|int8"
    "int8-run96-other|middle-axis-aligned-2024x30x96|int8"
    "int8-run96-self|reverse-middle-axis-aligned-2024x30x96|int8"
    "int8-run100-other|middle-axis-2024x30x100|int8"
    "int8-run100-self|reverse-middle-axis-2024x30x100|int8"
    "int8-run68-other|middle-axis-2024x30x68|int8"
    "int8-run68-self|reverse-middle-axis-2024x30x68|int8"
    "int8-run124-other|middle-axis-2024x30x124|int8"
    "int8-run124-self|reverse-middle-axis-2024x30x124|int8"
    "int8-run126-other|middle-axis-2024x30x126|int8"
    "int8-run252-other|middle-axis-2024x30x252|int8"
    "int8-run250-other|middle-axis-2024x30x250|int8"
    "int8-run250-self|reverse-middle-axis-2024x30x250|int8"
  )
elif [[ "${profile_suite}" == "int32-row-batch" ]]; then
  # The first pair remains key 9 in both builds; feature ON changes only the
  # reused leaf from one row/slot to two.  The per-row key9 and dense key0
  # probes must not change and catch unrelated INT32 codegen/runtime drift.
  specs=(
    "int32-row-batch-reuse-other|middle-axis-2024x30x100|int32"
    "int32-row-batch-reuse-self|reverse-middle-axis-2024x30x100|int32"
    "int32-compact-gather-run300|int32-compact-gather-reuse-self-run300|int32"
    "int32-compact-gather-other-run300|int32-compact-gather-reuse-other-run300|int32"
    "int32-compact-gather-run500|int32-compact-gather-reuse-self-run500|int32"
    "int32-full-tile-run512|int32-full-tile-reuse-self-run512|int32"
    "int32-full-tile-run1024|int32-full-tile-reuse-self-run1024|int32"
    "int32-full-tile-run1984|int32-full-tile-reuse-self-run1984|int32"
    "int32-resident-reuse-self|int32-resident-reuse-self-32x64x30x100|int32"
    "int32-adjacent-resident-reuse-self|int32-adjacent-resident-reuse-self-32x64x30x100|int32"
    "int32-adjacent-resident-reuse-other|int32-adjacent-resident-reuse-other-32x64x30x100|int32"
    "int32-single-period-cross-outer-self|int32-single-period-cross-outer-self-2024x30x100|int32"
    "int32-single-period-cross-outer-other|int32-single-period-cross-outer-other-2024x30x100|int32"
    "int32-resident-reuse-self-run512|int32-resident-reuse-self-32x64x30x512|int32"
    "int32-resident-reuse-other-run512|int32-resident-reuse-other-32x64x30x512|int32"
    "int32-resident-reuse-self-run448|int32-resident-reuse-self-32x64x30x448|int32"
    "int32-resident-reuse-other-run448|int32-resident-reuse-other-32x64x30x448|int32"
    "int32-resident-reuse-self-run576|int32-resident-reuse-self-32x64x30x576|int32"
    "int32-resident-reuse-other-run576|int32-resident-reuse-other-32x64x30x576|int32"
    "int32-resident-reuse-self-run640|int32-resident-reuse-self-32x64x30x640|int32"
    "int32-resident-reuse-other-run640|int32-resident-reuse-other-32x64x30x640|int32"
    "int32-resident-reuse-self-run768|int32-resident-reuse-self-32x64x30x768|int32"
    "int32-resident-reuse-other-run768|int32-resident-reuse-other-32x64x30x768|int32"
    "int32-resident-reuse-self-run896|int32-resident-reuse-self-32x64x30x896|int32"
    "int32-resident-reuse-other-run896|int32-resident-reuse-other-32x64x30x896|int32"
    "int32-resident-reuse-self-run1024|int32-resident-reuse-self-32x64x30x1024|int32"
    "int32-resident-reuse-other-run1024|int32-resident-reuse-other-32x64x30x1024|int32"
    "int32-resident-reuse-self-run1280|int32-resident-reuse-self-32x64x30x1280|int32"
    "int32-resident-reuse-other-run1280|int32-resident-reuse-other-32x64x30x1280|int32"
    "int32-key21-short-other|middle-axis-40x30x100|int32"
    "int32-key21-short-self|reverse-middle-axis-40x30x100|int32"
    "int32-key21-self-periods2|reverse-middle-axis-80x30x100|int32"
    "int32-key21-self-periods4|reverse-middle-axis-160x30x100|int32"
    "int32-key21-self-periods8|reverse-middle-axis-320x30x100|int32"
    "int32-key21-self-periods16|reverse-middle-axis-640x30x100|int32"
    "int32-key20-self-run320|reverse-middle-axis-40x30x320|int32"
    "int32-key21-self-period4|reverse-middle-axis-40x4x100|int32"
    "int32-key20-self-run16000|reverse-middle-axis-40x30x16000|int32"
    "int32-row-batch-per-row-control|scalar-row-middle-2024x30x100|int32"
    "int32-row-batch-dense-control|same-2024x3000|int32"
  )
elif [[ "${profile_suite}" == "int32-tile-batch" ]]; then
  # Keep key9, UB-flat, 40-core geometry and operand semantics fixed.  The
  # candidate changes only the Host tile cap from production (4096) to 2048;
  # the existing UB planner consequently changes batchRows from 2 to 4.
  specs=(
    "int32-tile-batch-reuse-other|int32-tile-batch-reuse-other-80x8x9001|int32"
    "int32-tile-batch-reuse-self|int32-tile-batch-reuse-self-80x8x9001|int32"
    "int32-tile-batch-proxy-other-control|middle-axis-2024x30x100|int32"
    "int32-tile-batch-proxy-self-control|reverse-middle-axis-2024x30x100|int32"
  )
elif [[ "${profile_suite}" == "int32-joint-tile-batch" ]]; then
  # A longer run and period expose the joint tileLength x batchRows tradeoff.
  # A 512-element cap changes the production 4096x2 plan to 512x15 while
  # preserving key9, core geometry, GM bytes and operand semantics.
  specs=(
    "int32-joint-reuse-other|int32-joint-reuse-other-40x30x4097|int32"
    "int32-joint-reuse-self|int32-joint-reuse-self-40x30x4097|int32"
  )
elif [[ "${profile_suite}" == "key10-arch" ]]; then
  # A/B/C architecture-tax matrix.  All key10 probes retain the production
  # Host plan and physical schedule.  key11 and the full-period key10 leaf are
  # negative controls and must remain byte-for-byte/runtime invariant.
  specs=(
    "key10-direct-short|int32-full-tile-reuse-self-run1024|int32"
    "key10-direct-long|int32-key10-direct-long-1280x30x1024|int32"
    "key10-materialized-short|int32-key10-materialized-short-80x30x3000|int32"
    "key10-materialized-long|int32-key10-materialized-long-400x30x3000|int32"
    "key10-multisegment|int32-key10-multisegment-80x30x13000|int32"
    "key11-mirror|int32-key11-direct-mirror-80x30x1024|int32"
    "key10-full-period-control|int32-key10-full-period-control-80x30x256|int32"
  )
elif [[ "${profile_suite}" == "cross-outer-group" ]]; then
  # Same physical layouts route to key10/key11 with group=1 and to the
  # output-local bounded key27/key28 executor with group=2.  The two operand
  # directions must move together; asymmetry rejects the schedule.
  specs=(
    "cross-outer-group-self|int32-key10-cross-outer-group-self-1280x30x1024|int32"
    "cross-outer-group-other|int32-key11-cross-outer-group-other-1280x30x1024|int32"
  )
elif [[ "${profile_suite}" == "materialized-period" ]]; then
  # The first pair has a 32B-aligned compact repeat and must switch from
  # key11/10 to packed key15/14 when the feature is ON.  The repeat=100 pair
  # must switch to padded key17/16 without reading or writing UB padding in GM.
  # The final two-sided probe detects unrelated key9 drift.
  specs=(
    "fp16-materialized-aligned-other|middle-axis-aligned-2024x30x96|float16"
    "fp16-materialized-aligned-self|reverse-middle-axis-aligned-2024x30x96|float16"
    "fp16-materialized-padded-other|middle-axis-2024x30x100|float16"
    "fp16-materialized-padded-self|reverse-middle-axis-2024x30x100|float16"
    "fp16-materialized-key9-control|two-sided-2024x3000|float16"
  )
elif [[ "${profile_suite}" == "cross-scalar-period" ]]; then
  # The short-run pair must switch from generic key9 to key18/19.  The long
  # pair exceeds the strict whole-period UB budget and must remain key9; the
  # final controls catch unrelated key11/key9 drift.
  specs=(
    "fp16-cross-self-scalar-short|scalar-row-middle-2024x30x100|float16"
    "fp16-cross-other-scalar-short|reverse-scalar-row-middle-2024x30x100|float16"
    "fp16-cross-self-scalar-long-control|scalar-row-long-256x8x3000|float16"
    "fp16-cross-other-scalar-long-control|reverse-scalar-row-long-256x8x3000|float16"
    "fp16-cross-key11-control|middle-axis-2024x30x100|float16"
    "fp16-cross-key9-control|two-sided-2024x3000|float16"
  )
fi

if [[ -n "${profile_labels}" ]]; then
  IFS=',' read -r -a requested_labels <<< "${profile_labels}"
  filtered_specs=()
  for requested_label in "${requested_labels[@]}"; do
    if [[ ! "${requested_label}" =~ ^[A-Za-z0-9._-]+$ ]]; then
      echo "ASCEND_S9_PROFILE_LABELS contains an invalid label: ${requested_label}" >&2
      exit 2
    fi
    matched=0
    for candidate_spec in "${specs[@]}"; do
      candidate_label="${candidate_spec%%|*}"
      if [[ "${candidate_label}" == "${requested_label}" ]]; then
        filtered_specs+=("${candidate_spec}")
        matched=$((matched + 1))
      fi
    done
    if [[ "${matched}" -ne 1 ]]; then
      echo "profile label must match exactly one suite entry: ${requested_label}" >&2
      exit 2
    fi
  done
  specs=("${filtered_specs[@]}")
fi

for spec in "${specs[@]}"; do
  IFS='|' read -r label benchmark_case dtype <<<"${spec}"
  application="python3 ${repo_root}/operators/greater/tests/benchmark_large_shapes.py"
  application+=" --case ${benchmark_case} --dtype ${dtype}"
  application+=" --warmup ${application_warmup}"
  application+=" --iterations ${profile_iterations}"
  application+=" --single-launch-profile"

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
        --replay-mode=kernel \
        --warm-up="${profile_warmup}" \
        --aic-metrics="${profile_metrics}" \
        --output="${profile_out}"
    ) 2>&1 | tee "${profile_log}"

    loaded_opapi=$(awk -F= '/^custom_opapi=/ {value=$2} END {print value}' \
      "${profile_log}")
    if [[ -z "${loaded_opapi}" || \
          "$(realpath "${loaded_opapi}")" != "$(realpath "${custom_opapi}")" ]]; then
      echo "profile loaded an unexpected custom op-api: ${loaded_opapi:-missing}" >&2
      exit 1
    fi
    case_extension_count=$(grep -Ec '^custom_ops_lib=' "${profile_log}" || true)
    loaded_case_extension=$(sed -n 's/^custom_ops_lib=//p' "${profile_log}")
    if [[ "${case_extension_count}" -ne 1 || \
          -z "${loaded_case_extension}" ]]; then
      echo "profile loaded an unexpected case extension: ${loaded_case_extension:-missing}" >&2
      exit 1
    fi
    if [[ "$(realpath "${loaded_case_extension}")" != \
          "${ASCEND_S9_CASE_EXTENSION}" ]]; then
      echo "profile loaded an unexpected case extension: ${loaded_case_extension}" >&2
      exit 1
    fi
    loaded_case_extension_sha256=$(python3 - \
      "${loaded_case_extension}" <<'PY'
import hashlib
import sys
from pathlib import Path

print(hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest())
PY
    )
    if [[ "${loaded_case_extension_sha256}" != \
          "${ASCEND_S9_CASE_EXTENSION_SHA256}" ]]; then
      echo "case extension changed during profiling" >&2
      exit 1
    fi

    protocol_count=$(grep -Ec \
      "warmup=${application_warmup} iterations=${profile_iterations} profile_scope=single-launch profile_range=${profile_range} .*accuracy=pass$" \
      "${profile_log}" || true)
    task_duration_count=$(grep -Ec \
      '^[[:space:]]*Task Duration\(us\):' "${profile_log}" || true)
    op_name_count=$(grep -Ec \
      '^[[:space:]]*Op Name:' "${profile_log}" || true)
    block_dim_count=$(grep -Ec \
      '^[[:space:]]*Block Dim:' "${profile_log}" || true)
    output_elements_count=$(grep -Ec \
      'case=.*output_elements=' "${profile_log}" || true)
    runtime_identity_count=$(grep -Ec \
      '^runtime_identity=' "${profile_log}" || true)
    if [[ "${protocol_count}" -ne 1 || \
          "${task_duration_count}" -ne 1 || \
          "${op_name_count}" -ne 1 || \
          "${block_dim_count}" -ne 1 || \
          "${output_elements_count}" -ne 1 || \
          "${runtime_identity_count}" -ne 1 ]]; then
      echo "profile launch identity is ambiguous for ${label}: " \
        "protocol=${protocol_count} task=${task_duration_count} " \
        "op=${op_name_count} block=${block_dim_count} " \
        "output=${output_elements_count} runtime=${runtime_identity_count}" >&2
      exit 1
    fi

    runtime_identity=$(sed -n 's/^runtime_identity=//p' \
      "${profile_log}" | tail -n 1)
    mapfile -t runtime_fields < <(python3 - \
      "${runtime_identity}" "${ASCEND_S9_CAPTURED_PHYSICAL_SOC}" <<'PY'
import json
import re
import sys

runtime = json.loads(sys.argv[1])
device_name = str(runtime.get("device_name", ""))
normalized_name = re.sub(r"\s+", "", device_name).lower()
if "ascend910b" not in normalized_name:
    raise SystemExit(
        f"ACL device is outside the Ascend 910B family: {device_name!r}; "
        f"the physical subtype remains authoritative from {sys.argv[2]!r}"
    )
logical_id = runtime.get("logical_device_id")
device_count = runtime.get("device_count")
if not isinstance(logical_id, int) or not isinstance(device_count, int):
    raise SystemExit(f"invalid runtime identity: {runtime}")
if device_count != 1 or logical_id != 0:
    raise SystemExit(
        "verified hardware profiles require exactly one ACL-visible NPU "
        f"with logical id 0; got count={device_count}, id={logical_id}. "
        "Isolate the intended card before profiling."
    )
torch_version = str(runtime.get("torch_version", ""))
torch_npu_version = str(runtime.get("torch_npu_version", ""))
if not torch_version or not torch_npu_version or torch_npu_version == "unknown":
    raise SystemExit(f"incomplete PyTorch runtime identity: {runtime}")
print(logical_id)
print(device_count)
print(device_name)
print(torch_version)
print(torch_npu_version)
PY
    )
    if [[ "${#runtime_fields[@]}" -ne 5 ]]; then
      echo "runtime identity parser returned incomplete data" >&2
      exit 1
    fi
    runtime_device_id="${runtime_fields[0]}"
    runtime_device_count="${runtime_fields[1]}"
    runtime_device_name="${runtime_fields[2]}"
    torch_version="${runtime_fields[3]}"
    torch_npu_version="${runtime_fields[4]}"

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
    logged_case=$(awk '
      /case=.*dtype=.*accuracy=pass$/ {
        for (i = 1; i <= NF; ++i) {
          if ($i ~ /^case=/) {split($i, pair, "="); value=pair[2]}
        }
      }
      END {print value}
    ' "${profile_log}")
    logged_dtype=$(awk '
      /case=.*dtype=.*accuracy=pass$/ {
        for (i = 1; i <= NF; ++i) {
          if ($i ~ /^dtype=/) {split($i, pair, "="); value=pair[2]}
        }
      }
      END {print value}
    ' "${profile_log}")
    if [[ "${logged_case}" != "${benchmark_case}" || \
          "${logged_dtype}" != "torch.${dtype}" ]]; then
      echo "profile application identity mismatch: case=${logged_case:-missing} " \
        "dtype=${logged_dtype:-missing}" >&2
      exit 1
    fi
    if [[ ! "${kernel_name}" =~ ^Greater ]]; then
      echo "profile selected a non-Greater kernel: ${kernel_name}" >&2
      exit 1
    fi
    tiling_key=""
    if [[ "${kernel_name}" =~ _([0-9]+)$ ]]; then
      tiling_key="${BASH_REMATCH[1]}"
    fi
    mapfile -t pipe_csvs < <(find "${profile_out}" -type f \
      -iname 'PipeUtilization.csv' -print | LC_ALL=C sort)
    mapfile -t basic_csvs < <(find "${profile_out}" -type f \
      -iname 'OpBasicInfo.csv' -print | LC_ALL=C sort)
    if [[ "${#pipe_csvs[@]}" -ne 1 || "${#basic_csvs[@]}" -ne 1 ]]; then
      echo "expected exactly one selected operator result for ${label}; " \
        "PipeUtilization=${#pipe_csvs[@]} OpBasicInfo=${#basic_csvs[@]}" >&2
      exit 1
    fi
    pipe_csv="${pipe_csvs[0]}"
    basic_csv="${basic_csvs[0]}"
    basic_row_count=$(python3 - "${basic_csv}" <<'PY'
import csv
import sys

with open(sys.argv[1], newline="", encoding="utf-8-sig") as file:
    print(sum(1 for _ in csv.DictReader(file)))
PY
    )
    if [[ "${basic_row_count}" -ne 1 ]]; then
      echo "expected one OpBasicInfo row for ${label}, got ${basic_row_count}" >&2
      exit 1
    fi

    if [[ -z "${task_duration}" || -z "${block_dim}" || \
          -z "${kernel_name}" || -z "${output_elements}" || \
          -z "${pipe_csv}" || -z "${basic_csv}" ]]; then
      echo "profile output is incomplete for ${label}; see ${profile_log}" >&2
      exit 1
    fi

    python3 - \
    "${pipe_csv}" "${summary_csv}" "${label}" "${benchmark_case}" \
    "${dtype}" "${task_duration}" "${block_dim}" "${timestamp}" \
    "${commit}" "${state}" "${experiment_label}" \
    "${kernel_name}" "${tiling_key}" \
    "${output_elements}" "${repeat}" \
    "${profile_protocol}" "${profile_range}" "${application_warmup}" \
    "${profile_iterations}" "${profile_warmup}" \
    "${ASCEND_S9_CAPTURED_PHYSICAL_SOC}" \
    "${ASCEND_S9_CAPTURED_CHIP_VERSION}" \
    "${ASCEND_S9_CAPTURED_PCIE_BUS_ID}" \
    "${ASCEND_S9_CAPTURED_DEVICE_ID}" "${ASCEND_S9_CAPTURED_CHIP_ID}" \
    "${ASCEND_S9_CAPTURED_COMPILE_TARGET}" \
    "${ASCEND_S9_CAPTURED_CANN_VERSION}" \
    "${ASCEND_S9_CAPTURED_OPS_VERSION}" \
    "${ASCEND_S9_CAPTURED_OPP_PATH}" \
    "${ASCEND_S9_CAPTURED_DRIVER_VERSION}" \
    "${ASCEND_S9_CAPTURED_HARDWARE_FINGERPRINT}" \
    "${ASCEND_S9_CAPTURED_TOOLCHAIN_FINGERPRINT}" \
    "${runtime_device_id}" "${runtime_device_count}" \
    "${runtime_device_name}" "${torch_version}" "${torch_npu_version}" \
    "${ASCEND_S9_BUILD_COMMIT}" "${custom_opapi_sha256}" \
    "${basic_csv}" <<'PY'
import csv
import math
import re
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
    profile_protocol,
    profile_range,
    application_warmup,
    application_iterations,
    msprof_warmup,
    physical_soc,
    physical_chip_version,
    pcie_bus_id,
    npu_device_id,
    npu_chip_id,
    compile_target,
    cann_version,
    ops_version,
    ascend_opp_path,
    driver_version,
    hardware_fingerprint,
    toolchain_fingerprint,
    runtime_device_id,
    runtime_device_count,
    runtime_device_name,
    torch_version,
    torch_npu_version,
    build_commit,
    custom_opapi_sha256,
    basic_csv,
) = sys.argv[1:]

with Path(pipe_path).open(newline="", encoding="utf-8-sig") as file:
    rows = list(csv.DictReader(file))
with Path(basic_csv).open(newline="", encoding="utf-8-sig") as file:
    basic_rows = list(csv.DictReader(file))

if Path(pipe_path).resolve().parent != Path(basic_csv).resolve().parent:
    raise ValueError(
        "PipeUtilization.csv and OpBasicInfo.csv are from different result roots"
    )

if len(basic_rows) != 1:
    raise ValueError(f"expected one OpBasicInfo row, got {len(basic_rows)}")
try:
    block_dim_value = int(block_dim)
except ValueError as error:
    raise ValueError(f"invalid log block dim: {block_dim!r}") from error
if block_dim_value <= 0:
    raise ValueError(f"non-positive log block dim: {block_dim_value}")
if len(rows) != block_dim_value:
    raise ValueError(
        f"PipeUtilization row count {len(rows)} != block_dim {block_dim}"
    )

basic = basic_rows[0]


def normalized_basic_field(*accepted: str) -> str:
    for field, value in basic.items():
        normalized = re.sub(r"[^a-z0-9]", "", field.lower())
        if normalized in accepted:
            return (value or "").strip()
    raise ValueError(
        f"OpBasicInfo has no field matching {accepted}: {list(basic)}"
    )


basic_kernel = normalized_basic_field("opname", "name")
basic_block_dim = normalized_basic_field("blockdim")
basic_task_duration = normalized_basic_field("taskdurationus", "durationus")
if basic_kernel != kernel_name:
    raise ValueError(
        f"OpBasicInfo kernel {basic_kernel!r} != log kernel {kernel_name!r}"
    )
if int(float(basic_block_dim)) != block_dim_value:
    raise ValueError(
        f"OpBasicInfo block dim {basic_block_dim} != log block dim {block_dim}"
    )
basic_task_duration_value = float(basic_task_duration)
task_duration_value = float(task_duration)
if not math.isfinite(basic_task_duration_value) or basic_task_duration_value <= 0:
    raise ValueError(f"invalid OpBasicInfo task duration: {basic_task_duration!r}")
if not math.isfinite(task_duration_value) or task_duration_value <= 0:
    raise ValueError(f"invalid log task duration: {task_duration!r}")
if not math.isclose(
    basic_task_duration_value, task_duration_value, rel_tol=1e-6, abs_tol=1e-3
):
    raise ValueError(
        "OpBasicInfo task duration "
        f"{basic_task_duration} != log task duration {task_duration}"
    )

required_pipe_fields = {
    "block_id",
    "sub_block_id",
    "aiv_time(us)",
    "aiv_scalar_time(us)",
    "aiv_scalar_ratio",
    "aiv_mte2_time(us)",
    "aiv_mte2_ratio",
    "aiv_mte2_active_bw(GB/s)",
    "aiv_vec_time(us)",
    "aiv_vec_ratio",
    "aiv_mte3_time(us)",
    "aiv_mte3_ratio",
}
missing_pipe_fields = required_pipe_fields - set(rows[0])
if missing_pipe_fields:
    raise ValueError(
        f"PipeUtilization is missing fields: {sorted(missing_pipe_fields)}"
    )
core_keys = [
    ((row["block_id"] or "").strip(), (row["sub_block_id"] or "").strip())
    for row in rows
]
if any(not block or not sub_block for block, sub_block in core_keys):
    raise ValueError(f"PipeUtilization has empty core ids: {core_keys}")
if len(set(core_keys)) != len(core_keys):
    raise ValueError(f"PipeUtilization has duplicate core rows: {core_keys}")
numeric_pipe_fields = required_pipe_fields - {"block_id", "sub_block_id"}
for index, row in enumerate(rows):
    parsed_values = {}
    for field in numeric_pipe_fields:
        value = row[field]
        try:
            parsed_values[field] = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"PipeUtilization row {index} has invalid {field}: {value!r}"
            ) from error
        if not math.isfinite(parsed_values[field]):
            raise ValueError(
                f"PipeUtilization row {index} has non-finite {field}: {value!r}"
            )
    if parsed_values["aiv_time(us)"] <= 0:
        raise ValueError(
            "PipeUtilization row "
            f"{index} has non-positive aiv_time(us): {row['aiv_time(us)']!r}"
        )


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
output_element_count = int(output_elements)
if output_element_count <= 0:
    raise ValueError(f"non-positive output element count: {output_element_count}")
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
    "profile_protocol",
    "profile_scope",
    "profile_range",
    "application_warmup",
    "application_iterations",
    "msprof_warmup",
    "selected_op_count",
    "physical_soc",
    "physical_chip_version",
    "pcie_bus_id",
    "npu_device_id",
    "npu_chip_id",
    "compile_target",
    "simulator_target",
    "cann_version",
    "ops_version",
    "ascend_opp_path",
    "driver_version",
    "hardware_fingerprint",
    "toolchain_fingerprint",
    "runtime_device_id",
    "runtime_device_count",
    "runtime_device_name",
    "torch_version",
    "torch_npu_version",
    "build_commit",
    "custom_opapi_sha256",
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
    "basic_csv",
    "pipe_csv",
]

summary = Path(summary_path)
summary_root = summary.resolve().parent
relative_basic_csv = str(Path(basic_csv).resolve().relative_to(summary_root))
relative_pipe_csv = str(Path(pipe_path).resolve().relative_to(summary_root))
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
            "profile_protocol": profile_protocol,
            "profile_scope": "single-launch",
            "profile_range": profile_range,
            "application_warmup": application_warmup,
            "application_iterations": application_iterations,
            "msprof_warmup": msprof_warmup,
            "selected_op_count": "1",
            "physical_soc": physical_soc,
            "physical_chip_version": physical_chip_version,
            "pcie_bus_id": pcie_bus_id,
            "npu_device_id": npu_device_id,
            "npu_chip_id": npu_chip_id,
            "compile_target": compile_target,
            "simulator_target": "none",
            "cann_version": cann_version,
            "ops_version": ops_version,
            "ascend_opp_path": ascend_opp_path,
            "driver_version": driver_version,
            "hardware_fingerprint": hardware_fingerprint,
            "toolchain_fingerprint": toolchain_fingerprint,
            "runtime_device_id": runtime_device_id,
            "runtime_device_count": runtime_device_count,
            "runtime_device_name": runtime_device_name,
            "torch_version": torch_version,
            "torch_npu_version": torch_npu_version,
            "build_commit": build_commit,
            "custom_opapi_sha256": custom_opapi_sha256,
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
            "basic_csv": relative_basic_csv,
            "pipe_csv": relative_pipe_csv,
        }
    )
PY
  done
done

final_inventory_output=$(python3 \
  "${repo_root}/scripts/verify-installed-artifacts.py" verify \
  "${local_opp_root}" "${ASCEND_S9_BUILD_INSTALLED_HASHES}")
final_installed_file_count=$(sed -n 's/^installed_file_count=//p' \
  <<< "${final_inventory_output}")
final_installed_tree_fingerprint=$(sed -n \
  's/^installed_tree_fingerprint=//p' <<< "${final_inventory_output}")
if [[ "${final_installed_file_count}" != "${installed_file_count}" || \
      "${final_installed_tree_fingerprint}" != \
        "${installed_tree_fingerprint}" ]]; then
  echo "installed OPP changed during profile collection" >&2
  exit 1
fi
echo "installed_opp_post_profile=match"

median_summary_csv="${profile_root}/profile-summary-medians.csv"
python3 "${repo_root}/scripts/summarize-greater-repeats.py" \
  "${summary_csv}" "${median_summary_csv}" "${profile_repeats}"

python3 - \
  "${profile_root}" "${summary_csv}" "${median_summary_csv}" \
  "${ASCEND_S9_CAPTURED_IDENTITY_JSON}" "${profile_protocol}" \
  "${profile_range}" "${profile_warmup}" "${profile_iterations}" \
  "${profile_repeats}" "${commit}" "${state}" "${profile_suite}" \
  "${profile_metrics}" <<'PY'
import hashlib
import json
import os
import sys
from pathlib import Path

(
    root,
    raw_summary,
    median_summary,
    device_identity,
    protocol,
    profile_range,
    warmup,
    iterations,
    repeats,
    commit,
    worktree,
    suite,
    metrics,
) = sys.argv[1:]
device = json.loads(Path(device_identity).read_text(encoding="utf-8"))
manifest = {
    "schema_version": 4,
    "operator": "Greater",
    "suite": suite,
    "commit": commit,
    "worktree": worktree,
    "environment": device,
    "measurement": {
        "backend": "hardware",
        "metric": metrics,
        "launch_protocol": {
            "name": protocol,
            "scope": "single-launch",
            "range": profile_range,
            "application_greater_launches": int(iterations),
            "application_warmup_launches": 0,
            "profiled_launch_is_correctness_checked": True,
            "msprof_launch_count": 1,
            "msprof_replay_mode": "kernel",
            "msprof_warmup_launches": int(warmup),
            "selected_op_count_per_repeat": 1,
            "selection_status": "verified",
        },
        "repeats": int(repeats),
    },
    "build_provenance": {
        "commit": os.environ["ASCEND_S9_BUILD_COMMIT"],
        "tooling_commit": commit,
        "binding_status": "verified",
        "worktree": worktree,
        "identity": "build-provenance/build-identity.txt",
        "device_identity": "build-provenance/device-identity.json",
        "installed_file_hashes": "build-provenance/installed-files.sha256",
    },
    "case_wrapper": {
        "extension": os.environ["ASCEND_S9_CASE_EXTENSION"],
        "extension_sha256": os.environ["ASCEND_S9_CASE_EXTENSION_SHA256"],
        "source_fingerprint": os.environ["ASCEND_S9_CASE_SOURCE_FINGERPRINT"],
        "source_file_count": int(os.environ["ASCEND_S9_CASE_SOURCE_FILE_COUNT"]),
    },
    "artifacts": {
        "raw_summary": Path(raw_summary).name,
        "median_summary": Path(median_summary).name,
        "profile_identity": "profile-identity.txt",
        "device_capabilities": "device-capabilities.json",
    },
}
for key, relative_path in {
    "raw_summary_sha256": manifest["artifacts"]["raw_summary"],
    "median_summary_sha256": manifest["artifacts"]["median_summary"],
    "build_identity_sha256": manifest["build_provenance"]["identity"],
    "build_device_identity_sha256": manifest["build_provenance"]["device_identity"],
    "installed_file_hashes_sha256": manifest["build_provenance"]["installed_file_hashes"],
    "profile_identity_sha256": manifest["artifacts"]["profile_identity"],
    "device_capabilities_sha256": manifest["artifacts"]["device_capabilities"],
}.items():
    manifest.setdefault("sha256", {})[key] = hashlib.sha256(
        (Path(root) / relative_path).read_bytes()
    ).hexdigest()
path = Path(root) / "profile-manifest.json"
path.write_text(
    json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
)
print(f"profile_manifest={path}")
PY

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
