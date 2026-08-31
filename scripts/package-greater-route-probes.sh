#!/usr/bin/env bash
set -Eeuo pipefail

# Build six correctness-checked OJ archives from one exact source revision.
# The only binary difference between archives is the physical-key delay
# selector recorded in each package's build identity and PACKAGE_INFO.txt.

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
case_dir=""
commit_ref="HEAD"
destination_root="${repo_root}/submissions/greater-route-probes"
official_cases="auto"
expected_soc="${ASCEND_S9_EXPECTED_PHYSICAL_SOC:-}"
work_root="${ASCEND_S9_SUBMISSION_WORK_ROOT:-${TMPDIR:-/tmp}}"
probe_keys_csv="20,21,22,23,25,27"
int32_tile_elements="${ASCEND_S9_GREATER_INT32_MAX_TILE_ELEMENTS:-0}"
include_baseline=0

usage() {
  cat >&2 <<'EOF'
usage: package-greater-route-probes.sh --case-dir PATH [options]

Options:
  --commit REF       exact commit shared by every package (default: HEAD)
  --destination DIR  output root (default: submissions/greater-route-probes)
  --official-cases SPEC
                     auto or comma-separated official case numbers
  --expected-soc SOC required physical SoC (for example Ascend910B4)
  --work-root DIR    isolated build root
  --keys LIST        comma-separated subset of 20,21,22,23,25,27
  --int32-tile-elements N
                     Host search cap shared by every package (default: 0,
                     the auto policy used by the 12160-capable production)
  --include-baseline also build selector 0 before the six probes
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
      expected_soc="${2:-}"
      shift 2
      ;;
    --work-root)
      work_root="${2:-}"
      shift 2
      ;;
    --keys)
      probe_keys_csv="${2:-}"
      shift 2
      ;;
    --int32-tile-elements)
      int32_tile_elements="${2:-}"
      shift 2
      ;;
    --include-baseline)
      include_baseline=1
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

if [[ -z "${case_dir}" ]]; then
  echo "--case-dir is required" >&2
  exit 2
fi
if [[ -z "${expected_soc}" ]]; then
  echo "--expected-soc or ASCEND_S9_EXPECTED_PHYSICAL_SOC is required" >&2
  exit 2
fi
if [[ ! "${probe_keys_csv}" =~ ^(20|21|22|23|25|27)(,(20|21|22|23|25|27))*$ ]]; then
  echo "--keys must be a comma-separated subset of 20,21,22,23,25,27" >&2
  exit 2
fi
if [[ ! "${int32_tile_elements}" =~ ^[0-9]+$ || \
      "${int32_tile_elements}" -gt 10752 || \
      ( "${int32_tile_elements}" -ne 0 && \
        $((int32_tile_elements % 64)) -ne 0 ) ]]; then
  echo "--int32-tile-elements must be 0 or a 64-element-aligned value in [64, 10752]" >&2
  exit 2
fi

IFS=',' read -r -a requested_keys <<< "${probe_keys_csv}"
seen_keys=","
probe_keys=()
if [[ "${include_baseline}" -eq 1 ]]; then
  probe_keys+=(0)
fi
for key in "${requested_keys[@]}"; do
  if [[ "${seen_keys}" == *",${key},"* ]]; then
    echo "duplicate route-probe key: ${key}" >&2
    exit 2
  fi
  seen_keys+="${key},"
  probe_keys+=("${key}")
done

resolved_commit="$(
  git -C "${repo_root}" rev-parse --verify "${commit_ref}^{commit}"
)"
short_commit="$(git -C "${repo_root}" rev-parse --short=12 "${resolved_commit}")"
mkdir -p "${destination_root}"
destination_root="$(realpath "${destination_root}")"
matrix="${destination_root}/ROUTE_PROBE_MATRIX.tsv"
if [[ -e "${matrix}" ]]; then
  echo "refusing to overwrite existing route-probe matrix: ${matrix}" >&2
  exit 1
fi
printf 'selector\tcommit\tarchive\tsha256\tpackage_info\n' > "${matrix}.partial"

for key in "${probe_keys[@]}"; do
  if [[ "${key}" == "0" ]]; then
    label="baseline"
  else
    label="key${key}"
  fi
  package_dir="${destination_root}/${label}"
  if [[ -e "${package_dir}" ]]; then
    echo "refusing to reuse package directory: ${package_dir}" >&2
    exit 1
  fi
  mkdir -p "${package_dir}"
  log="${package_dir}/package.log"

  command=(
    "${repo_root}/scripts/package-greater-submission.sh"
    --case-dir "${case_dir}"
    --commit "${resolved_commit}"
    --destination "${package_dir}"
    --official-cases "${official_cases}"
    --expected-soc "${expected_soc}"
    --work-root "${work_root}"
    --int32-tile-elements "${int32_tile_elements}"
    --route-probe-key "${key}"
  )
  "${command[@]}" 2>&1 | tee "${log}"

  archive="${package_dir}/greater.zip"
  if [[ ! -s "${archive}" ]]; then
    echo "route-probe package was not produced: ${archive}" >&2
    exit 1
  fi
  package_info="$(
    find "${package_dir}" -mindepth 2 -maxdepth 2 \
      -type f -name PACKAGE_INFO.txt -print -quit
  )"
  if [[ -z "${package_info}" ]]; then
    echo "PACKAGE_INFO.txt was not produced for key ${key}" >&2
    exit 1
  fi
  grep -Fx "commit=${resolved_commit}" "${package_info}"
  grep -Fx "int32_route_probe_key=${key}" "${package_info}"
  archive_sha256="$(sha256sum "${archive}" | awk '{print $1}')"
  upload_archive="${destination_root}/greater-route-${label}-${short_commit}.zip"
  cp "${archive}" "${upload_archive}"
  printf '%s\t%s\t%s\t%s\t%s\n' \
    "${key}" \
    "${resolved_commit}" \
    "${upload_archive}" \
    "${archive_sha256}" \
    "${package_info}" >> "${matrix}.partial"
done

mv "${matrix}.partial" "${matrix}"
echo "route_probe_matrix=${matrix}"
echo "route_probe_commit=${resolved_commit}"
