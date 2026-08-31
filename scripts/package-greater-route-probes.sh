#!/usr/bin/env bash
set -Eeuo pipefail

# Build the three orthogonal physical-key census archives from one exact
# revision. An optional, prebuilt D archive only distinguishes current key10
# when A/B/C return 000; it should not otherwise consume an OJ submission.

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
case_dir=""
commit_ref="HEAD"
destination_root="${repo_root}/submissions/greater-route-probes"
official_cases="auto"
expected_soc="${ASCEND_S9_EXPECTED_PHYSICAL_SOC:-}"
work_root="${ASCEND_S9_SUBMISSION_WORK_ROOT:-${TMPDIR:-/tmp}}"
probe_codes_csv="A,B,C,D"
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
  --codes LIST       comma-separated subset of A,B,C,D (default: A,B,C,D)
                     D is the key10-only fallback; submit it only after 000
  --int32-tile-elements N
                     Host search cap shared by every package (default: 0,
                     the auto policy used by the 12160-capable production)
  --include-baseline also build mask 0 before the census packages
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
    --codes)
      probe_codes_csv="${2:-}"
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
if [[ ! "${probe_codes_csv}" =~ ^(A|B|C|D)(,(A|B|C|D))*$ ]]; then
  echo "--codes must be a comma-separated subset of A,B,C,D" >&2
  exit 2
fi
if [[ ! "${int32_tile_elements}" =~ ^[0-9]+$ || \
      "${int32_tile_elements}" -gt 10752 || \
      ( "${int32_tile_elements}" -ne 0 && \
        $((int32_tile_elements % 64)) -ne 0 ) ]]; then
  echo "--int32-tile-elements must be 0 or a 64-element-aligned value in [64, 10752]" >&2
  exit 2
fi

IFS=',' read -r -a requested_codes <<< "${probe_codes_csv}"
seen_codes=","
probe_codes=()
if [[ "${include_baseline}" -eq 1 ]]; then
  probe_codes+=(0)
fi
for code in "${requested_codes[@]}"; do
  if [[ "${seen_codes}" == *",${code},"* ]]; then
    echo "duplicate route-probe code: ${code}" >&2
    exit 2
  fi
  seen_codes+="${code},"
  probe_codes+=("${code}")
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
printf 'code\tmask\tkeys\tcommit\tarchive\tsha256\tpackage_info\n' \
  > "${matrix}.partial"

for code in "${probe_codes[@]}"; do
  case "${code}" in
    0)
      label="baseline"
      mask=0
      keys="none"
      ;;
    A)
      label="probe-a"
      mask=144704000
      keys="9,21,23,27"
      ;;
    B)
      label="probe-b"
      mask=170917888
      keys="20,21,25,27"
      ;;
    C)
      label="probe-c"
      mask=180355072
      keys="22,23,25,27"
      ;;
    D)
      label="fallback-key10"
      mask=1024
      keys="10"
      ;;
    *)
      echo "internal error: unknown route-probe code ${code}" >&2
      exit 1
      ;;
  esac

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
    --route-probe-mask "${mask}"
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
    echo "PACKAGE_INFO.txt was not produced for probe ${code}" >&2
    exit 1
  fi
  grep -Fx "commit=${resolved_commit}" "${package_info}"
  grep -Fx "int32_route_probe_mask=${mask}" "${package_info}"
  archive_sha256="$(sha256sum "${archive}" | awk '{print $1}')"
  upload_archive="${destination_root}/greater-route-${label}-${short_commit}.zip"
  cp "${archive}" "${upload_archive}"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "${code}" \
    "${mask}" \
    "${keys}" \
    "${resolved_commit}" \
    "${upload_archive}" \
    "${archive_sha256}" \
    "${package_info}" >> "${matrix}.partial"
done

mv "${matrix}.partial" "${matrix}"
echo "route_probe_matrix=${matrix}"
echo "route_probe_commit=${resolved_commit}"
