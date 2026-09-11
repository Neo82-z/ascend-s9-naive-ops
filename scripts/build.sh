#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
operator_name="${1:-greater}"

case "${operator_name}" in
  greater|concat|index_add|transpose|square_sum_v1)
    source_stem="${operator_name}"
    ;;
  *)
    echo "unsupported operator: ${operator_name}" >&2
    exit 2
    ;;
esac

"${repo_root}/scripts/doctor.sh" --device

for source_path in \
  "${repo_root}/operators/${operator_name}/op_host/${source_stem}.cpp" \
  "${repo_root}/operators/${operator_name}/op_host/${source_stem}_tiling.h" \
  "${repo_root}/operators/${operator_name}/op_kernel/${source_stem}.cpp"; do
  if [[ ! -f "${source_path}" ]]; then
    echo "${operator_name} is not implemented yet: missing ${source_path}" >&2
    exit 1
  fi
done

cann_root="${ASCEND_CANN_PACKAGE_PATH:-${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:-}}}"
if [[ -z "${cann_root}" ]]; then
  for candidate in \
    /usr/local/Ascend/ascend-toolkit/latest \
    /usr/local/Ascend/cann \
    /usr/local/Ascend/latest; do
    if [[ -d "${candidate}" ]]; then
      cann_root="${candidate}"
      break
    fi
  done
fi
build_dir="${repo_root}/build/${operator_name}-910b"

# CANN's generated package targets do not reliably refresh every copied
# source when a kernel change is reverted. Reusing this directory can produce
# a new .run whose objects have new timestamps while dynamic/<op>.cpp still
# comes from the previous build. Always start production builds from an empty,
# operator-specific directory. Reject symlinks before removing generated data
# so the deletion target cannot escape the repository build tree.
if [[ -L "${build_dir}" ]]; then
  echo "refusing to replace symlinked build directory: ${build_dir}" >&2
  exit 1
fi
if [[ -e "${build_dir}" ]]; then
  case "${build_dir}" in
    "${repo_root}"/build/*-910b)
      rm -rf -- "${build_dir}"
      ;;
    *)
      echo "refusing to replace unexpected build directory: ${build_dir}" >&2
      exit 1
      ;;
  esac
fi

if command -v nproc >/dev/null 2>&1; then
  jobs="$(nproc)"
else
  jobs=4
fi

cmake \
  --preset 910b-validated \
  -B "${build_dir}" \
  -DASCEND_S9_OPERATOR="${operator_name}" \
  -DASCEND_S9_SQUARE_SUM_V1_KEY2_ROUTE_PROBE="${ASCEND_S9_SQUARE_SUM_V1_KEY2_ROUTE_PROBE:-OFF}" \
  -DASCEND_S9_INDEX_ADD_ROUTE_PROBE_MASK="${ASCEND_S9_INDEX_ADD_ROUTE_PROBE_MASK:-0}" \
  -DASCEND_S9_SQUARE_SUM_V1_ROUTE_PROBE_MASK="${ASCEND_S9_SQUARE_SUM_V1_ROUTE_PROBE_MASK:-0}" \
  -DASCEND_S9_TRANSPOSE_ROUTE_PROBE_MASK="${ASCEND_S9_TRANSPOSE_ROUTE_PROBE_MASK:-0}" \
  -DASCEND_CANN_PACKAGE_PATH="${cann_root}"

# Some CANN custom-op generators print a per-dtype compile failure but still
# return success from the aggregate CMake target. Without a log gate, the
# following package target can silently reuse that dtype's stale object.
build_log="$(mktemp "${TMPDIR:-/tmp}/ascend-s9-build.XXXXXX")"
trap 'rm -f "${build_log}"' EXIT

cmake --build "${build_dir}" --target binary --parallel "${jobs}" \
  2>&1 | tee "${build_log}"
if grep -Eq '\[ERROR\]|compile failed|(^|[[:space:]])[^[:space:]]+: error:' \
    "${build_log}"; then
  echo "binary build log contains a CANN/compiler failure; refusing to package stale objects" >&2
  exit 1
fi

cmake --build "${build_dir}" --target package --parallel "${jobs}" \
  2>&1 | tee -a "${build_log}"
if grep -Eq '\[ERROR\]|compile failed|(^|[[:space:]])[^[:space:]]+: error:' \
    "${build_log}"; then
  echo "package build log contains a CANN/compiler failure" >&2
  exit 1
fi

echo "build complete: ${build_dir}"
find "${build_dir}" -maxdepth 2 -type f -name 'custom_*.run' -print
