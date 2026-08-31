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

if command -v nproc >/dev/null 2>&1; then
  jobs="$(nproc)"
else
  jobs=4
fi

cmake \
  --preset 910b-release \
  -B "${build_dir}" \
  -DASCEND_S9_OPERATOR="${operator_name}" \
  -DASCEND_S9_SQUARE_SUM_V1_KEY2_ROUTE_PROBE="${ASCEND_S9_SQUARE_SUM_V1_KEY2_ROUTE_PROBE:-OFF}" \
  -DASCEND_CANN_PACKAGE_PATH="${cann_root}"
cmake --build "${build_dir}" --target binary --parallel "${jobs}"
cmake --build "${build_dir}" --target package --parallel "${jobs}"

echo "build complete: ${build_dir}"
find "${build_dir}" -maxdepth 2 -type f -name 'custom_*.run' -print
