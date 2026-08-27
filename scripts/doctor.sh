#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
device_mode=0
expected_cann_version="${ASCEND_S9_EXPECTED_CANN_VERSION:-8.5.0}"
expected_ops_package="${ASCEND_S9_EXPECTED_OPS_PACKAGE:-Ascend-cann-910b-ops}"

if [[ "${1:-}" == "--device" ]]; then
  device_mode=1
elif [[ $# -ne 0 ]]; then
  echo "usage: $0 [--device]" >&2
  exit 2
fi

failures=0

pass() {
  echo "[ok] $1"
}

warn() {
  echo "[warn] $1"
}

fail() {
  echo "[error] $1" >&2
  failures=$((failures + 1))
}

for command_name in bash cmake git python3; do
  if command -v "${command_name}" >/dev/null 2>&1; then
    pass "${command_name}: $(command -v "${command_name}")"
  else
    fail "missing command: ${command_name}"
  fi
done

if command -v cmake >/dev/null 2>&1; then
  cmake_version="$(cmake --version | awk 'NR == 1 {print $3}')"
  if python3 - "${cmake_version}" <<'PY'
import sys

parts = tuple(int(piece) for piece in sys.argv[1].split(".")[:3])
raise SystemExit(0 if parts >= (3, 19, 0) else 1)
PY
  then
    pass "CMake ${cmake_version} satisfies >= 3.19"
  else
    fail "CMake ${cmake_version} is older than 3.19"
  fi
fi

for required_path in \
  AGENTS.md \
  CMakeLists.txt \
  CMakePresets.json \
  operators/greater/CMakeLists.txt \
  operators/greater/op_host/CMakeLists.txt \
  operators/greater/op_kernel/CMakeLists.txt \
  operators/square_sum_v1/CMakeLists.txt \
  operators/square_sum_v1/op_host/CMakeLists.txt \
  operators/square_sum_v1/op_kernel/CMakeLists.txt; do
  if [[ -f "${repo_root}/${required_path}" ]]; then
    pass "${required_path}"
  else
    fail "missing repository file: ${required_path}"
  fi
done

if [[ "${device_mode}" -eq 1 ]]; then
  if [[ "$(uname -s)" == "Linux" ]]; then
    pass "Linux device-build host"
  else
    fail "device builds require Linux; current host is $(uname -s)"
  fi

  if command -v npu-smi >/dev/null 2>&1; then
    pass "npu-smi: $(command -v npu-smi)"
  else
    fail "npu-smi is unavailable"
  fi

  cann_root="${ASCEND_CANN_PACKAGE_PATH:-${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:-}}}"
  if [[ -z "${cann_root}" ]]; then
    for candidate in \
      /home/ma-user/Ascend/cann-8.5.0 \
      /usr/local/Ascend/ascend-toolkit/latest \
      /usr/local/Ascend/cann \
      /usr/local/Ascend/latest; do
      if [[ -d "${candidate}" ]]; then
        cann_root="${candidate}"
        break
      fi
    done
  fi

  if [[ -z "${cann_root}" || ! -d "${cann_root}" ]]; then
    fail "set ASCEND_CANN_PACKAGE_PATH to the CANN ${expected_cann_version} root"
  else
    pass "CANN root: ${cann_root}"
    asc_module="${cann_root}/compiler/tikcpp/ascendc_kernel_cmake"
    if [[ -d "${asc_module}" ]]; then
      pass "ASC CMake package: ${asc_module}"
    else
      fail "ASC CMake package not found under ${asc_module}"
    fi
    toolkit_info=$(find "${cann_root}" -type f \
      -name ascend_toolkit_install.info -print -quit 2>/dev/null || true)
    if [[ -z "${toolkit_info}" ]]; then
      fail "ascend_toolkit_install.info not found under ${cann_root}"
    else
      cann_version=$(sed -n 's/^version=//p' "${toolkit_info}" | head -n 1)
      if [[ "${cann_version}" == "${expected_cann_version}" ]]; then
        pass "CANN version: ${cann_version}"
      else
        fail "CANN ${expected_cann_version} is required; found ${cann_version:-unknown}"
      fi
    fi
    ops_info=$(find "${cann_root}" -type f \
      -name ascend_ops_install.info -print -quit 2>/dev/null || true)
    if [[ -z "${ops_info}" ]]; then
      fail "ascend_ops_install.info not found under ${cann_root}"
    else
      ops_version=$(sed -n 's/^version=//p' "${ops_info}" | head -n 1)
      ops_package=$(sed -n 's/^package_name=//p' "${ops_info}" | head -n 1)
      if [[ "${ops_version}" == "${expected_cann_version}" && \
            "${ops_package}" == "${expected_ops_package}" ]]; then
        pass "CANN ops: ${ops_package} ${ops_version}"
      else
        fail "${expected_ops_package} ${expected_cann_version} is required; found ${ops_package:-unknown} ${ops_version:-unknown}"
      fi
    fi
    if [[ -z "${ASCEND_OPP_PATH:-}" ]]; then
      fail "ASCEND_OPP_PATH is unset; source the CANN ${expected_cann_version} set_env.sh"
    elif [[ ! -d "${ASCEND_OPP_PATH}" ]]; then
      fail "ASCEND_OPP_PATH is not a directory: ${ASCEND_OPP_PATH}"
    else
      pass "ASCEND_OPP_PATH: ${ASCEND_OPP_PATH}"
    fi
  fi
else
  warn "device checks skipped; run with --device on the 910B host"
fi

if [[ "${failures}" -ne 0 ]]; then
  echo "doctor found ${failures} problem(s)" >&2
  exit 1
fi

echo "doctor checks passed"
