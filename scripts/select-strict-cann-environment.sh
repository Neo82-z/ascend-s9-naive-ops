#!/usr/bin/env bash

# Source this file with the selected CANN root. It removes stale toolkit/cann
# entries while preserving driver and toolbox paths needed by the same host.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo "source this script with the selected CANN root" >&2
  exit 2
fi

strict_cann_input="${1:-}"
if [[ -z "${strict_cann_input}" || ! -d "${strict_cann_input}" ]]; then
  echo "strict CANN environment requires an existing CANN root" >&2
  return 2
fi
strict_cann_root="$(python3 -c \
  'import sys; from pathlib import Path; print(Path(sys.argv[1]).resolve())' \
  "${strict_cann_input}")"
strict_removed_entries=()

strict_filter_path_variable() {
  local variable_name="$1"
  local original_value="${!variable_name:-}"
  local filtered_value=""
  local entry resolved_entry is_cann_package
  local entries=()
  if [[ -z "${original_value}" ]]; then
    printf -v "${variable_name}" '%s' ""
    export "${variable_name}"
    return
  fi
  IFS=':' read -r -a entries <<< "${original_value}"
  for entry in "${entries[@]}"; do
    [[ -n "${entry}" ]] || continue
    is_cann_package=0
    case "${entry}" in
      *'/Ascend/ascend-toolkit/'*|*'/Ascend/cann/'*|*'/Ascend/cann'|\
      *'/Ascend/cann-'*|*'/Ascend/latest/'*|*'/Ascend/latest')
        is_cann_package=1
        ;;
    esac
    if [[ "${is_cann_package}" -eq 1 ]]; then
      resolved_entry="$(python3 -c \
        'import sys; from pathlib import Path; print(Path(sys.argv[1]).resolve())' \
        "${entry}")"
      if [[ "${resolved_entry}" != "${strict_cann_root}" && \
            "${resolved_entry}" != "${strict_cann_root}/"* ]]; then
        strict_removed_entries+=("${variable_name}=${entry}")
        continue
      fi
    fi
    filtered_value="${filtered_value:+${filtered_value}:}${entry}"
  done
  printf -v "${variable_name}" '%s' "${filtered_value}"
  export "${variable_name}"
}

strict_filter_path_variable PATH
strict_filter_path_variable LD_LIBRARY_PATH
strict_filter_path_variable PYTHONPATH

export ASCEND_S9_STRICT_CANN_ROOT="${strict_cann_root}"
if [[ "${#strict_removed_entries[@]}" -gt 0 ]]; then
  printf -v ASCEND_S9_REMOVED_CANN_PATHS '%s|' "${strict_removed_entries[@]}"
  ASCEND_S9_REMOVED_CANN_PATHS="${ASCEND_S9_REMOVED_CANN_PATHS%|}"
else
  ASCEND_S9_REMOVED_CANN_PATHS="none"
fi
export ASCEND_S9_REMOVED_CANN_PATHS
echo "strict_cann_root=${ASCEND_S9_STRICT_CANN_ROOT}"
echo "removed_stale_cann_paths=${ASCEND_S9_REMOVED_CANN_PATHS}"

unset -f strict_filter_path_variable
unset strict_cann_input strict_cann_root strict_removed_entries
