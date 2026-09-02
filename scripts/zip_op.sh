#!/usr/bin/env bash
set -euo pipefail

# Adapted from the organizer-provided zip_op.sh example. Keep the archive
# layout unchanged: <op>_zip/{op_host,op_kernel,custom_*.run}.

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
operator_name="${1:-}"
run_file="${2:-}"

usage() {
  echo "usage: $0 <operator-name> /path/to/custom_*.run" >&2
}

if [[ -z "${operator_name}" || -z "${run_file}" ]]; then
  usage
  exit 2
fi

if [[ ! "${operator_name}" =~ ^[a-z0-9_]+$ ]]; then
  echo "invalid operator name: ${operator_name}" >&2
  exit 2
fi

operator_dir="${repo_root}/operators/${operator_name}"
if [[ ! -d "${operator_dir}/op_host" || ! -d "${operator_dir}/op_kernel" ]]; then
  echo "operator sources not found: ${operator_dir}" >&2
  exit 1
fi

if [[ ! -f "${run_file}" || "$(basename "${run_file}")" != custom_*.run ]]; then
  echo "run package must exist and match custom_*.run: ${run_file}" >&2
  exit 1
fi

if ! command -v zip >/dev/null 2>&1; then
  echo "zip is required but was not found" >&2
  exit 1
fi

# The organizer validates that the public kernel source and the source carried
# by the .run package are identical. CANN can leave the latter stale when a
# build directory is reused, even if the aggregate build returns success.
# Make that condition a hard local packaging failure.
audit_root="$(mktemp -d "${TMPDIR:-/tmp}/ascend-s9-run-source.XXXXXX")"
cleanup_audit() {
  rm -rf -- "${audit_root}"
}
trap cleanup_audit EXIT
embedded_root="${audit_root}/extracted"
"${run_file}" --noexec --extract="${embedded_root}" >/dev/null
embedded_kernel="${embedded_root}/packages/vendors/customize/op_impl/ai_core/tbe/customize_impl/dynamic/${operator_name}.cpp"
public_kernel="${operator_dir}/op_kernel/${operator_name}.cpp"
if [[ ! -f "${embedded_kernel}" ]]; then
  echo "run package does not carry expected kernel source: ${embedded_kernel}" >&2
  exit 1
fi
if ! cmp -s "${public_kernel}" "${embedded_kernel}"; then
  echo "run package kernel source does not match repository source: ${operator_name}.cpp" >&2
  echo "rebuild ${operator_name} from an empty build directory before packaging" >&2
  exit 1
fi

submission_root="${repo_root}/submissions"
package_dir="${submission_root}/${operator_name}_zip"
archive_path="${submission_root}/${operator_name}.zip"

rm -rf "${package_dir}"
rm -f "${archive_path}"
mkdir -p "${package_dir}"

cp -R "${operator_dir}/op_host" "${package_dir}/op_host"
cp -R "${operator_dir}/op_kernel" "${package_dir}/op_kernel"
cp "${run_file}" "${package_dir}/"

(
  cd "${submission_root}"
  zip -qr "${archive_path}" "${operator_name}_zip"
)

echo "submission archive: ${archive_path}"
echo "archive root: ${operator_name}_zip"
