#!/usr/bin/env bash

# Select and fingerprint the exact official case wrapper used by a profile.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo "source this script with an official operator case directory" >&2
  exit 2
fi

strict_case_dir="${1:-}"
if [[ -z "${strict_case_dir}" || ! -f "${strict_case_dir}/setup.py" ]]; then
  echo "strict case extension selection requires a valid case directory" >&2
  return 2
fi
strict_case_dir="$(realpath "${strict_case_dir}")"

mapfile -t strict_case_extensions < <(find "${strict_case_dir}" -maxdepth 1 \
  -type f -name 'custom_ops_lib*.so' -print | LC_ALL=C sort)
if [[ "${#strict_case_extensions[@]}" -eq 0 && \
      -d "${strict_case_dir}/build" ]]; then
  mapfile -t strict_case_extensions < <(find "${strict_case_dir}/build" \
    -type f -name 'custom_ops_lib*.so' -print | LC_ALL=C sort)
fi
if [[ "${#strict_case_extensions[@]}" -ne 1 ]]; then
  echo "expected exactly one selectable custom_ops_lib*.so for ${strict_case_dir}; " \
    "found ${#strict_case_extensions[@]}. Rebuild the official case in a clean directory." >&2
  return 1
fi

export ASCEND_S9_CASE_EXTENSION="$(realpath "${strict_case_extensions[0]}")"
mapfile -t strict_case_fingerprints < <(python3 - \
  "${strict_case_dir}" "${ASCEND_S9_CASE_EXTENSION}" <<'PY'
import hashlib
import sys
from pathlib import Path

case_dir = Path(sys.argv[1]).resolve()
extension = Path(sys.argv[2]).resolve()


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


source_suffixes = {".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".py"}
excluded_parts = {"build", "dist", "__pycache__", ".git"}
sources = [
    path
    for path in sorted(case_dir.rglob("*"))
    if path.is_file()
    and path.suffix.lower() in source_suffixes
    and not (set(path.relative_to(case_dir).parts) & excluded_parts)
    and not any(
        part.endswith(".egg-info") for part in path.relative_to(case_dir).parts
    )
]
if case_dir / "setup.py" not in sources:
    raise SystemExit("official case wrapper has no setup.py in its source set")
canonical = "".join(
    f"{digest(path)}  {path.relative_to(case_dir).as_posix()}\n" for path in sources
)
print(digest(extension))
print(hashlib.sha256(canonical.encode("utf-8")).hexdigest())
print(len(sources))
PY
)
if [[ "${#strict_case_fingerprints[@]}" -ne 3 ]]; then
  echo "case extension fingerprinting returned incomplete data" >&2
  return 1
fi
if [[ ! "${strict_case_fingerprints[2]}" =~ ^[0-9]+$ || \
      "${strict_case_fingerprints[2]}" -lt 2 ]]; then
  echo "official case wrapper source set is incomplete" >&2
  return 1
fi
export ASCEND_S9_CASE_EXTENSION_SHA256="${strict_case_fingerprints[0]}"
export ASCEND_S9_CASE_SOURCE_FINGERPRINT="${strict_case_fingerprints[1]}"
export ASCEND_S9_CASE_SOURCE_FILE_COUNT="${strict_case_fingerprints[2]}"
echo "case_extension=${ASCEND_S9_CASE_EXTENSION}"
echo "case_extension_sha256=${ASCEND_S9_CASE_EXTENSION_SHA256}"
echo "case_source_fingerprint=${ASCEND_S9_CASE_SOURCE_FINGERPRINT}"
echo "case_source_file_count=${ASCEND_S9_CASE_SOURCE_FILE_COUNT}"

unset strict_case_dir strict_case_extensions strict_case_fingerprints
