#!/usr/bin/env bash
set -euo pipefail

# Print only environment variables useful for reproducing an Ascend build or
# device run. Never persist credential-like ASCEND_* variables in evidence.
env | LC_ALL=C sort | awk -F= '
function is_sensitive(name, upper) {
  upper = toupper(name)
  return upper ~ /(^|_)(AK|SK|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|CREDENTIALS|PRIVATE_KEY|ACCESS_KEY|SECRET_KEY)($|_)/
}
{
  name = $1
  selected = name ~ /^ASCEND_/ ||
      name == "PATH" ||
      name == "LD_LIBRARY_PATH" ||
      name == "PYTHONPATH"
  if (selected && !is_sensitive(name)) {
    print
  }
}
'
