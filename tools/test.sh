#!/usr/bin/env bash
# Unit tests: tools/test.sh [file|dir]...   (tests/parity/run.sh compares with the reference implementation)
set -euo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh
exec loup test --strict --jobs "${JOBS:-4}" "${@:-tests/unit}"
