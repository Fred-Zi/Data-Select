#!/usr/bin/env bash
set -euo pipefail
exec python -u "$(dirname "$0")/scripts/run_selected.py" "$@"
