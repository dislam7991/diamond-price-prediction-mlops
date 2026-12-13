#!/usr/bin/env bash
# One command restores the prior alias, restarts Compose, and checks the loaded version.
set -euo pipefail
cd "$(dirname "$0")/.."
exec .venv/bin/python -m diamond.recovery "$@"
