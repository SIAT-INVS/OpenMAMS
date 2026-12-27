#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
python_bin="$root/resource_allocation/.venv/bin/python"
if [[ ! -x "$python_bin" ]]; then
    python_bin=python3
fi
exec "$python_bin" -m resource_allocation.benchmark "$@"
