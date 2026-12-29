#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
PYTHON="${PYTHON:-python3}"

if ! "${PYTHON}" -c 'import sys; sys.exit(sys.version_info < (3, 12))'; then
  echo "ERROR: Python 3.12 or newer is required. Set PYTHON=/path/to/python3.12." >&2
  exit 1
fi

"${PYTHON}" -m venv venv
venv/bin/pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
venv/bin/pip install -r requirements.txt

echo "Environment is ready. Run: source venv/bin/activate"
