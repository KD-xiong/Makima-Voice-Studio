#!/usr/bin/env bash
set -euo pipefail

export NO_PROXY="127.0.0.1,localhost"
export PYTHONUNBUFFERED=1

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_EXE="${PYTHON_EXE:-}"

if [[ -z "$PYTHON_EXE" ]]; then
  if [[ -x "$ROOT_DIR/GPT-SoVITS/.venv/bin/python" ]]; then
    PYTHON_EXE="$ROOT_DIR/GPT-SoVITS/.venv/bin/python"
  elif [[ -x "$ROOT_DIR/../GPT-SoVITS/.venv/bin/python" ]]; then
    PYTHON_EXE="$ROOT_DIR/../GPT-SoVITS/.venv/bin/python"
  else
    PYTHON_EXE="python3"
  fi
fi

echo "[Makima Voice Studio] Launching on http://127.0.0.1:7866 ..."
exec "$PYTHON_EXE" "$ROOT_DIR/app.py" "$@"
