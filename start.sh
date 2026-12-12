#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  if command -v uv >/dev/null 2>&1; then
    uv venv
  else
    python3 -m venv .venv
  fi
fi
if ! .venv/bin/python -c 'from importlib.util import find_spec; exit(not all(map(find_spec, ("torch", "numpy", "PySide6"))))'; then
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python .venv/bin/python -r requirements.txt
  else
    .venv/bin/python -m pip install -r requirements.txt
  fi
fi
exec .venv/bin/python hub.py "$@"
