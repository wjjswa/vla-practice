#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${VLA_PYTHON:=python3.11}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$PWD/.cache/pip}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/.cache/uv}"
export UV_LINK_MODE=hardlink
if ! test -x .venv/bin/python; then
  "$VLA_PYTHON" -m venv .venv
fi
.venv/bin/python -m pip install --disable-pip-version-check uv
.venv/bin/uv pip install --python .venv/bin/python 'cmake==3.31.6'
export PATH="$PWD/.venv/bin:$PATH"
.venv/bin/uv pip install --python .venv/bin/python -e '.[robot,dev]'
.venv/bin/python -m pip freeze > environment.freeze.txt
.venv/bin/python -m vla_lab doctor
