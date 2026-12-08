#!/usr/bin/env bash
# Source from the repository root. No changes to shell startup files or existing environments.
set -euo pipefail
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
if test -z "${HF_TOKEN_PATH:-}" && test -f "$HOME/.cache/huggingface/token"; then
  export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
fi
export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-$PWD/.cache/lerobot}"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
source .venv/bin/activate
