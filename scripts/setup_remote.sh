#!/usr/bin/env bash
# Provision a fresh cloud GPU box (Lambda first-class; also works on Vast.ai or any
# Ubuntu + CUDA host) for nanoGPT fine-tuning. Uses uv exclusively -- no pip, no conda.
#
# Usage (on the remote box, from the repo root):
#   bash scripts/setup_remote.sh
set -euo pipefail

cd "$(dirname "$0")/.."

# 1. Install uv if it isn't already present.
if ! command -v uv >/dev/null 2>&1; then
  echo ">> Installing uv ..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  # make uv available in the current shell
  export PATH="$HOME/.local/bin:$PATH"
fi
echo ">> uv: $(uv --version)"

# 2. Sync the locked environment (creates .venv from pyproject.toml + uv.lock).
echo ">> uv sync ..."
uv sync

# 3. Verify CUDA / GPU is visible to torch.
echo ">> Verifying GPU ..."
uv run python - <<'PY'
import torch
ok = torch.cuda.is_available()
print(f"torch {torch.__version__}  cuda_available={ok}")
if ok:
    print(f"device: {torch.cuda.get_device_name(0)}")
    print(f"bf16 supported: {torch.cuda.is_bf16_supported()}")
else:
    print("WARNING: CUDA not available -- training will run on CPU (very slow).")
PY

echo ">> Done. Next: bash scripts/finetune_shakespeare.sh   (or finetune_custom.sh)"
