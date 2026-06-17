#!/usr/bin/env bash
# Fine-tune GPT-2 on tiny-shakespeare end to end on a GPU box.
# Override the model size by editing config/finetune_shakespeare.py (init_from),
# or pass extra --key=value flags through to train.py, e.g.:
#   bash scripts/finetune_shakespeare.sh --init_from=gpt2-medium --max_iters=50
#
# Multi-GPU? Set NPROC to the number of GPUs:
#   NPROC=8 bash scripts/finetune_shakespeare.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"

NPROC="${NPROC:-1}"

echo ">> Preparing shakespeare data ..."
uv run python data/shakespeare/prepare.py

echo ">> Fine-tuning (NPROC=$NPROC) ..."
if [ "$NPROC" -gt 1 ]; then
  uv run torchrun --standalone --nproc_per_node="$NPROC" \
    train.py config/finetune_shakespeare.py "$@"
else
  uv run python train.py config/finetune_shakespeare.py "$@"
fi

echo ">> Sampling from the fine-tuned model ..."
uv run python sample.py --out_dir=out-shakespeare --init_from=resume \
  --num_samples=2 --max_new_tokens=200
