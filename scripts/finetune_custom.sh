#!/usr/bin/env bash
# Fine-tune GPT-2 on your own corpus end to end on a GPU box.
#
# 1. Put your text at data/custom/input.txt  (or pass INPUT=/path/to/file.txt)
# 2. Run:   bash scripts/finetune_custom.sh
#
# Override model size / hyperparams in config/finetune_custom.py, or pass extra
# --key=value flags straight through to train.py:
#   bash scripts/finetune_custom.sh --init_from=gpt2-xl --max_iters=500
#
# Multi-GPU? Set NPROC to the number of GPUs:  NPROC=8 bash scripts/finetune_custom.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"

NPROC="${NPROC:-1}"
INPUT="${INPUT:-data/custom/input.txt}"

if [ ! -f "$INPUT" ]; then
  echo "ERROR: no corpus found at '$INPUT'."
  echo "Place your text at data/custom/input.txt or run: INPUT=/path/to/file.txt bash scripts/finetune_custom.sh"
  exit 1
fi

echo ">> Preparing custom data from $INPUT ..."
uv run python data/custom/prepare.py --input "$INPUT"

echo ">> Fine-tuning (NPROC=$NPROC) ..."
if [ "$NPROC" -gt 1 ]; then
  uv run torchrun --standalone --nproc_per_node="$NPROC" \
    train.py config/finetune_custom.py "$@"
else
  uv run python train.py config/finetune_custom.py "$@"
fi

echo ">> Sampling from the fine-tuned model ..."
uv run python sample.py --out_dir=out-custom --init_from=resume \
  --num_samples=2 --max_new_tokens=200
