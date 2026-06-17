"""
Generic "bring-your-own-text" data prep for nanoGPT fine-tuning.

Reads a plain-text corpus, tokenizes it with the GPT-2 BPE (tiktoken), splits
90/10 into train/val, and writes train.bin / val.bin as uint16 arrays — the
exact format train.py's np.memmap loader expects.

Usage:
    # default: reads data/custom/input.txt
    uv run python data/custom/prepare.py

    # point at any text file
    uv run python data/custom/prepare.py --input /path/to/corpus.txt

    # or via env var
    CUSTOM_INPUT=/path/to/corpus.txt uv run python data/custom/prepare.py
"""
import os
import argparse
import tiktoken
import numpy as np

here = os.path.dirname(__file__)

parser = argparse.ArgumentParser(description="Prepare a custom text corpus for nanoGPT.")
parser.add_argument(
    "--input",
    default=os.environ.get("CUSTOM_INPUT", os.path.join(here, "input.txt")),
    help="Path to the input .txt corpus (default: data/custom/input.txt or $CUSTOM_INPUT)",
)
parser.add_argument(
    "--val-frac", type=float, default=0.1, help="Fraction held out for validation (default: 0.1)"
)
args = parser.parse_args()

if not os.path.exists(args.input):
    raise SystemExit(
        f"Input file not found: {args.input}\n"
        "Place your corpus at data/custom/input.txt or pass --input /path/to/file.txt"
    )

with open(args.input, "r", encoding="utf-8") as f:
    data = f.read()

n = len(data)
split = int(n * (1.0 - args.val_frac))
train_data = data[:split]
val_data = data[split:]

# encode with tiktoken gpt2 bpe
enc = tiktoken.get_encoding("gpt2")
train_ids = enc.encode_ordinary(train_data)
val_ids = enc.encode_ordinary(val_data)
print(f"input: {args.input} ({n:,} chars)")
print(f"train has {len(train_ids):,} tokens")
print(f"val has {len(val_ids):,} tokens")

# export to bin files (uint16 is enough: GPT-2 vocab is 50257 < 65536)
train_ids = np.array(train_ids, dtype=np.uint16)
val_ids = np.array(val_ids, dtype=np.uint16)
train_ids.tofile(os.path.join(here, "train.bin"))
val_ids.tofile(os.path.join(here, "val.bin"))
print(f"wrote {os.path.join(here, 'train.bin')} and val.bin")
