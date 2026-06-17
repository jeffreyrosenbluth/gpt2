# Fine-tuning nanoGPT

A practical, modernized setup for loading pretrained GPT-2 weights and fine-tuning them.
This repo is Karpathy's (now deprecated) nanoGPT, updated to run on current PyTorch and
managed entirely with [`uv`](https://docs.astral.sh/uv/) — no `pip`, no `conda`.

There are two workflows:

1. **[molab notebook](#1-molab-notebook-free-gpu)** — interactive, free GPU, zero setup.
2. **[Standalone on a Lambda cloud GPU](#2-standalone-on-a-lambda-cloud-gpu)** — scripted,
   scales to multi-GPU and longer runs.

---

## What was modernized

- `torch.load(..., weights_only=False)` in `train.py` / `sample.py` — required for our
  checkpoints on PyTorch ≥ 2.6.
- `torch.amp.GradScaler` (was the deprecated `torch.cuda.amp.GradScaler`).
- `pyproject.toml` + `uv.lock` for reproducible installs (the original had no pinned deps).
- A generic custom-dataset pipeline (`data/custom/prepare.py`) + `config/finetune_custom.py`.
- Run scripts (`scripts/`) and a marimo notebook (`notebooks/nanogpt_finetune.py`).

`model.py` (the `GPT` model, `from_pretrained`, flash attention, fused AdamW) was already
modern and is unchanged.

---

## Local setup (any machine)

```bash
uv sync          # creates .venv from pyproject.toml + uv.lock
```

> On Apple Silicon, the project pins a native arm64 Python (`.python-version` = 3.12).
> An x86_64/Rosetta interpreter (e.g. some Anaconda installs) has no modern torch wheel.

Run anything with `uv run python ...`. A quick CPU sanity check:

```bash
uv run python data/shakespeare/prepare.py
uv run python train.py config/finetune_shakespeare.py \
  --device=cpu --compile=False --init_from=gpt2 \
  --max_iters=2 --eval_interval=2 --eval_iters=1 --batch_size=1 --block_size=64
```

---

## 1. molab notebook (free GPU)

[molab](https://docs.marimo.io/guides/molab/) gives a free RTX Pro 6000 (96 GB VRAM),
12-hour sessions, and auto-installs packages on import.

1. Open `notebooks/nanogpt_finetune.py` in molab (upload it, or open from this repo).
2. Click the **notebook specs** button in the app header and **toggle the GPU on**.
3. **Run all.** The notebook clones the repo (for `model.py`), prepares data, loads GPT-2,
   fine-tunes, and gives you an interactive prompt/temperature sampler.
4. To use **your own text**, upload a `.txt` via the file sidebar and set `INPUT_PATH` in
   the data cell to its name.
5. **Persist your work:** download the checkpoint from the file sidebar before the session
   ends (12-hr cap, 90-min idle shutdown).

Run the same notebook locally with:

```bash
uvx marimo edit notebooks/nanogpt_finetune.py
```

---

## 2. Standalone on a Lambda cloud GPU

Karpathy's go-to is [Lambda](https://lambda.ai/). These steps also work on Vast.ai or any
Ubuntu + CUDA box.

**On your laptop:** launch a GPU instance (a single A100/H100 is plenty for GPT-2),
then SSH in.

**On the box:**

```bash
git clone https://github.com/karpathy/nanoGPT   # or your fork with these changes
cd nanoGPT
bash scripts/setup_remote.sh                      # installs uv, uv sync, verifies GPU
```

### Fine-tune on Shakespeare (smoke test)

```bash
bash scripts/finetune_shakespeare.sh
# bigger model / more steps:
bash scripts/finetune_shakespeare.sh --init_from=gpt2-medium --max_iters=200
# multi-GPU box (8 GPUs):
NPROC=8 bash scripts/finetune_shakespeare.sh
```

### Fine-tune on your own corpus

```bash
# from your laptop, copy your text up:
scp mycorpus.txt ubuntu@<instance-ip>:~/nanoGPT/data/custom/input.txt

# on the box:
bash scripts/finetune_custom.sh
# or point at any path, pick a model size, run longer:
INPUT=data/custom/input.txt bash scripts/finetune_custom.sh --init_from=gpt2-xl --max_iters=500
```

Both scripts prepare data → train → print samples. Tune hyperparameters in
`config/finetune_shakespeare.py` / `config/finetune_custom.py` or pass `--key=value` flags
straight through to `train.py`.

### Retrieve and use the model

```bash
# sample on the box:
uv run python sample.py --out_dir=out-custom --init_from=resume \
  --num_samples=3 --max_new_tokens=300

# copy the checkpoint back to your laptop, then TERMINATE the instance:
scp ubuntu@<instance-ip>:~/nanoGPT/out-custom/ckpt.pt ./
```

> **Remember to terminate the GPU instance** — cloud GPUs bill by the hour.

---

## Tips

- **Model sizes:** `gpt2` (124M), `gpt2-medium` (350M), `gpt2-large` (774M), `gpt2-xl`
  (1.5B). Start small; `gpt2` fine-tunes fast and fits anywhere.
- **OOM?** Lower `batch_size`, raise `gradient_accumulation_steps`, or shrink `block_size`.
- **Watch overfitting** on small corpora: keep `max_iters` modest and watch `val loss`.
- **Logging:** set `wandb_log=True` in a config (and `uv run wandb login`) for live curves.
