import marimo

__generated_with = "0.11.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell
def _(mo):
    mo.md(
        r"""
        # nanoGPT fine-tuning on molab

        Fine-tune OpenAI's GPT-2 on a text corpus, then sample from it — all on a free
        molab GPU (RTX Pro 6000, 96 GB VRAM).

        **Before running:** click the **notebook specs** button in the app header and
        **toggle the GPU on**. molab auto-installs packages as they're imported.

        Sessions run up to 12 hours and shut down after 90 minutes idle — download your
        checkpoint from the file sidebar when done to keep it.
        """
    )
    return


@app.cell
def _():
    # Make sure the nanoGPT repo (model.py) is importable. On molab, clone it; locally,
    # this notebook lives inside the repo so we just add the parent dir to the path.
    import os
    import sys
    import subprocess

    if os.path.exists(os.path.join(os.getcwd(), "model.py")):
        repo_dir = os.getcwd()
    elif os.path.exists(os.path.join(os.path.dirname(os.getcwd()), "model.py")):
        repo_dir = os.path.dirname(os.getcwd())  # notebooks/ -> repo root
    else:
        repo_dir = os.path.join(os.getcwd(), "nanoGPT")
        if not os.path.exists(repo_dir):
            subprocess.run(
                ["git", "clone", "https://github.com/karpathy/nanoGPT", repo_dir],
                check=True,
            )

    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)
    print("repo_dir:", repo_dir)
    return os, repo_dir, subprocess, sys


@app.cell
def _(mo):
    mo.md(r"""## 1. Check the GPU""")
    return


@app.cell
def _():
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"torch {torch.__version__}  device={device}")
    if device == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        print("bf16 supported:", torch.cuda.is_bf16_supported())
    else:
        print("No GPU detected — toggle the GPU in the molab notebook specs and re-run.")
    return device, torch


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 2. Prepare the data

        By default this uses tiny-shakespeare. To fine-tune on **your own text**, upload a
        file via the molab file sidebar and set `INPUT_PATH` below to its name.
        """
    )
    return


@app.cell
def _(os, repo_dir):
    import requests
    import numpy as np
    import tiktoken

    # Set this to an uploaded file to use your own corpus; None -> tiny-shakespeare.
    INPUT_PATH = None

    enc = tiktoken.get_encoding("gpt2")

    if INPUT_PATH is None:
        url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
        text = requests.get(url).text
    else:
        with open(INPUT_PATH, "r", encoding="utf-8") as f:
            text = f.read()

    n = len(text)
    train_text, val_text = text[: int(n * 0.9)], text[int(n * 0.9) :]
    train_ids = np.array(enc.encode_ordinary(train_text), dtype=np.uint16)
    val_ids = np.array(enc.encode_ordinary(val_text), dtype=np.uint16)

    data_dir = os.path.join(repo_dir, "data", "custom")
    os.makedirs(data_dir, exist_ok=True)
    train_ids.tofile(os.path.join(data_dir, "train.bin"))
    val_ids.tofile(os.path.join(data_dir, "val.bin"))
    print(f"train tokens: {len(train_ids):,}   val tokens: {len(val_ids):,}")
    return INPUT_PATH, data_dir, enc, np, requests, tiktoken


@app.cell
def _(mo):
    mo.md(r"""## 3. Load pretrained GPT-2 and fine-tune""")
    return


@app.cell
def _(mo):
    # Interactive knobs for the fine-tune run.
    model_size = mo.ui.dropdown(
        ["gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"],
        value="gpt2",
        label="pretrained model",
    )
    max_iters = mo.ui.slider(10, 500, value=100, step=10, label="iterations")
    lr = mo.ui.dropdown(["1e-5", "3e-5", "1e-4", "3e-4"], value="3e-5", label="learning rate")
    mo.hstack([model_size, max_iters, lr])
    return lr, max_iters, model_size


@app.cell
def _(data_dir, device, lr, max_iters, model_size, np, os, torch):
    from contextlib import nullcontext
    from model import GPT

    block_size = 256
    batch_size = 4
    grad_accum = 8

    train_data = np.memmap(os.path.join(data_dir, "train.bin"), dtype=np.uint16, mode="r")

    def get_batch():
        ix = torch.randint(len(train_data) - block_size, (batch_size,))
        x = torch.stack([torch.from_numpy(train_data[i : i + block_size].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(train_data[i + 1 : i + 1 + block_size].astype(np.int64)) for i in ix])
        return x.to(device), y.to(device)

    model = GPT.from_pretrained(model_size.value, dict(dropout=0.0))
    model.crop_block_size(block_size)
    model.to(device)

    optimizer = model.configure_optimizers(0.1, float(lr.value), (0.9, 0.95), device)

    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    ctx = torch.amp.autocast(device_type="cuda", dtype=amp_dtype) if use_amp else nullcontext()
    scaler = torch.amp.GradScaler(enabled=(use_amp and amp_dtype == torch.float16))

    model.train()
    for it in range(max_iters.value):
        optimizer.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            X, Y = get_batch()
            with ctx:
                _, loss = model(X, Y)
                loss = loss / grad_accum
            scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if it % 10 == 0 or it == max_iters.value - 1:
            print(f"iter {it}: loss {loss.item() * grad_accum:.4f}")

    print("done fine-tuning")
    return GPT, block_size, model, optimizer


@app.cell
def _(mo):
    mo.md(r"""## 4. Sample from the fine-tuned model""")
    return


@app.cell
def _(mo):
    prompt = mo.ui.text_area(value="ROMEO:", label="prompt", full_width=True)
    temperature = mo.ui.slider(0.1, 1.5, value=0.8, step=0.1, label="temperature")
    top_k = mo.ui.slider(1, 200, value=50, step=1, label="top_k")
    max_new = mo.ui.slider(20, 500, value=200, step=10, label="max new tokens")
    run_btn = mo.ui.run_button(label="Generate")
    mo.vstack([prompt, mo.hstack([temperature, top_k, max_new]), run_btn])
    return max_new, prompt, run_btn, temperature, top_k


@app.cell
def _(device, enc, max_new, mo, model, prompt, run_btn, temperature, top_k, torch):
    mo.stop(not run_btn.value, mo.md("*Press **Generate** to sample.*"))

    model.eval()
    ids = enc.encode_ordinary(prompt.value)
    x = torch.tensor(ids, dtype=torch.long, device=device)[None, ...]
    with torch.no_grad():
        y = model.generate(
            x, max_new_tokens=max_new.value, temperature=temperature.value, top_k=top_k.value
        )
    out = enc.decode(y[0].tolist())
    mo.md(f"```\n{out}\n```")
    return out, x


if __name__ == "__main__":
    app.run()
