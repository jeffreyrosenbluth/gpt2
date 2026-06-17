import time

out_dir = 'out-custom'
eval_interval = 5
eval_iters = 40
wandb_log = False  # feel free to turn on
wandb_project = 'custom'
wandb_run_name = 'ft-' + str(time.time())

dataset = 'custom'  # reads data/custom/train.bin + val.bin (see data/custom/prepare.py)

# Default to the 124M model so it fits the molab GPU and small Lambda boxes.
# Bump to 'gpt2-medium' (350M), 'gpt2-large' (774M), or 'gpt2-xl' (1.5B) if you
# have the VRAM (xl wants ~24-40GB; the molab RTX Pro 6000 with 96GB handles it).
init_from = 'gpt2'

# only save checkpoints if the validation loss improves
always_save_checkpoint = False

# the number of examples per iter:
# 1 batch_size * 32 grad_accum * 1024 tokens = 32,768 tokens/iter
batch_size = 1
gradient_accumulation_steps = 32
max_iters = 100

# finetune at constant LR
learning_rate = 3e-5
decay_lr = False
