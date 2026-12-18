from pathlib import Path

import numpy as np
import torch

from cs336_basics.transformer_lm import TransformerLM
from cs336_basics.optimizer import AdamW
from cs336_basics.data_loader import get_batch
from cs336_basics.training import train_step
from cs336_basics.cross_entropy import cross_entropy
from cs336_basics.lr_scheduler import get_lr_cosine_schedule
from cs336_basics.checkpoint import save_checkpoint


device = "mps" if torch.backends.mps.is_available() else "cpu"

batch_size = 4
context_length = 64
total_steps = 300

model = TransformerLM(
    vocab_size=10000,
    context_length=context_length,
    d_model=128,
    num_layers=2,
    num_heads=4,
    d_ff=384,
    rope_theta=10000,
).to(device)

optimizer = AdamW(
    model.parameters(),
    lr=0.001,
    weight_decay=0.01,
)

train_data = np.memmap(
    "data/train.bin", dtype="<u2", mode="r"
)

valid_data = np.memmap(
    "data/valid.bin", dtype="<u2", mode="r"
)


@torch.no_grad()
def evaluate(num_batches=10):

    model.eval()
    losses = []

    for _ in range(num_batches):
        x, y = get_batch(
            valid_data,
            batch_size,
            context_length,
            device,
        )

        loss = cross_entropy(model(x), y)
        losses.append(loss.item())

    return sum(losses) / len(losses)


Path("checkpoints").mkdir(exist_ok=True)

for step in range(total_steps):

    # Learning rate scheduling
    lr = get_lr_cosine_schedule(
        it=step,
        max_learning_rate=0.001,
        min_learning_rate=0.0001,
        warmup_iters=20,
        cosine_cycle_iters=total_steps,
    )

    for group in optimizer.param_groups:
        group["lr"] = lr

    # Sample a new batch
    inputs, targets = get_batch(
        train_data,
        batch_size,
        context_length,
        device,
    )

    loss = train_step(
        model, optimizer, inputs, targets
    )

    if step % 10 == 0:
        print(
            f"Step {step}: "
            f"Train Loss={loss:.4f}, LR={lr:.6f}"
        )

    # Validation and checkpoint
    if (step + 1) % 100 == 0:

        val_loss = evaluate()

        print(f"Validation Loss: {val_loss:.4f}")

        save_checkpoint(
            model,
            optimizer,
            step + 1,
            f"checkpoints/step_{step + 1}.pt",
        )