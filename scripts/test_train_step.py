import math
import numpy as np
import torch

from cs336_basics.transformer_lm import TransformerLM
from cs336_basics.optimizer import AdamW
from cs336_basics.data_loader import get_batch
from cs336_basics.training import train_step


torch.manual_seed(42)
np.random.seed(42)

device = "mps" if torch.backends.mps.is_available() else "cpu"

# Initialize a small model
model = TransformerLM(
    vocab_size=10000,
    context_length=32,
    d_model=64,
    num_layers=2,
    num_heads=4,
    d_ff=192,
    rope_theta=10000,
).to(device)

optimizer = AdamW(
    model.parameters(),
    lr=0.001,
    weight_decay=0.0,
)

# Load real training data
dataset = np.memmap(
    "data/train.bin",
    dtype="<u2",
    mode="r",
)

# Sample one fixed batch
inputs, targets = get_batch(
    dataset,
    batch_size=2,
    context_length=32,
    device=device,
)

losses = []

# Repeatedly train on the same batch
for step in range(100):

    loss = train_step(
        model, optimizer, inputs, targets
    )

    assert math.isfinite(loss)

    losses.append(loss)

    if step % 10 == 0 or step == 99:
        print(f"Step {step:3d}: Loss = {loss:.6f}")

assert losses[-1] < losses[0] * 0.5

print("Single Batch Overfitting Test PASSED")