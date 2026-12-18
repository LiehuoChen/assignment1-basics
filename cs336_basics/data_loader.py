import numpy as np
import torch


def get_batch(
    dataset: np.ndarray,
    batch_size: int,
    context_length: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:

    # Random starting positions
    starts = np.random.randint(
        0,
        len(dataset) - context_length,
        size=batch_size,
    )

    # Generate indices
    offsets = np.arange(context_length)

    indices = starts[:, None] + offsets[None, :]

    # Gather input and target tokens
    inputs = dataset[indices]
    targets = dataset[indices + 1]

    # Convert to tensors and move to device
    inputs = torch.tensor(
        inputs,
        dtype=torch.long,
        device=device,
    )

    targets = torch.tensor(
        targets,
        dtype=torch.long,
        device=device,
    )

    return inputs, targets