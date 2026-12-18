import torch


@torch.no_grad()
def gradient_clipping(parameters, max_l2_norm: float):

    parameters = [
        p for p in parameters if p.grad is not None
    ]

    if not parameters:
        return

    # Compute global gradient norm
    total_norm = torch.sqrt(
        sum(p.grad.float().square().sum()
            for p in parameters)
    )

    # Compute clipping coefficient
    scale = torch.clamp(
        max_l2_norm / (total_norm + 1e-6),
        max=1.0,
    )

    # Scale gradients in-place
    for p in parameters:
        p.grad.mul_(scale)