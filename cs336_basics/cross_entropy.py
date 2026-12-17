import torch


def cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:

    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()

    # Numerical stability
    max_logits = logits.max(dim=-1, keepdim=True).values
    shifted_logits = logits - max_logits

    # LogSumExp
    log_sum_exp = torch.log(
        torch.exp(shifted_logits).sum(dim=-1)
    )

    # Extract target logits
    target_logits = shifted_logits.gather(
        dim=-1,
        index=targets.unsqueeze(-1),
    ).squeeze(-1)

    # Compute cross entropy
    losses = log_sum_exp - target_logits

    return losses.mean()