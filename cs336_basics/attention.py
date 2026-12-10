
import math
import torch

from cs336_basics.softmax import softmax


def scaled_dot_product_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:

    # Step 1: Get head dimension
    d_k = Q.shape[-1]

    # Step 2: Compute attention scores
    scores = Q @ K.transpose(-2, -1)

    # Step 3: Scaling
    scores = scores / math.sqrt(d_k)

    # Step 4: Apply optional attention mask
    if mask is not None:
        scores = scores.masked_fill(
            ~mask,
            float("-inf"),
        )

    # Step 5: Stable softmax
    attention_weights = softmax(scores, dim=-1)

    # Step 6: Weighted sum of values
    output = attention_weights @ V

    return output
