import torch
from torch import Tensor


def softmax(x: Tensor, dim: int) -> Tensor:
    """Normalize logits along dim using a maximum shift for numerical stability."""
    if x.ndim and x.size(dim) == 0:
        return x.clone()

    input_dtype = x.dtype
    if input_dtype in (torch.float16, torch.bfloat16):
        x = x.float()

    shifted = x - x.amax(dim=dim, keepdim=True)
    exp = shifted.exp()
    return (exp / exp.sum(dim=dim, keepdim=True)).to(input_dtype)
