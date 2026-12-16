
import torch
import torch.nn as nn

from .mha import MultiHeadSelfAttention
from .normalization import RMSNorm
from .swiglu import SwiGLU


class TransformerBlock(nn.Module):

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        max_seq_len: int,
        theta: float = 10000.0,
        device=None,
        dtype=None,
    ):
        super().__init__()

        self.ln1 = RMSNorm(
            d_model,
            device=device,
            dtype=dtype,
        )

        self.attn = MultiHeadSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            max_seq_len=max_seq_len,
            theta=theta,
            device=device,
            dtype=dtype,
            use_rope=True,
        )

        self.ln2 = RMSNorm(
            d_model,
            device=device,
            dtype=dtype,
        )

        self.ffn = SwiGLU(
            d_model=d_model,
            d_ff=d_ff,
            device=device,
            dtype=dtype,
        )

    def forward(
        self,
        x: torch.Tensor,
        token_positions=None,
    ) -> torch.Tensor:

        x = x + self.attn(
            self.ln1(x),
            token_positions=token_positions,
        )

        x = x + self.ffn(self.ln2(x))

        return x
