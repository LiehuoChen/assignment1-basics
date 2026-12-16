
import torch
import torch.nn as nn

from .linear import Linear
from .rope import RotaryPositionalEmbedding
from .attention import scaled_dot_product_attention


class MultiHeadSelfAttention(nn.Module):

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        max_seq_len: int = 2048,
        theta: float = 10000.0,
        device=None,
        dtype=None,
        use_rope: bool = True,
    ):
        super().__init__()

        assert num_heads > 0
        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        # Linear projections
        self.q_proj = Linear(
            d_model, d_model,
            device=device, dtype=dtype,
        )

        self.k_proj = Linear(
            d_model, d_model,
            device=device, dtype=dtype,
        )

        self.v_proj = Linear(
            d_model, d_model,
            device=device, dtype=dtype,
        )

        self.o_proj = Linear(
            d_model, d_model,
            device=device, dtype=dtype,
        )

        # Rotary positional embedding
        self.rope = None

        if use_rope:
            assert self.head_dim % 2 == 0

            self.rope = RotaryPositionalEmbedding(
                theta=theta,
                d_k=self.head_dim,
                max_seq_len=max_seq_len,
                device=device,
            )

    def forward(
        self,
        x: torch.Tensor,
        token_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:

        batch_shape = x.shape[:-2]
        seq_len = x.shape[-2]

        # 1. QKV projections
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # 2. Split attention heads
        def split_heads(tensor):
            return tensor.reshape(
                *batch_shape,
                seq_len,
                self.num_heads,
                self.head_dim,
            ).transpose(-3, -2)

        q = split_heads(q)
        k = split_heads(k)
        v = split_heads(v)

        # 3. Apply RoPE to Q and K
        if self.rope is not None:

            if token_positions is None:
                token_positions = torch.arange(
                    seq_len,
                    device=x.device,
                )

            if token_positions.ndim > 1:
                token_positions = (
                    token_positions.unsqueeze(-2)
                )

            q = self.rope(q, token_positions)
            k = self.rope(k, token_positions)

        # 4. Causal attention mask
        mask = torch.ones(
            seq_len,
            seq_len,
            dtype=torch.bool,
            device=x.device,
        ).tril()

        # 5. Scaled dot-product attention
        o = scaled_dot_product_attention(
            q, k, v, mask
        )

        # 6. Concatenate attention heads
        o = o.transpose(-3, -2).reshape(
            *batch_shape,
            seq_len,
            self.d_model,
        )

        # 7. Output projection
        return self.o_proj(o)
