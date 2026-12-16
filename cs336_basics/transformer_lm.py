
import torch
import torch.nn as nn

from .embedding import Embedding
from .linear import Linear
from .normalization import RMSNorm
from .transformer_block import TransformerBlock


class TransformerLM(nn.Module):

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float = 10000.0,
        device=None,
        dtype=None,
    ):
        super().__init__()

        self.context_length = context_length

        # 1. Token Embedding
        self.token_embeddings = Embedding(
            vocab_size,
            d_model,
            device=device,
            dtype=dtype,
        )

        # 2. Transformer Block Stack
        self.layers = nn.ModuleList([
            TransformerBlock(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                max_seq_len=context_length,
                theta=rope_theta,
                device=device,
                dtype=dtype,
            )
            for _ in range(num_layers)
        ])

        # 3. Final RMSNorm
        self.ln_final = RMSNorm(
            d_model,
            device=device,
            dtype=dtype,
        )

        # 4. Vocabulary Projection
        self.lm_head = Linear(
            d_model,
            vocab_size,
            device=device,
            dtype=dtype,
        )

    def forward(
        self,
        token_ids: torch.Tensor,
    ) -> torch.Tensor:

        assert token_ids.shape[-1] <= self.context_length

        # Token Embedding
        x = self.token_embeddings(token_ids)

        # Transformer Blocks
        for layer in self.layers:
            x = layer(x)

        # Final Normalization
        x = self.ln_final(x)

        # Vocabulary Projection
        return self.lm_head(x)
