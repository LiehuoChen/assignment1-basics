
import torch
import torch.nn as nn


class RotaryPositionalEmbedding(nn.Module):

    def __init__(
        self,
        theta: float,
        d_k: int,
        max_seq_len: int,
        device=None,
    ):
        super().__init__()

        assert d_k % 2 == 0

        self.d_k = d_k
        self.max_seq_len = max_seq_len

        # Step 1: Compute rotation frequencies
        # Shape: [d_k // 2]
        inv_freq = 1.0 / (
            theta ** (
                torch.arange(
                    0,
                    d_k,
                    2,
                    device=device,
                    dtype=torch.float32,
                ) / d_k
            )
        )

        # Step 2: Generate token positions
        # Shape: [max_seq_len]
        positions = torch.arange(
            max_seq_len,
            device=device,
            dtype=torch.float32,
        )

        # Step 3: Compute rotation angles
        # Shape: [max_seq_len, d_k // 2]
        angles = positions[:, None] * inv_freq[None, :]

        # Step 4: Precompute sin/cos tables
        self.register_buffer(
            "cos_cached",
            torch.cos(angles),
            persistent=False,
        )

        self.register_buffer(
            "sin_cached",
            torch.sin(angles),
            persistent=False,
        )

    def forward(
        self,
        x: torch.Tensor,
        token_positions: torch.Tensor,
    ) -> torch.Tensor:

        # Step 1: Look up rotation coefficients
        cos = self.cos_cached[token_positions]
        sin = self.sin_cached[token_positions]

        cos = cos.to(x.dtype)
        sin = sin.to(x.dtype)

        # Step 2: Split even and odd features
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]

        # Step 3: Apply rotation
        rotated_even = x_even * cos - x_odd * sin
        rotated_odd = x_even * sin + x_odd * cos

        # Step 4: Restore original feature ordering
        output = torch.stack(
            [rotated_even, rotated_odd],
            dim=-1,
        ).flatten(-2)

        return output
