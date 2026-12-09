import torch
import torch.nn as nn

from cs336_basics.linear import Linear


def silu(x: torch.Tensor) -> torch.Tensor:
    """
    SiLU activation function.

    SiLU(x) = x * sigmoid(x)
    """
    return x * torch.sigmoid(x)


class SwiGLU(nn.Module):

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        device=None,
        dtype=None,
    ):
        super().__init__()

        # Gate projection: d_model -> d_ff
        self.w1 = Linear(
            d_model,
            d_ff,
            device=device,
            dtype=dtype,
        )

        # Down projection: d_ff -> d_model
        self.w2 = Linear(
            d_ff,
            d_model,
            device=device,
            dtype=dtype,
        )

        # Up projection: d_model -> d_ff
        self.w3 = Linear(
            d_model,
            d_ff,
            device=device,
            dtype=dtype,
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        # Gate projection and activation
        gate = silu(self.w1(x))

        # Up projection
        up = self.w3(x)

        # Element-wise gating
        hidden = gate * up

        # Down projection
        output = self.w2(hidden)

        return output
