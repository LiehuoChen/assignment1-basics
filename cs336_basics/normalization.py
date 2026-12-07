
import torch
import torch.nn as nn


class RMSNorm(nn.Module):

    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        device=None,
        dtype=None,
    ):
        super().__init__()

        self.eps = eps

        self.weight = nn.Parameter(
            torch.ones(
                d_model,
                device=device,
                dtype=dtype,
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        in_dtype = x.dtype

        # Convert to FP32 for numerical stability
        x = x.to(torch.float32)

        # Compute mean square along the feature dimension
        mean_square = x.pow(2).mean(dim=-1, keepdim=True)

        # Compute inverse RMS
        inv_rms = torch.rsqrt(mean_square + self.eps)

        # Normalize and apply learnable weight
        result = x * inv_rms * self.weight

        # Restore original dtype
        return result.to(in_dtype)
