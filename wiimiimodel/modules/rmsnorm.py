"""RMSNorm with optional fused FP32 residual addition (matching H-Net Norm Balance)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
        prenorm: bool = False,
        residual_in_fp32: bool = True,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        orig_dtype = hidden_states.dtype
        if residual is None:
            res = hidden_states.float() if residual_in_fp32 else hidden_states
        else:
            res = (
                (hidden_states.float() + residual.float())
                if residual_in_fp32
                else (hidden_states + residual)
            )

        normed = F.rms_norm(res.float(), (self.d_model,), self.weight.float(), self.eps).to(orig_dtype)
        if prenorm:
            return normed, res
        return normed
