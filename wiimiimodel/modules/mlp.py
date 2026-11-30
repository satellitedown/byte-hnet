"""MLP blocks for H-Net: SwiGLU (Transformer++) and param-matched ReLU^2."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from wiimiimodel.kernels.mxfp8_linear import MXFP8Linear, _HAS_MXFP8, mxfp8_swiglu
from wiimiimodel.kernels.nvfp4_linear import NVFP4Linear, _HAS_NVFP4, nvfp4_swiglu


class SwiGLU(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_intermediate: int | None = None,
        bias: bool = False,
        multiple_of: int = 128,
        linear_cls: type[nn.Linear] = nn.Linear,
        act: str = "swiglu",
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        if d_intermediate is None or d_intermediate <= 0:
            d_intermediate = int(8 * d_model / 3)
        d_intermediate = ((d_intermediate + multiple_of - 1) // multiple_of) * multiple_of
        self.d_intermediate = d_intermediate
        self.use_relu2 = act == "relu2glu"
        self.fc1 = linear_cls(d_model, 2 * d_intermediate, bias=bias, **factory_kwargs)
        self.fc2 = linear_cls(d_intermediate, d_model, bias=bias, **factory_kwargs)
        self._use_fused_nvfp4 = bool(
            _HAS_NVFP4
            and issubclass(linear_cls, NVFP4Linear)
            and not bias
            and d_model % 128 == 0
            and d_intermediate % 128 == 0
            and (d_model * d_intermediate) >= (640 * 1408)
        )
        self._use_fused_mxfp8 = bool(
            _HAS_MXFP8
            and issubclass(linear_cls, MXFP8Linear)
            and not bias
            and d_model % 128 == 0
            and d_intermediate % 128 == 0
            and (d_model * d_intermediate) >= (384 * 1280)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self._use_fused_nvfp4
            and self.training
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and self.fc1.weight.dtype == torch.bfloat16
            and self.fc2.weight.dtype == torch.bfloat16
            and (x.numel() // x.shape[-1]) >= 256
        ):
            return nvfp4_swiglu(x, self.fc1.weight, self.fc2.weight, use_relu2=self.use_relu2)
        if (
            self._use_fused_mxfp8
            and self.training
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and self.fc1.weight.dtype == torch.bfloat16
            and self.fc2.weight.dtype == torch.bfloat16
            and (x.numel() // x.shape[-1]) >= 256
        ):
            return mxfp8_swiglu(x, self.fc1.weight, self.fc2.weight, use_relu2=self.use_relu2)
        y, gate = self.fc1(x).chunk(2, dim=-1)
        if self.use_relu2:
            return self.fc2(F.relu(gate).square() * y)
        return self.fc2(F.silu(gate) * y)


class ReLU2MLP(nn.Module):
    """Parameter-matched squared-ReLU MLP: fc2(relu(fc1(x))^2)."""

    def __init__(
        self,
        d_model: int,
        d_intermediate: int | None = None,
        bias: bool = False,
        multiple_of: int = 128,
        linear_cls: type[nn.Linear] = nn.Linear,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        if d_intermediate is None or d_intermediate <= 0:
            d_ff = 4 * d_model
        else:
            # Match SwiGLU's 3*d_model*d_intermediate parameter budget with 2 matrices
            d_ff = int(round(1.5 * d_intermediate))
        d_ff = ((d_ff + multiple_of - 1) // multiple_of) * multiple_of
        self.d_intermediate = d_ff
        self.fc1 = linear_cls(d_model, d_ff, bias=bias, **factory_kwargs)
        self.fc2 = linear_cls(d_ff, d_model, bias=bias, **factory_kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)).square())
