"""Blackwell / Hopper native dynamic FP8 Linear layer via torch._scaled_mm.

Design:
- Subclasses `nn.Linear` so `state_dict`, `_init_weights`, and optimizer parameter
  grouping remain 100% drop-in compatible with standard BF16 checkpoints!
- Uses dynamic per-tensor `float8_e4m3fn` scaling (`amax / 448.0`) in both forward
  and backward (`use_fast_accum=True` forward, `use_fast_accum=False` backward for
  full FP32 accumulation accuracy).
- Pads dynamic H-Net sequence lengths `M` to multiples of 16 outside the autograd
  boundary so `torch.compile(dynamic=True)` traces cleanly with zero graph breaks.
- Falls back cleanly to BF16 `F.linear` on CPU, pre-Hopper GPUs, tiny batches
  (`M < 16`), unaligned dimensions (`K % 16 != 0` or `N % 16 != 0`), or `eval()`
  mode (preserving exact `step() == forward()` inference parity!).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

_FP8_CAPABLE: bool | None = None


def is_fp8_capable() -> bool:
    global _FP8_CAPABLE
    if _FP8_CAPABLE is None:
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability()
            _FP8_CAPABLE = (major > 8) or (major == 8 and minor >= 9)
        else:
            _FP8_CAPABLE = False
    return _FP8_CAPABLE


def _quantize_e4m3(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamically quantize a 2D contiguous tensor to float8_e4m3fn + FP32 inverse scale."""
    amax = x.abs().amax().float().clamp(min=1e-12)
    scale = (amax * (1.0 / 448.0)).reshape(1)
    x_fp8 = (x.float() * (448.0 / amax)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return x_fp8, scale


class _DynamicFP8Matmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_pad: torch.Tensor, weight: torch.Tensor):
        # x_pad: (M_pad, K) contiguous with M_pad % 16 == 0, K % 16 == 0
        # weight: (N, K) contiguous with N % 16 == 0
        x_fp8, scale_x = _quantize_e4m3(x_pad)
        w_fp8, scale_w = _quantize_e4m3(weight)

        out = torch._scaled_mm(
            x_fp8,
            w_fp8.t(),
            scale_a=scale_x,
            scale_b=scale_w,
            out_dtype=x_pad.dtype,
            use_fast_accum=True,
        )
        ctx.save_for_backward(x_pad, weight)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_pad, weight = ctx.saved_tensors
        dy = grad_out.contiguous()

        grad_x = None
        grad_w = None

        if ctx.needs_input_grad[0]:
            dy_fp8, scale_dy = _quantize_e4m3(dy)
            wt_fp8, scale_w = _quantize_e4m3(weight.t().contiguous())
            grad_x = torch._scaled_mm(
                dy_fp8,
                wt_fp8.t(),
                scale_a=scale_dy,
                scale_b=scale_w,
                out_dtype=x_pad.dtype,
                use_fast_accum=False,
            )

        if ctx.needs_input_grad[1]:
            dyt_fp8, scale_dyt = _quantize_e4m3(dy.t().contiguous())
            xt_fp8, scale_xt = _quantize_e4m3(x_pad.t().contiguous())
            grad_w = torch._scaled_mm(
                dyt_fp8,
                xt_fp8.t(),
                scale_a=scale_dyt,
                scale_b=scale_xt,
                out_dtype=weight.dtype,
                use_fast_accum=False,
            )

        return grad_x, grad_w


class FP8Linear(nn.Linear):
    """Drop-in nn.Linear replacement using dynamic FP8 Tensor Cores during training."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        fp8_eval: bool = False,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        self.fp8_eval = fp8_eval
        self._fp8_dims_ok = (in_features % 16 == 0) and (out_features % 16 == 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        use_fp8 = (
            self._fp8_dims_ok
            and x.is_cuda
            and is_fp8_capable()
            and (self.training or self.fp8_eval)
            and x.dtype in (torch.bfloat16, torch.float16)
        )
        if not use_fp8:
            return F.linear(x, self.weight, self.bias)

        orig_shape = x.shape
        x_2d = x if x.dim() == 2 else x.reshape(-1, orig_shape[-1])
        M = x_2d.shape[0]
        if M < 16:
            return F.linear(x, self.weight, self.bias)

        rem = M % 16
        pad = (16 - rem) % 16
        x_pad = F.pad(x_2d, (0, 0, 0, pad)).contiguous() if pad != 0 else x_2d.contiguous()
        out = _DynamicFP8Matmul.apply(x_pad, self.weight.contiguous())
        if pad != 0:
            out = out[:M]
        if self.bias is not None:
            out = out + self.bias
        return out if x.dim() == 2 else out.reshape(*orig_shape[:-1], self.out_features)
