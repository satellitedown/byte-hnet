"""Exact Triton EMA scan kernel (forward & backward) for H-Net DeChunk Smoother.

Computes the causal recurrence independently per sequence in a packed batch:
    z_bar[t] = p[t] * x[t] + (1 - p[t]) * z_bar[t - 1]
with z_bar[start - 1] = 0 at each sequence start in cu_seqlens.

Runs entirely in FP32 registers per (sequence, D-tile) with exact analytical
reverse-mode differentiation — zero numerical cancellation even when p -> 1.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _ema_fwd_kernel(
    x_ptr,
    p_ptr,
    out_ptr,
    cu_seqlens_ptr,
    D,
    stride_xt,
    stride_xd,
    stride_ot,
    stride_od,
    BLOCK_D: tl.constexpr,
):
    seq_id = tl.program_id(0)
    d_block = tl.program_id(1)

    start = tl.load(cu_seqlens_ptr + seq_id)
    end = tl.load(cu_seqlens_ptr + seq_id + 1)

    offs_d = d_block * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = offs_d < D

    h = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for t in range(start, end):
        p_t = tl.load(p_ptr + t).to(tl.float32)
        x_t = tl.load(x_ptr + t * stride_xt + offs_d * stride_xd, mask=d_mask, other=0.0).to(tl.float32)
        h = p_t * x_t + (1.0 - p_t) * h
        tl.store(out_ptr + t * stride_ot + offs_d * stride_od, h, mask=d_mask)


@triton.jit
def _ema_bwd_kernel(
    x_ptr,
    p_ptr,
    out_ptr,
    grad_out_ptr,
    grad_x_ptr,
    grad_p_partial_ptr,
    cu_seqlens_ptr,
    D,
    num_d_blocks,
    stride_xt,
    stride_xd,
    stride_ot,
    stride_od,
    stride_got,
    stride_god,
    stride_gxt,
    stride_gxd,
    BLOCK_D: tl.constexpr,
):
    seq_id = tl.program_id(0)
    d_block = tl.program_id(1)

    start = tl.load(cu_seqlens_ptr + seq_id)
    end = tl.load(cu_seqlens_ptr + seq_id + 1)
    seq_len = end - start

    offs_d = d_block * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = offs_d < D

    g = tl.zeros((BLOCK_D,), dtype=tl.float32)
    next_one_minus_p = 0.0

    for rev_i in range(0, seq_len):
        t = end - 1 - rev_i
        go_t = tl.load(
            grad_out_ptr + t * stride_got + offs_d * stride_god,
            mask=d_mask,
            other=0.0,
        ).to(tl.float32)
        g = go_t + next_one_minus_p * g

        p_t = tl.load(p_ptr + t).to(tl.float32)
        x_t = tl.load(
            x_ptr + t * stride_xt + offs_d * stride_xd,
            mask=d_mask,
            other=0.0,
        ).to(tl.float32)

        gx_t = p_t * g
        tl.store(grad_x_ptr + t * stride_gxt + offs_d * stride_gxd, gx_t, mask=d_mask)

        if t > start:
            h_prev = tl.load(
                out_ptr + (t - 1) * stride_ot + offs_d * stride_od,
                mask=d_mask,
                other=0.0,
            ).to(tl.float32)
        else:
            h_prev = tl.zeros((BLOCK_D,), dtype=tl.float32)

        dp_block = tl.sum(tl.where(d_mask, g * (x_t - h_prev), 0.0), axis=0)
        tl.store(grad_p_partial_ptr + t * num_d_blocks + d_block, dp_block)

        next_one_minus_p = 1.0 - p_t


class _TritonEMAScanFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, p: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
        x_c = x.contiguous()
        p_c = p.float().contiguous()
        cu_c = cu_seqlens.to(dtype=torch.int32, device=x.device).contiguous()

        T, D = x_c.shape
        num_seqs = cu_c.numel() - 1
        # Keep out in fp32 for exact backward h_prev and cast at return boundary
        out_fp32 = torch.empty((T, D), device=x.device, dtype=torch.float32)

        BLOCK_D = min(512, triton.next_power_of_2(D))
        num_d_blocks = triton.cdiv(D, BLOCK_D)
        grid = (num_seqs, num_d_blocks)

        _ema_fwd_kernel[grid](
            x_c,
            p_c,
            out_fp32,
            cu_c,
            D,
            x_c.stride(0),
            x_c.stride(1),
            out_fp32.stride(0),
            out_fp32.stride(1),
            BLOCK_D=BLOCK_D,
        )

        ctx.save_for_backward(x_c, p_c, out_fp32, cu_c)
        ctx.BLOCK_D = BLOCK_D
        ctx.orig_p_dtype = p.dtype
        return out_fp32.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, p_c, out_fp32, cu_c = ctx.saved_tensors
        go_c = grad_out.contiguous()

        T, D = x_c.shape
        num_seqs = cu_c.numel() - 1
        BLOCK_D = ctx.BLOCK_D
        num_d_blocks = triton.cdiv(D, BLOCK_D)

        grad_x = torch.empty((T, D), device=x_c.device, dtype=torch.float32)
        grad_p_partial = torch.empty((T, num_d_blocks), device=x_c.device, dtype=torch.float32)

        grid = (num_seqs, num_d_blocks)
        _ema_bwd_kernel[grid](
            x_c,
            p_c,
            out_fp32,
            go_c,
            grad_x,
            grad_p_partial,
            cu_c,
            D,
            num_d_blocks,
            x_c.stride(0),
            x_c.stride(1),
            out_fp32.stride(0),
            out_fp32.stride(1),
            go_c.stride(0),
            go_c.stride(1),
            grad_x.stride(0),
            grad_x.stride(1),
            BLOCK_D=BLOCK_D,
        )

        grad_p = grad_p_partial.sum(dim=-1)
        return grad_x.to(x_c.dtype), grad_p.to(ctx.orig_p_dtype), None


def _ema_scan_pytorch(x: torch.Tensor, p: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
    """Reference PyTorch implementation (used on CPU or for gradcheck)."""
    T, D = x.shape
    x_f = x.float()
    p_f = p.float()
    cu = cu_seqlens.tolist()
    outs = []
    for i in range(len(cu) - 1):
        start, end = cu[i], cu[i + 1]
        h = torch.zeros(D, device=x.device, dtype=torch.float32)
        for t in range(start, end):
            pt = p_f[t]
            h = pt * x_f[t] + (1.0 - pt) * h
            outs.append(h)
    if not outs:
        return torch.empty_like(x)
    return torch.stack(outs, dim=0).to(x.dtype)


def ema_scan_varlen(
    x: torch.Tensor,
    p: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    """Apply causal EMA smoother over packed variable-length sequences.

    Args:
        x: (T, D) compressed main-network outputs
        p: (T,) boundary probabilities at selected chunks
        cu_seqlens: (B + 1,) int32 cumulative sequence lengths
    Returns:
        out: (T, D) smoothed chunk representations
    """
    if x.is_cuda:
        return _TritonEMAScanFn.apply(x, p, cu_seqlens)
    return _ema_scan_pytorch(x, p, cu_seqlens)
