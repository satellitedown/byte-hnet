"""Dynamic Chunking (DC) modules matching H-Net (arXiv:2507.07955 Section 2.2).

Components:
- RoutingModule: Cosine similarity between adjacent projections (W_q, W_k identity-init)
- ChunkLayer: Direct boundary-marked selection (Downsampler)
- DeChunkLayer: Differentiable EMA Smoother (exact Triton kernel) + Causal Upsampler
- load_balancing_loss: Ratio loss guiding dynamic compression toward target N
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from wiimiimodel.kernels.ema_scan import ema_scan_varlen


@dataclass
class RoutingModuleOutput:
    boundary_prob: torch.Tensor   # (..., 2): [1 - p, p]
    boundary_mask: torch.Tensor   # (...,) bool
    selected_probs: torch.Tensor  # (..., 1): confidence c_t = p_t if b_t else 1 - p_t


@dataclass
class RoutingModuleState:
    has_seen_tokens: torch.Tensor    # (B,) bool
    last_hidden_state: torch.Tensor  # (B, D)


@dataclass
class DeChunkState:
    last_value: torch.Tensor         # (B, D) fp32


class RoutingModule(nn.Module):
    def __init__(self, d_model: int, device=None, dtype=None) -> None:
        super().__init__()
        self.d_model = d_model
        factory_kwargs = {"device": device, "dtype": dtype}
        self.q_proj_layer = nn.Linear(d_model, d_model, bias=False, **factory_kwargs)
        self.k_proj_layer = nn.Linear(d_model, d_model, bias=False, **factory_kwargs)
        with torch.no_grad():
            self.q_proj_layer.weight.copy_(torch.eye(d_model, device=device, dtype=dtype))
            self.k_proj_layer.weight.copy_(torch.eye(d_model, device=device, dtype=dtype))
        self.q_proj_layer.weight._no_reinit = True
        self.k_proj_layer.weight._no_reinit = True

    def allocate_inference_cache(self, batch_size: int, max_seqlen: int, device, dtype=None):
        return RoutingModuleState(
            has_seen_tokens=torch.zeros(batch_size, device=device, dtype=torch.bool),
            last_hidden_state=torch.zeros(batch_size, self.d_model, device=device, dtype=dtype),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        inference_params: Optional[RoutingModuleState] = None,
    ) -> RoutingModuleOutput:
        packed = cu_seqlens is not None
        if packed:
            h_in = hidden_states.unsqueeze(0)  # (1, T, D)
        else:
            h_in = hidden_states               # (B, L, D)

        # Compute cosine similarity in FP32 for numerical stability in BF16 training
        q = F.normalize(self.q_proj_layer(h_in[:, :-1]).float(), dim=-1, eps=1e-6)
        k = F.normalize(self.k_proj_layer(h_in[:, 1:]).float(), dim=-1, eps=1e-6)
        cos_sim = (q * k).sum(dim=-1)
        p = ((1.0 - cos_sim) * 0.5).clamp(min=0.0, max=1.0)
        p = F.pad(p, (1, 0), value=1.0)  # First position is always a boundary

        if packed:
            p = p.squeeze(0)  # (T,)
            # Force every sequence start in packed batch to p = 1.0 (out-of-place for autograd safety)
            seq_starts = torch.zeros_like(p, dtype=torch.bool)
            seq_starts[cu_seqlens[:-1].long()] = True
            p = torch.where(seq_starts, torch.ones_like(p), p)

        boundary_prob = torch.stack((1.0 - p, p), dim=-1)  # (..., 2)
        boundary_mask = p >= 0.5
        if mask is not None:
            boundary_mask = boundary_mask & mask

        if inference_params is not None:
            assert mask is not None
            has_mask = mask.any(dim=-1)
            inference_params.has_seen_tokens.copy_(has_mask | inference_params.has_seen_tokens)
            last_idx = (mask.sum(dim=-1) - 1).clamp(min=0)
            last_h = h_in[torch.arange(h_in.shape[0], device=h_in.device), last_idx]
            inference_params.last_hidden_state.copy_(
                torch.where(has_mask.unsqueeze(-1), last_h, inference_params.last_hidden_state)
            )

        selected_probs = torch.where(boundary_mask, p, 1.0 - p).unsqueeze(-1)
        return RoutingModuleOutput(
            boundary_prob=boundary_prob,
            boundary_mask=boundary_mask,
            selected_probs=selected_probs,
        )

    def step(
        self,
        hidden_states: torch.Tensor,
        inference_params: RoutingModuleState,
    ) -> RoutingModuleOutput:
        # hidden_states: (B, 1, D)
        h = hidden_states.squeeze(1)
        q = F.normalize(self.q_proj_layer(inference_params.last_hidden_state).float(), dim=-1, eps=1e-6)
        k = F.normalize(self.k_proj_layer(h).float(), dim=-1, eps=1e-6)
        cos_sim = (q * k).sum(dim=-1)
        p = ((1.0 - cos_sim) * 0.5).clamp(min=0.0, max=1.0)
        p = torch.where(inference_params.has_seen_tokens, p, torch.ones_like(p))

        inference_params.last_hidden_state.copy_(h)
        inference_params.has_seen_tokens.fill_(True)

        boundary_prob = torch.stack((1.0 - p, p), dim=-1)  # (B, 2)
        boundary_mask = p >= 0.5                           # (B,)
        selected_probs = torch.where(boundary_mask, p, 1.0 - p).unsqueeze(-1)
        return RoutingModuleOutput(
            boundary_prob=boundary_prob,
            boundary_mask=boundary_mask,
            selected_probs=selected_probs,
        )


class ChunkLayer(nn.Module):
    def forward(
        self,
        hidden_states: torch.Tensor,
        boundary_mask: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ):
        if cu_seqlens is not None:
            next_hidden = hidden_states[boundary_mask]
            # Cumulative count of selected boundaries at the end of each sequence
            csum = boundary_mask.to(torch.int32).cumsum(dim=0)
            seq_ends = cu_seqlens[1:].long() - 1
            next_cu = F.pad(csum[seq_ends].to(torch.int32), (1, 0), value=0)
            next_max_seqlen = int((next_cu[1:] - next_cu[:-1]).max().item()) if next_cu.numel() > 1 else 0
            return next_hidden, next_cu, next_max_seqlen, None

        # Unpacked (B, L, D)
        B, L, D = hidden_states.shape
        device = hidden_states.device
        num_tokens = boundary_mask.sum(dim=-1)
        next_max_seqlen = int(num_tokens.max().item())

        token_idx = torch.arange(L, device=device)[None, :] + (~boundary_mask).long() * L
        sorted_idx = torch.argsort(token_idx, dim=1)[:, :next_max_seqlen]
        next_hidden = torch.gather(
            hidden_states, dim=1, index=sorted_idx.unsqueeze(-1).expand(-1, -1, D)
        )
        next_mask = torch.arange(next_max_seqlen, device=device)[None, :] < num_tokens[:, None]
        return next_hidden, None, None, next_mask

    def step(self, hidden_states: torch.Tensor, boundary_mask: torch.Tensor) -> torch.Tensor:
        return hidden_states[boundary_mask]


class DeChunkLayer(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model

    def allocate_inference_cache(self, batch_size: int, max_seqlen: int, device, dtype=None):
        return DeChunkState(
            last_value=torch.zeros(batch_size, self.d_model, device=device, dtype=torch.float32)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        boundary_mask: torch.Tensor,
        boundary_prob: torch.Tensor,
        next_cu_seqlens: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        inference_params: Optional[DeChunkState] = None,
    ) -> torch.Tensor:
        orig_dtype = hidden_states.dtype
        p_all = boundary_prob[..., -1].float().clamp(min=1e-4, max=1.0 - 1e-4)

        if next_cu_seqlens is not None:
            # Packed mode: hidden_states is (T_chunks, D)
            p_sel = p_all[boundary_mask]
            smoothed = ema_scan_varlen(hidden_states, p_sel, next_cu_seqlens)
            plug_idx = (boundary_mask.to(torch.long).cumsum(dim=0) - 1).clamp(min=0)
            out = smoothed[plug_idx]
            return out.to(orig_dtype)

        # Unpacked mode: hidden_states is (B, M, D), boundary_mask is (B, L)
        B, L = boundary_mask.shape
        M = hidden_states.shape[1]
        device = hidden_states.device

        token_idx = torch.arange(L, device=device)[None, :] + (~boundary_mask).long() * L
        sorted_idx = torch.argsort(token_idx, dim=1)[:, :M]
        p_sel = torch.gather(p_all, dim=1, index=sorted_idx)  # (B, M)

        # Run exact EMA scan per batch item via packed cu_seqlens of equal length M
        cu_m = torch.arange(B + 1, device=device, dtype=torch.int32) * M
        smoothed = ema_scan_varlen(
            hidden_states.reshape(B * M, self.d_model),
            p_sel.reshape(B * M),
            cu_m,
        ).view(B, M, self.d_model)

        plug_idx = (boundary_mask.to(torch.long).cumsum(dim=1) - 1).clamp(min=0)
        out = torch.gather(
            smoothed, dim=1, index=plug_idx.unsqueeze(-1).expand(-1, -1, self.d_model)
        )

        if inference_params is not None:
            assert mask is not None
            last_idx = (mask.sum(dim=-1) - 1).clamp(min=0)
            last_out = out[torch.arange(B, device=device), last_idx]
            inference_params.last_value.copy_(last_out.float())

        return out.to(orig_dtype)

    def step(
        self,
        hidden_states: torch.Tensor,
        boundary_mask: torch.Tensor,
        boundary_prob: torch.Tensor,
        inference_params: DeChunkState,
    ) -> torch.Tensor:
        # hidden_states: (B_selected, 1, D), boundary_mask: (B,), boundary_prob: (B, 2)
        B = boundary_mask.shape[0]
        device = boundary_mask.device
        out_dtype = hidden_states.dtype

        p = torch.zeros(B, device=device, dtype=torch.float32)
        if boundary_mask.any():
            p[boundary_mask] = boundary_prob[boundary_mask, -1].float().clamp(min=1e-4, max=1.0 - 1e-4)

        cur = torch.zeros(B, self.d_model, device=device, dtype=torch.float32)
        if hidden_states.shape[0] > 0:
            cur[boundary_mask] = hidden_states.squeeze(1).float()

        result = p.unsqueeze(-1) * cur + (1.0 - p.unsqueeze(-1)) * inference_params.last_value
        inference_params.last_value.copy_(result)
        return result.to(out_dtype).unsqueeze(1)


def load_balancing_loss(
    router_output: RoutingModuleOutput,
    target_ratio: float,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """H-Net Ratio Loss (arXiv:2507.07955 Eq. 10).

    L_ratio = N / (N - 1) * ((N - 1) * F * G + (1 - F) * (1 - G))
    where F = mean(b_t), G = mean(p_t), N = target_ratio > 1.
    """
    p = router_output.boundary_prob[..., -1].float()
    b = router_output.boundary_mask.float()

    if mask is not None:
        m = mask.float()
        denom = m.sum().clamp(min=1.0)
        F_val = (b * m).sum() / denom
        G_val = (p * m).sum() / denom
    else:
        F_val = b.mean()
        G_val = p.mean()

    N = float(target_ratio)
    return ((1.0 - F_val) * (1.0 - G_val) + F_val * G_val * (N - 1.0)) * (N / (N - 1.0))
