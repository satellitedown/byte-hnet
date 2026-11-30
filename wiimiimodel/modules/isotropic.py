"""Isotropic stack of Mamba-2 and/or Transformer blocks + post-network RMSNorm Balance.

Supports:
- Standard pre-norm FP32 residual accumulation
- Fast compiled Block / Full Attention Residuals (Kimi arXiv:2603.15031, zero-init
  depth queries, RMSNorm depth keys, exact step() == forward() parity, boundary-fused!)
- ResFormer Value Residual Learning across attention layers
- Optional Blackwell/Hopper dynamic FP8Linear projections in Main Stage
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from wiimiimodel.config import HNetConfig, get_stage_cfg
from wiimiimodel.kernels.fp8_linear import FP8Linear
from wiimiimodel.kernels.mamba2_ssd import build_ssd_chunk_meta
from wiimiimodel.kernels.mxfp8_linear import MXFP8Linear
from wiimiimodel.kernels.nvfp4_linear import NVFP4Linear

from .attention import build_packed_attn_meta
from .block import create_block
from .rmsnorm import RMSNorm


def _attn_res_mix_impl(
    query: torch.Tensor,
    norm_weight: torch.Tensor,
    sources: list[torch.Tensor],
) -> torch.Tensor:
    """Depth-wise softmax attention over completed block vectors (runs in compiled graph)."""
    orig_dtype = sources[0].dtype
    V = torch.stack(sources, dim=0)  # (N_src, ..., D) in orig_dtype
    d_model = V.shape[-1]
    K = F.rms_norm(V.float(), (d_model,), norm_weight.float(), 1e-6)
    logits = (K * query.float()).sum(dim=-1)  # (N_src, ...)
    alpha = torch.softmax(logits, dim=0).unsqueeze(-1).to(orig_dtype)
    return (alpha * V).sum(dim=0)


_COMPILED_ATTN_RES_MIX = None


def _fast_attn_res_mix(
    query: torch.Tensor,
    norm_weight: torch.Tensor,
    sources: list[torch.Tensor],
) -> torch.Tensor:
    global _COMPILED_ATTN_RES_MIX
    if query.is_cuda and torch.is_grad_enabled():
        if _COMPILED_ATTN_RES_MIX is None:
            _COMPILED_ATTN_RES_MIX = torch.compile(_attn_res_mix_impl, dynamic=True)
        return _COMPILED_ATTN_RES_MIX(query, norm_weight, sources)
    return _attn_res_mix_impl(query, norm_weight, sources)


def get_seq_idx(cu_seqlens: torch.Tensor) -> torch.Tensor:
    """Convert cu_seqlens (B+1,) to per-token seq_idx (T,) int32."""
    lengths = cu_seqlens[1:] - cu_seqlens[:-1]
    return torch.repeat_interleave(
        torch.arange(lengths.numel(), device=cu_seqlens.device, dtype=torch.int32),
        lengths,
    )


@dataclass
class IsotropicInferenceParams:
    max_seqlen: int
    max_batch_size: int
    seqlen_offset: int = 0
    key_value_memory_dict: dict = field(default_factory=dict)

    def reset(self, max_seqlen: int, max_batch_size: int) -> None:
        self.max_seqlen = max_seqlen
        self.max_batch_size = max_batch_size
        self.seqlen_offset = 0
        for v in self.key_value_memory_dict.values():
            if isinstance(v, torch.Tensor):
                v.zero_()
            elif isinstance(v, list):
                for t in v:
                    if isinstance(t, torch.Tensor):
                        t.zero_()


class Isotropic(nn.Module):
    def __init__(
        self,
        config: HNetConfig,
        pos_idx: int,
        stage_idx: int,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.stage_idx = stage_idx
        self.is_main_stage = stage_idx == config.num_stages
        self.d_model = config.d_model[stage_idx]
        self.ssm_cfg = get_stage_cfg(config.ssm_cfg, stage_idx)
        self.attn_cfg = get_stage_cfg(config.attn_cfg, stage_idx)

        arch_layout = config.arch_layout
        for _ in range(stage_idx):
            arch_layout = arch_layout[1]
        layout_str = arch_layout[pos_idx]
        layout_parse = re.findall(r"([mMtT])(\d+)", layout_str)

        if getattr(config, "nvfp4_all", False) or (getattr(config, "nvfp4_main", False) and self.is_main_stage):
            linear_cls = NVFP4Linear
        elif getattr(config, "mxfp8_all", False) or (getattr(config, "mxfp8_main", False) and self.is_main_stage):
            linear_cls = MXFP8Linear
        elif config.fp8_main and self.is_main_stage:
            linear_cls = FP8Linear
        else:
            linear_cls = nn.Linear
        mlp_type = config.mlp_type if self.is_main_stage else "swiglu"
        use_vres = bool(config.value_residual and self.is_main_stage)

        layers = []
        layer_idx = 0
        self.arch_full: list[str] = []
        self.height = 0
        seen_attn = False
        for arch, n_str in layout_parse:
            n_layer = int(n_str)
            for i in range(n_layer):
                vres_mode = "none"
                if use_vres and arch in ("t", "T"):
                    if not seen_attn:
                        vres_mode = "produce"
                        seen_attn = True
                    else:
                        vres_mode = "consume"
                layers.append(
                    create_block(
                        arch,
                        self.d_model,
                        d_intermediate=config.d_intermediate[stage_idx],
                        ssm_cfg=self.ssm_cfg,
                        attn_cfg=self.attn_cfg,
                        layer_idx=layer_idx + i,
                        linear_cls=linear_cls,
                        mlp_type=mlp_type,
                        value_residual_mode=vres_mode,
                        **factory_kwargs,
                    )
                )
            self.height += n_layer if arch.islower() else 2 * n_layer
            self.arch_full.extend([arch] * n_layer)
            layer_idx += n_layer

        self.layers = nn.ModuleList(layers)
        self.has_attn = any(a in ("t", "T") for a in self.arch_full)
        self.has_ssm = any(a in ("m", "M") for a in self.arch_full)
        self.window_size = self.attn_cfg["window_size"]
        self.use_value_residual = use_vres and self.has_attn

        # Boundary-fused Block / Full Attention Residuals (Kimi arXiv:2603.15031) on Main Stage
        if self.is_main_stage and config.attn_res_block_size != 0 and len(self.layers) > 1:
            self.attn_res_block_size = (
                1 if config.attn_res_block_size < 0 else int(config.attn_res_block_size)
            )
            n_blocks = math.ceil(len(self.layers) / self.attn_res_block_size)
            self.attn_res_queries = nn.ParameterList(
                [nn.Parameter(torch.zeros(self.d_model, device=device, dtype=torch.float32)) for _ in range(n_blocks)]
            )
            self.attn_res_norm_weights = nn.ParameterList(
                [nn.Parameter(torch.ones(self.d_model, device=device, dtype=torch.float32)) for _ in range(n_blocks)]
            )
            for p in self.attn_res_queries:
                p._no_weight_decay = True
            for p in self.attn_res_norm_weights:
                p._no_weight_decay = True
        else:
            self.attn_res_block_size = 0
            self.attn_res_queries = None
            self.attn_res_norm_weights = None

        # Post-network RMSNorm (H-Net Norm Balance, Paper Section 2.3)
        self.rmsnorm = RMSNorm(self.d_model, eps=1e-5, **factory_kwargs)

        # Modded-NanoGPT per-layer resid_lambdas + x0_lambdas (Main Stage)
        self.use_resid_x0 = bool(self.is_main_stage and getattr(config, "resid_x0_lambdas", False))
        if self.use_resid_x0:
            self.resid_lambdas = nn.Parameter(torch.ones(len(self.layers), device=device, dtype=torch.float32))
            self.x0_lambdas = nn.Parameter(torch.full((len(self.layers),), 0.1, device=device, dtype=torch.float32))
            self.resid_lambdas._no_weight_decay = True
            self.x0_lambdas._no_weight_decay = True
        else:
            self.register_parameter("resid_lambdas", None)
            self.register_parameter("x0_lambdas", None)

        # Modded-NanoGPT U-Net long skip connections across Main Stage (0..half-1 -> L-1..half)
        self.use_unet_skips = bool(
            self.is_main_stage and getattr(config, "unet_skips", False) and len(self.layers) >= 4
        )
        if self.use_unet_skips:
            n_skips = len(self.layers) // 2
            self.unet_skip_weights = nn.Parameter(torch.zeros(n_skips, device=device, dtype=torch.float32))
            self.unet_skip_weights._no_weight_decay = True
        else:
            self.register_parameter("unet_skip_weights", None)

        # DeepSeek Jan 2026 2-stream Manifold-Constrained Hyper-Connections (Birkhoff doubly-stochastic!)
        self.use_mhc2 = bool(self.is_main_stage and int(getattr(config, "mhc_streams", 1)) == 2)
        if self.use_mhc2:
            n_l = len(self.layers)
            self.mhc_pre = nn.Parameter(torch.zeros((n_l, 2), device=device, dtype=torch.float32))
            self.mhc_post = nn.Parameter(torch.zeros((n_l, 2), device=device, dtype=torch.float32))
            self.mhc_mix = nn.Parameter(torch.full((n_l,), -4.0, device=device, dtype=torch.float32))
            self.mhc_pre._no_weight_decay = True
            self.mhc_post._no_weight_decay = True
            self.mhc_mix._no_weight_decay = True
        else:
            self.register_parameter("mhc_pre", None)
            self.register_parameter("mhc_post", None)
            self.register_parameter("mhc_mix", None)

    def allocate_inference_cache(self, batch_size: int, max_seqlen: int, dtype=None):
        kv_dict = {}
        for i, layer in enumerate(self.layers):
            kv_dict[i] = layer.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype)
        return IsotropicInferenceParams(
            max_seqlen=max_seqlen,
            max_batch_size=batch_size,
            key_value_memory_dict=kv_dict,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: Optional[int] = None,
        mask: Optional[torch.Tensor] = None,
        inference_params: Optional[IsotropicInferenceParams] = None,
        segment_len: int = 0,
    ) -> torch.Tensor:
        packed = cu_seqlens is not None

        if packed:
            seq_idx = get_seq_idx(cu_seqlens)
            T = hidden_states.shape[0]
            head_dim = self.d_model // self.attn_cfg["num_heads"] if self.has_attn else 0
            use_varlen_fa = (
                hidden_states.is_cuda
                and hidden_states.dtype in (torch.bfloat16, torch.float16)
                and head_dim > 0
                and head_dim % 8 == 0
                and head_dim <= 256
            )
            attn_meta = (
                build_packed_attn_meta(
                    cu_seqlens,
                    seq_idx,
                    max_seqlen if max_seqlen is not None else int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item()),
                    self.window_size,
                    need_scatter=not use_varlen_fa,
                )
                if (self.has_attn and T > 0)
                else None
            )
            use_py_ssd = not (
                hidden_states.is_cuda
                and self.ssm_cfg["headdim"] >= 32
                and self.ssm_cfg["chunk_size"] >= 64
            )
            ssd_meta = (
                build_ssd_chunk_meta(seq_idx, self.ssm_cfg["chunk_size"])
                if (self.has_ssm and use_py_ssd and T > 0)
                else None
            )
            chunk_sz = self.ssm_cfg["chunk_size"] if self.has_ssm else 0
            n_seg = (
                T // segment_len
                if (segment_len > 0 and chunk_sz > 0 and T > segment_len and T % segment_len == 0 and segment_len % chunk_sz == 0)
                else 1
            )
            attn_kwargs: dict = {"attn_meta": attn_meta}
            ssm_kwargs: dict = {"seq_idx": seq_idx, "ssd_meta": ssd_meta, "n_segments": n_seg}
        else:
            attn_kwargs = {}
            ssm_kwargs = {}

        v0: Optional[torch.Tensor] = None

        if self.attn_res_block_size > 0:
            orig_dtype = hidden_states.dtype
            S = self.attn_res_block_size
            blocks: list[torch.Tensor] = [hidden_states]
            h_block_in = hidden_states
            n_layers = len(self.layers)

            for b_idx, start in enumerate(range(0, n_layers, S)):
                end = min(start + S, n_layers)
                h = h_block_in
                residual = h.float() * 0.0
                for idx in range(start, end):
                    layer = self.layers[idx]
                    arch = self.arch_full[idx]
                    kwargs = ssm_kwargs if arch in ("m", "M") else attn_kwargs
                    out = layer(h, residual, inference_params=inference_params, mixer_kwargs=kwargs)
                    if len(out) == 3:
                        h, residual, v0 = out
                        attn_kwargs = {**attn_kwargs, "v0": v0}
                    else:
                        h, residual = out
                # Pure block residual contribution: sum_{l in block} f_l(h_l)
                block_delta = (residual + h.float() - h_block_in.float()).to(orig_dtype)
                blocks.append(block_delta)
                h_block_in = _fast_attn_res_mix(
                    self.attn_res_queries[b_idx],
                    self.attn_res_norm_weights[b_idx],
                    blocks,
                )

            hidden_states = self.rmsnorm(
                h_block_in, residual=None, prenorm=False, residual_in_fp32=True
            )
        elif self.use_mhc2:
            orig_dtype = hidden_states.dtype
            s0 = hidden_states.float()
            s1 = s0
            zero_res = s0 * 0.0
            for idx, (layer, arch) in enumerate(zip(self.layers, self.arch_full)):
                w_pre = torch.softmax(self.mhc_pre[idx], dim=0)
                h_in = (w_pre[0] * s0 + w_pre[1] * s1).to(orig_dtype)
                kwargs = ssm_kwargs if arch in ("m", "M") else attn_kwargs
                out = layer(
                    h_in,
                    zero_res,
                    inference_params=inference_params,
                    mixer_kwargs=kwargs,
                )
                if len(out) == 3:
                    h_out, res_out, v0 = out
                    attn_kwargs = {**attn_kwargs, "v0": v0}
                else:
                    h_out, res_out = out
                delta = res_out + h_out.float() - h_in.float()
                a = torch.sigmoid(self.mhc_mix[idx])
                w_post = 2.0 * torch.sigmoid(self.mhc_post[idx])
                s0_new = (1.0 - a) * s0 + a * s1 + w_post[0] * delta
                s1_new = a * s0 + (1.0 - a) * s1 + w_post[1] * delta
                s0, s1 = s0_new, s1_new
            hidden_states = self.rmsnorm(
                (0.5 * (s0 + s1)).to(orig_dtype), residual=None, prenorm=False, residual_in_fp32=True
            )
        else:
            # Match requires_grad on initial zero residual so torch.compile sees identical
            # tensor metadata across layer 0 and layers 1..N (zero recompiles!).
            orig_dtype = hidden_states.dtype
            x0_fp32 = hidden_states.float() if self.use_resid_x0 else None
            n_layers = len(self.layers)
            half_layers = n_layers // 2
            saved_skips: list[torch.Tensor] = []
            residual = hidden_states.float() * 0.0
            for idx, (layer, arch) in enumerate(zip(self.layers, self.arch_full)):
                if self.use_resid_x0 and idx > 0:
                    rl = self.resid_lambdas[idx]
                    xl = self.x0_lambdas[idx]
                    residual = rl * residual + xl * x0_fp32
                    hidden_states = (rl * hidden_states.float()).to(orig_dtype)
                if self.use_unet_skips:
                    if idx < half_layers:
                        saved_skips.append(residual + hidden_states.float())
                    elif idx >= n_layers - half_layers:
                        skip_idx = n_layers - 1 - idx
                        residual = residual + self.unet_skip_weights[idx - (n_layers - half_layers)] * saved_skips[skip_idx]
                kwargs = ssm_kwargs if arch in ("m", "M") else attn_kwargs
                out = layer(
                    hidden_states,
                    residual,
                    inference_params=inference_params,
                    mixer_kwargs=kwargs,
                )
                if len(out) == 3:
                    hidden_states, residual, v0 = out
                    attn_kwargs = {**attn_kwargs, "v0": v0}
                else:
                    hidden_states, residual = out

            hidden_states = self.rmsnorm(
                hidden_states, residual=residual, prenorm=False, residual_in_fp32=True
            )

        if inference_params is not None:
            inference_params.seqlen_offset += hidden_states.shape[1]

        return hidden_states

    def step(
        self,
        hidden_states: torch.Tensor,
        inference_params: IsotropicInferenceParams,
    ) -> torch.Tensor:
        v0: Optional[torch.Tensor] = None

        if self.attn_res_block_size > 0:
            orig_dtype = hidden_states.dtype
            S = self.attn_res_block_size
            blocks: list[torch.Tensor] = [hidden_states]
            h_block_in = hidden_states
            n_layers = len(self.layers)

            for b_idx, start in enumerate(range(0, n_layers, S)):
                end = min(start + S, n_layers)
                h = h_block_in
                residual = h.float() * 0.0
                for idx in range(start, end):
                    layer = self.layers[idx]
                    out = layer.step(h, inference_params, residual=residual, v0=v0)
                    if len(out) == 3:
                        h, residual, v0 = out
                    else:
                        h, residual = out
                block_delta = (residual + h.float() - h_block_in.float()).to(orig_dtype)
                blocks.append(block_delta)
                h_block_in = _attn_res_mix_impl(
                    self.attn_res_queries[b_idx],
                    self.attn_res_norm_weights[b_idx],
                    blocks,
                )

            hidden_states = self.rmsnorm(
                h_block_in, residual=None, prenorm=False, residual_in_fp32=True
            )
        elif self.use_mhc2:
            orig_dtype = hidden_states.dtype
            s0 = hidden_states.float()
            s1 = s0
            zero_res = s0 * 0.0
            for idx, layer in enumerate(self.layers):
                w_pre = torch.softmax(self.mhc_pre[idx], dim=0)
                h_in = (w_pre[0] * s0 + w_pre[1] * s1).to(orig_dtype)
                out = layer.step(h_in, inference_params, residual=zero_res, v0=v0)
                if len(out) == 3:
                    h_out, res_out, v0 = out
                else:
                    h_out, res_out = out
                delta = res_out + h_out.float() - h_in.float()
                a = torch.sigmoid(self.mhc_mix[idx])
                w_post = 2.0 * torch.sigmoid(self.mhc_post[idx])
                s0_new = (1.0 - a) * s0 + a * s1 + w_post[0] * delta
                s1_new = a * s0 + (1.0 - a) * s1 + w_post[1] * delta
                s0, s1 = s0_new, s1_new
            hidden_states = self.rmsnorm(
                (0.5 * (s0 + s1)).to(orig_dtype), residual=None, prenorm=False, residual_in_fp32=True
            )
        else:
            orig_dtype = hidden_states.dtype
            x0_fp32 = hidden_states.float() if self.use_resid_x0 else None
            n_layers = len(self.layers)
            half_layers = n_layers // 2
            saved_skips: list[torch.Tensor] = []
            residual = hidden_states.float() * 0.0
            for idx, layer in enumerate(self.layers):
                if self.use_resid_x0 and idx > 0:
                    rl = self.resid_lambdas[idx]
                    xl = self.x0_lambdas[idx]
                    residual = rl * residual + xl * x0_fp32
                    hidden_states = (rl * hidden_states.float()).to(orig_dtype)
                if self.use_unet_skips:
                    if idx < half_layers:
                        saved_skips.append(residual + hidden_states.float())
                    elif idx >= n_layers - half_layers:
                        skip_idx = n_layers - 1 - idx
                        residual = residual + self.unet_skip_weights[idx - (n_layers - half_layers)] * saved_skips[skip_idx]
                out = layer.step(hidden_states, inference_params, residual=residual, v0=v0)
                if len(out) == 3:
                    hidden_states, residual, v0 = out
                else:
                    hidden_states, residual = out
            hidden_states = self.rmsnorm(
                hidden_states, residual=residual, prenorm=False, residual_in_fp32=True
            )

        inference_params.seqlen_offset += 1
        return hidden_states
