"""Pre-norm Block (m, M, t, T) matching H-Net paper Section 2 & 3."""

from __future__ import annotations

from functools import partial
from typing import Optional

import torch
import torch.nn as nn

from .attention import CausalMHA
from .mamba2 import Mamba2Layer
from .mlp import ReLU2MLP, SwiGLU
from .rmsnorm import RMSNorm


def create_block(
    arch: str,
    d_model: int,
    d_intermediate: int | None = None,
    ssm_cfg: dict | None = None,
    attn_cfg: dict | None = None,
    norm_epsilon: float = 1e-5,
    layer_idx: int | None = None,
    residual_in_fp32: bool = True,
    linear_cls: type[nn.Linear] = nn.Linear,
    mlp_type: str = "swiglu",
    value_residual_mode: str = "none",
    device=None,
    dtype=None,
) -> "Block":
    ssm_cfg = ssm_cfg or {}
    attn_cfg = attn_cfg or {}
    factory_kwargs = {"device": device, "dtype": dtype}

    if arch in ("t", "T"):
        mixer_cls = partial(
            CausalMHA,
            **attn_cfg,
            value_residual_mode=value_residual_mode,
            layer_idx=layer_idx,
            linear_cls=linear_cls,
            **factory_kwargs,
        )
    elif arch in ("m", "M"):
        mixer_cls = partial(
            Mamba2Layer,
            **ssm_cfg,
            layer_idx=layer_idx,
            linear_cls=linear_cls,
            **factory_kwargs,
        )
    else:
        raise ValueError(f"Unsupported block arch code: {arch}")

    if arch in ("T", "M"):
        if mlp_type == "relu2":
            mlp_cls = partial(
                ReLU2MLP,
                d_intermediate=d_intermediate,
                linear_cls=linear_cls,
                **factory_kwargs,
            )
        else:
            mlp_cls = partial(
                SwiGLU,
                d_intermediate=d_intermediate,
                linear_cls=linear_cls,
                act=mlp_type,
                **factory_kwargs,
            )
    elif arch in ("t", "m"):
        mlp_cls = None
    else:
        raise ValueError(f"Unsupported block arch code: {arch}")

    norm_cls = partial(RMSNorm, eps=norm_epsilon, **factory_kwargs)
    return Block(
        d_model=d_model,
        mixer_cls=mixer_cls,
        mlp_cls=mlp_cls,
        norm_cls=norm_cls,
        residual_in_fp32=residual_in_fp32,
    )


class Block(nn.Module):
    def __init__(
        self,
        d_model: int,
        mixer_cls,
        mlp_cls=None,
        norm_cls=RMSNorm,
        residual_in_fp32: bool = True,
    ) -> None:
        super().__init__()
        self.residual_in_fp32 = residual_in_fp32
        self.norm1 = norm_cls(d_model)
        self.mixer = mixer_cls(d_model)
        self.returns_v0 = getattr(self.mixer, "value_residual_mode", "none") == "produce"
        self.consumes_v0 = getattr(self.mixer, "value_residual_mode", "none") == "consume"
        if mlp_cls is not None:
            self.norm2 = norm_cls(d_model)
            self.mlp = mlp_cls(d_model)
        else:
            self.norm2 = None
            self.mlp = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        inference_params=None,
        mixer_kwargs: dict | None = None,
    ):
        hidden_states, residual = self.norm1(
            hidden_states,
            residual=residual,
            prenorm=True,
            residual_in_fp32=self.residual_in_fp32,
        )
        mixer_out = self.mixer(
            hidden_states,
            inference_params=inference_params,
            **(mixer_kwargs or {}),
        )
        if self.returns_v0:
            hidden_states, v0 = mixer_out
        else:
            hidden_states = mixer_out
            v0 = None

        if self.mlp is not None:
            hidden_states, residual = self.norm2(
                hidden_states,
                residual=residual,
                prenorm=True,
                residual_in_fp32=self.residual_in_fp32,
            )
            hidden_states = self.mlp(hidden_states)

        if self.returns_v0:
            return hidden_states, residual, v0
        return hidden_states, residual

    def allocate_inference_cache(self, batch_size: int, max_seqlen: int, dtype=None):
        return self.mixer.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype)

    def step(
        self,
        hidden_states: torch.Tensor,
        inference_params,
        residual: Optional[torch.Tensor] = None,
        v0: Optional[torch.Tensor] = None,
    ):
        hidden_states, residual = self.norm1(
            hidden_states,
            residual=residual,
            prenorm=True,
            residual_in_fp32=self.residual_in_fp32,
        )
        if self.consumes_v0:
            mixer_out = self.mixer.step(hidden_states, inference_params, v0=v0)
        else:
            mixer_out = self.mixer.step(hidden_states, inference_params)

        if self.returns_v0:
            hidden_states, v0_out = mixer_out
        else:
            hidden_states = mixer_out
            v0_out = None

        if self.mlp is not None:
            hidden_states, residual = self.norm2(
                hidden_states,
                residual=residual,
                prenorm=True,
                residual_in_fp32=self.residual_in_fp32,
            )
            hidden_states = self.mlp(hidden_states)

        if self.returns_v0:
            return hidden_states, residual, v0_out
        return hidden_states, residual
