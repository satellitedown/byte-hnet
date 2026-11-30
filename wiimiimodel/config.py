"""Configuration dataclasses for H-Net (arXiv:2507.07955 + From Tokens to Bytes)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class AttnConfig:
    num_heads: list[int] = field(default_factory=list)
    rotary_emb_dim: list[int] = field(default_factory=list)
    window_size: list[int] = field(default_factory=list)  # -1 for global causal attention
    rotary_base: float = 10000.0
    gated_attn: str = "none"  # "none" | "head" | "element" (Qwen NeurIPS 2025 arXiv:2505.06708)
    num_kv_heads: list[int] = field(default_factory=list)  # empty or 0 = MHA; >0 = GQA KV heads
    qk_scale: bool = False  # Learnable per-head QK-Norm attention logit scale (init 1.2)


@dataclass
class SSMConfig:
    d_conv: int = 4
    expand: int = 2
    d_state: int | list[int] = 64
    headdim: int = 64
    chunk_size: int = 64
    ngroups: int = 1


@dataclass
class HNetConfig:
    arch_layout: list[Any] = field(default_factory=list)
    d_model: list[int] = field(default_factory=list)
    d_intermediate: list[int] = field(default_factory=list)
    vocab_size: int = 256
    ssm_cfg: SSMConfig = field(default_factory=SSMConfig)
    attn_cfg: AttnConfig = field(default_factory=AttnConfig)
    tie_embeddings: bool = False
    target_ratios: list[float] = field(default_factory=lambda: [3.0, 2.5])
    ratio_loss_weight: float = 0.03
    lr_multipliers: list[float] = field(default_factory=lambda: [2.5, 1.5, 1.0])
    initializer_range: float = 0.02
    fp8_main: bool = False             # Legacy dynamic FP8 Linear layers in Main Stage
    mxfp8_main: bool = False           # Blackwell native single-pass dual-quant MXFP8 Linear in Main Stage
    mxfp8_all: bool = False            # Blackwell native MXFP8 Linear across all eligible stages (Stage 1 + Main)
    nvfp4_main: bool = False           # Blackwell native pretraining-grade NVFP4 (2D-W + RHT + SR) in Main Stage
    nvfp4_all: bool = False            # Blackwell native NVFP4 across all eligible stages (Stage 1 + Main)
    attn_res_block_size: int = 0       # 0=off, >0=Block AttnRes (S layers/block), -1=Full AttnRes (arXiv:2603.15031)
    value_residual: bool = False       # ResFormer value residual from layer 0 in Main Stage
    mlp_type: str = "swiglu"           # "swiglu" | "relu2" | "relu2glu"
    # Wave-3/4 Modded-NanoGPT / DeepSeek / Engram / mHC architecture options (all backwards-compatible defaults)
    resid_x0_lambdas: bool = False     # Per-layer learnable residual + x0-anchoring scalars in Main Stage
    unet_skips: bool = False           # U-Net long skip connections across Main Stage (0..L/2-1 -> L-1..L/2)
    mhc_streams: int = 1               # 1=off; 2=DeepSeek Jan 2026 2-stream Birkhoff doubly-stochastic mHC in Main
    zero_init_lm_head: bool = False    # Zero-initialize lm_head weights (uniform initial entropy)
    zero_init_proj: bool = False       # Zero-initialize Main Transformer residual output projections
    lm_head_bias: bool = False         # Learnable byte-unigram bias on lm_head (can init to log byte prior)
    smear_gate: bool = False           # Causal 1-byte input smear gate right after embeddings
    ngram_vocab_size: int = 0          # >0 enables causal 2..ngram_order-byte Engram/BLT hash embeddings
    ngram_dim: int = 64                # Embedding dim of hash n-gram tables (projected to d_model[0])
    ngram_order: int = 3               # Max n-gram length (3 = 2+3-byte, 4 = 2+3+4-byte)
    mtp_bytes: int = 1                 # >1 enables DeepSeek-V3 Multi-Byte Prediction auxiliary training heads
    mtp_weight: float = 0.25           # Auxiliary loss weight for MTP heads (dropped at inference)

    @property
    def num_stages(self) -> int:
        return len(self.d_model) - 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HNetConfig:
        d = dict(data)
        if isinstance(d.get("attn_cfg"), dict):
            d["attn_cfg"] = AttnConfig(**d["attn_cfg"])
        if isinstance(d.get("ssm_cfg"), dict):
            d["ssm_cfg"] = SSMConfig(**d["ssm_cfg"])
        return cls(**d)

    @classmethod
    def from_json(cls, path: str | Path) -> HNetConfig:
        return cls.from_dict(json.loads(Path(path).read_text()))


def get_stage_cfg(cfg: AttnConfig | SSMConfig, stage_idx: int) -> dict[str, Any]:
    """Extract per-stage scalar values from a config dataclass."""
    out: dict[str, Any] = {}
    for k, v in asdict(cfg).items():
        if isinstance(v, list):
            if len(v) > stage_idx:
                out[k] = v[stage_idx]
            else:
                out[k] = 0
        else:
            out[k] = v
    return out
