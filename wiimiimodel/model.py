"""Recursive H-Net and HNetForCausalLM (arXiv:2507.07955 + From Tokens to Bytes).

Preserves every architectural invariant from the paper:
- Recursive Encoder -> Routing -> Chunk -> MainNetwork -> DeChunk -> STE+Residual -> Decoder
- Post-network RMSNorm Balance (inside every Isotropic component)
- FP32 zero-initialized residual projection (Separation of Two Streams)
- Trainable pad_dimension expansion / slice contraction across stage widths
- Depth-scaled weight initialization + identity-initialized cosine similarity routers
- Per-stage LR modulation tags (lambda^s)
- Full autoregressive step() matching forward() bit-for-bit
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union

import torch
import torch.nn as nn

from .config import HNetConfig
from .modules.dc import (
    ChunkLayer,
    DeChunkLayer,
    DeChunkState,
    RoutingModule,
    RoutingModuleOutput,
    RoutingModuleState,
    load_balancing_loss,
)
from .modules.isotropic import Isotropic, IsotropicInferenceParams
from .modules.rmsnorm import RMSNorm


def ste_func(x: torch.Tensor) -> torch.Tensor:
    """Compile-friendly Straight-Through Estimator: forward=1, backward=identity."""
    return 1.0 + (x - x.detach())


@dataclass
class HNetState:
    encoder_state: Optional[IsotropicInferenceParams] = None
    routing_module_state: Optional[RoutingModuleState] = None
    main_network_state: Optional[Union["HNetState", IsotropicInferenceParams]] = None
    dechunk_state: Optional[DeChunkState] = None
    decoder_state: Optional[IsotropicInferenceParams] = None
    prev_embed: Optional[torch.Tensor] = None
    prev_bytes: Optional[torch.Tensor] = None


@dataclass
class CausalLMOutput:
    logits: torch.Tensor
    bpred_output: list[RoutingModuleOutput]
    inference_params: Optional[HNetState] = None
    last_hidden: Optional[torch.Tensor] = None


class HNet(nn.Module):
    def __init__(
        self,
        config: HNetConfig,
        stage_idx: int = 0,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.config = config
        self.stage_idx = stage_idx
        self.d_model = config.d_model[stage_idx]

        arch_layout = config.arch_layout
        for _ in range(stage_idx):
            arch_layout = arch_layout[1]

        assert isinstance(arch_layout, list), f"Invalid arch_layout at stage {stage_idx}: {arch_layout}"
        if len(arch_layout) == 3:
            sub_names = ["encoder", "main_network", "decoder"]
            self.is_innermost = False
        elif len(arch_layout) == 1:
            sub_names = ["main_network"]
            self.is_innermost = True
        else:
            raise ValueError(f"Unsupported arch_layout length {len(arch_layout)}: {arch_layout}")

        for name in sub_names:
            if self.is_innermost or name in ("encoder", "decoder"):
                pos_idx = 0 if (self.is_innermost or name == "encoder") else 2
                sub = Isotropic(
                    config=config,
                    pos_idx=pos_idx,
                    stage_idx=stage_idx,
                    **factory_kwargs,
                )
            else:
                sub = HNet(
                    config=config,
                    stage_idx=stage_idx + 1,
                    **factory_kwargs,
                )
            self.add_module(name, sub)

        if not self.is_innermost:
            self.routing_module = RoutingModule(self.d_model, **factory_kwargs)
            self.chunk_layer = ChunkLayer()
            self.dechunk_layer = DeChunkLayer(self.d_model)

            # Separation of Two Streams: FP32 zero-initialized residual projection
            self.residual_proj = nn.Linear(
                self.d_model, self.d_model, device=device, dtype=torch.float32
            )
            nn.init.zeros_(self.residual_proj.weight)
            nn.init.zeros_(self.residual_proj.bias)
            self.residual_proj.weight._no_reinit = True
            self._combine_fn = self._combine_streams_impl

        if stage_idx > 0 and self.d_model > config.d_model[stage_idx - 1]:
            self.pad_dimension = nn.Parameter(
                torch.zeros(self.d_model - config.d_model[stage_idx - 1], **factory_kwargs)
            )
        else:
            self.register_parameter("pad_dimension", None)

    def _combine_streams_impl(
        self,
        dechunked: torch.Tensor,
        selected_probs: torch.Tensor,
        enc_out: torch.Tensor,
    ) -> torch.Tensor:
        residual = self.residual_proj(enc_out.float())
        return (dechunked.float() * ste_func(selected_probs.float()) + residual).to(enc_out.dtype)

    def _init_weights(self, initializer_range: float = 0.02, parent_residuals: int = 0) -> None:
        n_residuals = parent_residuals
        if self.is_innermost:
            n_residuals += self.main_network.height
            self._init_isotropic(
                self.main_network,
                initializer_range,
                n_residuals,
                zero_init_proj=bool(getattr(self.config, "zero_init_proj", False)),
            )
        else:
            n_residuals += self.encoder.height + self.decoder.height
            self._init_isotropic(self.encoder, initializer_range, n_residuals)
            self._init_isotropic(self.decoder, initializer_range, n_residuals)
            self.main_network._init_weights(initializer_range, n_residuals)

    @staticmethod
    def _init_isotropic(
        module: nn.Module,
        initializer_range: float,
        n_residuals: int,
        zero_init_proj: bool = False,
    ) -> None:
        scaled_std = initializer_range / (max(n_residuals, 1) ** 0.5)
        for name, m in module.named_modules():
            if isinstance(m, nn.Linear) and not getattr(m.weight, "_no_reinit", False):
                if "out_proj" in name or "fc2" in name:
                    if zero_init_proj:
                        nn.init.zeros_(m.weight)
                    else:
                        nn.init.normal_(m.weight, mean=0.0, std=scaled_std)
                else:
                    nn.init.normal_(m.weight, mean=0.0, std=initializer_range)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def tag_stage_idx(self) -> None:
        """Tag every parameter with its owning hierarchy stage index for LR modulation."""
        for p in self.parameters():
            p._stage_idx = self.stage_idx
        if not self.is_innermost:
            self.main_network.tag_stage_idx()

    def allocate_inference_cache(self, batch_size: int, max_seqlen: int, dtype=None) -> HNetState:
        if self.is_innermost:
            return HNetState(
                main_network_state=self.main_network.allocate_inference_cache(
                    batch_size, max_seqlen, dtype=dtype
                )
            )
        device = self.residual_proj.weight.device
        return HNetState(
            encoder_state=self.encoder.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype),
            routing_module_state=self.routing_module.allocate_inference_cache(
                batch_size, max_seqlen, device, dtype=dtype
            ),
            main_network_state=self.main_network.allocate_inference_cache(
                batch_size, max_seqlen, dtype=dtype
            ),
            dechunk_state=self.dechunk_layer.allocate_inference_cache(
                batch_size, max_seqlen, device, dtype=dtype
            ),
            decoder_state=self.decoder.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: Optional[int] = None,
        mask: Optional[torch.Tensor] = None,
        inference_params: Optional[HNetState] = None,
        segment_len: int = 0,
    ) -> tuple[torch.Tensor, list[RoutingModuleOutput]]:
        if inference_params is None:
            state = HNetState()
        else:
            state = inference_params
            assert mask is not None, "Unpacked mask required when inference_params is provided"

        D_in = hidden_states.shape[-1]
        if self.pad_dimension is not None:
            pad_vec = self.pad_dimension.to(hidden_states.dtype).expand(*hidden_states.shape[:-1], -1)
            hidden_states = torch.cat((hidden_states, pad_vec), dim=-1)

        if self.is_innermost:
            hidden_states = self.main_network(
                hidden_states,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                mask=mask,
                inference_params=state.main_network_state,
                segment_len=segment_len,
            )
            return hidden_states[..., :D_in], []

        enc_out = self.encoder(
            hidden_states,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            mask=mask,
            inference_params=state.encoder_state,
            segment_len=segment_len,
        )

        bpred_output = self.routing_module(
            enc_out,
            cu_seqlens=cu_seqlens,
            mask=mask,
            inference_params=state.routing_module_state,
        )

        chunked, next_cu, next_max, next_mask = self.chunk_layer(
            enc_out, bpred_output.boundary_mask, cu_seqlens=cu_seqlens, mask=mask
        )

        main_out, inner_bpreds = self.main_network(
            chunked,
            cu_seqlens=next_cu,
            max_seqlen=next_max,
            mask=next_mask,
            inference_params=state.main_network_state,
            segment_len=0,
        )

        dechunked = self.dechunk_layer(
            main_out,
            bpred_output.boundary_mask,
            bpred_output.boundary_prob,
            next_cu_seqlens=next_cu,
            mask=mask,
            inference_params=state.dechunk_state,
        )

        combined = self._combine_fn(dechunked, bpred_output.selected_probs, enc_out)

        dec_out = self.decoder(
            combined,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            mask=mask,
            inference_params=state.decoder_state,
            segment_len=segment_len,
        )

        return dec_out[..., :D_in], [bpred_output, *inner_bpreds]

    def step(
        self,
        hidden_states: torch.Tensor,
        inference_params: HNetState,
    ) -> tuple[torch.Tensor, list[RoutingModuleOutput]]:
        D_in = hidden_states.shape[-1]
        if self.pad_dimension is not None:
            pad_vec = self.pad_dimension.to(hidden_states.dtype).expand(*hidden_states.shape[:-1], -1)
            hidden_states = torch.cat((hidden_states, pad_vec), dim=-1)

        if self.is_innermost:
            hidden_states = self.main_network.step(
                hidden_states, inference_params.main_network_state
            )
            return hidden_states[..., :D_in], []

        enc_out = self.encoder.step(hidden_states, inference_params.encoder_state)
        residual = self.residual_proj(enc_out.float())

        bpred_output = self.routing_module.step(enc_out, inference_params.routing_module_state)
        chunked = self.chunk_layer.step(enc_out, bpred_output.boundary_mask)

        if chunked.shape[0] > 0:
            main_out, inner_bpreds = self.main_network.step(
                chunked, inference_params.main_network_state
            )
        else:
            main_out = chunked
            inner_bpreds = []

        dechunked = self.dechunk_layer.step(
            main_out,
            bpred_output.boundary_mask,
            bpred_output.boundary_prob,
            inference_params.dechunk_state,
        )

        combined = (
            dechunked.float() * ste_func(bpred_output.selected_probs.float()).unsqueeze(1) + residual
        ).to(enc_out.dtype)

        dec_out = self.decoder.step(combined, inference_params.decoder_state)
        return dec_out[..., :D_in], [bpred_output, *inner_bpreds]


class HNetForCausalLM(nn.Module):
    def __init__(self, config: HNetConfig, device=None, dtype=None) -> None:
        super().__init__()
        self.config = config
        factory_kwargs = {"device": device, "dtype": dtype}
        d_embed = config.d_model[0]

        self.embeddings = nn.Embedding(config.vocab_size, d_embed, **factory_kwargs)
        # Optional Modded-NanoGPT causal 1-byte smear gate
        self.use_smear_gate = bool(getattr(config, "smear_gate", False))
        if self.use_smear_gate:
            self.smear_lambda = nn.Parameter(torch.zeros(d_embed, device=device, dtype=torch.float32))
            self.smear_lambda._no_weight_decay = True
        else:
            self.register_parameter("smear_lambda", None)

        # Optional Meta BLT / DeepSeek Engram causal 2..ngram_order-byte hash embeddings
        self.ngram_vocab_size = int(getattr(config, "ngram_vocab_size", 0))
        self.ngram_order = int(getattr(config, "ngram_order", 3))
        if self.ngram_vocab_size > 0:
            assert (self.ngram_vocab_size & (self.ngram_vocab_size - 1)) == 0, "ngram_vocab_size must be a power of 2"
            assert self.ngram_order in (3, 4), "ngram_order must be 3 (2+3-byte) or 4 (2+3+4-byte)"
            d_ng = int(getattr(config, "ngram_dim", 64))
            n_tables = self.ngram_order - 1
            self.ngram_tables = nn.ModuleList(
                [nn.Embedding(self.ngram_vocab_size, d_ng, **factory_kwargs) for _ in range(n_tables)]
            )
            self.ngram_proj = nn.Linear(d_ng, d_embed, bias=False, **factory_kwargs) if d_ng != d_embed else None
            self.ngram_scale = nn.Parameter(torch.tensor(0.25, device=device, dtype=torch.float32))
            self.ngram_scale._no_weight_decay = True
        else:
            self.ngram_tables = None
            self.ngram_proj = None
            self.register_parameter("ngram_scale", None)

        self.backbone = HNet(config=config, stage_idx=0, **factory_kwargs)
        self.lm_head = nn.Linear(
            d_embed, config.vocab_size, bias=bool(getattr(config, "lm_head_bias", False)), **factory_kwargs
        )
        if config.tie_embeddings:
            self.lm_head.weight = self.embeddings.weight

        # Optional DeepSeek-V3 Multi-Byte Prediction auxiliary training heads (dropped at inference!)
        self.mtp_bytes = int(getattr(config, "mtp_bytes", 1))
        if self.mtp_bytes > 1:
            self.mtp_heads = nn.ModuleList(
                [
                    nn.Sequential(
                        RMSNorm(d_embed, eps=1e-5, **factory_kwargs),
                        nn.Linear(d_embed, d_embed, bias=False, **factory_kwargs),
                        nn.SiLU(),
                        nn.Linear(d_embed, config.vocab_size, bias=False, **factory_kwargs),
                    )
                    for _ in range(self.mtp_bytes - 1)
                ]
            )
        else:
            self.mtp_heads = None

        self.init_weights(config.initializer_range)
        self.tag_stage_indices()

    def init_weights(self, initializer_range: float = 0.02) -> None:
        if getattr(self.config, "zero_init_lm_head", False) and not self.config.tie_embeddings:
            nn.init.zeros_(self.lm_head.weight)
        else:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=initializer_range)
        if self.lm_head.bias is not None:
            nn.init.zeros_(self.lm_head.bias)
        nn.init.normal_(self.embeddings.weight, mean=0.0, std=1.0)
        if self.ngram_tables is not None:
            for tbl in self.ngram_tables:
                nn.init.normal_(tbl.weight, mean=0.0, std=0.05)
            if self.ngram_proj is not None:
                nn.init.normal_(self.ngram_proj.weight, mean=0.0, std=initializer_range)
        if self.mtp_heads is not None:
            for head in self.mtp_heads:
                nn.init.normal_(head[1].weight, mean=0.0, std=initializer_range)
                nn.init.zeros_(head[3].weight)
        self.backbone._init_weights(initializer_range)

    def tag_stage_indices(self) -> None:
        for p in self.embeddings.parameters():
            p._stage_idx = 0
        for p in self.lm_head.parameters():
            p._stage_idx = 0
        if self.smear_lambda is not None:
            self.smear_lambda._stage_idx = 0
        if self.ngram_tables is not None:
            for p in self.ngram_tables.parameters():
                p._stage_idx = 0
            if self.ngram_proj is not None:
                for p in self.ngram_proj.parameters():
                    p._stage_idx = 0
            self.ngram_scale._stage_idx = 0
        if self.mtp_heads is not None:
            for p in self.mtp_heads.parameters():
                p._stage_idx = 0
        self.backbone.tag_stage_idx()

    def _embed_packed(self, input_ids: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
        h = self.embeddings(input_ids)
        if not self.use_smear_gate and self.ngram_tables is None:
            return h
        T = input_ids.shape[0]
        dev = input_ids.device
        starts = cu_seqlens[:-1].long()
        is_s0 = torch.zeros(T, device=dev, dtype=torch.bool)
        is_s0[starts] = True
        valid1 = ~is_s0
        if self.use_smear_gate:
            prev = torch.roll(h, 1, dims=0) * valid1.unsqueeze(-1).to(h.dtype)
            h = h + self.smear_lambda.to(h.dtype) * prev
        if self.ngram_tables is not None:
            is_s1 = torch.zeros(T, device=dev, dtype=torch.bool)
            starts1 = starts + 1
            is_s1[starts1[starts1 < T]] = True
            valid2 = valid1 & (~is_s1)
            b0 = input_ids.long()
            b1 = torch.roll(b0, 1, dims=0)
            b2 = torch.roll(b0, 2, dims=0)
            mask_v = self.ngram_vocab_size - 1
            h2 = ((b1 * 257 + b0 + 1) * 2654435761) & mask_v
            h3 = (((b2 * 257 + b1) * 257 + b0 + 1) * 2246822519) & mask_v
            ng = (
                self.ngram_tables[0](h2) * valid1.unsqueeze(-1).to(h.dtype)
                + self.ngram_tables[1](h3) * valid2.unsqueeze(-1).to(h.dtype)
            )
            if self.ngram_order >= 4:
                is_s2 = torch.zeros(T, device=dev, dtype=torch.bool)
                starts2 = starts + 2
                is_s2[starts2[starts2 < T]] = True
                valid3 = valid2 & (~is_s2)
                b3 = torch.roll(b0, 3, dims=0)
                h4 = ((((b3 * 257 + b2) * 257 + b1) * 257 + b0 + 1) * 3266489917) & mask_v
                ng = ng + self.ngram_tables[2](h4) * valid3.unsqueeze(-1).to(h.dtype)
            if self.ngram_proj is not None:
                ng = self.ngram_proj(ng)
            h = h + self.ngram_scale.to(h.dtype) * ng
        return h

    def _embed_unpacked(
        self, input_ids: torch.Tensor, inference_params: Optional[HNetState] = None
    ) -> torch.Tensor:
        e = self.embeddings(input_ids)  # (B, L, D)
        h = e
        B, L, _ = e.shape
        if self.use_smear_gate:
            prev = torch.zeros_like(e)
            if L > 1:
                prev[:, 1:] = e[:, :-1]
            h = h + self.smear_lambda.to(h.dtype) * prev
            if inference_params is not None:
                inference_params.prev_embed = e[:, -1:, :].detach().clone()
        if self.ngram_tables is not None:
            b0 = input_ids.long()
            b1 = torch.zeros_like(b0)
            b2 = torch.zeros_like(b0)
            if L > 1:
                b1[:, 1:] = b0[:, :-1]
            if L > 2:
                b2[:, 2:] = b0[:, :-2]
            pos = torch.arange(L, device=input_ids.device).unsqueeze(0)
            valid1 = (pos >= 1).unsqueeze(-1).to(h.dtype)
            valid2 = (pos >= 2).unsqueeze(-1).to(h.dtype)
            mask_v = self.ngram_vocab_size - 1
            h2 = ((b1 * 257 + b0 + 1) * 2654435761) & mask_v
            h3 = (((b2 * 257 + b1) * 257 + b0 + 1) * 2246822519) & mask_v
            ng = self.ngram_tables[0](h2) * valid1 + self.ngram_tables[1](h3) * valid2
            if self.ngram_order >= 4:
                b3 = torch.zeros_like(b0)
                if L > 3:
                    b3[:, 3:] = b0[:, :-3]
                valid3 = (pos >= 3).unsqueeze(-1).to(h.dtype)
                h4 = ((((b3 * 257 + b2) * 257 + b1) * 257 + b0 + 1) * 3266489917) & mask_v
                ng = ng + self.ngram_tables[2](h4) * valid3
            if self.ngram_proj is not None:
                ng = self.ngram_proj(ng)
            h = h + self.ngram_scale.to(h.dtype) * ng
            if inference_params is not None:
                hist_len = self.ngram_order - 1
                pb = torch.full((B, hist_len), -1, device=input_ids.device, dtype=torch.long)
                take = min(L, hist_len)
                if take > 0:
                    pb[:, hist_len - take :] = b0[:, -take:]
                inference_params.prev_bytes = pb
        return h

    def _embed_step(self, input_ids: torch.Tensor, inference_params: HNetState) -> torch.Tensor:
        e = self.embeddings(input_ids)  # (B, 1, D)
        h = e
        B = input_ids.shape[0]
        if self.use_smear_gate:
            if inference_params.prev_embed is not None:
                h = h + self.smear_lambda.to(h.dtype) * inference_params.prev_embed
            inference_params.prev_embed = e.detach().clone()
        if self.ngram_tables is not None:
            hist_len = self.ngram_order - 1
            if inference_params.prev_bytes is None:
                inference_params.prev_bytes = torch.full((B, hist_len), -1, device=input_ids.device, dtype=torch.long)
            pb = inference_params.prev_bytes
            b0 = input_ids[:, 0].long()
            b1 = pb[:, -1].clamp(min=0)
            b2 = pb[:, -2].clamp(min=0)
            valid1 = (pb[:, -1] >= 0).view(B, 1, 1).to(h.dtype)
            valid2 = (pb[:, -2] >= 0).view(B, 1, 1).to(h.dtype)
            mask_v = self.ngram_vocab_size - 1
            h2 = (((b1 * 257 + b0 + 1) * 2654435761) & mask_v).unsqueeze(1)
            h3 = ((((b2 * 257 + b1) * 257 + b0 + 1) * 2246822519) & mask_v).unsqueeze(1)
            ng = self.ngram_tables[0](h2) * valid1 + self.ngram_tables[1](h3) * valid2
            if self.ngram_order >= 4:
                b3 = pb[:, -3].clamp(min=0)
                valid3 = (pb[:, -3] >= 0).view(B, 1, 1).to(h.dtype)
                h4 = (((((b3 * 257 + b2) * 257 + b1) * 257 + b0 + 1) * 3266489917) & mask_v).unsqueeze(1)
                ng = ng + self.ngram_tables[2](h4) * valid3
            if self.ngram_proj is not None:
                ng = self.ngram_proj(ng)
            h = h + self.ngram_scale.to(h.dtype) * ng
            new_pb = torch.cat((pb[:, 1:], b0.unsqueeze(1)), dim=1)
            inference_params.prev_bytes = new_pb
        return h

    def compute_mtp_loss(
        self,
        last_hidden: torch.Tensor,
        targets: torch.Tensor,
        ce_fn=None,
    ) -> torch.Tensor:
        """Compute strictly document-isolated Multi-Byte Prediction auxiliary CE loss for offsets +2..+K."""
        if self.mtp_heads is None or last_hidden is None:
            return targets.new_zeros((), dtype=torch.float32)
        if ce_fn is None:
            ce_fn = lambda lg, tgt: torch.nn.functional.cross_entropy(lg.float(), tgt, ignore_index=-100)
        valid_k = targets != -100
        losses = []
        for idx, head in enumerate(self.mtp_heads):
            k = idx + 1
            # Position t predicts targets[t + k] iff targets[t..t+k] all stay inside the same document!
            valid_k = valid_k[:-1] & (targets[k:] != -100)
            tgt_k = torch.where(valid_k, targets[k:], -100)
            lg_k = head(last_hidden[:-k])
            losses.append(ce_fn(lg_k, tgt_k))
        return torch.stack(losses).mean()

    def count_parameters(self) -> dict[str, int]:
        by_stage: dict[str, int] = {}
        total = 0
        for p in self.parameters():
            n = p.numel()
            total += n
            k = f"stage_{getattr(p, '_stage_idx', 0)}"
            by_stage[k] = by_stage.get(k, 0) + n
        by_stage["total"] = total
        return by_stage

    def allocate_inference_cache(self, batch_size: int, max_seqlen: int, dtype=None) -> HNetState:
        return self.backbone.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype)

    def forward(
        self,
        input_ids: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        inference_params: Optional[HNetState] = None,
        num_last_tokens: int = 0,
        segment_len: int = 0,
    ) -> CausalLMOutput:
        """
        Two calling modes:
        1. Packed 1D mode: input_ids (T,) with explicit cu_seqlens (num_docs+1,) int32
           (ideal for packed multi-document training with exact doc isolation!)
        2. Batched 2D mode: input_ids (B, L)
           - If mask is None: converts to packed mode with cu_seqlens = [0, L, 2L, ..., B*L]
           - If mask is provided (e.g., prefill inference): runs unpacked mode
        """
        if input_ids.dim() == 1:
            assert cu_seqlens is not None, "1D packed input_ids requires cu_seqlens"
            hidden_states = self._embed_packed(input_ids, cu_seqlens)  # (T, D)
            # Avoid CPU-GPU sync when caller passes fixed segment_len upper bound on Stage 0!
            max_seqlen = segment_len if segment_len > 0 else int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())
            hidden_states, bpred_output = self.backbone(
                hidden_states,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                mask=None,
                inference_params=None,
                segment_len=segment_len,
            )
            if num_last_tokens > 0:
                hidden_states = hidden_states[-num_last_tokens:]
            logits = self.lm_head(hidden_states)
            last_h = hidden_states if (self.training and self.mtp_heads is not None) else None
            return CausalLMOutput(
                logits=logits, bpred_output=bpred_output, inference_params=None, last_hidden=last_h
            )

        # 2D (B, L)
        B, L = input_ids.shape
        if mask is None:
            assert inference_params is None, "inference_params requires mask"
            if cu_seqlens is None:
                cu_seqlens = torch.arange(B + 1, device=input_ids.device, dtype=torch.int32) * L
                max_seqlen = L
            else:
                max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())
            hidden_flat = self._embed_packed(input_ids.reshape(B * L), cu_seqlens)
            hidden_flat, bpred_output = self.backbone(
                hidden_flat,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                mask=None,
                inference_params=None,
            )
            hidden_states = hidden_flat.view(B, L, -1)
        else:
            hidden_states = self._embed_unpacked(input_ids, inference_params=inference_params)
            hidden_states, bpred_output = self.backbone(
                hidden_states,
                cu_seqlens=None,
                max_seqlen=None,
                mask=mask,
                inference_params=inference_params,
            )

        if num_last_tokens > 0:
            hidden_states = hidden_states[:, -num_last_tokens:]
        logits = self.lm_head(hidden_states)
        last_h = hidden_states if (self.training and self.mtp_heads is not None) else None
        return CausalLMOutput(
            logits=logits,
            bpred_output=bpred_output,
            inference_params=inference_params,
            last_hidden=last_h,
        )

    def step(self, input_ids: torch.Tensor, inference_params: HNetState) -> CausalLMOutput:
        assert input_ids.shape[0] == 1, "HNetForCausalLM.step currently supports batch_size=1"
        hidden_states = self._embed_step(input_ids, inference_params)
        hidden_states, bpred_output = self.backbone.step(hidden_states, inference_params)
        logits = self.lm_head(hidden_states)
        return CausalLMOutput(
            logits=logits, bpred_output=bpred_output, inference_params=inference_params
        )

    def compute_ratio_loss(
        self,
        bpred_outputs: list[RoutingModuleOutput],
        target_ratios: Optional[list[float]] = None,
    ) -> tuple[torch.Tensor, list[float]]:
        """Compute total ratio loss and actual compression ratios (1 / F) per stage."""
        ratios = target_ratios if target_ratios is not None else self.config.target_ratios
        assert len(bpred_outputs) == len(ratios)
        total_loss = torch.zeros((), device=bpred_outputs[0].boundary_prob.device, dtype=torch.float32)
        actual_ratios: list[float] = []
        for out, target_n in zip(bpred_outputs, ratios):
            total_loss = total_loss + load_balancing_loss(out, target_n)
            frac = float(out.boundary_mask.float().mean().item())
            actual_ratios.append(1.0 / max(frac, 1e-6))
        return total_loss, actual_ratios
