"""Rigorous, reproducible hill-climbing benchmark harness for WiiMii H-Net.

Evaluates every experiment on identical deterministic data & held-out validation
(32 val batches = 2.1M bytes), recording:
  - val_bpb at fixed wall-clock budget (North Star: combines speed + sample efficiency)
  - val_bpb_mid at fixed byte budget (isolates pure sample efficiency)
  - steady-state bytes/sec (early vs late half to catch dynamo recompile fallbacks)
  - dynamo compile & recompile counts
  - Stage 0 x Stage 1 compression ratios & peak VRAM
All results append to runs/hillclimb/experiments.jsonl.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch._dynamo
import torch.nn.functional as F

from wiimiimodel.config import HNetConfig
from wiimiimodel.data import AsyncBatchPrefetcher, MemmapBytePretrainDataset
from wiimiimodel.model import HNetForCausalLM
from wiimiimodel.optim import build_hnet_optimizer, set_optimizer_lr_scale
from wiimiimodel.train_utils import compile_hnet_blocks, configure_cuda_fast_math

LN2 = math.log(2.0)


@torch.inference_mode()
def eval_val(
    model: HNetForCausalLM,
    val_ds: MemmapBytePretrainDataset,
    batch_size: int,
    num_batches: int = 32,
    device: str = "cuda",
) -> tuple[float, list[float]]:
    model.eval()
    tot_nll = 0.0
    tot_n = 0
    ratios_sum: list[float] | None = None
    for i in range(num_batches):
        x, y, cu = val_ds.sample_batch(
            batch_size,
            device=device,
            deterministic_offset=i * batch_size * (val_ds.seq_len + 1),
        )
        out = model(x, cu_seqlens=cu)
        tot_nll += float(F.cross_entropy(out.logits.float(), y, ignore_index=-100, reduction="sum").item())
        tot_n += int((y != -100).sum().item())
        _, r = model.compute_ratio_loss(out.bpred_output)
        if ratios_sum is None:
            ratios_sum = [0.0] * len(r)
        for s, rv in enumerate(r):
            ratios_sum[s] += rv
    model.train()
    bpb = (tot_nll / max(tot_n, 1)) / LN2
    avg_r = [rv / num_batches for rv in (ratios_sum or [])]
    return bpb, avg_r


def main() -> None:
    parser = argparse.ArgumentParser(description="Hill-climb benchmark harness")
    parser.add_argument("--name", type=str, required=True, help="Experiment label")
    parser.add_argument("--notes", type=str, default="")
    parser.add_argument("--config", type=Path, default=Path("configs/hnet_2stage_85m.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/pretrain"))
    parser.add_argument("--log-file", type=Path, default=Path("runs/hillclimb/experiments.jsonl"))
    parser.add_argument("--budget-sec", type=float, default=90.0)
    parser.add_argument("--mid-bytes-mb", type=float, default=25.0, help="Evaluate sample-efficiency BPB at this MB mark")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--muon-lr", type=float, default=0.008)
    parser.add_argument("--adam-lr", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--ratio-loss-weight", type=float, default=None)
    parser.add_argument("--target-ratios", type=str, default=None, help="Comma-separated e.g. 4.0,2.0")
    parser.add_argument("--lr-multipliers", type=str, default=None, help="Comma-separated e.g. 2.5,1.5,1.0")
    parser.add_argument("--window-sizes", type=str, default=None, help="Comma-separated e.g. -1,-1,-1")
    parser.add_argument("--num-kv-heads", type=str, default=None, help="Comma-separated GQA KV heads e.g. 0,6,2")
    parser.add_argument("--rotary-emb-dims", type=str, default=None, help="Comma-separated RoPE dims e.g. 0,64,32")
    parser.add_argument("--d-intermediate", type=str, default=None, help="Comma-separated MLP d_intermediate e.g. 0,1408,2688")
    parser.add_argument("--arch-layout", type=str, default=None, help='JSON arch_layout e.g. \'["m2", ["T1m2M2", ["T13"], "M2m2T1"], "m2"]\'')
    parser.add_argument("--qk-scale", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--mhc-streams", type=int, default=None)
    parser.add_argument("--lm-head-bias-prior", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--d-states", type=str, default=None, help="Comma-separated SSM d_state per stage e.g. 32,64,64")
    parser.add_argument("--fp8-main", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--mxfp8-main", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--mxfp8-all", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--mxfp8-bf16-cooldown", action=argparse.BooleanOptionalAction, default=False, help="Switch MXFP8 layers to exact BF16 during cooldown (NVIDIA MXFP8 recipe)")
    parser.add_argument("--nvfp4-main", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--nvfp4-all", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--nvfp4-bf16-cooldown", action=argparse.BooleanOptionalAction, default=False, help="Switch NVFP4 layers to exact BF16 during cooldown (NVIDIA arXiv:2509.25149)")
    parser.add_argument("--segment-parallel", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--fused-clip", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--async-data", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--ngram-lr-mult", type=float, default=1.0)
    parser.add_argument("--gated-attn", type=str, default=None)
    parser.add_argument("--attn-res-block-size", type=int, default=None)
    parser.add_argument("--value-residual", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--mlp-type", type=str, default=None)
    parser.add_argument("--resid-x0-lambdas", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--unet-skips", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--zero-init-lm-head", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--zero-init-proj", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--smear-gate", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--ngram-vocab-size", type=int, default=None)
    parser.add_argument("--ngram-dim", type=int, default=None)
    parser.add_argument("--ngram-order", type=int, default=None)
    parser.add_argument("--mtp-bytes", type=int, default=None)
    parser.add_argument("--mtp-weight", type=float, default=None)
    parser.add_argument("--ns-steps", type=int, default=5)
    parser.add_argument("--muon-momentum", type=float, default=0.95)
    parser.add_argument("--normuon-beta2", type=float, default=0.95)
    parser.add_argument("--cautious-opt", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--eval-every-sec", type=float, default=0.0, help="Log periodic val_bpb curve every N train seconds")
    parser.add_argument("--momentum-warmup-steps", type=int, default=0)
    parser.add_argument("--cooldown-schedule", type=str, default="cosine", choices=["cosine", "linear", "sqrt"])
    parser.add_argument("--warmup-frac", type=float, default=0.08)
    parser.add_argument("--cooldown-frac", type=float, default=0.22)
    parser.add_argument("--min-lr-frac", type=float, default=0.05)
    parser.add_argument("--progressive-ga-frac", type=float, default=0.0, help="Run ga=1 for first frac of budget, then grad-accum")
    parser.add_argument("--prog-seqlen-frac", type=float, default=0.0, help="Run seq_len//2 (batch*2) for first frac of budget, then seq_len")
    parser.add_argument("--swa-frac", type=float, default=0.0, help="Average FP32 model weights over final frac of budget")
    parser.add_argument("--adam-beta1", type=float, default=0.9)
    parser.add_argument("--embed-lr-mult", type=float, default=1.0)
    parser.add_argument("--head-lr-mult", type=float, default=1.0)
    parser.add_argument("--wd-decay", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--fp32-master", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stochastic-rounding", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--z-loss-weight", type=float, default=0.0)
    parser.add_argument("--logit-softcap", type=float, default=0.0)
    parser.add_argument("--compile-mode", type=str, default="transformer", choices=["none", "transformer", "all"])
    parser.add_argument("--respect-doc-boundaries", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--bos-aligned", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    configure_cuda_fast_math()
    torch._dynamo.reset()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    cfg = HNetConfig.from_json(args.config)
    if args.ratio_loss_weight is not None:
        cfg.ratio_loss_weight = args.ratio_loss_weight
    if args.target_ratios is not None:
        cfg.target_ratios = [float(x) for x in args.target_ratios.split(",")]
    if args.lr_multipliers is not None:
        cfg.lr_multipliers = [float(x) for x in args.lr_multipliers.split(",")]
    if args.window_sizes is not None:
        cfg.attn_cfg.window_size = [int(x) for x in args.window_sizes.split(",")]
    if args.num_kv_heads is not None:
        cfg.attn_cfg.num_kv_heads = [int(x) for x in args.num_kv_heads.split(",")]
    if args.rotary_emb_dims is not None:
        cfg.attn_cfg.rotary_emb_dim = [int(x) for x in args.rotary_emb_dims.split(",")]
    if args.d_intermediate is not None:
        cfg.d_intermediate = [int(x) for x in args.d_intermediate.split(",")]
    if args.arch_layout is not None:
        cfg.arch_layout = json.loads(args.arch_layout)
    if args.qk_scale is not None:
        cfg.attn_cfg.qk_scale = args.qk_scale
    if args.mhc_streams is not None:
        cfg.mhc_streams = args.mhc_streams
    if args.lm_head_bias_prior:
        cfg.lm_head_bias = True
    if args.d_states is not None:
        cfg.ssm_cfg.d_state = [int(x) for x in args.d_states.split(",")]
    if args.fp8_main is not None and hasattr(cfg, "fp8_main"):
        cfg.fp8_main = args.fp8_main
    if args.mxfp8_main is not None and hasattr(cfg, "mxfp8_main"):
        cfg.mxfp8_main = args.mxfp8_main
    if args.mxfp8_all is not None and hasattr(cfg, "mxfp8_all"):
        cfg.mxfp8_all = args.mxfp8_all
    if args.nvfp4_main is not None and hasattr(cfg, "nvfp4_main"):
        cfg.nvfp4_main = args.nvfp4_main
    if args.nvfp4_all is not None and hasattr(cfg, "nvfp4_all"):
        cfg.nvfp4_all = args.nvfp4_all
    if args.gated_attn is not None and hasattr(cfg.attn_cfg, "gated_attn"):
        cfg.attn_cfg.gated_attn = args.gated_attn
    if args.attn_res_block_size is not None and hasattr(cfg, "attn_res_block_size"):
        cfg.attn_res_block_size = args.attn_res_block_size
    if args.value_residual is not None and hasattr(cfg, "value_residual"):
        cfg.value_residual = args.value_residual
    if args.mlp_type is not None and hasattr(cfg, "mlp_type"):
        cfg.mlp_type = args.mlp_type
    if args.resid_x0_lambdas is not None:
        cfg.resid_x0_lambdas = args.resid_x0_lambdas
    if args.unet_skips is not None:
        cfg.unet_skips = args.unet_skips
    if args.zero_init_lm_head is not None:
        cfg.zero_init_lm_head = args.zero_init_lm_head
    if args.zero_init_proj is not None:
        cfg.zero_init_proj = args.zero_init_proj
    if args.smear_gate is not None:
        cfg.smear_gate = args.smear_gate
    if args.ngram_vocab_size is not None:
        cfg.ngram_vocab_size = args.ngram_vocab_size
    if args.ngram_dim is not None:
        cfg.ngram_dim = args.ngram_dim
    if args.ngram_order is not None:
        cfg.ngram_order = args.ngram_order
    if args.mtp_bytes is not None:
        cfg.mtp_bytes = args.mtp_bytes
    if args.mtp_weight is not None:
        cfg.mtp_weight = args.mtp_weight

    model = HNetForCausalLM(cfg, device="cuda", dtype=torch.bfloat16)
    if args.compile_mode == "transformer":
        compile_hnet_blocks(model, compile_mamba=False)
    elif args.compile_mode == "all":
        compile_hnet_blocks(model, compile_mamba=True)

    opt_kwargs = dict(
        muon_lr=args.muon_lr,
        adam_lr=args.adam_lr,
        weight_decay=args.weight_decay,
        lr_multipliers=cfg.lr_multipliers,
        use_muon=True,
        use_normuon=True,
        use_polar_express=True,
        cautious_wd=True,
    )
    # Pass optional newer optimizer kwargs if supported
    import inspect
    sig = inspect.signature(build_hnet_optimizer)
    if "ns_steps" in sig.parameters:
        opt_kwargs["ns_steps"] = args.ns_steps
    if "fp32_master" in sig.parameters:
        opt_kwargs["fp32_master"] = args.fp32_master
    if "stochastic_rounding" in sig.parameters:
        opt_kwargs["stochastic_rounding"] = args.stochastic_rounding
    if "adam_betas" in sig.parameters:
        opt_kwargs["adam_betas"] = (args.adam_beta1, 0.95)
    if "embed_lr_mult" in sig.parameters:
        opt_kwargs["embed_lr_mult"] = args.embed_lr_mult
    if "head_lr_mult" in sig.parameters:
        opt_kwargs["head_lr_mult"] = args.head_lr_mult
    if "ngram_lr_mult" in sig.parameters:
        opt_kwargs["ngram_lr_mult"] = args.ngram_lr_mult
    if "cautious_opt" in sig.parameters:
        opt_kwargs["cautious_opt"] = args.cautious_opt
    if "muon_momentum" in sig.parameters:
        opt_kwargs["muon_momentum"] = args.muon_momentum
    if "normuon_beta2" in sig.parameters:
        opt_kwargs["normuon_beta2"] = args.normuon_beta2
    optimizer = build_hnet_optimizer(model, **opt_kwargs)

    ds_kwargs = dict(split="train", seq_len=args.seq_len, seed=args.seed, respect_doc_boundaries=args.respect_doc_boundaries)
    ds_sig = inspect.signature(MemmapBytePretrainDataset.__init__)
    if "bos_aligned" in ds_sig.parameters:
        ds_kwargs["bos_aligned"] = args.bos_aligned
    train_ds = MemmapBytePretrainDataset(args.data_dir, **ds_kwargs)
    val_ds = MemmapBytePretrainDataset(args.data_dir, split="val", seq_len=args.seq_len, seed=args.seed + 1)

    if args.lm_head_bias_prior and model.lm_head.bias is not None:
        import numpy as np
        # Compute exact empirical UTF-8 byte unigram log-prior on first 4M training bytes (0.01s!)
        sample_mm = np.asarray(train_ds.mmaps[0][: min(4_000_000, len(train_ds.mmaps[0]))], dtype=np.uint8)
        counts = np.bincount(sample_mm, minlength=cfg.vocab_size).astype(np.float64) + 1.0
        log_prior = np.log(counts / counts.sum())
        log_prior -= log_prior.mean()
        with torch.no_grad():
            model.lm_head.bias.copy_(torch.from_numpy(log_prior).to(model.lm_head.bias.device, model.lm_head.bias.dtype))

    ce_fn = torch.compile(
        lambda lg, tgt: F.cross_entropy(lg.float(), tgt, ignore_index=-100), dynamic=True
    )

    # 3 compile-warmup steps (excluded from budget timer, zero weight changes)
    from wiimiimodel.optim import polar_express_orthogonalize, warmup_muon_kernels
    _ = polar_express_orthogonalize(torch.randn(2, 64, 128, device="cuda", dtype=torch.bfloat16), steps=args.ns_steps)
    warmup_muon_kernels(optimizer, device="cuda")
    seg_len = args.seq_len if args.segment_parallel else 0
    model.train()
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        x, y, cu = train_ds.sample_batch(args.batch_size, device="cuda")
        out = model(x, cu_seqlens=cu, segment_len=seg_len)
        ce = ce_fn(out.logits, y)
        rl, _ = model.compute_ratio_loss(out.bpred_output)
        wl = ce + cfg.ratio_loss_weight * rl
        if cfg.mtp_bytes > 1 and out.last_hidden is not None:
            wl = wl + cfg.mtp_weight * model.compute_mtp_loss(out.last_hidden, y, ce_fn=ce_fn)
        wl.backward()
        optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # Reset train_ds RNG so every experiment sees the exact same training sequence!
    import numpy as np
    train_ds.rng = np.random.default_rng(args.seed)
    short_ds = None
    short_prefetcher = None
    if args.prog_seqlen_frac > 0.0:
        short_ds_kwargs = dict(ds_kwargs)
        short_ds_kwargs["seq_len"] = args.seq_len // 2
        short_ds = MemmapBytePretrainDataset(args.data_dir, **short_ds_kwargs)
        short_ds.rng = np.random.default_rng(args.seed)
        if args.async_data:
            short_prefetcher = AsyncBatchPrefetcher(short_ds, args.batch_size * 2, device="cuda", prefetch=3)
    prefetcher = AsyncBatchPrefetcher(train_ds, args.batch_size, device="cuda", prefetch=3) if args.async_data else None

    mid_bytes_target = int(args.mid_bytes_mb * 1e6)
    mid_val_bpb = None
    mid_eval_sec = 0.0
    next_eval_sec = args.eval_every_sec if args.eval_every_sec > 0.0 else float("inf")
    val_curve: list[dict] = []

    t_start = time.perf_counter()
    half_recorded = False
    half_time = 0.0
    half_bytes = 0
    step = 0
    total_bytes = 0
    mxfp8_switched_bf16 = False
    nvfp4_switched_bf16 = False
    swa_accum: list[torch.Tensor] | None = None
    swa_count = 0
    params_list = list(model.parameters())

    while True:
        elapsed = (time.perf_counter() - t_start) - mid_eval_sec
        if elapsed >= args.budget_sec:
            break

        if not half_recorded and elapsed >= args.budget_sec * 0.5:
            half_recorded = True
            half_time = elapsed
            half_bytes = total_bytes

        frac = min(1.0, elapsed / args.budget_sec)
        stable_end = 1.0 - args.cooldown_frac
        if frac < args.warmup_frac:
            lr_f = max(0.05, frac / max(args.warmup_frac, 1e-6))
        elif frac < stable_end:
            lr_f = 1.0
        else:
            cd = min(1.0, (frac - stable_end) / max(args.cooldown_frac, 1e-6))
            if args.cooldown_schedule == "linear":
                decay = 1.0 - cd
            elif args.cooldown_schedule == "sqrt":
                decay = 1.0 - math.sqrt(cd)
            else:
                decay = 0.5 * (1.0 + math.cos(math.pi * cd))
            lr_f = args.min_lr_frac + (1.0 - args.min_lr_frac) * decay
        wd_f = lr_f if (args.wd_decay and frac >= stable_end) else None
        set_optimizer_lr_scale(optimizer, args.muon_lr, args.adam_lr, lr_f, wd_factor=wd_f)

        # Optional NVIDIA MXFP8 / NVFP4 recipe: switch quantized layers -> exact BF16 at cooldown start!
        if args.mxfp8_bf16_cooldown and not mxfp8_switched_bf16 and frac >= stable_end:
            mxfp8_switched_bf16 = True
            for mod in model.modules():
                if hasattr(mod, "_mxfp8_eligible"):
                    mod._mxfp8_eligible = False
                if hasattr(mod, "_use_fused_mxfp8"):
                    mod._use_fused_mxfp8 = False
        if args.nvfp4_bf16_cooldown and not nvfp4_switched_bf16 and frac >= stable_end:
            nvfp4_switched_bf16 = True
            for mod in model.modules():
                if hasattr(mod, "_nvfp4_eligible"):
                    mod._nvfp4_eligible = False
                if hasattr(mod, "_use_fused_nvfp4"):
                    mod._use_fused_nvfp4 = False

        # Optional Muon momentum warmup (0.85 -> 0.95)
        if args.momentum_warmup_steps > 0:
            mf = min(1.0, step / float(args.momentum_warmup_steps))
            mom = 0.85 + 0.10 * mf
            for g in optimizer.param_groups:
                if g.get("use_muon"):
                    g["momentum"] = mom

        cur_ga = 1 if (args.progressive_ga_frac > 0.0 and frac < args.progressive_ga_frac) else args.grad_accum
        use_short_seq = (short_ds is not None) and (frac < args.prog_seqlen_frac)
        cur_seg_len = (args.seq_len // 2 if use_short_seq else args.seq_len) if args.segment_parallel else 0

        optimizer.zero_grad(set_to_none=True)
        for _ in range(cur_ga):
            if use_short_seq:
                x, y, cu = short_prefetcher.next_batch() if short_prefetcher is not None else short_ds.sample_batch(args.batch_size * 2, device="cuda")
            else:
                x, y, cu = prefetcher.next_batch() if prefetcher is not None else train_ds.sample_batch(args.batch_size, device="cuda")
            total_bytes += int(x.numel())
            out = model(x, cu_seqlens=cu, segment_len=cur_seg_len)
            if args.logit_softcap > 0.0 or args.z_loss_weight > 0.0:
                logits = out.logits.float()
                if args.logit_softcap > 0.0:
                    logits = args.logit_softcap * torch.tanh(logits / args.logit_softcap)
                ce = F.cross_entropy(logits, y, ignore_index=-100)
                if args.z_loss_weight > 0.0:
                    valid = y != -100
                    lse = torch.logsumexp(logits[valid], dim=-1)
                    ce = ce + args.z_loss_weight * lse.square().mean()
            else:
                ce = ce_fn(out.logits, y)
            rl, _ = model.compute_ratio_loss(out.bpred_output)
            tot_loss = ce + cfg.ratio_loss_weight * rl
            if cfg.mtp_bytes > 1 and out.last_hidden is not None:
                mtp_l = model.compute_mtp_loss(out.last_hidden, y, ce_fn=ce_fn)
                tot_loss = tot_loss + cfg.mtp_weight * mtp_l
            (tot_loss / cur_ga).backward()

        if args.fused_clip:
            optimizer.step(max_grad_norm=1.0)
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        step += 1

        # Optional Stochastic Weight Averaging during final swa_frac of cooldown (multi-tensor, ~0.05ms)
        if args.swa_frac > 0.0 and frac >= (1.0 - args.swa_frac):
            with torch.no_grad():
                if swa_accum is None:
                    swa_accum = [p.detach().float().clone() for p in params_list]
                    swa_count = 1
                else:
                    swa_count += 1
                    w = 1.0 / swa_count
                    torch._foreach_lerp_(swa_accum, [p.detach().float() for p in params_list], w)

        if mid_val_bpb is None and mid_bytes_target > 0 and total_bytes >= mid_bytes_target:
            torch.cuda.synchronize()
            te0 = time.perf_counter()
            mid_val_bpb, _ = eval_val(model, val_ds, args.batch_size, num_batches=24)
            torch.cuda.synchronize()
            mid_eval_sec += time.perf_counter() - te0

        cur_train_sec = (time.perf_counter() - t_start) - mid_eval_sec
        if cur_train_sec >= next_eval_sec and cur_train_sec < args.budget_sec - 2.0:
            torch.cuda.synchronize()
            te0 = time.perf_counter()
            vb_c, _ = eval_val(model, val_ds, args.batch_size, num_batches=24)
            torch.cuda.synchronize()
            mid_eval_sec += time.perf_counter() - te0
            val_curve.append({"sec": round(cur_train_sec, 1), "mb": round(total_bytes / 1e6, 1), "val_bpb": round(vb_c, 5)})
            print(f"  [CURVE] {args.name} @ {cur_train_sec:5.1f}s ({total_bytes/1e6:5.1f}MB): val_bpb={vb_c:.4f}", flush=True)
            next_eval_sec += args.eval_every_sec

    if short_prefetcher is not None:
        short_prefetcher.close()
    if prefetcher is not None:
        prefetcher.close()

    torch.cuda.synchronize()
    total_train_sec = (time.perf_counter() - t_start) - mid_eval_sec
    vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

    if swa_accum is not None and swa_count > 1:
        with torch.no_grad():
            for p, acc in zip(params_list, swa_accum):
                p.copy_(acc.to(p.dtype))

    val_bpb, val_ratios = eval_val(model, val_ds, args.batch_size, num_batches=32)
    bps_total = total_bytes / max(total_train_sec, 1e-6)
    bps_early = half_bytes / max(half_time, 1e-6) if half_recorded else bps_total
    bps_late = (total_bytes - half_bytes) / max(total_train_sec - half_time, 1e-6) if half_recorded else bps_total

    # Dynamo recompile telemetry
    frames_compiled = int(torch._dynamo.utils.counters.get("frames", {}).get("ok", 0))
    recompiles = sum(torch._dynamo.utils.counters.get("recompiles", {}).values()) if "recompiles" in torch._dynamo.utils.counters else 0

    tot_comp = 1.0
    for r in val_ratios:
        tot_comp *= r

    rec = {
        "name": args.name,
        "notes": args.notes,
        "config": str(args.config),
        "params_m": round(model.count_parameters()["total"] / 1e6, 2),
        "budget_sec": args.budget_sec,
        "train_sec": round(total_train_sec, 2),
        "steps": step,
        "total_bytes": total_bytes,
        "bytes_per_sec": round(bps_total, 1),
        "bps_early": round(bps_early, 1),
        "bps_late": round(bps_late, 1),
        "val_bpb": round(val_bpb, 5),
        "mid_val_bpb": round(mid_val_bpb, 5) if mid_val_bpb is not None else None,
        "mid_bytes_mb": args.mid_bytes_mb,
        "val_ratios": [round(r, 3) for r in val_ratios],
        "val_comp": round(tot_comp, 3),
        "peak_vram_gb": round(vram_gb, 2),
        "dynamo_frames_ok": frames_compiled,
    }
    if val_curve:
        rec["val_curve"] = val_curve

    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    with args.log_file.open("a") as f:
        f.write(json.dumps(rec) + "\n")

    print(
        f"[BENCH] {args.name:30s} | {rec['params_m']:5.1f}M | steps={step:4d} | "
        f"{bps_total/1e3:6.1f} KB/s (early={bps_early/1e3:5.1f}, late={bps_late/1e3:5.1f}) | "
        f"val_bpb={val_bpb:.4f} | mid@{args.mid_bytes_mb:.0f}M={rec['mid_val_bpb']} | "
        f"comp={'x'.join(f'{r:.2f}' for r in val_ratios)}={tot_comp:.2f}x | "
        f"vram={vram_gb:.1f}G | frames={frames_compiled}",
        flush=True,
    )


if __name__ == "__main__":
    main()
