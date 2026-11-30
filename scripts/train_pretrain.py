"""Time-budgeted byte-level H-Net base pretraining script (V4 Hill-Climb Champion).

V4 Champion Recipe (verified across 105+ controlled RTX 5090 experiments, 5-min & 15-min):
- Pure-BF16 zero-math-change V4 systems (zero quantization floor at any horizon!):
  * 1-pass register-shift-register Triton causal_conv1d_silu (shift4, FP32 registers)
  * Zero-cat Split-3 Mamba-2 in_proj backward (-4.0 ms/step)
  * Bit-exact segment-parallel Stage-0 Mamba-2 SSD (n_segments = B, -2.8 ms/step)
  * Native zero-scatter Varlen FlashAttention-2 with Stage-1 SWA=256
  * Compiled all 30 blocks + Router + residual_proj+STE + RMSNorm + CrossEntropy
  * 3-stream Triton Symmetric Polar Express NorMuon + fused zero-sync max_grad_norm clipping
  * Async pinned-memory prefetcher (dedicated CUDA copy stream) + expandable_segments:True
- 1-sqrt(t) WSD cooldown to 0.0 (Hagele et al. 2024, 25% cooldown) + FP32 shadow master weights
- Optional Blackwell-native MXFP8 (--mxfp8-main / --mxfp8-all) with automatic BF16 cooldown switch
  (--mxfp8-bf16-cooldown, NVIDIA arXiv:2506.08027 recipe) & optional DeepSeek Engram 2+3+4-byte hash tables
- Full resumable checkpointing (--resume latest.pt) restoring model, optimizer
  (including FP32 master weights, momentum, v_row, Adam moments), step, total_bytes,
  elapsed_sec, and dataset/torch RNG states for seamless multi-day Colab H100 runs!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from wiimiimodel.config import HNetConfig
from wiimiimodel.data import AsyncBatchPrefetcher, MemmapBytePretrainDataset
from wiimiimodel.model import HNetForCausalLM
from wiimiimodel.optim import (
    build_hnet_optimizer,
    get_wsd_lr_factor,
    polar_express_orthogonalize,
    set_optimizer_lr_scale,
)
from wiimiimodel.tokenizer import ByteTokenizer
from wiimiimodel.train_utils import compile_hnet_blocks, configure_cuda_fast_math, save_ckpt
from wiimiimodel.visualize import format_chunks_plain, inspect_chunks


LN2 = math.log(2.0)


@torch.inference_mode()
def evaluate_bpb(
    model: HNetForCausalLM,
    val_ds: MemmapBytePretrainDataset,
    batch_size: int,
    num_batches: int = 20,
    device: str = "cuda",
) -> dict:
    model.eval()
    total_nll = 0.0
    total_bytes = 0
    stage_ratios_sum: list[float] | None = None

    for i in range(num_batches):
        x, y, cu = val_ds.sample_batch(
            batch_size,
            device=device,
            deterministic_offset=i * batch_size * (val_ds.seq_len + 1),
        )
        out = model(x, cu_seqlens=cu)
        nll = F.cross_entropy(out.logits.float(), y, ignore_index=-100, reduction="sum")
        n_valid = int((y != -100).sum().item())
        total_nll += float(nll.item())
        total_bytes += n_valid

        _, ratios = model.compute_ratio_loss(out.bpred_output)
        if stage_ratios_sum is None:
            stage_ratios_sum = [0.0] * len(ratios)
        for s, r in enumerate(ratios):
            stage_ratios_sum[s] += r

    model.train()
    val_nats = total_nll / max(total_bytes, 1)
    val_bpb = val_nats / LN2
    avg_ratios = [r / num_batches for r in (stage_ratios_sum or [])]
    return {"val_bpb": val_bpb, "val_nats": val_nats, "ratios": avg_ratios}


def _sync_grads_ddp(params: list[torch.nn.Parameter], world_size: int) -> None:
    """Coalesced flat-buffer gradient AllReduce (zero torch.compile/custom_op hook conflicts)."""
    grads_by_dtype: dict[torch.dtype, list[torch.Tensor]] = {}
    for p in params:
        if p.grad is not None:
            grads_by_dtype.setdefault(p.grad.dtype, []).append(p.grad)
    inv_ws = 1.0 / float(world_size)
    for glist in grads_by_dtype.values():
        flat = torch._utils._flatten_dense_tensors(glist)
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        flat.mul_(inv_ws)
        for g, synced in zip(glist, torch._utils._unflatten_dense_tensors(flat, glist)):
            g.copy_(synced)


def _broadcast_params_ddp(model: torch.nn.Module) -> None:
    """Ensure bit-identical initial parameters and buffers across all DDP ranks."""
    for t in list(model.parameters()) + list(model.buffers()):
        dist.broadcast(t.data, src=0)


def _collect_resume_extra(
    elapsed_sec: float,
    best_val_bpb: float,
    train_ds: MemmapBytePretrainDataset,
) -> dict:
    extra: dict = {
        "elapsed_sec": elapsed_sec,
        "best_val_bpb": best_val_bpb,
        "data_rng_state": train_ds.rng.bit_generator.state,
        "torch_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        extra["cuda_rng_state"] = torch.cuda.get_rng_state_all()
    return extra


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain byte-level 2-stage H-Net from scratch")
    parser.add_argument("--config", type=Path, default=Path("configs/hnet_2stage_85m_v2.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/pretrain"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/pretrain"))
    parser.add_argument("--resume", type=Path, default=None, help="Path to resumable checkpoint (e.g. runs/pretrain/latest.pt)")
    parser.add_argument("--budget-minutes", type=float, default=85.0, help="Total wall-clock training budget in minutes")
    parser.add_argument(
        "--session-minutes",
        type=float,
        default=0.0,
        help="Optional per-session wall-clock cap (0 = disabled). Ideal with --max-steps for day/night H100<->5090 handoffs!",
    )
    parser.add_argument("--max-steps", type=int, default=0, help="Optional hard step cap (0 = time-budgeted)")
    parser.add_argument("--batch-size", type=int, default=32, help="Microbatch sequences")
    parser.add_argument("--seq-len", type=int, default=2048, help="Bytes per sequence")
    parser.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation microsteps")
    parser.add_argument("--muon-lr", type=float, default=0.008)
    parser.add_argument("--adam-lr", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--ns-steps", type=int, default=4, help="Polar Express orthogonalization steps (4 = Champion)")
    parser.add_argument("--cooldown-schedule", type=str, default="sqrt", choices=["sqrt", "cosine", "linear"])
    parser.add_argument("--warmup-frac", type=float, default=0.05)
    parser.add_argument("--cooldown-frac", type=float, default=0.25)
    parser.add_argument("--min-lr-frac", type=float, default=0.0)
    parser.add_argument("--progressive-ga-frac", type=float, default=0.0, help="Optional ga=1 for first frac of budget")
    parser.add_argument("--ngram-lr-mult", type=float, default=1.0, help="Dedicated sparse LR multiplier for Engram tables")
    parser.add_argument("--mxfp8-main", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--mxfp8-all", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--mxfp8-bf16-cooldown", action=argparse.BooleanOptionalAction, default=True, help="Switch MXFP8 layers to exact BF16 during cooldown")
    parser.add_argument("--nvfp4-main", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--nvfp4-all", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--nvfp4-bf16-cooldown", action=argparse.BooleanOptionalAction, default=True, help="Switch NVFP4 layers to exact BF16 during cooldown (NVIDIA arXiv:2509.25149)")
    parser.add_argument("--segment-parallel", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fused-clip", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--async-data", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ratio-loss-weight", type=float, default=None)
    parser.add_argument("--target-ratios", type=str, default=None, help="Optional comma-separated override e.g. 4.0,2.0")
    parser.add_argument("--use-muon", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-normuon", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-polar-express", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cautious-wd", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fp32-master", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--stochastic-rounding", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--compile-blocks", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval-interval-sec", type=float, default=180.0)
    parser.add_argument(
        "--ckpt-interval-sec",
        type=float,
        default=0.0,
        help="Minimum seconds between saving heavy resumable latest.pt (0 = save on every eval; e.g. 1800 for Colab Drive)",
    )
    parser.add_argument("--probe-mode", type=str, default="text", choices=["text", "code"])
    parser.add_argument("--log-interval", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_dist = world_size > 1
    rank = int(os.environ.get("RANK", "0")) if is_dist else 0
    local_rank = int(os.environ.get("LOCAL_RANK", "0")) if is_dist else 0
    is_master = rank == 0

    if is_dist:
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
        try:
            dist.init_process_group(backend="nccl", device_id=torch.device(device))
        except TypeError:
            dist.init_process_group(backend="nccl")
        # Independent NVFP4 stochastic rounding streams per rank -> world_size x lower SR variance!
        try:
            import wiimiimodel.kernels.nvfp4_linear as _nv4
            _nv4._SR_SEED_COUNTER = (_nv4._SR_SEED_COUNTER ^ (rank * 0x9E3779B9)) & 0x7FFFFFFF
        except Exception:
            pass
    else:
        device = "cuda"

    configure_cuda_fast_math()
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed(args.seed + rank)

    resume_ckpt = None
    if args.resume is not None:
        if is_master:
            print(f"[pretrain] Resuming full training state from {args.resume} (world_size={world_size}) ...")
        resume_ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        cfg = HNetConfig.from_dict(resume_ckpt["config"])
    else:
        cfg = HNetConfig.from_json(args.config)

    if args.ratio_loss_weight is not None:
        cfg.ratio_loss_weight = args.ratio_loss_weight
    if args.target_ratios is not None:
        cfg.target_ratios = [float(x) for x in args.target_ratios.split(",")]
    if args.mxfp8_main is not None:
        cfg.mxfp8_main = args.mxfp8_main
    if args.mxfp8_all is not None:
        cfg.mxfp8_all = args.mxfp8_all
    if args.nvfp4_main is not None:
        cfg.nvfp4_main = args.nvfp4_main
    if args.nvfp4_all is not None:
        cfg.nvfp4_all = args.nvfp4_all

    if is_master:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        cfg.save_json(args.out_dir / "config.json")
    if is_dist:
        dist.barrier()

    model = HNetForCausalLM(cfg, device=device, dtype=torch.bfloat16)
    if resume_ckpt is not None:
        cleaned = {k.replace("_orig_mod.", ""): v for k, v in resume_ckpt["model"].items()}
        model.load_state_dict(cleaned, strict=True)
    if is_dist:
        _broadcast_params_ddp(model)

    counts = model.count_parameters()
    n_nvfp4 = sum(1 for m in model.modules() if getattr(m, "_nvfp4_eligible", False))
    n_mxfp8 = sum(1 for m in model.modules() if getattr(m, "_mxfp8_eligible", False))
    prec_tag = (
        f"NVFP4({n_nvfp4}L, bf16_cd={args.nvfp4_bf16_cooldown})" if n_nvfp4 > 0
        else (f"MXFP8({n_mxfp8}L, bf16_cd={args.mxfp8_bf16_cooldown})" if n_mxfp8 > 0 else "BF16")
    )
    if is_master:
        print(f"[pretrain] Model params: {counts['total']/1e6:.2f}M | by stage: { {k: f'{v/1e6:.2f}M' for k, v in counts.items() if k != 'total'} }")
        print(
            f"[pretrain] Arch: {cfg.arch_layout} | d_model={cfg.d_model} | window={cfg.attn_cfg.window_size} | "
            f"target_ratios={cfg.target_ratios} | precision={prec_tag} | world_size={world_size} | "
            f"fp32_master={args.fp32_master} | ns_steps={args.ns_steps}"
        )

    if args.compile_blocks:
        if is_master:
            print("[pretrain] Compiling all Transformer + Mamba-2 blocks, RMSNorm, Router, and residual combiners (dynamic=True)...")
        compile_hnet_blocks(model, compile_mamba=True)

    optimizer = build_hnet_optimizer(
        model,
        muon_lr=args.muon_lr,
        adam_lr=args.adam_lr,
        weight_decay=args.weight_decay,
        lr_multipliers=cfg.lr_multipliers,
        use_muon=args.use_muon,
        use_normuon=args.use_normuon,
        use_polar_express=args.use_polar_express,
        cautious_wd=args.cautious_wd,
        ns_steps=args.ns_steps,
        fp32_master=args.fp32_master,
        stochastic_rounding=args.stochastic_rounding,
        ngram_lr_mult=args.ngram_lr_mult,
    )

    train_ds = MemmapBytePretrainDataset(args.data_dir, split="train", seq_len=args.seq_len, seed=args.seed + rank * 10007)
    val_ds = MemmapBytePretrainDataset(args.data_dir, split="val", seq_len=args.seq_len, seed=args.seed + 1)

    step = 0
    total_bytes = 0
    elapsed_offset = 0.0
    best_val_bpb = float("inf")

    if resume_ckpt is not None:
        if "optimizer" in resume_ckpt:
            optimizer.load_state_dict(resume_ckpt["optimizer"])
            # Ensure optimizer state tensors live on the active CUDA device
            for state in optimizer.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.to(device)
        step = int(resume_ckpt.get("step", 0))
        total_bytes = int(resume_ckpt.get("total_bytes", 0))
        elapsed_offset = float(resume_ckpt.get("elapsed_sec", 0.0))
        best_val_bpb = float(resume_ckpt.get("best_val_bpb", resume_ckpt.get("val_bpb", float("inf"))))
        if is_master and "data_rng_state" in resume_ckpt:
            train_ds.rng.bit_generator.state = resume_ckpt["data_rng_state"]
        elif not is_master:
            # Distinct deterministic stream per non-master rank on resume
            train_ds.rng = np.random.default_rng(args.seed + rank * 10007 + step * 31)
        if not is_dist:
            if "torch_rng_state" in resume_ckpt:
                torch.set_rng_state(resume_ckpt["torch_rng_state"].cpu())
            if "cuda_rng_state" in resume_ckpt and torch.cuda.is_available():
                try:
                    torch.cuda.set_rng_state_all([s.cpu() for s in resume_ckpt["cuda_rng_state"]])
                except Exception:
                    pass
        if is_master:
            print(
                f"[pretrain] Resumed at step={step}, total_bytes={total_bytes/1e9:.3f} GB, "
                f"elapsed={elapsed_offset/60:.1f}m, best_val_bpb={best_val_bpb:.4f}"
            )
        del resume_ckpt

    bytes_per_step = args.batch_size * args.seq_len * args.grad_accum * world_size
    if is_master:
        print(
            f"[pretrain] Data: {train_ds.total_bytes/1e9:.2f} GB train, {val_ds.total_bytes/1e6:.1f} MB val | "
            f"batch={args.batch_size}x{args.seq_len}x{args.grad_accum}x{world_size}gpu = {bytes_per_step:,} B/step "
            f"(~{bytes_per_step/4.57:,.0f} BPE tok-eq/step)"
        )

    budget_sec = args.budget_minutes * 60.0
    metrics_path = args.out_dir / "metrics.jsonl"
    tok = ByteTokenizer()
    if args.probe_mode == "code":
        probe_text = (
            '<!DOCTYPE html><html><body><div class="card"><h1>Hello</h1></div>'
            '<script>const sum = (arr) => arr.reduce((a, b) => a + b, 0);</script></body></html>'
        )
    else:
        probe_text = "The quick brown fox jumps over the lazy dog. Hierarchical networks learn dynamic chunking directly from raw UTF-8 bytes!"

    ce_fn = (
        torch.compile(lambda lg, tgt: F.cross_entropy(lg.float(), tgt, ignore_index=-100), dynamic=True)
        if args.compile_blocks
        else (lambda lg, tgt: F.cross_entropy(lg.float(), tgt, ignore_index=-100))
    )

    # Warm up Triton/Inductor/Polar Express before starting wall-clock timer (zero weight mutation)
    model.train()
    if is_master:
        print("[pretrain] Running 3 compile-warmup steps...")
    from wiimiimodel.optim import warmup_muon_kernels
    _ = polar_express_orthogonalize(
        torch.randn(2, 64, 128, device=device, dtype=torch.bfloat16), steps=args.ns_steps
    )
    warmup_muon_kernels(optimizer, device=device)
    params_list = list(model.parameters())
    seg_len = args.seq_len if args.segment_parallel else 0
    saved_rng = train_ds.rng.bit_generator.state
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        x, y, cu = train_ds.sample_batch(args.batch_size, device=device)
        out = model(x, cu_seqlens=cu, segment_len=seg_len)
        ce = ce_fn(out.logits, y)
        rl, _ = model.compute_ratio_loss(out.bpred_output)
        (ce + cfg.ratio_loss_weight * rl).backward()
        if is_dist:
            _sync_grads_ddp(params_list, world_size)
        optimizer.zero_grad(set_to_none=True)
    train_ds.rng.bit_generator.state = saved_rng
    torch.cuda.synchronize()
    if is_dist:
        dist.barrier()
    torch.cuda.reset_peak_memory_stats()

    prefetcher = AsyncBatchPrefetcher(train_ds, args.batch_size, device=device, prefetch=3) if args.async_data else None
    t_start = time.perf_counter()
    last_eval_t = t_start
    last_ckpt_t = t_start
    last_log_t = t_start
    last_log_bytes = total_bytes
    mxfp8_switched_bf16 = False
    nvfp4_switched_bf16 = False
    session_sec = args.session_minutes * 60.0 if args.session_minutes > 0 else 0.0
    stop_reason: str | None = None

    def _handle_stop(signum, _frame):
        nonlocal stop_reason
        if stop_reason is None:
            stop_reason = f"signal:{signum}"
            if is_master:
                print(f"\n[pretrain] Graceful stop requested ({stop_reason}); finishing current step & saving latest.pt...", flush=True)

    prev_sigterm = signal.signal(signal.SIGTERM, _handle_stop)
    prev_sigint = signal.signal(signal.SIGINT, _handle_stop)

    if is_master:
        print(
            f"[pretrain] Starting training loop (budget={args.budget_minutes:.1f} min, "
            f"session={args.session_minutes:.1f} min, max_steps={args.max_steps or 'time-based'}, "
            f"schedule={args.cooldown_schedule}->{args.min_lr_frac})..."
        )
    try:
        while True:
            session_now = time.perf_counter() - t_start
            elapsed = elapsed_offset + session_now
            local_stop = 0
            if stop_reason is not None:
                local_stop = 2 if stop_reason.startswith("signal:") else 1
            elif is_master and session_sec > 0 and session_now >= session_sec:
                stop_reason = "session_limit"
                print(f"\n[pretrain] Session limit ({args.session_minutes:.1f}m) reached; saving latest.pt cleanly...", flush=True)
                local_stop = 1
            elif args.max_steps > 0 and step >= args.max_steps:
                local_stop = 1
            elif is_master and args.max_steps == 0 and elapsed >= budget_sec:
                local_stop = 1

            if is_dist:
                stop_t = torch.tensor([local_stop], device=device, dtype=torch.int32)
                dist.all_reduce(stop_t, op=dist.ReduceOp.MAX)
                stop_code = int(stop_t.item())
                if stop_code > 0:
                    if stop_code == 2 and stop_reason is None:
                        stop_reason = "signal:ddp"
                    break
            elif local_stop > 0:
                break

            if args.max_steps > 0:
                frac = min(1.0, step / max(float(args.max_steps), 1.0))
            else:
                frac = min(1.0, elapsed / max(budget_sec, 1.0))

            stable_end = 1.0 - args.cooldown_frac
            if frac < args.warmup_frac:
                lr_factor = max(0.05, frac / max(args.warmup_frac, 1e-6))
            elif frac < stable_end:
                lr_factor = 1.0
            else:
                cd = min(1.0, (frac - stable_end) / max(args.cooldown_frac, 1e-6))
                if args.cooldown_schedule == "linear":
                    decay = 1.0 - cd
                elif args.cooldown_schedule == "sqrt":
                    decay = 1.0 - math.sqrt(cd)
                else:
                    decay = 0.5 * (1.0 + math.cos(math.pi * cd))
                lr_factor = args.min_lr_frac + (1.0 - args.min_lr_frac) * decay

            set_optimizer_lr_scale(optimizer, args.muon_lr, args.adam_lr, lr_factor)

            if args.mxfp8_bf16_cooldown and not mxfp8_switched_bf16 and frac >= stable_end:
                mxfp8_switched_bf16 = True
                for mod in model.modules():
                    if hasattr(mod, "_mxfp8_eligible"):
                        mod._mxfp8_eligible = False
                    if hasattr(mod, "_use_fused_mxfp8"):
                        mod._use_fused_mxfp8 = False
            if args.nvfp4_bf16_cooldown and not nvfp4_switched_bf16 and frac >= stable_end:
                nvfp4_switched_bf16 = True
                switched = 0
                for mod in model.modules():
                    if getattr(mod, "_nvfp4_eligible", False):
                        mod._nvfp4_eligible = False
                        switched += 1
                    if getattr(mod, "_use_fused_nvfp4", False):
                        mod._use_fused_nvfp4 = False
                if switched > 0 and is_master:
                    print(f"[pretrain] Cooldown started (frac={frac:.3f}): switched {switched} NVFP4 layers -> exact BF16!", flush=True)

            cur_ga = 1 if (args.progressive_ga_frac > 0.0 and frac < args.progressive_ga_frac) else args.grad_accum
            will_log = (step == 0) or ((step + 1) % args.log_interval == 0)

            optimizer.zero_grad(set_to_none=True)
            ce_accum = 0.0
            rl_accum = 0.0
            ratios_accum = [0.0] * cfg.num_stages
            local_step_bytes = 0

            for _ in range(cur_ga):
                x, y, cu = prefetcher.next_batch() if prefetcher is not None else train_ds.sample_batch(args.batch_size, device=device)
                local_step_bytes += int(x.numel())
                out = model(x, cu_seqlens=cu, segment_len=seg_len)
                ce = ce_fn(out.logits, y)
                r_loss, ratios = model.compute_ratio_loss(out.bpred_output)
                loss = (ce + cfg.ratio_loss_weight * r_loss) / cur_ga
                loss.backward()

                if will_log:
                    ce_accum += float(ce.item()) / cur_ga
                    rl_accum += float(r_loss.item()) / cur_ga
                    for s, r in enumerate(ratios):
                        ratios_accum[s] += r / cur_ga

            if is_dist:
                _sync_grads_ddp(params_list, world_size)

            if args.fused_clip and hasattr(optimizer, "step"):
                optimizer.step(max_grad_norm=args.grad_clip)
                grad_norm = float(args.grad_clip)
            else:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(params_list, args.grad_clip).item())
                optimizer.step()

            step += 1
            total_bytes += local_step_bytes * world_size

            if will_log:
                if is_dist:
                    stats_t = torch.tensor([ce_accum, rl_accum, *ratios_accum], device=device, dtype=torch.float32)
                    dist.all_reduce(stats_t, op=dist.ReduceOp.SUM)
                    stats_t.div_(float(world_size))
                    vals = stats_t.tolist()
                    ce_accum, rl_accum = vals[0], vals[1]
                    ratios_accum = vals[2:]
                if is_master:
                    now = time.perf_counter()
                    dt = max(now - last_log_t, 1e-6)
                    bps = (total_bytes - last_log_bytes) / dt
                    last_log_t = now
                    last_log_bytes = total_bytes

                    train_bpb = ce_accum / LN2
                    tot_comp = 1.0
                    for r in ratios_accum:
                        tot_comp *= r
                    vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                    ratio_str = "x".join(f"{r:.2f}" for r in ratios_accum)
                    print(
                        f"step {step:5d} | {elapsed/60:5.1f}m/{args.budget_minutes:4.1f}m | "
                        f"{total_bytes/1e9:5.3f} GB | {bps/1e6:5.2f} MB/s | "
                        f"bpb={train_bpb:.4f} | rloss={rl_accum:.3f} | comp={ratio_str}={tot_comp:.2f}x | "
                        f"gn={grad_norm:.2f} | lr_f={lr_factor:.3f} | vram={vram_gb:.1f}G",
                        flush=True,
                    )
                    with metrics_path.open("a") as f:
                        f.write(
                            json.dumps(
                                {
                                    "phase": "pretrain",
                                    "step": step,
                                    "elapsed_sec": round(elapsed, 2),
                                    "total_bytes": total_bytes,
                                    "bytes_per_sec": round(bps, 1),
                                    "train_bpb": round(train_bpb, 5),
                                    "ratio_loss": round(rl_accum, 5),
                                    "ratios": [round(r, 3) for r in ratios_accum],
                                    "total_compression": round(tot_comp, 3),
                                    "grad_norm": round(grad_norm, 3),
                                    "lr_factor": round(lr_factor, 4),
                                }
                            )
                            + "\n"
                        )

            now = time.perf_counter()
            do_eval = (now - last_eval_t) >= args.eval_interval_sec if is_master else False
            if is_dist:
                eval_t = torch.tensor([1 if do_eval else 0], device=device, dtype=torch.int32)
                dist.broadcast(eval_t, src=0)
                do_eval = bool(eval_t.item())
            if do_eval:
                if is_master:
                    last_eval_t = now
                    cur_elapsed = elapsed_offset + (now - t_start)
                    ev = evaluate_bpb(model, val_ds, batch_size=args.batch_size, num_batches=20, device=device)
                    val_bpb = ev["val_bpb"]
                    r_str = "x".join(f"{r:.2f}" for r in ev["ratios"])
                    print(f"  >>> [VAL step {step}] val_bpb={val_bpb:.4f} | val_ratios={r_str}", flush=True)

                    viz = inspect_chunks(model, probe_text, tok)
                    for s, (ch, cr) in enumerate(zip(viz["stage_chunks"], viz["stage_ratios"])):
                        print(f"  >>> [CHUNKS S{s} ({cr:.2f} B/ch)] {format_chunks_plain(ch[:18])}", flush=True)

                    if val_bpb < best_val_bpb:
                        best_val_bpb = val_bpb
                        save_ckpt(args.out_dir / "best.pt", model, cfg, step, total_bytes, val_bpb)
                    if args.ckpt_interval_sec <= 0.0 or (now - last_ckpt_t) >= args.ckpt_interval_sec:
                        last_ckpt_t = now
                        save_ckpt(
                            args.out_dir / "latest.pt",
                            model,
                            cfg,
                            step,
                            total_bytes,
                            val_bpb,
                            optimizer=optimizer,
                            extra=_collect_resume_extra(cur_elapsed, best_val_bpb, train_ds),
                        )
                    with metrics_path.open("a") as f:
                        f.write(
                            json.dumps(
                                {
                                    "phase": "pretrain_val",
                                    "step": step,
                                    "elapsed_sec": round(cur_elapsed, 2),
                                    "total_bytes": total_bytes,
                                    "val_bpb": round(val_bpb, 5),
                                    "val_ratios": [round(r, 3) for r in ev["ratios"]],
                                }
                            )
                            + "\n"
                        )
                if is_dist:
                    dist.barrier()
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)
        if prefetcher is not None:
            prefetcher.close()

    if is_dist:
        dist.barrier()

    if is_master:
        total_elapsed = elapsed_offset + (time.perf_counter() - t_start)
        if stop_reason is not None and stop_reason.startswith("signal:"):
            # Fast exit on user/idle wake or Spot preemption: skip heavy final eval so latest.pt saves in seconds
            val_bpb = best_val_bpb if math.isfinite(best_val_bpb) else float("nan")
        else:
            ev = evaluate_bpb(model, val_ds, batch_size=args.batch_size, num_batches=32, device=device)
            val_bpb = ev["val_bpb"]
            if val_bpb < best_val_bpb:
                best_val_bpb = val_bpb
                save_ckpt(args.out_dir / "best.pt", model, cfg, step, total_bytes, val_bpb)
            save_ckpt(
                args.out_dir / "final.pt",
                model,
                cfg,
                step,
                total_bytes,
                val_bpb,
                extra={"elapsed_sec": total_elapsed},
            )
        save_ckpt(
            args.out_dir / "latest.pt",
            model,
            cfg,
            step,
            total_bytes,
            val_bpb,
            optimizer=optimizer,
            extra=_collect_resume_extra(total_elapsed, best_val_bpb, train_ds),
        )

        session_elapsed = time.perf_counter() - t_start
        avg_bps = total_bytes / max(total_elapsed, 1e-6)
        tag = f"PAUSED ({stop_reason})" if stop_reason else "COMPLETE"
        print(
            f"\n[pretrain] {tag} in {total_elapsed/60:.2f} min (session {session_elapsed/60:.2f}m) | "
            f"steps={step} | total_bytes={total_bytes/1e9:.3f} GB (~{total_bytes/4.57e9:.3f}B tok-eq) | "
            f"avg={avg_bps/1e6:.2f} MB/s | final_val_bpb={val_bpb:.4f} | best_val_bpb={best_val_bpb:.4f}"
        )
        if not (stop_reason and stop_reason.startswith("signal:")):
            viz = inspect_chunks(model, probe_text, tok)
            for s, (ch, cr) in enumerate(zip(viz["stage_chunks"], viz["stage_ratios"])):
                print(f"  [FINAL CHUNKS S{s} ({cr:.2f} B/ch)] {format_chunks_plain(ch)}")

    if is_dist:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
