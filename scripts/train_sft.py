"""Time-budgeted Chat Supervised Fine-Tuning (SFT) for byte-level H-Net.

Loads a pretrained H-Net checkpoint and fine-tunes on packed multi-turn
conversations (smol-smoltalk) with:
- Exact per-conversation cu_seqlens (zero cross-conversation leakage)
- Assistant-only byte cross-entropy loss (including terminating IM_END byte)
- Gentle ratio-loss regularization to preserve learned hierarchical chunking
- Cosine LR decay within the target wall-clock budget
- Periodic held-out chat val BPB + live sample chat generations
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from wiimiimodel.config import HNetConfig
from wiimiimodel.data import PackedChatSFTDataset
from wiimiimodel.model import HNetForCausalLM
from wiimiimodel.optim import build_hnet_optimizer, set_optimizer_lr_scale, warmup_muon_kernels
from wiimiimodel.tokenizer import ByteTokenizer
from wiimiimodel.train_utils import (
    compile_hnet_blocks,
    configure_cuda_fast_math,
    save_ckpt,
    stream_chat_reply,
)

LN2 = math.log(2.0)


@torch.inference_mode()
def evaluate_sft_bpb(
    model: HNetForCausalLM,
    val_ds: PackedChatSFTDataset,
    target_bytes: int,
    num_batches: int = 20,
    device: str = "cuda",
) -> dict:
    model.eval()
    total_nll = 0.0
    total_sup = 0
    ratios_sum: list[float] | None = None

    for i in range(num_batches):
        x, y, cu, sup = val_ds.sample_packed_batch(
            target_bytes, device=device, deterministic_start=i * 32
        )
        out = model(x, cu_seqlens=cu)
        nll = F.cross_entropy(out.logits.float(), y, ignore_index=-100, reduction="sum")
        total_nll += float(nll.item())
        total_sup += sup
        _, ratios = model.compute_ratio_loss(out.bpred_output)
        if ratios_sum is None:
            ratios_sum = [0.0] * len(ratios)
        for s, r in enumerate(ratios):
            ratios_sum[s] += r

    model.train()
    bpb = (total_nll / max(total_sup, 1)) / LN2
    return {"val_bpb": bpb, "ratios": [r / num_batches for r in (ratios_sum or [])]}


def sample_chat_preview(model: HNetForCausalLM, tok: ByteTokenizer, coder: bool = False) -> None:
    model.eval()
    if coder:
        prompts = [
            "Write a single-file HTML page with CSS for a clean dark-mode portfolio header.",
            "Write a Python function to flatten a nested list without using external libraries.",
            "Write a JavaScript function that debounces button clicks.",
        ]
    else:
        prompts = [
            "Hi! How are you?",
            "Explain what gravity is in two simple sentences.",
            "Can you give me three quick tips for staying focused while studying?",
        ]
    print("  >>> [CHAT SAMPLES]")
    for p in prompts:
        reply = "".join(
            stream_chat_reply(
                model,
                [{"role": "user", "content": p}],
                tok,
                max_new_bytes=320 if coder else 220,
                temperature=0.5 if coder else 0.65,
                top_p=0.9,
            )
        ).strip().replace("\n", " ")
        print(f"      U: {p}\n      A: {reply[:320]}")
    model.train()


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat SFT for pretrained byte-level H-Net")
    parser.add_argument("--pretrain-ckpt", type=Path, default=Path("runs/pretrain/final.pt"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/sft"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/sft"))
    parser.add_argument("--budget-minutes", type=float, default=18.0)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--target-bytes-per-micro", type=int, default=16384)
    parser.add_argument("--max-seq-len", type=int, default=2048, help="Max bytes per conversation (use 4096 for coder SFT)")
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--muon-lr", type=float, default=2.5e-3)
    parser.add_argument("--adam-lr", type=float, default=2.5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.02)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--ns-steps", type=int, default=4)
    parser.add_argument("--fp32-master", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fused-clip", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--coder-prompts", action="store_true", help="Use HTML/Python/JS coding prompts for live SFT previews")
    parser.add_argument("--ratio-loss-weight", type=float, default=0.02)
    parser.add_argument("--compile-blocks", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval-interval-sec", type=float, default=120.0)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()

    configure_cuda_fast_math()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = "cuda"
    ckpt = torch.load(args.pretrain_ckpt, map_location=device, weights_only=False)
    cfg = HNetConfig.from_dict(ckpt["config"])
    cfg.ratio_loss_weight = args.ratio_loss_weight

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save_json(args.out_dir / "config.json")

    model = HNetForCausalLM(cfg, device=device, dtype=torch.bfloat16)
    cleaned = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model"].items()}
    model.load_state_dict(cleaned, strict=True)
    print(f"[sft] Loaded pretrained weights from {args.pretrain_ckpt} (pretrain val_bpb={ckpt.get('val_bpb', 'n/a')})")

    if args.compile_blocks:
        compile_hnet_blocks(model, compile_mamba=True)

    optimizer = build_hnet_optimizer(
        model,
        muon_lr=args.muon_lr,
        adam_lr=args.adam_lr,
        weight_decay=args.weight_decay,
        lr_multipliers=cfg.lr_multipliers,
        use_muon=True,
        use_normuon=True,
        use_polar_express=True,
        cautious_wd=True,
        ns_steps=args.ns_steps,
        fp32_master=args.fp32_master,
    )

    train_ds = PackedChatSFTDataset(args.data_dir, split="train", max_seq_len=args.max_seq_len, seed=args.seed)
    val_ds = PackedChatSFTDataset(args.data_dir, split="val", max_seq_len=args.max_seq_len, seed=args.seed + 1)
    print(f"[sft] Data: {train_ds.num_conversations:,} train convs, {val_ds.num_conversations:,} val convs")

    tok = ByteTokenizer()
    budget_sec = args.budget_minutes * 60.0
    metrics_path = args.out_dir / "metrics.jsonl"
    ce_fn = (
        torch.compile(lambda lg, tgt: F.cross_entropy(lg.float(), tgt, ignore_index=-100), dynamic=True)
        if args.compile_blocks
        else (lambda lg, tgt: F.cross_entropy(lg.float(), tgt, ignore_index=-100))
    )

    # Compile & Triton PE warmup
    warmup_muon_kernels(optimizer, device=device)
    model.train()
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        x, y, cu, _ = train_ds.sample_packed_batch(args.target_bytes_per_micro, device=device)
        out = model(x, cu_seqlens=cu)
        ce = ce_fn(out.logits, y)
        rl, _ = model.compute_ratio_loss(out.bpred_output)
        (ce + cfg.ratio_loss_weight * rl).backward()
        optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()

    # Baseline SFT val BPB before fine-tuning
    ev0 = evaluate_sft_bpb(model, val_ds, args.target_bytes_per_micro, num_batches=20, device=device)
    print(f"[sft] Pre-SFT chat val_bpb = {ev0['val_bpb']:.4f} | ratios={ev0['ratios']}", flush=True)

    t_start = time.perf_counter()
    last_eval_t = t_start
    best_val_bpb = ev0["val_bpb"]
    step = 0
    total_bytes = 0
    total_sup_bytes = 0

    while True:
        elapsed = time.perf_counter() - t_start
        if args.max_steps > 0 and step >= args.max_steps:
            break
        if args.max_steps == 0 and elapsed >= budget_sec:
            break

        frac = (step / max(args.max_steps, 1)) if args.max_steps > 0 else min(1.0, elapsed / max(budget_sec, 1.0))
        if frac < 0.05:
            lr_factor = max(0.05, frac / 0.05)
        else:
            cd = (frac - 0.05) / 0.95
            lr_factor = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, cd)))
        set_optimizer_lr_scale(optimizer, args.muon_lr, args.adam_lr, lr_factor)

        optimizer.zero_grad(set_to_none=True)
        ce_acc = 0.0
        rl_acc = 0.0
        ratios_acc = [0.0] * cfg.num_stages
        step_bytes = 0
        step_sup = 0

        for _ in range(args.grad_accum):
            x, y, cu, sup = train_ds.sample_packed_batch(args.target_bytes_per_micro, device=device)
            if sup == 0:
                continue
            out = model(x, cu_seqlens=cu)
            ce = ce_fn(out.logits, y)
            r_loss, ratios = model.compute_ratio_loss(out.bpred_output)
            loss = (ce + cfg.ratio_loss_weight * r_loss) / args.grad_accum
            loss.backward()

            ce_acc += float(ce.item()) / args.grad_accum
            rl_acc += float(r_loss.item()) / args.grad_accum
            for s, r in enumerate(ratios):
                ratios_acc[s] += r / args.grad_accum
            step_bytes += x.numel()
            step_sup += sup

        if args.fused_clip and hasattr(optimizer, "step"):
            optimizer.step(max_grad_norm=args.grad_clip)
            gn = float(args.grad_clip)
        else:
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
            optimizer.step()

        step += 1
        total_bytes += step_bytes
        total_sup_bytes += step_sup

        if step == 1 or step % args.log_interval == 0:
            train_bpb = ce_acc / LN2
            r_str = "x".join(f"{r:.2f}" for r in ratios_acc)
            print(
                f"sft step {step:4d} | {elapsed/60:4.1f}m/{args.budget_minutes:4.1f}m | "
                f"{total_bytes/1e6:6.1f} MB ({total_sup_bytes/1e6:5.1f} MB sup) | "
                f"bpb={train_bpb:.4f} | comp={r_str} | gn={gn:.2f} | lr_f={lr_factor:.3f}",
                flush=True,
            )
            with metrics_path.open("a") as f:
                f.write(
                    json.dumps(
                        {
                            "phase": "sft",
                            "step": step,
                            "elapsed_sec": round(elapsed, 2),
                            "total_bytes": total_bytes,
                            "train_bpb": round(train_bpb, 5),
                            "ratios": [round(r, 3) for r in ratios_acc],
                            "lr_factor": round(lr_factor, 4),
                        }
                    )
                    + "\n"
                )

        now = time.perf_counter()
        if (now - last_eval_t) >= args.eval_interval_sec:
            last_eval_t = now
            ev = evaluate_sft_bpb(model, val_ds, args.target_bytes_per_micro, num_batches=20, device=device)
            val_bpb = ev["val_bpb"]
            print(f"  >>> [SFT VAL step {step}] chat_val_bpb={val_bpb:.4f} | ratios={[round(r, 2) for r in ev['ratios']]}", flush=True)
            sample_chat_preview(model, tok, coder=args.coder_prompts)
            save_ckpt(args.out_dir / "latest.pt", model, cfg, step, total_bytes, val_bpb)
            if val_bpb < best_val_bpb:
                best_val_bpb = val_bpb
                save_ckpt(args.out_dir / "best.pt", model, cfg, step, total_bytes, val_bpb)

    total_elapsed = time.perf_counter() - t_start
    ev = evaluate_sft_bpb(model, val_ds, args.target_bytes_per_micro, num_batches=32, device=device)
    val_bpb = ev["val_bpb"]
    save_ckpt(
        args.out_dir / "final.pt",
        model,
        cfg,
        step,
        total_bytes,
        val_bpb,
        extra={"elapsed_sec": total_elapsed},
    )
    if val_bpb < best_val_bpb:
        best_val_bpb = val_bpb
        save_ckpt(args.out_dir / "best.pt", model, cfg, step, total_bytes, val_bpb)

    print(
        f"\n[sft] COMPLETE in {total_elapsed/60:.2f} min | steps={step} | "
        f"final_chat_val_bpb={val_bpb:.4f} | best_chat_val_bpb={best_val_bpb:.4f}"
    )
    sample_chat_preview(model, tok, coder=args.coder_prompts)


if __name__ == "__main__":
    main()
