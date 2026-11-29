"""Profile and hill-climb H-Net training speed and convergence on RTX 5090.

Phase A: Micro-profile every H-Net component (Stage 0 Mamba-2, Stage 1, Stage 2, DC, Optim)
         and benchmark throughput optimizations (batch size, seq_len, chunk_size, torch.compile).
Phase B: Compare optimizer/hyperparameter configurations on fixed wall-clock convergence (BPB).
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from wiimiimodel.config import HNetConfig
from wiimiimodel.data import MemmapBytePretrainDataset
from wiimiimodel.model import HNetForCausalLM
from wiimiimodel.optim import build_hnet_optimizer, get_wsd_lr_factor, set_optimizer_lr_scale


def configure_cuda_fast_math() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    torch.set_float32_matmul_precision("high")
    torch._dynamo.config.cache_size_limit = 64


def bench_throughput(
    cfg: HNetConfig,
    batch_size: int,
    seq_len: int,
    compile_mode: str = "none",
    chunk_size: int = 64,
    grad_accum: int = 1,
    n_warmup: int = 4,
    n_iters: int = 12,
    use_real_data: MemmapBytePretrainDataset | None = None,
) -> dict:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    cfg_local = HNetConfig.from_dict(cfg.to_dict())
    cfg_local.ssm_cfg.chunk_size = chunk_size
    model = HNetForCausalLM(cfg_local, device="cuda", dtype=torch.bfloat16)

    if compile_mode == "blocks":
        def _compile_iso(mod):
            for name, child in mod.named_children():
                if child.__class__.__name__ == "Isotropic":
                    for i, layer in enumerate(child.layers):
                        child.layers[i] = torch.compile(layer, dynamic=True)
                else:
                    _compile_iso(child)
        _compile_iso(model.backbone)
    elif compile_mode == "transformer_only":
        def _compile_t(mod):
            for name, child in mod.named_children():
                if child.__class__.__name__ == "Isotropic":
                    for i, (layer, arch) in enumerate(zip(child.layers, child.arch_full)):
                        if arch in ("t", "T"):
                            child.layers[i] = torch.compile(layer, dynamic=True)
                else:
                    _compile_t(child)
        _compile_t(model.backbone)
    elif compile_mode == "full":
        model = torch.compile(model, dynamic=True)

    opt = build_hnet_optimizer(model, muon_lr=0.012, adam_lr=1.2e-3)

    def get_batch():
        if use_real_data is not None:
            return use_real_data.sample_batch(batch_size, device="cuda")
        x = torch.randint(32, 126, (batch_size * seq_len,), device="cuda", dtype=torch.long)
        y = torch.randint(32, 126, (batch_size * seq_len,), device="cuda", dtype=torch.long)
        cu = torch.arange(batch_size + 1, device="cuda", dtype=torch.int32) * seq_len
        return x, y, cu

    def step_once():
        opt.zero_grad(set_to_none=True)
        step_bytes = 0
        for _ in range(grad_accum):
            x, y, cu = get_batch()
            step_bytes += int(x.numel())
            out = model(x, cu_seqlens=cu)
            ce = F.cross_entropy(out.logits, y, ignore_index=-100)
            r_loss, ratios = model.compute_ratio_loss(out.bpred_output)
            loss = (ce + cfg_local.ratio_loss_weight * r_loss) / grad_accum
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        return ratios, step_bytes

    for _ in range(n_warmup):
        step_once()
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    last_ratios = []
    total_bytes = 0
    for _ in range(n_iters):
        last_ratios, sb = step_once()
        total_bytes += sb
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    bytes_per_sec = total_bytes / dt
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    del model, opt
    torch.cuda.empty_cache()

    return {
        "batch_size": batch_size,
        "seq_len": seq_len,
        "chunk_size": chunk_size,
        "compile_mode": compile_mode,
        "bytes_per_sec": bytes_per_sec,
        "ms_per_step": (dt / n_iters) * 1000.0,
        "peak_vram_gb": peak_gb,
        "ratios": [round(r, 2) for r in last_ratios],
    }


def profile_components(cfg: HNetConfig, batch_size: int = 8, seq_len: int = 2048) -> None:
    """Measure exact CUDA time breakdown across Stage 0, Stage 1, Main Stage, DC, Backward, Optim."""
    model = HNetForCausalLM(cfg, device="cuda", dtype=torch.bfloat16)
    opt = build_hnet_optimizer(model)

    x = torch.randint(32, 126, (batch_size * seq_len,), device="cuda", dtype=torch.long)
    y = torch.randint(32, 126, (batch_size * seq_len,), device="cuda", dtype=torch.long)
    cu = torch.arange(batch_size + 1, device="cuda", dtype=torch.int32) * seq_len

    # Warmup
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        out = model(x, cu_seqlens=cu)
        ce = F.cross_entropy(out.logits, y)
        rl, _ = model.compute_ratio_loss(out.bpred_output)
        (ce + cfg.ratio_loss_weight * rl).backward()
        opt.step()
    torch.cuda.synchronize()

    timings: dict[str, list[float]] = {k: [] for k in ["s0_enc", "s0_dc", "s1_enc", "s1_dc", "main", "s1_dec", "s0_dec", "bwd", "opt"]}
    for _ in range(8):
        opt.zero_grad(set_to_none=True)
        ev = {k: torch.cuda.Event(enable_timing=True) for k in range(11)}
        ev[0].record()
        h0 = model.embeddings(x)
        b0 = model.backbone
        h0_enc = b0.encoder(h0, cu_seqlens=cu, max_seqlen=seq_len)
        ev[1].record()

        res0 = b0.residual_proj(h0_enc.float())
        bp0 = b0.routing_module(h0_enc, cu_seqlens=cu)
        c0, cu1, max1, _ = b0.chunk_layer(h0_enc, bp0.boundary_mask, cu_seqlens=cu)
        ev[2].record()

        b1 = b0.main_network
        pad1 = b1.pad_dimension.to(c0.dtype).expand(c0.shape[0], -1)
        h1_in = torch.cat((c0, pad1), dim=-1)
        h1_enc = b1.encoder(h1_in, cu_seqlens=cu1, max_seqlen=max1)
        ev[3].record()

        res1 = b1.residual_proj(h1_enc.float())
        bp1 = b1.routing_module(h1_enc, cu_seqlens=cu1)
        c1, cu2, max2, _ = b1.chunk_layer(h1_enc, bp1.boundary_mask, cu_seqlens=cu1)
        ev[4].record()

        b2 = b1.main_network
        pad2 = b2.pad_dimension.to(c1.dtype).expand(c1.shape[0], -1)
        h2_in = torch.cat((c1, pad2), dim=-1)
        h2_out = b2.main_network(h2_in, cu_seqlens=cu2, max_seqlen=max2)[..., : c1.shape[-1]]
        ev[5].record()

        d1 = b1.dechunk_layer(h2_out, bp1.boundary_mask, bp1.boundary_prob, next_cu_seqlens=cu2)
        h1_comb = (d1.float() * bp1.selected_probs.float() + res1).to(h1_enc.dtype)
        h1_dec = b1.decoder(h1_comb, cu_seqlens=cu1, max_seqlen=max1)[..., : c0.shape[-1]]
        ev[6].record()

        d0 = b0.dechunk_layer(h1_dec, bp0.boundary_mask, bp0.boundary_prob, next_cu_seqlens=cu1)
        h0_comb = (d0.float() * bp0.selected_probs.float() + res0).to(h0_enc.dtype)
        h0_dec = b0.decoder(h0_comb, cu_seqlens=cu, max_seqlen=seq_len)
        logits = model.lm_head(h0_dec)
        ev[7].record()

        loss = F.cross_entropy(logits, y)
        loss.backward()
        ev[8].record()

        opt.step()
        ev[9].record()
        torch.cuda.synchronize()

        keys = ["s0_enc", "s0_dc", "s1_enc", "s1_dc", "main", "s1_dec", "s0_dec", "bwd", "opt"]
        for idx, k in enumerate(keys):
            timings[k].append(ev[idx].elapsed_time(ev[idx + 1]))

    print(f"\n=== CUDA Component Profile (B={batch_size}, L={seq_len}, total={batch_size*seq_len} bytes) ===")
    total_ms = sum(sum(v) / len(v) for v in timings.values())
    for k, v in timings.items():
        avg = sum(v) / len(v)
        print(f"  {k:8s}: {avg:6.2f} ms ({100.0 * avg / total_ms:5.1f}%)")
    print(f"  TOTAL   : {total_ms:6.2f} ms ({(batch_size * seq_len) / (total_ms / 1000.0):,.0f} bytes/sec)\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Hill-climb H-Net speed on RTX 5090")
    parser.add_argument("--config", type=Path, default=Path("configs/hnet_2stage_85m.json"))
    parser.add_argument("--data-dir", type=Path, default=None)
    args = parser.parse_args()

    configure_cuda_fast_math()
    cfg = HNetConfig.from_json(args.config)
    ds = MemmapBytePretrainDataset(args.data_dir, split="train", seq_len=2048) if args.data_dir else None

    profile_components(cfg, batch_size=8, seq_len=2048)

    configs = [
        ("eager_triton_b16_l2048_ga4_q256", dict(batch_size=16, seq_len=2048, chunk_size=256, grad_accum=4, compile_mode="none")),
        ("eager_triton_b32_l2048_ga4_q256", dict(batch_size=32, seq_len=2048, chunk_size=256, grad_accum=4, compile_mode="none")),
        ("eager_triton_b48_l2048_ga4_q256", dict(batch_size=48, seq_len=2048, chunk_size=256, grad_accum=4, compile_mode="none")),
        ("compileT_b32_l2048_ga4_q256", dict(batch_size=32, seq_len=2048, chunk_size=256, grad_accum=4, compile_mode="transformer_only")),
        ("compileT_b48_l2048_ga4_q256", dict(batch_size=48, seq_len=2048, chunk_size=256, grad_accum=4, compile_mode="transformer_only")),
        ("compileT_b24_l4096_ga4_q256", dict(batch_size=24, seq_len=4096, chunk_size=256, grad_accum=4, compile_mode="transformer_only")),
        ("compileT_b32_l2048_ga8_q256", dict(batch_size=32, seq_len=2048, chunk_size=256, grad_accum=8, compile_mode="transformer_only")),
    ]

    print("=== Throughput Hill-Climb Sweep ===")
    results = []
    for name, kw in configs:
        try:
            ds_cur = (
                MemmapBytePretrainDataset(args.data_dir, split="train", seq_len=kw["seq_len"])
                if args.data_dir
                else None
            )
            r = bench_throughput(cfg, use_real_data=ds_cur, **kw)
            results.append((name, r))
            print(
                f"  {name:32s} | {r['bytes_per_sec']:10,.0f} B/s | "
                f"{r['ms_per_step']:6.1f} ms/step | {r['peak_vram_gb']:5.2f} GB | ratios={r['ratios']}"
            )
        except Exception as e:
            print(f"  {name:32s} | FAILED: {e}")

    if results:
        best_name, best_r = max(results, key=lambda x: x[1]["bytes_per_sec"])
        print(f"\nBest throughput config: {best_name} -> {best_r['bytes_per_sec']:,.0f} B/s ({best_r['peak_vram_gb']:.2f} GB VRAM)")


if __name__ == "__main__":
    main()
