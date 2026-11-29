# byte-hnet — From-Scratch Byte-Level 2-Stage H-Net Pretraining Pipeline

A clean, self-contained, from-scratch PyTorch + Triton implementation of **H-Net** (*Dynamic Chunking for End-to-End Hierarchical Sequence Modeling*, [arXiv:2507.07955](https://arxiv.org/abs/2507.07955)) incorporating training & scaling recipes from Cartesia's October 2026 *From Tokens to Bytes* series and 2025–2026 fast-training optimizer & Blackwell kernel advances, extensively hill-climbed across **140 controlled experiments** (Waves 1–4) on a single **NVIDIA RTX 5090** (**5.2–5.9× faster than R0**, `746 KB/s` pure-BF16 / `834 KB/s` Blackwell MXFP8, 15-min record **`1.2265` BPB** in pure BF16, 5-min record **`1.3951` BPB** with Engram + MXFP8) and ready to scale on **Colab H100**.

## Architecture Highlights

- **Tokenizer-Free Pure UTF-8 Bytes (`vocab_size = 256`):** Zero BPE or hand-crafted pretokenization regexes. Uses strictly invalid UTF-8 bytes (`250–255`) as collision-free document/chat control bytes (`BOS=254`, `EOS=255`, `IM_START=250`, `IM_END=251`).
- **2-Stage Recursive Hierarchy (V2 Champion `configs/hnet_2stage_85m_v2.json`, 88.97M params):**
  - **Stage 0** (`d=256`, 3.78M params): `m4` Mamba-2 encoder/decoder, Dynamic Chunking target **`4.0×`**
  - **Stage 1** (`d=384`, 12.42M params): `T1m4` / `m4T1` (Local **Sliding-Window Attention `window_size=256`** + Mamba-2), Dynamic Chunking target **`2.0×`** (25% shorter Stage 1 vs `[3.0, 2.5]`!)
  - **Main Network** (`d=640`, 72.76M params): `T12` global causal Transformer (RoPE + QK-RMSNorm + SwiGLU) operating on **~7.5–8.0× compressed chunks**
- **Faithful H-Net Dynamic Chunking + Optional 2025–2026 Research Modules (all verified `~1e-7` exact `step()==forward()`):**
  - Identity-initialized cosine-similarity `RoutingModule`
  - Differentiable `DeChunkLayer` with custom exact FP32-register **Triton EMA scan** (forward + backward)
  - Straight-Through Estimator (STE) confidence weighting + zero-initialized FP32 `residual_proj` + post-network RMSNorm Balance + load-balancing ratio loss ($\alpha = 0.03$)
  - Config-gated research extensions in codebase: Blackwell-native `64×128` single-pass dual-quant `MXFP8Linear` + **Fused `MXFP8SwiGLU`** (`mxfp8_main` / `mxfp8_all`), DeepSeek Engram / Meta BLT causal 2/3/4-byte hash tables (`ngram_vocab_size`, `ngram_order`), Native Varlen FA2 GQA (`num_kv_heads`) + QK-scale, DeepSeek Jan 2026 2-stream Birkhoff mHC (`mhc_streams=2`), Qwen NeurIPS 2025 Gated Attention (`gated_attn`), Kimi 2026 Block/Full Attention Residuals (`attn_res_block_size`), ResFormer Value Residual (`value_residual`), ReLU²/ReLU²-GLU MLP, and Modded-NanoGPT smear gate / U-Net skips / byte-prior bias.

## V2 + V3 + V4 Hill-Climbing Results (140 Controlled Experiments on RTX 5090)

Every experiment ran via `scripts/bench_harness.py` on identical deterministic data seeds and identical 2.1M-byte held-out validation (`runs/hillclimb/experiments.jsonl`; complete tables of tried/kept/rejected/not-yet-tried in `experiment_report.html`).

### Multi-Horizon Head-to-Head Summary (5-Min, Time-to-Target, 15-Min Durability & 313.7M Scaling)
| Run | Horizon | Config & Systems Stack | Throughput (avg / late) | Mid BPB | **Final `val_bpb`** | Peak VRAM & Takeaway |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `E00` (original code) | 90s ref | `[3.0, 2.5]`, SWA 512, BF16, `ns=5` | `483.4 / 503.3 KB/s` | — | `1.7718` | Original V1 code (`21.3G`) |
| `C07` (Wave-1 Champion) | 5 min | `[4.0, 2.0]`, SWA 256, FP32 Master, `ns=4` | `573.0 / 580.6 KB/s` | `1.6960` | `1.5205` | `20.9G` |
| `C10` (Wave-2 V3 Champion) | 5 min | Varlen FA2+SWA + cached SSD + compile-all + Triton PE + 3-stream opt | `707.2 / 722.6 KB/s` | `1.6937` | `1.4738` | `19.8G` (Wave-2 ref) |
| `C18` (Pure-BF16 V4) | 5 min | `C10` + `Split3Linear` + `shift4 conv1d` + `segSSD` + `fusedClip` + `async` + `1-√t` | `741.8 / 746.3 KB/s` | `1.7040` | `1.4849` | `19.8G` (+4.9% pure-BF16 speed) |
| **`C16` (V4 Blackwell MXFP8)** | 5 min | Exact 88.97M + **MXFP8-all + Fused `MXFP8SwiGLU`** + V4 | **`813.6 / 822.3 KB/s`** | `1.7019` | **`1.4463`** | **`18.7G` (−0.0275 BPB, +15.0% speed)** |
| **`T01b` (Direct Time Proof)** | **255s** | Exact 88.97M `C16` in **255s** (−15% budget) | `812.4 / 820.6 KB/s` | `1.6993` | **`1.4610`** | **Beats C10 300s (`1.4738`) in ~251s (−16.3%!)** |
| **`C15` (V4 MXFP8 + Engram)** | 5 min | `C16` + **DeepSeek Engram 2+3+4-byte 32K (7× LR)** + `prog_ga=0.25` | `775.9 / 796.0 KB/s` | **`1.6054`** | **`1.3951`** | **`16.9G` (−0.0787 BPB vs C10; ~223s / −25.7% time!)** |
| `L01` (15m C10 Ref) | **15 min** | C10 BF16 (cosine 0.05; inherits Split3+shift4) | `703.1 / 695.5 KB/s` | `1.4317` (300M) | `1.2277` | `19.8G` (633 MB) |
| **`L04` (15m V4 Champion)** | **15 min** | **Exact 88.97M Pure-BF16 V4** + `1-√t` to `0.0` (0 quantization floor!) | **`716.6 / 708.3 KB/s`** | `1.4434` (300M) | **`1.2265`** | **`19.8G` (NEW 15m record! −0.041 at 12m!)** |
| `L02 / L05` (15m MXFP8 / Engram) | 15 min | RTN MXFP8-all / Unregularized `wd=0` Engram 32K | `793.2 / 712.1 KB/s` | `1.4949 / 1.4529` | `1.2554 / 1.2570` | Caught 11.5% RTN SwiGLU bwd floor & `wd=0` Engram saturation past 300 MB! |
| **`S05b` (313.7M Colab V4)** | 45s | 313.7M Colab + **Blackwell MXFP8-all + FusedSwiGLU** + V4 | **`322.6 / 377.4 KB/s`** | — | `1.9569` | **`20.3G` (+18.3% late vs S04 `319.0`, +52% avg vs S01!)** |

### What Won vs. What We Gated / Rejected (Zero Intelligence Sacrifice)
- **Kept as Long-Horizon Defaults (`V4 Pure-BF16 Champion` — Waves 1–4):**
  1. **Wave-3/4 Zero-Math-Change Systems:** 1-pass register-shift-register Triton `causal_conv1d_silu` (`shift4`, FP32 registers, 1.65× kernel speedup), zero-cat `_Split3LinearFn` for Mamba-2 `in_proj` backward (`−4.0 ms/step`), bit-exact segment-parallel Stage-0 Mamba-2 SSD (`n_segments=B`, `0.00e+00` parity, `−2.8 ms/step`), fused zero-sync `max_grad_norm` clipping inside `HybridNorMuonAdamW.step()` (`−1.5 ms/step`), `AsyncBatchPrefetcher` (pinned memory + dedicated CUDA copy stream, `−1.0 ms/step`), `expandable_segments:True`, and `1-√t` WSD cooldown to `0.0`.
  2. **Wave-2 V3 Core:** Native zero-scatter Varlen FlashAttention-2 + Stage-1 SWA=256 (9.57× faster S1), zero-recompute & zero-cat Mamba-2 SSD backward, compile all 30 blocks + Router + residual_proj+STE + RMSNorm + CE, **Triton Symmetric Polar Express** (2.0–2.84× vs cuBLAS) + algebra-fused NorMuon + 3-stream concurrent optimizer (`opt.step()` `19.5 → 6.48 ms`).
  3. **Wave-1 Core:** FP32 shadow master weights (`--fp32-master`, `−0.0361 BPB`), 4-step FP16 PE (`ns_steps=4`), Cartesia `[4.0, 2.0]` compression ratios, Stage-1 SWA=256.
- **Kept as Opt-In Short/Medium-Horizon Accelerators (Gated by 15-Min Durability Check!):**
  - **Blackwell `MXFP8Linear` + Fused `MXFP8SwiGLU` (`--mxfp8-main` / `--mxfp8-all`):** +15–18% speed & 5-min winner (`1.4463` vs `1.4738`, −16.3% wall-clock), +52% avg / +42.5% late on 313.7M vs `S01`; gated off by default for multi-hour runs due to 11.5% RTN SwiGLU bwd error floor past 300 MB (needs stochastic-rounding backward per NVIDIA arXiv:2506.08027).
  - **DeepSeek Engram 2+3+4-Byte Hash Tables (`configs/hnet_2stage_85m_v4_engram.json`):** Smashed 5-min record (`1.3951`, −25.7% wall-clock, `16.9G` VRAM); gated opt-in until weight-decayed/dropout-regularized Engram is tuned for multi-hour runs.
- **Tested & Rejected (Waves 1–4):**
  - Wave 3/4 rejects: `Cautious AdamW + Muon mom=0.92/b2=0.98`, `[4.5, 2.0]` ratios, `prog_seqlen 1024→2048`, `byte_prior + smear` (all beat 90s but regressed by 3 min in `D03`/`D04`/`D06`/`D07`), `GQA 10Q/2KV`, `Half-RoPE + QK-scale`, `ReLU²-GLU`, eager 2-stream `mHC`, `m2/m3 + T13` co-design, `MTP (k=4)`, `resid_x0_lambdas`, `U-Net skips`, `zero_init_head/proj`, `SWA on 1-√t`, `Adam β1=0.8 + WD decay`, `8×/4× embed/head LR`.
  - Wave 1/2 rejects: `Stage-0 d_state=32` (`C09`), `ns_steps=3`, `BOS-aligned packing`, `Qwen Gated Attn`, `ResFormer V-Res`, `ReLU² MLP`, `Logit Softcap + Z-Loss`, custom rowwise `FP8Linear`.

## Initial 1.7-Hour Proof-of-Concept Checkpoint Summary

- **Base Pretrain (`runs/pretrain/final.pt`, 88.97M):** 88m on 1× RTX 5090 | 1.98 GB FineWeb-Edu + Cosmopedia-v2 | Held-out `val_bpb`: `8.13 → 1.1300`
- **Chat SFT (`runs/sft/best.pt`, 88.97M):** 14m | 72,579 filtered natural conversations | Held-out `chat_val_bpb`: `1.2337 → 0.6976`
- **Streaming Inference (`step()`):** ~230 bytes/sec (~50 BPE token-equivalents/sec), 100% backwards-compatible with V2 codebase.

## Usage

### 0. Setup (`uv`, Python 3.12, CUDA 13.0 / PyTorch)
```bash
git clone https://github.com/satellitedown/byte-hnet.git
cd byte-hnet
uv sync
```

### 1. Prepare Byte-Level Pretraining & SFT Shards
```bash
uv run python scripts/prepare_data.py --train-mb 4000 --sft-convs 80000
```

### 2. Run Full Verification Suite (24 Tests: Kernels, Parity, V2/V3/V4 Stack, MXFP8, Exact `--resume`)
```bash
uv run pytest -v tests/test_hnet.py
```

### 3. Local RTX 5090 Pretraining (V4 Champion Stack + Full `--resume`)
```bash
# Long-horizon Pure-BF16 V4 Champion (~746 KB/s, 19.8 GB VRAM, zero quantization floor, 15m record 1.2265)
uv run python scripts/train_pretrain.py \
  --config configs/hnet_2stage_85m_v2.json --out-dir runs/pretrain_v4 \
  --budget-minutes 120 --batch-size 32 --seq-len 2048 --grad-accum 2

# Short-horizon Blackwell MXFP8 + DeepSeek Engram mode (814-834 KB/s, 1.3951 BPB in 5 min, 16.9 GB VRAM)
uv run python scripts/train_pretrain.py \
  --config configs/hnet_2stage_85m_v4_engram.json --mxfp8-all --no-mxfp8-bf16-cooldown \
  --ngram-lr-mult 7.0 --progressive-ga-frac 0.25 --out-dir runs/pretrain_v4_engram --budget-minutes 5

# Resume seamlessly across sessions with zero loss spike
uv run python scripts/train_pretrain.py \
  --resume runs/pretrain_v4/latest.pt --out-dir runs/pretrain_v4 --budget-minutes 240
```

### 4. Interactive Streaming Chat & Learned Chunk Visualization
```bash
uv run python scripts/chat.py --checkpoint runs/sft/best.pt --show-chunks
```

### 5. Colab H100 (80 GB) 313.7M Scaling Run (Google AI Ultra 5x CU Budget)
`configs/hnet_2stage_300m_colab.json` (`313.73M` params, `["m4", ["T1m4", ["T20"], "m4T1"], "m4"]`, `d=[384, 640, 1024]`, `d_state=64`, `[4.0, 2.0]`, SWA 256, BF16) tested cleanly on RTX 5090 with the full V3 stack at **`319.0 KB/s` late in only `21.0 GB` VRAM** (`S04`, −22.7% avg wall-clock and −2.2 GB VRAM vs `S01`). On an 80 GB H100 SXM5 (~560–680 KB/s at `B=48, ga=2`, ~196 KB/step):
- **~13–16 hours (~160–200 Colab CUs on H100)** trains ~`30 GB` of raw UTF-8 bytes (~`6.5B` BPE token-equivalents = **full Chinchilla-optimal** for 314M!).
- Save `out-dir` to Google Drive and pass `--resume /content/drive/MyDrive/wiimii_314m/latest.pt` across 12–24h sessions:
```bash
# Prepare larger pretraining corpus (~32 GB bytes)
uv run python scripts/prepare_data.py --train-mb 32000 --sft-convs 120000

# Session 1 (e.g. first 10 hours on Colab H100 80 GB)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run python scripts/train_pretrain.py \
  --config configs/hnet_2stage_300m_colab.json \
  --out-dir /content/drive/MyDrive/wiimii_314m \
  --budget-minutes 1080 --batch-size 48 --seq-len 2048 --grad-accum 2 \
  --muon-lr 0.006 --adam-lr 8.0e-4 --ns-steps 4 --fp32-master

# Session 2+ (resumes exact step, FP32 master weights, NorMuon/Adam moments, & data RNG!)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run python scripts/train_pretrain.py \
  --resume /content/drive/MyDrive/wiimii_314m/latest.pt \
  --out-dir /content/drive/MyDrive/wiimii_314m \
  --budget-minutes 1080 --batch-size 48 --seq-len 2048 --grad-accum 2 \
  --muon-lr 0.006 --adam-lr 8.0e-4 --ns-steps 4 --fp32-master
```

### 6. C4 565M Byte-Level Coding Model (24h Colab H100, Native Byte-Level FIM)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/satellitedown/byte-hnet/blob/main/notebooks/colab_c4_565m_coder.ipynb)

`configs/hnet_2stage_565m_coder.json` (`564.7M` params, `["m4", ["T1m4", ["T24"], "m4T1"], "m4"]`, `d=[384, 768, 1280]`, `[4.0, 2.0]`, `seq_len=4096` bytes → `512` global Transformer chunks) trains to **`~1.15×` Chinchilla (`~55 GB` / `~13B` code tok-eq)** in a single **24-hour Colab H100 80 GB session (`~432 CUs`)** using 100% open, ungated coding datasets + native byte-level Fill-in-the-Middle (`<FIM_PREFIX>/<FIM_SUFFIX>/<FIM_MIDDLE>`):
```bash
# 1. Build 55 GB curated code + FIM pretrain shards + 150K coding/web SFT (run on CPU High-RAM to save CUs!)
uv run python scripts/prepare_coder_data.py --train-mb 56000 --sft-convs 150000 --max-sft-bytes 4096

# 2. Pretrain 565M coder (23.5h H100 80 GB, atomic Drive checkpoints every 30 min)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run python scripts/train_pretrain.py \
  --config configs/hnet_2stage_565m_coder.json --data-dir data/pretrain_coder \
  --out-dir runs/pretrain_565m --budget-minutes 1410 --batch-size 16 --seq-len 4096 --grad-accum 4 \
  --muon-lr 0.0055 --adam-lr 7.0e-4 --ns-steps 4 --fp32-master --ckpt-interval-sec 1800 --probe-mode code

# 3. 30-min Coding + HTML/Web SFT (4096-byte context) & interactive chat / FIM autocomplete
uv run python scripts/train_sft.py --pretrain-ckpt runs/pretrain_565m/best.pt --data-dir data/sft_coder \
  --out-dir runs/sft_565m --budget-minutes 30 --max-seq-len 4096 --target-bytes-per-micro 32768 --coder-prompts
uv run python scripts/chat.py --checkpoint runs/sft_565m/best.pt --show-chunks
```

### 7. Local/Cloud Dashboard TUI, Auto-Idle Local Training & Omarchy Bar Widget
Seamless day/night **Colab H100 ↔ Local RTX 5090** handoff (`262,144` B/step exact parity, `--session-minutes`, graceful `SIGTERM` checkpoint save):
```bash
# Install hnet-ctl & hnet-tui on PATH + official google-colab-cli
chmod +x scripts/hnet_ctl.py scripts/dashboard_tui.py
ln -sf "$PWD/scripts/hnet_ctl.py" ~/.local/bin/hnet-ctl
ln -sf "$PWD/scripts/dashboard_tui.py" ~/.local/bin/hnet-tui
uv tool install google-colab-cli && colab usage

# Launch interactive terminal dashboard TUI (progress, BPB sparkline, GPU stats, auto-idle toggle, cloud handoff)
hnet-tui

# Optional: Install native Omarchy top-right bar widget with built-in Wayland IdleMonitor
mkdir -p ~/.config/omarchy/plugins/byte-hnet.trainer
cp omarchy-plugin/* ~/.config/omarchy/plugins/byte-hnet.trainer/
omarchy plugin enable byte-hnet.trainer && omarchy bar put byte-hnet.trainer --section right
```
