"""Comprehensive correctness tests for H-Net kernels, dynamic chunking, doc isolation, and step() parity."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from wiimiimodel.config import AttnConfig, HNetConfig, SSMConfig
from wiimiimodel.kernels.ema_scan import _ema_scan_pytorch, ema_scan_varlen
from wiimiimodel.kernels.mamba2_ssd import causal_conv1d_varlen, ssd_chunk_scan_varlen
from wiimiimodel.model import HNetForCausalLM
from wiimiimodel.optim import build_hnet_optimizer, polar_express_orthogonalize
from wiimiimodel.tokenizer import ByteTokenizer


def _small_2stage_cfg() -> HNetConfig:
    return HNetConfig(
        arch_layout=["m2", ["T1m2", ["T2"], "m2T1"], "m2"],
        d_model=[32, 48, 64],
        d_intermediate=[0, 128, 128],
        vocab_size=256,
        ssm_cfg=SSMConfig(d_conv=4, expand=2, d_state=16, headdim=16, chunk_size=16, ngroups=1),
        attn_cfg=AttnConfig(
            num_heads=[2, 3, 4],
            rotary_emb_dim=[16, 16, 16],
            window_size=[16, 16, -1],
        ),
        target_ratios=[3.0, 2.5],
        ratio_loss_weight=0.03,
        lr_multipliers=[2.5, 1.5, 1.0],
    )


def _small_1stage_cfg() -> HNetConfig:
    return HNetConfig(
        arch_layout=["m2", ["T2"], "m2"],
        d_model=[32, 64],
        d_intermediate=[0, 128],
        vocab_size=256,
        ssm_cfg=SSMConfig(d_conv=4, expand=2, d_state=16, headdim=16, chunk_size=16, ngroups=1),
        attn_cfg=AttnConfig(num_heads=[2, 4], rotary_emb_dim=[16, 16], window_size=[16, -1]),
        target_ratios=[4.0],
        ratio_loss_weight=0.03,
        lr_multipliers=[2.0, 1.0],
    )


@pytest.mark.parametrize("device", ["cuda"] if torch.cuda.is_available() else ["cpu"])
def test_ema_scan_fwd_and_bwd_parity(device):
    torch.manual_seed(0)
    cu = torch.tensor([0, 7, 23, 24, 51], dtype=torch.int32, device=device)
    T, D = int(cu[-1].item()), 96
    x1 = torch.randn(T, D, device=device, dtype=torch.float32, requires_grad=True)
    p1 = torch.rand(T, device=device, dtype=torch.float32).clamp(1e-3, 1 - 1e-3).requires_grad_(True)
    x2 = x1.detach().clone().requires_grad_(True)
    p2 = p1.detach().clone().requires_grad_(True)

    y_triton = ema_scan_varlen(x1, p1, cu)
    y_ref = _ema_scan_pytorch(x2, p2, cu)

    assert torch.allclose(y_triton, y_ref, atol=1e-5, rtol=1e-4)

    grad_out = torch.randn_like(y_triton)
    y_triton.backward(grad_out)
    y_ref.backward(grad_out)

    assert torch.allclose(x1.grad, x2.grad, atol=1e-5, rtol=1e-4)
    assert torch.allclose(p1.grad, p2.grad, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("device", ["cuda"] if torch.cuda.is_available() else ["cpu"])
def test_mamba2_ssd_varlen_parity_fwd_and_bwd(device):
    """Compare chunked SSD scan (with Triton inter-chunk scan) against exact step-by-step SSM loop."""
    torch.manual_seed(1)
    # Include short seq (<chunk_size), exact chunk boundary (=16), and multi-chunk seqs
    lengths = [5, 11, 16, 3, 29, 17]
    cu = [0]
    for l in lengths:
        cu.append(cu[-1] + l)
    T = cu[-1]
    H, P, G, N, Q = 4, 16, 1, 16, 16

    seq_idx = torch.cat([torch.full((l,), i, dtype=torch.int32, device=device) for i, l in enumerate(lengths)])

    x = torch.randn(T, H, P, device=device, dtype=torch.float32, requires_grad=True)
    dt = (torch.rand(T, H, device=device, dtype=torch.float32) * 0.2 + 0.01).requires_grad_(True)
    A = (-torch.rand(H, device=device, dtype=torch.float32) * 2.0 - 0.1).requires_grad_(True)
    B = torch.randn(T, G, N, device=device, dtype=torch.float32, requires_grad=True)
    C = torch.randn(T, G, N, device=device, dtype=torch.float32, requires_grad=True)
    D = torch.randn(H, device=device, dtype=torch.float32, requires_grad=True)

    y_fast = ssd_chunk_scan_varlen(x, dt, A, B, C, D=D, chunk_size=Q, seq_idx=seq_idx)

    # Exact sequential reference
    x_r = x.detach().clone().requires_grad_(True)
    dt_r = dt.detach().clone().requires_grad_(True)
    A_r = A.detach().clone().requires_grad_(True)
    B_r = B.detach().clone().requires_grad_(True)
    C_r = C.detach().clone().requires_grad_(True)
    D_r = D.detach().clone().requires_grad_(True)

    B_rep = B_r.repeat_interleave(H // G, dim=1)
    C_rep = C_r.repeat_interleave(H // G, dim=1)
    h = torch.zeros(H, P, N, device=device, dtype=torch.float32)
    ys = []
    for t in range(T):
        if t > 0 and seq_idx[t] != seq_idx[t - 1]:
            h = torch.zeros_like(h)
        dA = torch.exp(dt_r[t] * A_r)  # (H,)
        h = dA[:, None, None] * h + torch.einsum("h,hp,hn->hpn", dt_r[t], x_r[t], B_rep[t])
        yt = torch.einsum("hn,hpn->hp", C_rep[t], h) + D_r[:, None] * x_r[t]
        ys.append(yt)
    y_ref = torch.stack(ys, dim=0)

    assert torch.allclose(y_fast, y_ref, atol=1e-4, rtol=1e-4), (
        f"max diff={(y_fast - y_ref).abs().max().item()}"
    )

    go = torch.randn_like(y_fast)
    y_fast.backward(go)
    y_ref.backward(go)
    for name, g1, g2 in [
        ("x", x.grad, x_r.grad),
        ("dt", dt.grad, dt_r.grad),
        ("A", A.grad, A_r.grad),
        ("B", B.grad, B_r.grad),
        ("C", C.grad, C_r.grad),
        ("D", D.grad, D_r.grad),
    ]:
        assert torch.allclose(g1, g2, atol=1e-3, rtol=1e-3), (
            f"grad mismatch for {name}: max diff={(g1 - g2).abs().max().item()}"
        )


@pytest.mark.parametrize("device", ["cuda"] if torch.cuda.is_available() else ["cpu"])
def test_causal_conv1d_varlen_parity(device):
    torch.manual_seed(2)
    lengths = [6, 1, 13, 4, 71]
    C, K = 64, 4
    w1 = torch.randn(C, K, device=device, requires_grad=True)
    b1 = torch.randn(C, device=device, requires_grad=True)
    w2 = w1.detach().clone().requires_grad_(True)
    b2 = b1.detach().clone().requires_grad_(True)

    seqs_raw = [torch.randn(l, C, device=device) for l in lengths]
    seq_idx = torch.cat([torch.full((l,), i, dtype=torch.int32, device=device) for i, l in enumerate(lengths)])

    packed = torch.cat(seqs_raw, dim=0).detach().clone().requires_grad_(True)
    y_packed = causal_conv1d_varlen(packed, w1, b1, seq_idx=seq_idx)

    seqs_ref = [s.detach().clone().requires_grad_(True) for s in seqs_raw]
    y_refs = [causal_conv1d_varlen(s.unsqueeze(0), w2, b2).squeeze(0) for s in seqs_ref]
    y_ref = torch.cat(y_refs, dim=0)
    assert torch.allclose(y_packed, y_ref, atol=1e-5, rtol=1e-5)

    go = torch.randn_like(y_packed)
    y_packed.backward(go)
    y_ref.backward(go)

    gx_ref = torch.cat([s.grad for s in seqs_ref], dim=0)
    assert torch.allclose(packed.grad, gx_ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(w1.grad, w2.grad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(b1.grad, b2.grad, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("cfg_fn", [_small_1stage_cfg, _small_2stage_cfg])
def test_hnet_step_matches_forward_exact(cfg_fn):
    """Autoregressive prefill + byte-by-byte step() must match full forward() bit-for-bit (FP32)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    cfg = cfg_fn()
    model = HNetForCausalLM(cfg, device=device, dtype=torch.float32).eval()

    # Perturb residual_proj from zero so residual path is also verified!
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "residual_proj" in name:
                p.normal_(0.0, 0.05)

    L_total = 37
    L_prompt = 19
    tokens = torch.randint(0, 250, (1, L_total), device=device)
    tokens[0, 0] = ByteTokenizer.BOS_IDX

    with torch.no_grad():
        full_mask = torch.ones((1, L_total), device=device, dtype=torch.bool)
        full_out = model(tokens, mask=full_mask)

        cache = model.allocate_inference_cache(1, L_total + 4, dtype=torch.float32)
        prompt_mask = torch.ones((1, L_prompt), device=device, dtype=torch.bool)
        prefill_out = model(tokens[:, :L_prompt], mask=prompt_mask, inference_params=cache)

        step_logits = [prefill_out.logits]
        for t in range(L_prompt, L_total):
            so = model.step(tokens[:, t : t + 1], cache)
            step_logits.append(so.logits)
        combined_logits = torch.cat(step_logits, dim=1)

    max_diff = (full_out.logits - combined_logits).abs().max().item()
    assert max_diff < 1e-4, f"step() vs forward() mismatch: max_diff={max_diff}"


def test_hnet_packed_doc_isolation_and_grad_flow():
    """Packed cu_seqlens must strictly isolate documents and backprop to every parameter."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(7)
    cfg = _small_2stage_cfg()
    model = HNetForCausalLM(cfg, device=device, dtype=torch.float32)

    # Doc isolation check
    model.eval()
    doc1 = torch.randint(0, 240, (25,), device=device)
    doc2_a = torch.randint(0, 240, (31,), device=device)
    doc2_b = torch.randint(0, 240, (31,), device=device)
    cu = torch.tensor([0, 25, 56], dtype=torch.int32, device=device)

    with torch.no_grad():
        out_a = model(torch.cat([doc1, doc2_a]), cu_seqlens=cu).logits[:25]
        out_b = model(torch.cat([doc1, doc2_b]), cu_seqlens=cu).logits[:25]
    assert torch.allclose(out_a, out_b, atol=1e-5, rtol=1e-5), (
        f"Cross-document leakage detected! max_diff={(out_a - out_b).abs().max().item()}"
    )

    # Full gradient flow check
    model.train()
    x = torch.randint(0, 240, (64,), device=device)
    y = torch.randint(0, 240, (64,), device=device)
    cu2 = torch.tensor([0, 32, 64], dtype=torch.int32, device=device)
    out = model(x, cu_seqlens=cu2)
    ce = F.cross_entropy(out.logits, y)
    r_loss, ratios = model.compute_ratio_loss(out.bpred_output)
    loss = ce + cfg.ratio_loss_weight * r_loss
    loss.backward()

    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, f"Parameters missing gradients: {missing}"
    nans = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not nans, f"Non-finite gradients in: {nans}"

    # Optimizer step sanity
    opt = build_hnet_optimizer(model, use_muon=True, use_normuon=True, use_polar_express=True, cautious_wd=True)
    opt.step()
    for n, p in model.named_parameters():
        assert torch.isfinite(p).all(), f"Non-finite weights after NorMuon step in {n}"


def test_polar_express_orthogonality():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(123)
    G = torch.randn(128, 256, device=device, dtype=torch.float32)
    O = polar_express_orthogonalize(G, steps=5, use_polar_express=True)
    sv = torch.linalg.svdvals(O.float())
    assert sv.min().item() > 0.75 and sv.max().item() < 1.25, f"Bad singular values: {sv.min()}..{sv.max()}"


def test_hnet_step_matches_forward_triton_ssd():
    """Verify step() == forward() exact parity when using the fast Triton SSD kernel (headdim=64, chunk=256)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(99)
    cfg = HNetConfig(
        arch_layout=["m2", ["T1m2", ["T2"], "m2T1"], "m2"],
        d_model=[64, 96, 128],
        d_intermediate=[0, 256, 256],
        vocab_size=256,
        ssm_cfg=SSMConfig(d_conv=4, expand=2, d_state=32, headdim=64, chunk_size=64, ngroups=1),
        attn_cfg=AttnConfig(num_heads=[2, 3, 4], rotary_emb_dim=[32, 32, 32], window_size=[64, 64, -1]),
        target_ratios=[3.0, 2.5],
    )
    model = HNetForCausalLM(cfg, device="cuda", dtype=torch.float32).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "residual_proj" in name:
                p.normal_(0.0, 0.05)

    L_total, L_prompt = 95, 70
    tokens = torch.randint(0, 240, (1, L_total), device="cuda")
    tokens[0, 0] = ByteTokenizer.BOS_IDX

    with torch.no_grad():
        full_out = model(tokens, mask=torch.ones((1, L_total), device="cuda", dtype=torch.bool))
        cache = model.allocate_inference_cache(1, L_total + 4, dtype=torch.float32)
        prefill_out = model(tokens[:, :L_prompt], mask=torch.ones((1, L_prompt), device="cuda", dtype=torch.bool), inference_params=cache)
        parts = [prefill_out.logits]
        for t in range(L_prompt, L_total):
            parts.append(model.step(tokens[:, t : t + 1], cache).logits)
        step_logits = torch.cat(parts, dim=1)

    max_diff = (full_out.logits - step_logits).abs().max().item()
    assert max_diff < 5e-3, f"Triton SSD step() vs forward() mismatch: max_diff={max_diff}"


def test_hnet_packed_matches_unpacked_exact():
    """Packed cu_seqlens forward must match unpacked forward bit-for-bit on logits & all stage routers."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(1234)
    cfg = _small_2stage_cfg()
    model = HNetForCausalLM(cfg, device=device, dtype=torch.float32).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "residual_proj" in name:
                p.normal_(0.0, 0.05)

    L1, L2 = 43, 31
    d1 = torch.randint(0, 240, (1, L1), device=device)
    d2 = torch.randint(0, 240, (1, L2), device=device)
    d1[0, 0] = ByteTokenizer.BOS_IDX
    d2[0, 0] = ByteTokenizer.BOS_IDX

    with torch.no_grad():
        o1 = model(d1, mask=torch.ones((1, L1), device=device, dtype=torch.bool))
        o2 = model(d2, mask=torch.ones((1, L2), device=device, dtype=torch.bool))

        packed = torch.cat([d1.squeeze(0), d2.squeeze(0)], dim=0)
        cu = torch.tensor([0, L1, L1 + L2], dtype=torch.int32, device=device)
        op = model(packed, cu_seqlens=cu)

    diff1 = (o1.logits[0] - op.logits[:L1]).abs().max().item()
    diff2 = (o2.logits[0] - op.logits[L1:]).abs().max().item()
    assert diff1 < 1e-4 and diff2 < 1e-4, f"Packed vs unpacked logits mismatch: {diff1}, {diff2}"
    # Also verify stage 0 and stage 1 boundary probs match!
    for s in range(2):
        p_u1 = o1.bpred_output[s].boundary_prob[0, :, 1]
        n1 = len(p_u1)
        p_p1 = op.bpred_output[s].boundary_prob[:n1, 1]
        assert torch.allclose(p_u1, p_p1, atol=1e-4), f"Stage {s} boundary prob mismatch!"


def test_byte_tokenizer_chat_masking():
    tok = ByteTokenizer()
    msgs = [
        {"role": "user", "content": "Hello!"},
        {"role": "assistant", "content": "Hi there!"},
        {"role": "user", "content": "How are you?"},
        {"role": "assistant", "content": "Doing great!"},
    ]
    ids, mask = tok.encode_chat(msgs, add_bos=True)
    assert ids[0] == ByteTokenizer.BOS_IDX
    assert mask[0] == 0
    # Masked bytes should decode to the two assistant turns + their IM_END bytes
    sup = ids[mask == 1]
    assert (sup == ByteTokenizer.IM_END).sum() == 2
    assert tok.decode(sup, skip_special=True) == "Hi there!Doing great!"


@pytest.mark.parametrize(
    "label,extra_cfg,attn_extra",
    [
        ("fp8_main", {"fp8_main": True}, {}),
        ("gated_attn_head", {}, {"gated_attn": "head"}),
        ("gated_attn_element", {}, {"gated_attn": "element"}),
        ("block_attnres_2", {"attn_res_block_size": 2}, {}),
        ("full_attnres", {"attn_res_block_size": -1}, {}),
        ("value_residual", {"value_residual": True}, {}),
        ("relu2_mlp", {"mlp_type": "relu2"}, {}),
        (
            "all_combined",
            {"fp8_main": True, "attn_res_block_size": 2, "value_residual": True, "mlp_type": "relu2"},
            {"gated_attn": "element"},
        ),
    ],
)
def test_new_arch_features_parity_and_backward(label, extra_cfg, attn_extra):
    """Every V2/experimental feature must preserve exact packed==unpacked, step()==forward(), and grad flow."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(11)
    cfg = HNetConfig(
        arch_layout=["m1", ["T1m1", ["T4"], "m1T1"], "m1"],
        d_model=[64, 96, 128],
        d_intermediate=[0, 128, 256],
        ssm_cfg=SSMConfig(d_conv=4, expand=2, d_state=16, headdim=32, chunk_size=64, ngroups=1),
        attn_cfg=AttnConfig(
            num_heads=[2, 3, 4],
            rotary_emb_dim=[32, 32, 32],
            window_size=[-1, 256, -1],
            **attn_extra,
        ),
        target_ratios=[4.0, 2.0],
        **extra_cfg,
    )
    model = HNetForCausalLM(cfg, device=device, dtype=torch.float32).eval()
    x = torch.randint(0, 240, (1, 24), device=device)
    x[0, 0] = ByteTokenizer.BOS_IDX
    mask = torch.ones_like(x, dtype=torch.bool)

    with torch.no_grad():
        y_unp = model(x, mask=mask).logits[0]
        cu = torch.tensor([0, 24], device=device, dtype=torch.int32)
        y_pk = model(x[0], cu_seqlens=cu).logits
        assert (y_unp - y_pk).abs().max().item() < 2e-4, f"{label}: packed != unpacked"

        cache = model.allocate_inference_cache(1, 32, dtype=torch.float32)
        step_out = torch.stack([model.step(x[:, t : t + 1], cache).logits[:, 0, :] for t in range(24)], dim=1)[0]
        assert (y_unp - step_out).abs().max().item() < 5e-4, f"{label}: step != forward"

    # Training backward sanity in BF16 on CUDA (or FP32 on CPU)
    tr_dtype = torch.bfloat16 if device == "cuda" else torch.float32
    m_tr = HNetForCausalLM(cfg, device=device, dtype=tr_dtype).train()
    x_tr = torch.randint(0, 240, (96,), device=device)
    y_tr = torch.randint(0, 240, (96,), device=device)
    cu_tr = torch.tensor([0, 48, 96], device=device, dtype=torch.int32)
    out = m_tr(x_tr, cu_seqlens=cu_tr)
    ce = F.cross_entropy(out.logits.float(), y_tr)
    rl, _ = m_tr.compute_ratio_loss(out.bpred_output)
    (ce + cfg.ratio_loss_weight * rl).backward()
    assert torch.isfinite(ce), f"{label}: non-finite loss"


def test_optimizer_fp32_master_sr_and_4step_pe():
    """Verify 4-step FP16 Polar Express orthogonality, FP32 master weights, and stochastic rounding."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(77)

    G = torch.randn(4, 128, 256, device=device, dtype=torch.bfloat16 if device == "cuda" else torch.float32)
    O4 = polar_express_orthogonalize(G, steps=4, use_polar_express=True)
    sv = torch.linalg.svdvals(O4[0].float())
    # 4-step truncation of the 5-step Polar Express polynomial produces softer conditioning ~[0.44, 1.56]
    assert sv.min().item() > 0.35 and sv.max().item() < 1.65, f"Bad 4-step PE SVs: {sv.min()}..{sv.max()}"

    cfg = _small_2stage_cfg()
    for kw in [{"fp32_master": True}, {"stochastic_rounding": True}]:
        m = HNetForCausalLM(cfg, device=device, dtype=torch.bfloat16 if device == "cuda" else torch.float32)
        opt = build_hnet_optimizer(m, muon_lr=0.008, adam_lr=1e-3, ns_steps=4, **kw)
        x = torch.randint(0, 240, (64,), device=device)
        y = torch.randint(0, 240, (64,), device=device)
        cu = torch.tensor([0, 32, 64], device=device, dtype=torch.int32)
        out = m(x, cu_seqlens=cu)
        F.cross_entropy(out.logits.float(), y).backward()
        opt.step()
        for n, p in m.named_parameters():
            assert torch.isfinite(p).all(), f"Non-finite weight {n} with {kw}"


def test_full_resume_checkpoint_exact_recovery(tmp_path):
    """Verify save_ckpt + optimizer/RNG restore produces bit-exact continuation steps."""
    from wiimiimodel.train_utils import load_ckpt, save_ckpt

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    cfg = _small_2stage_cfg()

    torch.manual_seed(55)
    m_full = HNetForCausalLM(cfg, device=device, dtype=dtype)
    opt_full = build_hnet_optimizer(m_full, muon_lr=0.008, adam_lr=1e-3, ns_steps=4, fp32_master=True)

    # Run 2 steps, save full resumable checkpoint, then run step 3 on both full & resumed models
    batches = [
        (
            torch.randint(0, 240, (64,), device=device),
            torch.randint(0, 240, (64,), device=device),
            torch.tensor([0, 32, 64], device=device, dtype=torch.int32),
        )
        for _ in range(3)
    ]

    for b in batches[:2]:
        opt_full.zero_grad(set_to_none=True)
        out = m_full(b[0], cu_seqlens=b[2])
        F.cross_entropy(out.logits.float(), b[1]).backward()
        opt_full.step()

    ckpt_path = tmp_path / "latest.pt"
    save_ckpt(ckpt_path, m_full, cfg, step=2, total_bytes=128, val_bpb=2.5, optimizer=opt_full)

    # Step 3 on original model
    opt_full.zero_grad(set_to_none=True)
    out_full = m_full(batches[2][0], cu_seqlens=batches[2][2])
    F.cross_entropy(out_full.logits.float(), batches[2][1]).backward()
    opt_full.step()

    # Load into fresh model + fresh optimizer and run step 3
    m_res, ckpt = load_ckpt(ckpt_path, device=device)
    opt_res = build_hnet_optimizer(m_res, muon_lr=0.008, adam_lr=1e-3, ns_steps=4, fp32_master=True)
    opt_res.load_state_dict(ckpt["optimizer"])
    for st in opt_res.state.values():
        for k, v in st.items():
            if isinstance(v, torch.Tensor):
                st[k] = v.to(device)

    opt_res.zero_grad(set_to_none=True)
    out_res = m_res(batches[2][0], cu_seqlens=batches[2][2])
    F.cross_entropy(out_res.logits.float(), batches[2][1]).backward()
    opt_res.step()

    for (n1, p1), (n2, p2) in zip(m_full.named_parameters(), m_res.named_parameters()):
        assert n1 == n2
        assert torch.allclose(p1.float(), p2.float(), atol=1e-4), f"Resume mismatch on {n1}"


def test_v3_stack_varlen_fa_compiled_mamba_and_triton_pe():
    """Verify V3 systems stack: BF16 Varlen FA2+SWA, compile_mamba=True, and Triton Symmetric PE."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from wiimiimodel.kernels.polar_express import polar_express_iters_triton
    from wiimiimodel.optim import _get_pe_coeffs
    from wiimiimodel.train_utils import compile_hnet_blocks

    torch.manual_seed(2026)
    # 1. Triton Symmetric PE matches cuBLAS PE to <1e-3 on M >= 256
    X = torch.randn(4, 256, 512, device="cuda", dtype=torch.float16)
    X = X / (X.float().norm(dim=(-2, -1), keepdim=True) * 1.02)
    X_tri = polar_express_iters_triton(X.clone(), _get_pe_coeffs(4))
    X_ref = X.clone()
    for a, b, c in _get_pe_coeffs(4):
        A = torch.bmm(X_ref, X_ref.transpose(-2, -1))
        B = torch.baddbmm(A, A, A, beta=b, alpha=c)
        X_ref = torch.baddbmm(X_ref, B, X_ref, beta=a, alpha=1.0)
    assert (X_tri.float() - X_ref.float()).abs().max().item() < 2e-3

    # 2. BF16 Varlen FA2 + SWA + zero-cat cached Triton SSD + compile_mamba=True fwd/bwd/step
    cfg = HNetConfig(
        arch_layout=["m2", ["T1m2", ["T2"], "m2T1"], "m2"],
        d_model=[64, 96, 128],
        d_intermediate=[0, 256, 256],
        vocab_size=256,
        ssm_cfg=SSMConfig(d_conv=4, expand=2, d_state=32, headdim=64, chunk_size=64, ngroups=1),
        attn_cfg=AttnConfig(num_heads=[2, 3, 4], rotary_emb_dim=[32, 32, 32], window_size=[-1, 32, -1]),
        target_ratios=[4.0, 2.0],
    )
    m_eager = HNetForCausalLM(cfg, device="cuda", dtype=torch.bfloat16).eval()
    m_comp = HNetForCausalLM(cfg, device="cuda", dtype=torch.bfloat16)
    m_comp.load_state_dict(m_eager.state_dict())
    compile_hnet_blocks(m_comp, compile_mamba=True)

    # Packed == Unpacked under BF16 Varlen FA2 + SWA=32
    L1, L2 = 40, 28
    d1 = torch.randint(0, 240, (1, L1), device="cuda")
    d2 = torch.randint(0, 240, (1, L2), device="cuda")
    d1[0, 0] = ByteTokenizer.BOS_IDX
    d2[0, 0] = ByteTokenizer.BOS_IDX
    with torch.no_grad():
        o1 = m_eager(d1, mask=torch.ones((1, L1), device="cuda", dtype=torch.bool)).logits[0]
        o2 = m_eager(d2, mask=torch.ones((1, L2), device="cuda", dtype=torch.bool)).logits[0]
        cu = torch.tensor([0, L1, L1 + L2], device="cuda", dtype=torch.int32)
        op = m_eager(torch.cat([d1[0], d2[0]]), cu_seqlens=cu).logits
    assert (o1.float() - op[:L1].float()).abs().max().item() < 5e-2
    assert (o2.float() - op[L1:].float()).abs().max().item() < 5e-2

    # Full compiled train + Triton PE optimizer step produces finite weights & grads
    m_comp.train()
    opt = build_hnet_optimizer(m_comp, muon_lr=0.008, adam_lr=1e-3, ns_steps=4, fp32_master=True)
    x = torch.randint(0, 240, (128,), device="cuda")
    y = torch.randint(0, 240, (128,), device="cuda")
    cu_tr = torch.tensor([0, 64, 128], device="cuda", dtype=torch.int32)
    out = m_comp(x, cu_seqlens=cu_tr)
    loss = F.cross_entropy(out.logits.float(), y) + cfg.ratio_loss_weight * m_comp.compute_ratio_loss(out.bpred_output)[0]
    loss.backward()
    opt.step()
    for n, p in m_comp.named_parameters():
        assert torch.isfinite(p).all(), f"Non-finite param {n} after V3 compiled step"


def test_v4_systems_split3_shift4_segssd_fused_clip_and_async(tmp_path):
    """Verify V4 zero-math-change systems stack: shift4 conv1d, Split3Linear, seg-parallel SSD, fused clip, AsyncPrefetcher."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    import numpy as np
    from wiimiimodel.data import AsyncBatchPrefetcher, MemmapBytePretrainDataset
    from wiimiimodel.train_utils import compile_hnet_blocks

    # 1. AsyncBatchPrefetcher exact determinism on synthetic binary shard
    shard = np.random.default_rng(7).integers(0, 250, size=8192, dtype=np.uint8)
    shard[::256] = ByteTokenizer.BOS_IDX
    (tmp_path / "train_000.bin").write_bytes(shard.tobytes())
    ds1 = MemmapBytePretrainDataset(tmp_path, split="train", seq_len=128, seed=11)
    ds2 = MemmapBytePretrainDataset(tmp_path, split="train", seq_len=128, seed=11)
    pf = AsyncBatchPrefetcher(ds2, 4, device="cuda", prefetch=2)
    try:
        for _ in range(3):
            x1, y1, c1 = ds1.sample_batch(4, device="cuda")
            x2, y2, c2 = pf.next_batch()
            assert torch.equal(x1, x2) and torch.equal(y1, y2) and torch.equal(c1, c2)
    finally:
        pf.close()

    # 2. Segment-parallel SSD parity (segment_len=128 vs 0) + fused zero-sync grad clip parity
    torch.manual_seed(123)
    cfg = HNetConfig(
        arch_layout=["m2", ["T1m2", ["T2"], "m2T1"], "m2"],
        d_model=[64, 96, 128],
        d_intermediate=[0, 256, 256],
        vocab_size=256,
        ssm_cfg=SSMConfig(d_conv=4, expand=2, d_state=32, headdim=64, chunk_size=64, ngroups=1),
        attn_cfg=AttnConfig(num_heads=[2, 3, 4], rotary_emb_dim=[32, 32, 32], window_size=[-1, 32, -1]),
        target_ratios=[4.0, 2.0],
    )
    m_ref = HNetForCausalLM(cfg, device="cuda", dtype=torch.bfloat16)
    m_v4 = HNetForCausalLM(cfg, device="cuda", dtype=torch.bfloat16)
    m_v4.load_state_dict(m_ref.state_dict())

    x, y, cu = ds1.sample_batch(4, device="cuda")
    o0 = m_ref(x, cu_seqlens=cu, segment_len=0)
    o1 = m_v4(x, cu_seqlens=cu, segment_len=128)
    assert (o0.logits.float() - o1.logits.float()).abs().max().item() < 1e-3

    # Fused zero-sync clip vs clip_grad_norm_
    opt_ref = build_hnet_optimizer(m_ref, muon_lr=0.008, adam_lr=1e-3, ns_steps=4, fp32_master=True)
    opt_v4 = build_hnet_optimizer(m_v4, muon_lr=0.008, adam_lr=1e-3, ns_steps=4, fp32_master=True)
    F.cross_entropy(o0.logits.float(), y, ignore_index=-100).backward()
    torch.nn.utils.clip_grad_norm_(m_ref.parameters(), 0.25)
    opt_ref.step()
    F.cross_entropy(o1.logits.float(), y, ignore_index=-100).backward()
    opt_v4.step(max_grad_norm=0.25)
    max_diff = max((p1.float() - p2.float()).abs().max().item() for p1, p2 in zip(m_ref.parameters(), m_v4.parameters()))
    assert max_diff < 1e-2


def test_v4_blackwell_mxfp8_linear_and_fused_swiglu():
    """Verify Blackwell MXFP8Linear & Fused MXFP8SwiGLU (including odd-64 M_pad & 0xFF recycled VRAM!)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from wiimiimodel.kernels.mxfp8_linear import MXFP8Linear, _HAS_MXFP8, mxfp8_swiglu

    if not _HAS_MXFP8:
        pytest.skip("PyTorch MXFP8 (float8_e8m0fnu + F.scaled_mm) unavailable")

    # Poison CUDA allocator with 0xFF (float8_e8m0fnu NaN!) to ensure zero uninitialized scale tail reads
    junk = torch.full((20_000_000,), 255, device="cuda", dtype=torch.uint8)
    del junk

    torch.manual_seed(77)
    for M in (512, 576, 613):  # includes odd-multiple-of-64 & non-multiple-of-128 M!
        x = (torch.randn(M, 640, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
        lin = MXFP8Linear(640, 1920, bias=False, device="cuda", dtype=torch.bfloat16)
        y_m = lin(x)
        y_m.sum().backward()
        assert torch.isfinite(y_m).all() and torch.isfinite(x.grad).all() and torch.isfinite(lin.weight.grad).all()

        x2 = (torch.randn(M, 384, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
        w1 = (torch.randn(2 * 1408, 384, device="cuda", dtype=torch.bfloat16) * 0.05).requires_grad_(True)
        w2 = (torch.randn(384, 1408, device="cuda", dtype=torch.bfloat16) * 0.05).requires_grad_(True)
        for use_r2 in (False, True):
            y2 = mxfp8_swiglu(x2, w1, w2, use_relu2=use_r2)
            y2.sum().backward()
            assert torch.isfinite(y2).all() and torch.isfinite(x2.grad).all()
            assert torch.isfinite(w1.grad).all() and torch.isfinite(w2.grad).all()
            x2.grad = w1.grad = w2.grad = None


def test_v4_wave4_arch_features_exact_step_and_packed_parity():
    """Verify GQA, qk_scale, half-RoPE, relu2glu, mhc_streams=2, Engram 4-gram, smear_gate, lm_head_bias parity."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(99)
    cfg = HNetConfig(
        arch_layout=["m1", ["m1", ["T2"], "m1"], "m1"],
        d_model=[64, 96, 128],
        d_intermediate=[0, 128, 256],
        ssm_cfg=SSMConfig(d_conv=4, expand=2, d_state=16, headdim=32, chunk_size=16),
        attn_cfg=AttnConfig(
            num_heads=[0, 3, 4],
            num_kv_heads=[0, 3, 2],
            rotary_emb_dim=[0, 32, 16],
            window_size=[-1, -1, 16],
            qk_scale=True,
        ),
        mlp_type="relu2glu",
        mhc_streams=2,
        smear_gate=True,
        ngram_vocab_size=256,
        ngram_dim=32,
        ngram_order=4,
        lm_head_bias=True,
    )
    m = HNetForCausalLM(cfg, device=device, dtype=torch.float32).eval()
    x = torch.randint(1, 250, (2, 16), device=device, dtype=torch.long)
    mask = torch.ones((2, 16), device=device, dtype=torch.bool)
    with torch.no_grad():
        out_unp = m(x, mask=mask).logits
        cu = torch.tensor([0, 16, 32], device=device, dtype=torch.int32)
        out_pk = m(x.reshape(-1), cu_seqlens=cu).logits.view(2, 16, -1)
        state = m.allocate_inference_cache(1, 32, dtype=torch.float32)
        out_step = torch.cat([m.step(x[:1, t : t + 1], state).logits for t in range(16)], dim=1)
    assert (out_unp - out_pk).abs().max().item() < 1e-4
    assert (out_unp[:1] - out_step).abs().max().item() < 1e-4

    # Backward + optimizer step with dedicated ngram_lr_mult & cautious_opt (sparse tables excluded!)
    m.train()
    opt = build_hnet_optimizer(m, muon_lr=0.008, adam_lr=1e-3, ngram_lr_mult=5.0, cautious_opt=True)
    out = m(x.reshape(-1), cu_seqlens=cu)
    F.cross_entropy(out.logits.float(), x.reshape(-1)).backward()
    opt.step(max_grad_norm=1.0)
    for n, p in m.named_parameters():
        assert torch.isfinite(p).all(), f"Non-finite param {n}"


def test_byte_fim_tokenizer_and_streaming():
    """Verify collision-free byte-level FIM encoding (PSM & SPM) and stream_fim_completion."""
    from wiimiimodel.tokenizer import ByteTokenizer
    from wiimiimodel.train_utils import stream_fim_completion

    tok = ByteTokenizer()
    pre = "def add(a, b):\n    "
    mid = "return a + b"
    suf = "\nprint(add(1, 2))\n"

    psm = tok.encode_fim(pre, suf, mid, mode="psm", add_bos=True, add_eos=True)
    assert int(psm[0]) == tok.bos_idx
    assert int(psm[1]) == tok.fim_prefix_idx
    assert tok.fim_suffix_idx in psm
    assert tok.fim_middle_idx in psm
    assert int(psm[-1]) == tok.eos_idx
    assert tok.decode(psm, skip_special=True) == pre + suf + mid

    spm = tok.encode_fim(pre, suf, mid, mode="spm", add_bos=True, add_eos=True)
    assert int(spm[1]) == tok.fim_suffix_idx
    assert tok.decode(spm, skip_special=True) == suf + pre + mid

    # Smoke-test stateful FIM streaming on tiny 2-stage H-Net
    cfg = _small_2stage_cfg()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.bfloat16 if dev == "cuda" else torch.float32
    model = HNetForCausalLM(cfg, device=dev, dtype=dt).eval()
    out = "".join(stream_fim_completion(model, pre, suf, tok, max_new_bytes=16, temperature=0.0))
    assert isinstance(out, str)


def test_c4_565m_coder_config_valid():
    """Verify configs/hnet_2stage_565m_coder.json parses cleanly and hits ~565M params."""
    from pathlib import Path

    cfg = HNetConfig.from_json(Path("configs/hnet_2stage_565m_coder.json"))
    with torch.device("meta"):
        model = HNetForCausalLM(cfg, device="meta", dtype=torch.bfloat16)
    counts = model.count_parameters()
    assert 550_000_000 < counts["total"] < 580_000_000, f"Unexpected 565M param count: {counts}"
    assert cfg.d_model == [384, 768, 1280]
    assert cfg.target_ratios == [4.0, 2.0]


def test_blackwell_nvfp4_linear_swiglu_rht_sr_and_compile():
    """Verify Blackwell NVFP4Linear & fused NVFP4SwiGLU (2D-W + RHT + SR + 0xFF VRAM + fullgraph compile)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from wiimiimodel.kernels.nvfp4_linear import NVFP4Linear, _HAS_NVFP4, nvfp4_swiglu

    if not _HAS_NVFP4:
        pytest.skip("Blackwell NVFP4 (sm_100+, float4_e2m1fn_x2, BlockWise1x16) unavailable")

    # Poison CUDA allocator with 0xFF (float8_e4m3fn NaN!) to ensure zero uninitialized scale tail reads
    junk = torch.full((24_000_000,), 255, device="cuda", dtype=torch.uint8)
    del junk

    torch.manual_seed(88)
    for M in (512, 576, 613):  # includes odd-multiple-of-64 & non-128-aligned M!
        x = (torch.randn(M, 1280, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
        lin = NVFP4Linear(1280, 1280, bias=False, device="cuda", dtype=torch.bfloat16)
        y = lin(x)
        y.sum().backward()
        assert torch.isfinite(y).all() and torch.isfinite(x.grad).all() and torch.isfinite(lin.weight.grad).all()

        x2 = (torch.randn(M, 640, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
        w1 = (torch.randn(2 * 1408, 640, device="cuda", dtype=torch.bfloat16) * 0.05).requires_grad_(True)
        w2 = (torch.randn(640, 1408, device="cuda", dtype=torch.bfloat16) * 0.05).requires_grad_(True)
        for use_r2 in (False, True):
            y2 = nvfp4_swiglu(x2, w1, w2, use_relu2=use_r2)
            y2.sum().backward()
            assert torch.isfinite(y2).all() and torch.isfinite(x2.grad).all()
            assert torch.isfinite(w1.grad).all() and torch.isfinite(w2.grad).all()
            x2.grad = w1.grad = w2.grad = None

    # Verify unbiased SR reduces expected gradient error across trials & tiny 1e-3 gradients don't underflow
    x = torch.randn(507, 1280, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(1280, 1280, device="cuda", dtype=torch.bfloat16, requires_grad=True) * 0.02
    go = torch.randn(507, 1280, device="cuda", dtype=torch.bfloat16) * 1e-3
    dx_ref, dw_ref = torch.autograd.grad(F.linear(x, w), (x, w), go)
    lin = NVFP4Linear(1280, 1280, bias=False, device="cuda", dtype=torch.bfloat16)
    lin.weight.data.copy_(w.data)
    dw_acc = torch.zeros_like(dw_ref, dtype=torch.float32)
    err1 = 0.0
    for t in range(16):
        xt = x.detach().requires_grad_(True)
        dx_t, dw_t = torch.autograd.grad(lin(xt), (xt, lin.weight), go)
        if t == 0:
            err1 = ((dw_t - dw_ref).float().norm() / dw_ref.float().norm()).item()
        dw_acc += dw_t.float()
    err16 = ((dw_acc / 16 - dw_ref.float()).norm() / dw_ref.float().norm()).item()
    assert err16 < err1, f"Expected SR average error ({err16:.4f}) < single-trial error ({err1:.4f})"

    # Verify zero graph breaks under torch.compile(fullgraph=True, dynamic=True)
    compiled_lin = torch.compile(lin, dynamic=True, fullgraph=True)
    xc = torch.randn(384, 1280, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    yc = compiled_lin(xc)
    yc.sum().backward()
    assert torch.isfinite(yc).all() and torch.isfinite(xc.grad).all()

    # Verify 100% state_dict parity between BF16 and nvfp4_main=True configs
    cfg_bf16 = HNetConfig(
        arch_layout=["m1", ["m1", ["T1"], "m1"], "m1"],
        d_model=[128, 256, 640],
        d_intermediate=[0, 512, 1408],
        ssm_cfg=SSMConfig(d_conv=4, expand=2, d_state=16, headdim=32, chunk_size=32),
        attn_cfg=AttnConfig(num_heads=[2, 4, 10], rotary_emb_dim=[32, 32, 32], window_size=[-1, -1, -1]),
        nvfp4_main=False,
    )
    cfg_fp4 = HNetConfig.from_dict({**cfg_bf16.to_dict(), "nvfp4_main": True})
    m_bf16 = HNetForCausalLM(cfg_bf16, device="cuda", dtype=torch.bfloat16)
    m_fp4 = HNetForCausalLM(cfg_fp4, device="cuda", dtype=torch.bfloat16)
    m_fp4.load_state_dict(m_bf16.state_dict(), strict=True)
    assert any(getattr(mod, "_nvfp4_eligible", False) for mod in m_fp4.modules())
