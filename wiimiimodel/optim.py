"""Zero-Copy Contiguous-Bucket Compiled NorMuon (FP16 Polar Express) + Cautious WD + Multi-Tensor AdamW.

Ultra-fast RTX 5090 (Blackwell) & H100 (Hopper) implementation:
- Packs same-shaped Muon 2D weight states (`momentum_buffer`, `v_row`, `master_param`)
  into contiguous 3D `(K, M, N)` bucket buffers with per-parameter views in `self.state`
  (100% state_dict / --resume compatible, zero 700 MB/step FP32 stack/unbind copy waste!).
- Fuses momentum lerp, Nesterov, 4/5-step FP16-TensorCore `baddbmm` Polar Express,
  NorMuon row-normalization, Cautious WD, in-place FP32 master update, and BF16 cast
  into ONE `torch.compile(dynamic=True)` graph with 0-D tensor LR (zero WSD recompiles!).
- Multi-tensor `torch._foreach_*` Cautious AdamW with precision-preserving `load_state_dict`.
"""

from __future__ import annotations

import math

import torch
from torch.optim import Optimizer

from wiimiimodel.kernels.polar_express import polar_express_iters_triton

_POLAR_EXPRESS_COEFFS: list[tuple[float, float, float]] = [
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
]
_POLAR_EXPRESS_SAFE_CACHE: dict[int, list[tuple[float, float, float]]] = {}


def _get_pe_coeffs(steps: int) -> list[tuple[float, float, float]]:
    if steps not in _POLAR_EXPRESS_SAFE_CACHE:
        _POLAR_EXPRESS_SAFE_CACHE[steps] = [
            (a / 1.01, b / (1.01 ** 3), c / (1.01 ** 5))
            for a, b, c in _POLAR_EXPRESS_COEFFS[: steps - 1]
        ] + [_POLAR_EXPRESS_COEFFS[steps - 1]]
    return _POLAR_EXPRESS_SAFE_CACHE[steps]


_NS_COEFFS = (3.4445, -4.7750, 2.0315)


def _fp32_to_bf16_sr(x: torch.Tensor) -> torch.Tensor:
    """Unbiased stochastic rounding from FP32 -> BF16 using sign-magnitude bit addition."""
    x_f = x.float().contiguous()
    bits = x_f.view(torch.int32)
    rand_bits = torch.randint(0, 65536, bits.shape, device=bits.device, dtype=torch.int32)
    rounded = (bits + rand_bits) & ~0xFFFF
    return rounded.view(torch.float32).to(torch.bfloat16)


def _pe_bmm_fp16_core(X_in: torch.Tensor, steps: int, transposed: bool) -> torch.Tensor:
    X = X_in.transpose(-2, -1).contiguous() if transposed else X_in.contiguous()
    norm = X.float().norm(dim=(-2, -1), keepdim=True).clamp(min=1e-7)
    X = (X.float() / (norm * 1.02)).to(torch.float16)
    for a, b, c in _get_pe_coeffs(steps):
        A = torch.bmm(X, X.transpose(-2, -1))
        B = torch.baddbmm(A, A, A, beta=b, alpha=c)
        X = torch.baddbmm(X, B, X, beta=a, alpha=1.0)
    if transposed:
        X = X.transpose(-2, -1)
    return X


def _pe_bmm_fp16_5(G: torch.Tensor) -> torch.Tensor:
    return _pe_bmm_fp16_core(G, 5, G.shape[-2] > G.shape[-1])


def _pe_bmm_fp16_4(G: torch.Tensor) -> torch.Tensor:
    return _pe_bmm_fp16_core(G, 4, G.shape[-2] > G.shape[-1])


def _pe_bmm_fp16_3(G: torch.Tensor) -> torch.Tensor:
    return _pe_bmm_fp16_core(G, 3, G.shape[-2] > G.shape[-1])


_COMPILED_PE_CACHE: dict[int, object] = {}


def _get_compiled_pe(steps: int):
    if steps not in _COMPILED_PE_CACHE:
        fn = {3: _pe_bmm_fp16_3, 4: _pe_bmm_fp16_4, 5: _pe_bmm_fp16_5}[steps]
        _COMPILED_PE_CACHE[steps] = torch.compile(fn, dynamic=True)
    return _COMPILED_PE_CACHE[steps]


def _make_muon_pre_step(transposed: bool):
    """Compiled pre-PE kernel: fused grad_scale, in-place momentum, Nesterov, row-parallel norm, FP16 scale."""

    def _pre(
        G: torch.Tensor,
        mom: torch.Tensor,
        beta1_t: torch.Tensor,
        grad_scale_t: torch.Tensor,
    ) -> torch.Tensor:
        g_s = G * grad_scale_t.to(G.dtype)
        one_m_b1 = (1.0 - beta1_t).to(G.dtype)
        b1_g = beta1_t.to(G.dtype)
        mom.mul_(b1_g).add_(g_s * one_m_b1)
        nesterov = g_s * one_m_b1 + mom * b1_g
        # Row-parallel Frobenius norm (K*M blocks instead of K blocks -> saturates all SMs!)
        row_sq_sum = nesterov.float().square().sum(dim=-1)
        norm = row_sq_sum.sum(dim=-1).sqrt().clamp(min=1e-7)[:, None, None]
        X = (nesterov.float() / (norm * 1.02)).to(torch.float16)
        return X.transpose(-2, -1).contiguous() if transposed else X.contiguous()

    return torch.compile(_pre, dynamic=True)


def _make_muon_post_step(transposed: bool, use_normuon: bool, cautious_wd: bool):
    """Compiled post-PE kernel: algebra-fused NorMuon + Cautious WD + in-place FP32 master update."""

    def _post(
        X_pe: torch.Tensor,
        v_row: torch.Tensor,
        master: torch.Tensor,
        lr_t: torch.Tensor,
        wd_t: torch.Tensor,
        beta2_t: torch.Tensor,
        scale_t: torch.Tensor,
    ) -> torch.Tensor:
        ortho = (X_pe.transpose(-2, -1) if transposed else X_pe).float()
        if use_normuon:
            # Algebra-fused NorMuon: compute exact orig_norm & after_norm from (K, M, 1) row_sq
            # in 1 pass instead of 3 full HBM passes over the giant (K, M, N) matrix!
            row_sq = ortho.square().mean(dim=-1, keepdim=True)
            v_row.mul_(beta2_t).add_(row_sq * (1.0 - beta2_t))
            n_cols = ortho.shape[-1]
            orig_norm = (row_sq.sum(dim=-2, keepdim=True) * n_cols).sqrt().clamp(min=1e-8)
            inv_v = torch.rsqrt(v_row + 1e-8)
            after_norm = ((row_sq / (v_row + 1e-8)).sum(dim=-2, keepdim=True) * n_cols).sqrt().clamp(min=1e-8)
            row_scale = inv_v * (orig_norm / after_norm) * scale_t
            updates = ortho * row_scale
        else:
            updates = ortho * scale_t

        if cautious_wd:
            wd_mask = (updates * master >= 0).float()
            master.add_(master * wd_mask * (-lr_t * wd_t))
        else:
            master.mul_(1.0 - lr_t * wd_t)
        master.add_(updates * (-lr_t))
        return master.to(torch.bfloat16)

    return torch.compile(_post, dynamic=True)


_MUON_PRE_CACHE: dict[bool, object] = {}
_MUON_POST_CACHE: dict[tuple[bool, bool, bool], object] = {}


def _get_muon_pre_step(transposed: bool):
    fn = _MUON_PRE_CACHE.get(transposed)
    if fn is None:
        fn = _make_muon_pre_step(transposed)
        _MUON_PRE_CACHE[transposed] = fn
    return fn


def _get_muon_post_step(transposed: bool, use_normuon: bool, cautious_wd: bool):
    key = (transposed, use_normuon, cautious_wd)
    fn = _MUON_POST_CACHE.get(key)
    if fn is None:
        fn = _make_muon_post_step(*key)
        _MUON_POST_CACHE[key] = fn
    return fn


@torch.no_grad()
def warmup_muon_kernels(optimizer: Optimizer, device: str | torch.device = "cuda") -> None:
    """Compile pre/post Muon kernels and autotune Triton Symmetric PE shapes with zero weight mutation."""
    if not torch.cuda.is_available():
        return
    seen_shapes: set[tuple[int, int, int, int, bool, bool]] = set()
    for group in optimizer.param_groups:
        if not group.get("use_muon", False):
            continue
        ns_steps = group.get("ns_steps", 4)
        use_normuon = group.get("use_normuon", True)
        cautious_wd = group.get("cautious_wd", True)
        by_shape: dict[tuple[int, int], int] = {}
        for p in group["params"]:
            if p.is_cuda and p.ndim == 2 and p.dtype == torch.bfloat16:
                sh = (p.shape[0], p.shape[1])
                by_shape[sh] = by_shape.get(sh, 0) + 1
        for (out_dim, in_dim), k_cnt in by_shape.items():
            seen_shapes.add((k_cnt, out_dim, in_dim, ns_steps, use_normuon, cautious_wd))

    if not seen_shapes:
        return
    z_sc = {k: torch.tensor(v, device=device, dtype=torch.float32) for k, v in [("lr", 0.008), ("wd", 0.1), ("b1", 0.95), ("b2", 0.95), ("sc", 2.0), ("gs", 1.0)]}
    for trans in (False, True):
        m_d, n_d = (128, 64) if trans else (64, 128)
        pre_fn = _get_muon_pre_step(trans)
        x_fp16 = pre_fn(
            torch.randn(2, m_d, n_d, device=device, dtype=torch.bfloat16),
            torch.zeros(2, m_d, n_d, device=device, dtype=torch.bfloat16),
            z_sc["b1"],
            z_sc["gs"],
        )
        for un, cwd in {(s[4], s[5]) for s in seen_shapes}:
            post_fn = _get_muon_post_step(trans, un, cwd)
            _ = post_fn(
                x_fp16,
                torch.zeros(2, m_d, 1, device=device, dtype=torch.float32),
                torch.zeros(2, m_d, n_d, device=device, dtype=torch.float32),
                z_sc["lr"], z_sc["wd"], z_sc["b2"], z_sc["sc"],
            )
    # Autotune Triton Symmetric PE on each unique (M_small, N_big) shape
    tuned_mn: set[tuple[int, int]] = set()
    for k_cnt, out_dim, in_dim, ns_steps, _, _ in seen_shapes:
        m_s, n_b = min(out_dim, in_dim), max(out_dim, in_dim)
        if (m_s, n_b) in tuned_mn:
            continue
        tuned_mn.add((m_s, n_b))
        dummy = torch.randn((k_cnt, m_s, n_b), device=device, dtype=torch.float16) * 0.02
        polar_express_iters_triton(dummy, _get_pe_coeffs(ns_steps))


@torch.no_grad()
def polar_express_orthogonalize(
    G: torch.Tensor,
    steps: int = 5,
    use_polar_express: bool = True,
) -> torch.Tensor:
    """Compute approximate polar factor U V^T of a 2D or batched 3D tensor (..., M, N)."""
    assert G.ndim in (2, 3)
    if G.is_cuda and G.ndim == 3 and use_polar_express and steps in (3, 4, 5):
        fn = _get_compiled_pe(steps)
        return fn(G).to(G.dtype)

    compute_dtype = torch.float16 if G.is_cuda else torch.float32
    transposed = G.shape[-2] > G.shape[-1]
    X = G.transpose(-2, -1).contiguous() if transposed else G.contiguous()

    norm = X.float().norm(dim=(-2, -1), keepdim=True).clamp(min=1e-7)
    X = (X.float() / (norm * 1.02)).to(compute_dtype)

    if use_polar_express:
        coeffs = _get_pe_coeffs(steps)
        for a, b, c in coeffs:
            A = X @ X.transpose(-2, -1)
            B = b * A + c * (A @ A)
            X = a * X + B @ X
    else:
        a, b, c = _NS_COEFFS
        for _ in range(steps):
            A = X @ X.transpose(-2, -1)
            B = b * A + c * (A @ A)
            X = a * X + B @ X

    if transposed:
        X = X.transpose(-2, -1)
    return X.to(G.dtype)


class HybridNorMuonAdamW(Optimizer):
    """Zero-copy contiguous-bucket compiled NorMuon (FP16 Polar Express + CWD) for hidden 2D matrices
    + Multi-Tensor Cautious AdamW for embeddings, router, residual_proj, norms, SSM scalars.
    """

    def __init__(
        self,
        param_groups: list[dict],
        muon_lr: float = 0.015,
        adam_lr: float = 1.5e-3,
        momentum: float = 0.95,
        normuon_beta2: float = 0.95,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
        ns_steps: int = 5,
        use_normuon: bool = True,
        use_polar_express: bool = True,
        cautious_wd: bool = True,
        cautious_opt: bool = False,
        fp32_master: bool = False,
        stochastic_rounding: bool = False,
    ) -> None:
        defaults = dict(
            lr=adam_lr,
            muon_lr=muon_lr,
            adam_lr=adam_lr,
            momentum=momentum,
            normuon_beta2=normuon_beta2,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            use_normuon=use_normuon,
            use_polar_express=use_polar_express,
            cautious_wd=cautious_wd,
            cautious_opt=cautious_opt,
            fp32_master=fp32_master,
            stochastic_rounding=stochastic_rounding,
            lr_multiplier=1.0,
            use_muon=False,
        )
        super().__init__(param_groups, defaults)
        self._muon_buckets: dict[tuple, dict] = {}
        self._aux_streams: dict[torch.device, tuple[torch.cuda.Stream, torch.cuda.Stream]] = {}
        self._unit_scale: dict[torch.device, torch.Tensor] = {}

    def _get_aux_streams(self, device: torch.device) -> tuple[torch.cuda.Stream, torch.cuda.Stream]:
        streams = self._aux_streams.get(device)
        if streams is None:
            streams = (torch.cuda.Stream(device=device), torch.cuda.Stream(device=device))
            self._aux_streams[device] = streams
        return streams

    def load_state_dict(self, state_dict: dict) -> None:
        """Restore optimizer state preserving exact FP32 master weights & moments on param device."""
        super().load_state_dict(state_dict)
        self._muon_buckets.clear()
        fp32_keys = {"master_param", "exp_avg", "exp_avg_sq", "v_row"}
        saved_state = state_dict.get("state", {})
        flat_params = [p for g in self.param_groups for p in g["params"]]
        for idx, p in enumerate(flat_params):
            st = self.state.get(p)
            src = saved_state.get(idx)
            if st is None or src is None:
                continue
            for k, v in st.items():
                if isinstance(v, torch.Tensor):
                    if k in fp32_keys and k in src and isinstance(src[k], torch.Tensor):
                        st[k] = src[k].to(device=p.device, dtype=torch.float32).clone()
                    else:
                        st[k] = v.to(device=p.device)

    def _get_or_init_muon_bucket(
        self,
        group_idx: int,
        shape_key: tuple[int, int, torch.dtype],
        plist: list[torch.Tensor],
        use_normuon: bool,
        fp32_master: bool,
    ) -> dict:
        key = (group_idx, shape_key)
        bucket = self._muon_buckets.get(key)
        if bucket is not None and bucket["params"] == plist:
            return bucket

        out_dim, in_dim, p_dtype = shape_key
        K = len(plist)
        device = plist[0].device
        mom_buf = torch.zeros((K, out_dim, in_dim), device=device, dtype=p_dtype)
        v_row_buf = torch.zeros((K, out_dim, 1), device=device, dtype=torch.float32)
        master_buf = (
            torch.empty((K, out_dim, in_dim), device=device, dtype=torch.float32)
            if (fp32_master and p_dtype != torch.float32)
            else None
        )

        for i, p in enumerate(plist):
            st = self.state[p]
            if "momentum_buffer" in st:
                mom_buf[i].copy_(st["momentum_buffer"].to(device=device, dtype=p_dtype))
            st["momentum_buffer"] = mom_buf[i]
            if use_normuon:
                if "v_row" in st:
                    v_row_buf[i].copy_(st["v_row"].to(device=device, dtype=torch.float32))
                st["v_row"] = v_row_buf[i]
            if master_buf is not None:
                if "master_param" in st:
                    master_buf[i].copy_(st["master_param"].to(device=device, dtype=torch.float32))
                else:
                    master_buf[i].copy_(p.detach().float())
                st["master_param"] = master_buf[i]

        min_dim = min(out_dim, in_dim)
        max_dim = max(out_dim, in_dim)
        bucket = {
            "params": list(plist),
            "mom_buf": mom_buf,
            "v_row_buf": v_row_buf,
            "master_buf": master_buf,
            "pe_A": torch.empty((K, min_dim, min_dim), device=device, dtype=torch.float16),
            "pe_B": torch.empty((K, min_dim, min_dim), device=device, dtype=torch.float16),
            "pe_Xnext": torch.empty((K, min_dim, max_dim), device=device, dtype=torch.float16),
            "scalars": {
                k: torch.zeros((), device=device, dtype=torch.float32)
                for k in ("lr", "wd", "beta1", "beta2", "scale")
            },
        }
        self._muon_buckets[key] = bucket
        return bucket

    @torch.no_grad()
    def step(self, closure=None, max_grad_norm: float | None = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # Detect CUDA device to overlap independent AdamW & small Muon buckets on aux streams
        cuda_dev = None
        for group in self.param_groups:
            for p in group["params"]:
                if p.is_cuda:
                    cuda_dev = p.device
                    break
            if cuda_dev is not None:
                break

        # Optional fused zero-sync global gradient norm clipping!
        # Computes 0-D GPU grad_scale once (zero .item() sync, zero 178MB grad rewrite pass!).
        grad_scale_t: torch.Tensor | None = None
        if max_grad_norm is not None and max_grad_norm > 0.0:
            all_grads = [p.grad for g in self.param_groups for p in g["params"] if p.grad is not None]
            if all_grads:
                norms = torch._foreach_norm(all_grads, 2.0)
                total_norm = torch.linalg.vector_norm(torch.stack([n.float() for n in norms]))
                grad_scale_t = (max_grad_norm / (total_norm + 1e-6)).clamp(max=1.0)
        if grad_scale_t is None and cuda_dev is not None:
            grad_scale_t = self._unit_scale.get(cuda_dev)
            if grad_scale_t is None:
                grad_scale_t = torch.ones((), device=cuda_dev, dtype=torch.float32)
                self._unit_scale[cuda_dev] = grad_scale_t

        main_stream = torch.cuda.current_stream(cuda_dev) if cuda_dev is not None else None
        aux_muon_stream = None
        adam_stream = None
        used_aux_muon = False
        used_adam_stream = False
        if cuda_dev is not None:
            aux_muon_stream, adam_stream = self._get_aux_streams(cuda_dev)

        for g_idx, group in enumerate(self.param_groups):
            use_muon = group["use_muon"]
            mult = group["lr_multiplier"]
            wd = group["weight_decay"]
            cautious_wd = group["cautious_wd"]
            fp32_master = group["fp32_master"]
            stochastic_rounding = group["stochastic_rounding"]

            if use_muon:
                lr = group["muon_lr"] * mult
                beta1 = group["momentum"]
                beta2 = group["normuon_beta2"]
                ns_steps = group["ns_steps"]
                use_normuon = group["use_normuon"]
                use_pe = group["use_polar_express"]

                by_shape: dict[tuple[int, int, torch.dtype], list[torch.Tensor]] = {}
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    by_shape.setdefault((p.shape[0], p.shape[1], p.dtype), []).append(p)

                for (out_dim, in_dim, p_dtype), plist in by_shape.items():
                    scale = 0.2 * math.sqrt(max(out_dim, in_dim))
                    # Fast path: zero-copy contiguous bucket + Triton Symmetric PE + algebra-fused NorMuon!
                    if (
                        plist[0].is_cuda
                        and fp32_master
                        and p_dtype == torch.bfloat16
                        and use_pe
                        and ns_steps in (3, 4, 5)
                    ):
                        # Overlap smaller Stage-0/1 buckets on aux_muon_stream concurrently with Main buckets
                        n_elems = len(plist) * out_dim * in_dim
                        use_aux = (aux_muon_stream is not None) and (n_elems < 10_000_000)
                        if use_aux and not used_aux_muon:
                            aux_muon_stream.wait_stream(main_stream)
                            used_aux_muon = True
                        ctx = torch.cuda.stream(aux_muon_stream) if use_aux else torch.cuda.stream(main_stream)
                        with ctx:
                            bucket = self._get_or_init_muon_bucket(
                                g_idx, (out_dim, in_dim, p_dtype), plist, use_normuon, fp32_master
                            )
                            if use_aux:
                                for p in plist:
                                    p.grad.record_stream(aux_muon_stream)
                                if grad_scale_t is not None:
                                    grad_scale_t.record_stream(aux_muon_stream)
                            G_stack = torch.stack([p.grad for p in plist], dim=0)
                            sbuf = bucket["scalars"]
                            sbuf["lr"].fill_(lr)
                            sbuf["wd"].fill_(wd)
                            sbuf["beta1"].fill_(beta1)
                            sbuf["beta2"].fill_(beta2)
                            sbuf["scale"].fill_(scale)
                            transposed = out_dim > in_dim
                            pre_fn = _get_muon_pre_step(transposed)
                            post_fn = _get_muon_post_step(transposed, use_normuon, cautious_wd)
                            X_fp16 = pre_fn(G_stack, bucket["mom_buf"], sbuf["beta1"], grad_scale_t)
                            X_pe = polar_express_iters_triton(
                                X_fp16,
                                _get_pe_coeffs(ns_steps),
                                A_buf=bucket["pe_A"],
                                B_buf=bucket["pe_B"],
                                X_next_buf=bucket["pe_Xnext"],
                            )
                            p_new = post_fn(
                                X_pe,
                                bucket["v_row_buf"],
                                bucket["master_buf"],
                                sbuf["lr"],
                                sbuf["wd"],
                                sbuf["beta2"],
                                sbuf["scale"],
                            )
                            torch._foreach_copy_(plist, list(p_new.unbind(0)))
                        continue

                    # Generic path (CPU, BF16-only, stochastic_rounding, or custom ns_steps)
                    for p in plist:
                        state = self.state[p]
                        if len(state) == 0:
                            state["momentum_buffer"] = torch.zeros_like(p)
                            if use_normuon:
                                state["v_row"] = torch.zeros(
                                    (p.shape[0], 1), device=p.device, dtype=torch.float32
                                )
                            if fp32_master and p.dtype != torch.float32:
                                state["master_param"] = p.detach().float().clone()

                    grads = [p.grad for p in plist]
                    if max_grad_norm is not None and max_grad_norm > 0.0 and grad_scale_t is not None:
                        grads = torch._foreach_mul(grads, grad_scale_t.to(grads[0].dtype))
                    bufs = [self.state[p]["momentum_buffer"] for p in plist]

                    torch._foreach_lerp_(bufs, grads, 1.0 - beta1)
                    nesterov = torch._foreach_lerp(grads, bufs, beta1)

                    G_stack = torch.stack(nesterov, dim=0)
                    ortho = polar_express_orthogonalize(
                        G_stack, steps=ns_steps, use_polar_express=use_pe
                    ).float()

                    if use_normuon:
                        v_list = [self.state[p]["v_row"] for p in plist]
                        v_rows = torch.stack(v_list, dim=0)
                        row_sq = ortho.square().mean(dim=-1, keepdim=True)
                        v_rows.lerp_(row_sq, 1.0 - beta2)
                        orig_norm = ortho.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-8)
                        ortho = ortho * torch.rsqrt(v_rows + 1e-8)
                        ortho = ortho * (orig_norm / ortho.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-8))
                        torch._foreach_copy_(v_list, list(v_rows.unbind(0)))

                    if fp32_master and p_dtype != torch.float32:
                        m_list = [self.state[p]["master_param"] for p in plist]
                        p_stack = torch.stack(m_list, dim=0)
                        updates = ortho * scale
                        if wd > 0.0:
                            if cautious_wd:
                                wd_mask = (updates * p_stack >= 0).float()
                                p_stack.add_(p_stack * wd_mask, alpha=-lr * wd)
                            else:
                                p_stack.mul_(1.0 - lr * wd)
                        p_stack.add_(updates, alpha=-lr)
                        torch._foreach_copy_(m_list, list(p_stack.unbind(0)))
                        torch._foreach_copy_(plist, list(p_stack.to(p_dtype).unbind(0)))
                    elif stochastic_rounding and p_dtype == torch.bfloat16:
                        p_stack = torch.stack(plist, dim=0).float()
                        updates = ortho * scale
                        if wd > 0.0:
                            if cautious_wd:
                                wd_mask = (updates * p_stack >= 0).float()
                                p_stack.add_(p_stack * wd_mask, alpha=-lr * wd)
                            else:
                                p_stack.mul_(1.0 - lr * wd)
                        p_stack.add_(updates, alpha=-lr)
                        p_bf16 = _fp32_to_bf16_sr(p_stack)
                        torch._foreach_copy_(plist, list(p_bf16.unbind(0)))
                    else:
                        updates = (ortho * scale).to(p_dtype)
                        p_stack = torch.stack(plist, dim=0)
                        if wd > 0.0:
                            if cautious_wd:
                                wd_mask = (updates * p_stack >= 0).to(p_dtype)
                                p_stack.add_(p_stack * wd_mask, alpha=-lr * wd)
                            else:
                                p_stack.mul_(1.0 - lr * wd)
                        p_stack.add_(updates, alpha=-lr)
                        torch._foreach_copy_(plist, list(p_stack.unbind(0)))
            else:
                lr = group["adam_lr"] * mult
                beta1, beta2 = group["betas"]
                eps = group["eps"]

                run_on_adam_stream = (adam_stream is not None) and any(
                    p.is_cuda and p.grad is not None for p in group["params"]
                )
                if run_on_adam_stream and not used_adam_stream:
                    adam_stream.wait_stream(main_stream)
                    used_adam_stream = True
                adam_ctx = (
                    torch.cuda.stream(adam_stream)
                    if run_on_adam_stream
                    else (torch.cuda.stream(main_stream) if main_stream is not None else _NullContext())
                )
                with adam_ctx:
                    params_f32: list[torch.Tensor] = []
                    params_orig: list[torch.Tensor] = []
                    params_need_copy_o: list[torch.Tensor] = []
                    params_need_copy_f: list[torch.Tensor] = []
                    grads_f32: list[torch.Tensor] = []
                    ms: list[torch.Tensor] = []
                    vs: list[torch.Tensor] = []
                    step_val = None

                    for p in group["params"]:
                        if p.grad is None:
                            continue
                        if run_on_adam_stream:
                            p.grad.record_stream(adam_stream)
                        state = self.state[p]
                        if len(state) == 0:
                            state["step"] = 0
                            state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                            state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                            if fp32_master and p.dtype != torch.float32:
                                state["master_param"] = p.detach().float().clone()
                        state["step"] += 1
                        step_val = state["step"]
                        params_orig.append(p)
                        if fp32_master and p.dtype != torch.float32:
                            p_f = state["master_param"]
                            params_f32.append(p_f)
                            params_need_copy_o.append(p)
                            params_need_copy_f.append(p_f)
                        elif p.dtype != torch.float32:
                            p_f = p.float()
                            params_f32.append(p_f)
                            params_need_copy_o.append(p)
                            params_need_copy_f.append(p_f)
                        else:
                            params_f32.append(p)
                        grads_f32.append(p.grad.float())
                        ms.append(state["exp_avg"])
                        vs.append(state["exp_avg_sq"])

                    if not params_orig:
                        continue

                    if max_grad_norm is not None and max_grad_norm > 0.0 and grad_scale_t is not None:
                        if run_on_adam_stream:
                            grad_scale_t.record_stream(adam_stream)
                        torch._foreach_mul_(grads_f32, grad_scale_t)

                    bc1 = 1.0 - beta1 ** step_val
                    bc2 = 1.0 - beta2 ** step_val

                    torch._foreach_lerp_(ms, grads_f32, 1.0 - beta1)
                    g_sq = torch._foreach_mul(grads_f32, grads_f32)
                    torch._foreach_lerp_(vs, g_sq, 1.0 - beta2)

                    denom = torch._foreach_sqrt(vs)
                    torch._foreach_div_(denom, math.sqrt(bc2))
                    torch._foreach_add_(denom, eps)

                    updates = torch._foreach_div(ms, denom)
                    torch._foreach_div_(updates, bc1)

                    if group.get("cautious_opt", False) and not group.get("is_sparse_table", False):
                        # Liang et al. 2025 Cautious Optimizer: mask updates aligned with current gradient
                        # (excluded on sparse embedding tables where most rows have zero grad per batch)
                        align_prods = torch._foreach_mul(updates, grads_f32)
                        for u_t, ap_t in zip(updates, align_prods):
                            m_c = (ap_t > 0).float()
                            u_t.mul_(m_c).div_(m_c.mean().clamp(min=1e-3))

                    if wd > 0.0:
                        if cautious_wd:
                            prods = torch._foreach_mul(updates, params_f32)
                            masks = [(pr >= 0).float() for pr in prods]
                            wd_terms = torch._foreach_mul(params_f32, masks)
                            torch._foreach_add_(params_f32, wd_terms, alpha=-lr * wd)
                            torch._foreach_add_(params_f32, updates, alpha=-lr)
                        else:
                            torch._foreach_mul_(params_f32, 1.0 - lr * wd)
                            torch._foreach_add_(params_f32, updates, alpha=-lr)
                    else:
                        torch._foreach_add_(params_f32, updates, alpha=-lr)

                    if params_need_copy_o:
                        if stochastic_rounding and not fp32_master:
                            casted = [
                                _fp32_to_bf16_sr(pf) if po.dtype == torch.bfloat16 else pf.to(po.dtype)
                                for po, pf in zip(params_need_copy_o, params_need_copy_f)
                            ]
                        else:
                            casted = [pf.to(po.dtype) for po, pf in zip(params_need_copy_o, params_need_copy_f)]
                        torch._foreach_copy_(params_need_copy_o, casted)

        if main_stream is not None:
            if used_aux_muon:
                main_stream.wait_stream(aux_muon_stream)
            if used_adam_stream:
                main_stream.wait_stream(adam_stream)

        return loss


class _NullContext:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


def build_hnet_optimizer(
    model: torch.nn.Module,
    muon_lr: float = 0.012,
    adam_lr: float = 1.2e-3,
    weight_decay: float = 0.1,
    lr_multipliers: list[float] | None = None,
    use_muon: bool = True,
    use_normuon: bool = True,
    use_polar_express: bool = True,
    cautious_wd: bool = True,
    cautious_opt: bool = False,
    ns_steps: int = 5,
    fp32_master: bool = False,
    stochastic_rounding: bool = False,
    adam_betas: tuple[float, float] = (0.9, 0.95),
    muon_momentum: float = 0.95,
    normuon_beta2: float = 0.95,
    embed_lr_mult: float = 1.0,
    head_lr_mult: float = 1.0,
    ngram_lr_mult: float = 1.0,
) -> HybridNorMuonAdamW:
    """Partition H-Net parameters into stage-modulated NorMuon and AdamW groups."""
    if lr_multipliers is None:
        lr_multipliers = getattr(model.config, "lr_multipliers", [2.5, 1.5, 1.0])

    buckets: dict[tuple[bool, float, float, bool], list[torch.nn.Parameter]] = {}

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue

        stage_idx = getattr(p, "_stage_idx", 0)
        mult = lr_multipliers[min(stage_idx, len(lr_multipliers) - 1)]
        is_sparse_table = "ngram_tables" in name
        if is_sparse_table:
            mult = mult * ngram_lr_mult * embed_lr_mult
        elif "embeddings" in name:
            mult = mult * embed_lr_mult
        elif "lm_head" in name or "mtp_heads" in name:
            mult = mult * head_lr_mult

        no_wd = (
            getattr(p, "_no_weight_decay", False)
            or p.ndim < 2
            or name.endswith(".bias")
            or "norm" in name
            or "pad_dimension" in name
            or "embeddings" in name
            or is_sparse_table
        )
        wd = 0.0 if no_wd else weight_decay

        is_excluded_from_muon = (
            "embeddings" in name
            or is_sparse_table
            or "lm_head" in name
            or "mtp_heads" in name
            or "routing_module" in name
            or "residual_proj" in name
            or "conv_weight" in name
            or "gate_proj" in name
        )
        param_uses_muon = bool(use_muon and p.ndim == 2 and not is_excluded_from_muon)

        key = (param_uses_muon, mult, wd, is_sparse_table)
        buckets.setdefault(key, []).append(p)

    param_groups = []
    for (param_uses_muon, mult, wd, is_sparse_table), params in buckets.items():
        param_groups.append(
            {
                "params": params,
                "use_muon": param_uses_muon,
                "is_sparse_table": is_sparse_table,
                "lr_multiplier": mult,
                "weight_decay": wd,
                "base_weight_decay": wd,
                "muon_lr": muon_lr,
                "adam_lr": adam_lr,
                "lr": muon_lr if param_uses_muon else adam_lr,
            }
        )

    return HybridNorMuonAdamW(
        param_groups,
        muon_lr=muon_lr,
        adam_lr=adam_lr,
        momentum=muon_momentum,
        betas=adam_betas,
        normuon_beta2=normuon_beta2,
        weight_decay=weight_decay,
        ns_steps=ns_steps,
        use_normuon=use_normuon,
        use_polar_express=use_polar_express,
        cautious_wd=cautious_wd,
        cautious_opt=cautious_opt,
        fp32_master=fp32_master,
        stochastic_rounding=stochastic_rounding,
    )


def get_wsd_lr_factor(
    step: int,
    total_steps: int,
    warmup_frac: float = 0.05,
    decay_frac: float = 0.20,
    min_lr_ratio: float = 0.05,
) -> float:
    """Warmup-Stable-Decay (WSD) multiplier in [min_lr_ratio, 1.0]."""
    if total_steps <= 1:
        return 1.0
    warmup_steps = max(1, int(total_steps * warmup_frac))
    decay_steps = max(1, int(total_steps * decay_frac))
    stable_end = max(warmup_steps, total_steps - decay_steps)

    if step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    if step < stable_end:
        return 1.0
    progress = min(1.0, float(step - stable_end) / float(max(1, total_steps - stable_end)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def set_optimizer_lr_scale(
    optimizer: HybridNorMuonAdamW,
    base_muon_lr: float,
    base_adam_lr: float,
    lr_factor: float,
    wd_factor: float | None = None,
) -> None:
    for group in optimizer.param_groups:
        group["muon_lr"] = base_muon_lr * lr_factor
        group["adam_lr"] = base_adam_lr * lr_factor
        group["lr"] = (group["muon_lr"] if group["use_muon"] else group["adam_lr"]) * group["lr_multiplier"]
        if wd_factor is not None and "base_weight_decay" in group:
            group["weight_decay"] = group["base_weight_decay"] * wd_factor
