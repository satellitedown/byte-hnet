"""Shared training & generation utilities for wiimiimodel."""

from __future__ import annotations

from pathlib import Path

import torch

from .config import HNetConfig
from .model import HNetForCausalLM
from .tokenizer import ByteTokenizer


def configure_cuda_fast_math() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
    torch.set_float32_matmul_precision("high")
    torch._dynamo.config.cache_size_limit = 64
    if torch.cuda.is_available():
        try:
            if hasattr(torch._C, "_accelerator_setAllocatorSettings"):
                torch._C._accelerator_setAllocatorSettings("expandable_segments:True")
            else:
                torch.cuda.memory._set_allocator_settings("expandable_segments:True")
        except Exception:
            pass


def compile_hnet_blocks(model: HNetForCausalLM, compile_mamba: bool = True) -> None:
    """Compile all Transformer and Mamba-2 blocks, post-stage RMSNorms, Routers, and residual combiners."""
    def _walk(mod):
        if mod.__class__.__name__ == "HNet" and not mod.is_innermost:
            mod.routing_module = torch.compile(mod.routing_module, dynamic=True)
            mod._combine_fn = torch.compile(mod._combine_streams_impl, dynamic=True)
        for _name, child in mod.named_children():
            cname = child.__class__.__name__
            if cname == "Isotropic":
                for i, (layer, arch) in enumerate(zip(child.layers, child.arch_full)):
                    if compile_mamba or arch in ("t", "T"):
                        child.layers[i] = torch.compile(layer, dynamic=True)
                child.rmsnorm = torch.compile(child.rmsnorm, dynamic=True)
            else:
                _walk(child)

    _walk(model.backbone)


def save_ckpt(
    path: Path,
    model: HNetForCausalLM,
    cfg: HNetConfig,
    step: int,
    total_bytes: int,
    val_bpb: float,
    optimizer: torch.optim.Optimizer | None = None,
    extra: dict | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw_sd = {k.replace("_orig_mod.", ""): v.detach().cpu() for k, v in model.state_dict().items()}
    payload = {
        "config": cfg.to_dict(),
        "model": raw_sd,
        "step": step,
        "total_bytes": total_bytes,
        "val_bpb": val_bpb,
        **(extra or {}),
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_ckpt(path: Path, device: str = "cuda") -> tuple[HNetForCausalLM, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = HNetConfig.from_dict(ckpt["config"])
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = HNetForCausalLM(cfg, device=device, dtype=dtype)
    cleaned = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model"].items()}
    model.load_state_dict(cleaned, strict=True)
    return model, ckpt


@torch.inference_mode()
def stream_chat_reply(
    model: HNetForCausalLM,
    messages: list[dict[str, str]],
    tokenizer: ByteTokenizer,
    max_new_bytes: int = 512,
    temperature: float = 0.6,
    top_p: float = 0.9,
    no_repeat_ngram_bytes: int = 24,
    max_prompt_bytes: int = 3584,
):
    """Stream assistant response byte-by-byte using H-Net's exact stateful step() inference."""
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    prompt_ids, _ = tokenizer.encode_chat(messages, add_generation_prompt=True, add_bos=True)
    if len(prompt_ids) > max_prompt_bytes:
        prompt_ids = prompt_ids[-max_prompt_bytes:]
        prompt_ids[0] = tokenizer.bos_idx

    input_ids = torch.from_numpy(prompt_ids.astype("int64")).to(device).unsqueeze(0)
    cache = model.allocate_inference_cache(1, input_ids.shape[1] + max_new_bytes + 8, dtype=dtype)
    mask = torch.ones_like(input_ids, dtype=torch.bool)

    out = model(input_ids, mask=mask, inference_params=cache)
    logits = out.logits[0, -1, :].float()

    generated: list[int] = []
    byte_buf: list[int] = []

    for _ in range(max_new_bytes):
        step_logits = logits.clone()
        step_logits[tokenizer.bos_idx] = -float("inf")
        step_logits[tokenizer.im_start_idx] = -float("inf")
        step_logits[tokenizer.pad_idx] = -float("inf")
        step_logits[tokenizer.fim_prefix_idx] = -float("inf")
        step_logits[tokenizer.fim_suffix_idx] = -float("inf")
        step_logits[tokenizer.fim_middle_idx] = -float("inf")
        step_logits[tokenizer.file_sep_idx] = -float("inf")

        # Byte-level exact n-gram loop guard (avoids distorting single-byte letter frequencies)
        if no_repeat_ngram_bytes > 1 and len(generated) >= no_repeat_ngram_bytes - 1:
            prefix = generated[-(no_repeat_ngram_bytes - 1) :]
            plen = len(prefix)
            for i in range(len(generated) - plen):
                if generated[i : i + plen] == prefix:
                    step_logits[generated[i + plen]] = -float("inf")

        if temperature <= 0.0:
            next_id = int(torch.argmax(step_logits).item())
        else:
            step_logits = step_logits / temperature
            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(step_logits, descending=True)
                cum_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                remove = cum_probs > top_p
                remove[1:] = remove[:-1].clone()
                remove[0] = False
                step_logits[sorted_idx[remove]] = -float("inf")
            probs = torch.softmax(step_logits, dim=-1)
            next_id = int(torch.multinomial(probs, 1).item())

        if next_id in (tokenizer.im_end_idx, tokenizer.eos_idx):
            break

        generated.append(next_id)
        byte_buf.append(next_id)
        text_chunk, byte_buf = tokenizer.decode_streaming(byte_buf)
        if text_chunk:
            yield text_chunk

        next_tensor = torch.tensor([[next_id]], dtype=torch.long, device=device)
        out = model.step(next_tensor, cache)
        logits = out.logits[0, -1, :].float()

    if byte_buf:
        yield tokenizer.decode(byte_buf, skip_special=True)


@torch.inference_mode()
def stream_fim_completion(
    model: HNetForCausalLM,
    prefix: str,
    suffix: str,
    tokenizer: ByteTokenizer,
    mode: str = "psm",
    max_new_bytes: int = 256,
    temperature: float = 0.2,
    top_p: float = 0.95,
    max_prompt_bytes: int = 3584,
):
    """Stream byte-level Fill-in-the-Middle completion between `prefix` and `suffix`."""
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    # Keep total FIM prompt within max_prompt_bytes by trimming outer context if needed
    pre_b = prefix.encode("utf-8", errors="ignore")
    suf_b = suffix.encode("utf-8", errors="ignore")
    budget = max_prompt_bytes - 4
    if len(pre_b) + len(suf_b) > budget:
        suf_keep = min(len(suf_b), budget // 3)
        pre_keep = budget - suf_keep
        pre_b = pre_b[-pre_keep:]
        suf_b = suf_b[:suf_keep]

    prompt_ids = tokenizer.encode_fim(pre_b, suf_b, middle=b"", mode=mode, add_bos=True, add_eos=False)
    input_ids = torch.from_numpy(prompt_ids.astype("int64")).to(device).unsqueeze(0)
    cache = model.allocate_inference_cache(1, input_ids.shape[1] + max_new_bytes + 8, dtype=dtype)
    mask = torch.ones_like(input_ids, dtype=torch.bool)

    out = model(input_ids, mask=mask, inference_params=cache)
    logits = out.logits[0, -1, :].float()

    byte_buf: list[int] = []
    for _ in range(max_new_bytes):
        step_logits = logits.clone()
        for sb in (
            tokenizer.bos_idx,
            tokenizer.im_start_idx,
            tokenizer.im_end_idx,
            tokenizer.pad_idx,
            tokenizer.fim_prefix_idx,
            tokenizer.fim_suffix_idx,
            tokenizer.fim_middle_idx,
            tokenizer.file_sep_idx,
        ):
            step_logits[sb] = -float("inf")

        if temperature <= 0.0:
            next_id = int(torch.argmax(step_logits).item())
        else:
            step_logits = step_logits / temperature
            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(step_logits, descending=True)
                cum_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                remove = cum_probs > top_p
                remove[1:] = remove[:-1].clone()
                remove[0] = False
                step_logits[sorted_idx[remove]] = -float("inf")
            probs = torch.softmax(step_logits, dim=-1)
            next_id = int(torch.multinomial(probs, 1).item())

        if next_id == tokenizer.eos_idx:
            break

        byte_buf.append(next_id)
        text_chunk, byte_buf = tokenizer.decode_streaming(byte_buf)
        if text_chunk:
            yield text_chunk

        next_tensor = torch.tensor([[next_id]], dtype=torch.long, device=device)
        out = model.step(next_tensor, cache)
        logits = out.logits[0, -1, :].float()

    if byte_buf:
        yield tokenizer.decode(byte_buf, skip_special=True)
