"""Visualize H-Net's learned Stage 0 and Stage 1 dynamic chunk boundaries in terminal."""

from __future__ import annotations

import torch

from .model import HNetForCausalLM
from .tokenizer import ByteTokenizer

# Alternating subtle ANSI background colors to highlight chunk boundaries cleanly
_PALETTE = [
    "\033[48;5;24m\033[97m",   # deep blue
    "\033[48;5;58m\033[97m",   # olive
    "\033[48;5;53m\033[97m",   # plum
    "\033[48;5;23m\033[97m",   # teal
    "\033[48;5;94m\033[97m",   # amber
    "\033[48;5;60m\033[97m",   # slate
]
_RESET = "\033[0m"


@torch.inference_mode()
def inspect_chunks(
    model: HNetForCausalLM,
    text: str,
    tokenizer: ByteTokenizer | None = None,
) -> dict:
    """Run forward pass on text and map Stage 0 and Stage 1 boundaries back to byte indices."""
    tok = tokenizer or ByteTokenizer()
    device = next(model.parameters()).device
    raw_bytes = tok.encode_text(text, add_bos=True, add_eos=False)
    input_ids = torch.from_numpy(raw_bytes.astype("int64")).to(device).unsqueeze(0)
    mask = torch.ones_like(input_ids, dtype=torch.bool)

    was_training = model.training
    model.eval()
    out = model(input_ids, mask=mask)
    if was_training:
        model.train()

    # Strip leading BOS byte for display alignment
    text_bytes = raw_bytes[1:]
    L = len(text_bytes)
    stage_chunks: list[list[bytes]] = []
    stage_ratios: list[float] = []

    # Map each stage's boundary indices onto original byte positions
    active_byte_positions = list(range(len(raw_bytes)))
    for bpred in out.bpred_output:
        bmask = bpred.boundary_mask[0].bool().cpu().tolist()
        # Current boundary positions in raw_bytes coordinates
        stage_starts = [pos for pos, is_b in zip(active_byte_positions, bmask) if is_b]
        # Convert to text_bytes coordinates (excluding BOS at index 0)
        text_starts = sorted({max(0, p - 1) for p in stage_starts if p >= 1})
        if not text_starts or text_starts[0] != 0:
            text_starts = [0] + text_starts
        chunks = []
        for idx, s in enumerate(text_starts):
            e = text_starts[idx + 1] if idx + 1 < len(text_starts) else L
            if e > s:
                chunks.append(bytes(text_bytes[s:e].tolist()))
        stage_chunks.append(chunks)
        stage_ratios.append(L / max(len(chunks), 1))
        active_byte_positions = stage_starts

    return {
        "text": text,
        "num_bytes": L,
        "stage_chunks": stage_chunks,
        "stage_ratios": stage_ratios,
    }


def format_chunks_ansi(chunks: list[bytes]) -> str:
    parts = []
    for i, ch in enumerate(chunks):
        s = ch.decode("utf-8", errors="replace").replace("\n", "\\n")
        color = _PALETTE[i % len(_PALETTE)]
        parts.append(f"{color}{s}{_RESET}")
    return "".join(parts)


def format_chunks_plain(chunks: list[bytes]) -> str:
    return " | ".join(
        ch.decode("utf-8", errors="replace").replace("\n", "\\n") for ch in chunks
    )
