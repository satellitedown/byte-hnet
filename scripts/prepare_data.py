"""Download and pack pure UTF-8 byte shards for H-Net pretraining and Chat SFT.

Pretraining mix (aligned with SmolLM3 / Cartesia From Tokens to Bytes I):
  - 70% HuggingFaceFW/fineweb-edu (sample-10BT)
  - 30% HuggingFaceTB/smollm-corpus (cosmopedia-v2)
Stored as flat uint8 binary shards (`data/pretrain/train_*.bin`, `val_000.bin`)
with BOS (254) ... EOS (255) document markers for zero-bleed packed training.

Chat SFT mix:
  - HuggingFaceTB/smol-smoltalk (curated for compact conversational models)
  - Small set of clean multi-turn conversational bootstrap examples
Stored as `data/sft/sft_{train,val}_{ids.bin,mask.bin,offsets.npy}` with exact
assistant-only byte loss masks.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from datasets import load_dataset
from tqdm import tqdm

from wiimiimodel.tokenizer import ByteTokenizer


_CONVO_BOOTSTRAP: list[list[dict[str, str]]] = [
    [
        {"role": "user", "content": "Hi!"},
        {"role": "assistant", "content": "Hello! How can I help you today?"},
    ],
    [
        {"role": "user", "content": "Hey, how are you doing?"},
        {"role": "assistant", "content": "I'm doing great, thanks for asking! What would you like to talk about?"},
    ],
    [
        {"role": "user", "content": "Who are you?"},
        {"role": "assistant", "content": "I'm WiiMii, a byte-level H-Net language model trained from scratch without a tokenizer. I read and write text directly as raw UTF-8 bytes using dynamic chunking!"},
    ],
    [
        {"role": "user", "content": "What makes your architecture different from a regular LLM?"},
        {"role": "assistant", "content": "Instead of using a fixed BPE tokenizer, I use a 2-stage Hierarchical Network (H-Net) with dynamic chunking. Mamba-2 layers read raw bytes, learned routers group them into semantic chunks, a Transformer main network reasons over the chunks, and decoders expand them back to bytes."},
    ],
    [
        {"role": "user", "content": "Hello! Can we have a quick chat?"},
        {"role": "assistant", "content": "Of course! I'd be happy to chat with you. What's on your mind?"},
        {"role": "user", "content": "Tell me an interesting fact about space."},
        {"role": "assistant", "content": "A day on Venus is longer than a year on Venus. It takes Venus about 243 Earth days to rotate once on its axis, but only about 225 Earth days to complete one orbit around the Sun."},
    ],
    [
        {"role": "user", "content": "Thanks for your help!"},
        {"role": "assistant", "content": "You're very welcome! Let me know if you have any other questions."},
    ],
    [
        {"role": "user", "content": "Good morning!"},
        {"role": "assistant", "content": "Good morning! Hope you're having a wonderful start to your day. How can I help?"},
    ],
    [
        {"role": "user", "content": "What can you help me with?"},
        {"role": "assistant", "content": "I can chat with you, answer everyday questions, explain concepts simply, help brainstorm ideas, or write short stories. What would you like to try?"},
    ],
    [
        {"role": "user", "content": "Tell me a fun fact."},
        {"role": "assistant", "content": "Octopuses have three hearts and blue blood! Two hearts pump blood to their gills, and the third pumps it to the rest of their body."},
        {"role": "user", "content": "That's cool, tell me another one!"},
        {"role": "assistant", "content": "Honey never spoils. Archaeologists have found pots of honey in ancient Egyptian tombs that are over 3,000 years old and still completely edible."},
    ],
    [
        {"role": "user", "content": "How's it going?"},
        {"role": "assistant", "content": "Going really well! Just here and ready to chat. What's new with you?"},
    ],
]


def prepare_pretrain(
    out_dir: Path,
    target_train_mb: int = 4000,
    val_mb: int = 20,
    shard_mb: int = 500,
    fineweb_ratio: float = 0.70,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("target_train_mb", 0) >= target_train_mb and (out_dir / "val_000.bin").exists():
            print(f"[pretrain] Already prepared ({meta['train_bytes']/1e9:.2f} GB) in {out_dir}, skipping.")
            return

    tok = ByteTokenizer()
    t0 = time.time()
    print(f"[pretrain] Streaming FineWeb-Edu ({fineweb_ratio:.0%}) + Cosmopedia-v2 ({1-fineweb_ratio:.0%}) -> {target_train_mb} MB train + {val_mb} MB val...")

    ds_fw = iter(
        load_dataset(
            "HuggingFaceFW/fineweb-edu",
            name="sample-10BT",
            split="train",
            streaming=True,
        )
    )
    ds_cosmo = iter(
        load_dataset(
            "HuggingFaceTB/smollm-corpus",
            name="cosmopedia-v2",
            split="train",
            streaming=True,
        )
    )

    val_target = val_mb * 1024 * 1024
    train_target = target_train_mb * 1024 * 1024
    shard_bytes_target = shard_mb * 1024 * 1024

    rng = np.random.default_rng(12345)

    def next_doc_bytes() -> bytes:
        use_fw = rng.random() < fineweb_ratio
        for _ in range(10):
            try:
                row = next(ds_fw) if use_fw else next(ds_cosmo)
                text = row.get("text", "")
                if text and len(text) >= 64:
                    raw = text.strip().encode("utf-8", errors="ignore")
                    if len(raw) >= 64:
                        return bytes([tok.bos_idx]) + raw + bytes([tok.eos_idx])
            except StopIteration:
                use_fw = not use_fw
        raise RuntimeError("Dataset stream exhausted unexpectedly")

    # 1. Held-out validation shard first (strictly disjoint from train)
    val_buf = bytearray()
    with tqdm(total=val_target, unit="B", unit_scale=True, desc="pretrain val") as pbar:
        while len(val_buf) < val_target:
            doc = next_doc_bytes()
            val_buf.extend(doc)
            pbar.update(len(doc))
    val_path = out_dir / "val_000.bin"
    val_path.write_bytes(val_buf)

    # 2. Train shards
    total_written = 0
    shard_idx = 0
    cur_buf = bytearray()
    with tqdm(total=train_target, unit="B", unit_scale=True, desc="pretrain train") as pbar:
        while total_written < train_target:
            doc = next_doc_bytes()
            cur_buf.extend(doc)
            total_written += len(doc)
            pbar.update(len(doc))
            if len(cur_buf) >= shard_bytes_target or total_written >= train_target:
                sp = out_dir / f"train_{shard_idx:03d}.bin"
                sp.write_bytes(cur_buf)
                cur_buf.clear()
                shard_idx += 1

    meta = {
        "target_train_mb": target_train_mb,
        "train_bytes": total_written,
        "val_bytes": len(val_buf),
        "num_train_shards": shard_idx,
        "fineweb_ratio": fineweb_ratio,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[pretrain] Done in {meta['elapsed_sec']}s: {total_written/1e9:.2f} GB train ({shard_idx} shards), {len(val_buf)/1e6:.1f} MB val.")


def prepare_sft(
    out_dir: Path,
    max_convs: int = 120_000,
    val_convs: int = 2000,
    max_conv_bytes: int = 2048,
    force: bool = False,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    if not force and meta_path.exists() and (out_dir / "sft_train_ids.bin").exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("chat_filtered"):
            print(f"[sft] Already prepared chat-filtered ({meta['train_convs']} train convs, {meta['train_bytes']/1e6:.1f} MB) in {out_dir}, skipping.")
            return

    tok = ByteTokenizer()
    t0 = time.time()
    print(f"[sft] Streaming conversational mix from HuggingFaceTB/smol-smoltalk + everyday-conversations...")

    ds = load_dataset("HuggingFaceTB/smol-smoltalk", split="train", streaming=True)
    try:
        ds_everyday = load_dataset("HuggingFaceTB/everyday-conversations-llama3.1-2k", split="train_sft")
    except Exception:
        ds_everyday = []

    val_ids, val_masks, val_offs = bytearray(), bytearray(), [0]
    tr_ids, tr_masks, tr_offs = bytearray(), bytearray(), [0]

    def append_conv(
        msgs: list[dict[str, str]],
        ids_buf: bytearray,
        mask_buf: bytearray,
        offs: list[int],
    ) -> bool:
        if not msgs or len(msgs) < 2:
            return False
        cleaned = []
        has_asst = False
        for m in msgs:
            role = (m.get("role") or "").strip().lower()
            content = (m.get("content") or "").strip()
            if role not in ("system", "user", "assistant") or not content:
                continue
            if role == "assistant":
                has_asst = True
            cleaned.append({"role": role, "content": content})
        if not has_asst or len(cleaned) < 2:
            return False

        enc_ids, enc_mask = tok.encode_chat(cleaned, add_generation_prompt=False, add_bos=True)
        if len(enc_ids) < 16 or len(enc_ids) > max_conv_bytes:
            return False
        if int(enc_mask.sum()) < 4:
            return False

        ids_buf.extend(enc_ids.tobytes())
        mask_buf.extend(enc_mask.tobytes())
        offs.append(len(ids_buf))
        return True

    # 1. Clean greeting / identity / casual bootstrap (~1,000 turns, ~1% of mix)
    for _ in range(100):
        for msgs in _CONVO_BOOTSTRAP:
            append_conv(msgs, tr_ids, tr_masks, tr_offs)

    # 2. Upsample pure casual multi-turn conversations (everyday-conversations-llama3.1-2k, 5x -> ~11k convs)
    everyday_added = 0
    for rep in range(5):
        for row in ds_everyday:
            msgs = row.get("messages")
            if msgs and append_conv(msgs, tr_ids, tr_masks, tr_offs):
                everyday_added += 1
    print(f"[sft] Added {everyday_added:,} everyday-conversations samples.")

    # 3. Conversational & helpful Q&A from smol-smoltalk (filtering out code dumps & rigid puzzles)
    preferred_sources = {"smol-magpie-ultra-short", "openhermes-50k", "everyday-conversations", "smollm-rewrite-30k"}
    val_count = 0
    tr_count = len(tr_offs) - 1

    with tqdm(total=max_convs, unit="conv", desc="sft chat mix") as pbar:
        for row in ds:
            src = row.get("source", "")
            if src and src not in preferred_sources:
                continue
            msgs = row.get("messages")
            if not msgs:
                continue
            # Filter out heavy fenced code-block dumps so the model stays natural & conversational
            joined = " ".join((m.get("content") or "") for m in msgs)
            if "```" in joined or "def " in joined or "import " in joined:
                continue

            if val_count < val_convs:
                if append_conv(msgs, val_ids, val_masks, val_offs):
                    val_count += 1
            else:
                reps = 4 if src == "everyday-conversations" else 1
                added = False
                for _ in range(reps):
                    if append_conv(msgs, tr_ids, tr_masks, tr_offs):
                        tr_count += 1
                        added = True
                if added:
                    pbar.update(reps)
                    if tr_count >= max_convs:
                        break

    (out_dir / "sft_val_ids.bin").write_bytes(val_ids)
    (out_dir / "sft_val_mask.bin").write_bytes(val_masks)
    np.save(out_dir / "sft_val_offsets.npy", np.array(val_offs, dtype=np.int64))

    (out_dir / "sft_train_ids.bin").write_bytes(tr_ids)
    (out_dir / "sft_train_mask.bin").write_bytes(tr_masks)
    np.save(out_dir / "sft_train_offsets.npy", np.array(tr_offs, dtype=np.int64))

    meta = {
        "chat_filtered": True,
        "train_convs": len(tr_offs) - 1,
        "train_bytes": len(tr_ids),
        "val_convs": len(val_offs) - 1,
        "val_bytes": len(val_ids),
        "max_conv_bytes": max_conv_bytes,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[sft] Done in {meta['elapsed_sec']}s: {meta['train_convs']:,} train convs ({meta['train_bytes']/1e6:.1f} MB), {meta['val_convs']:,} val convs.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare byte-level pretraining & chat SFT datasets")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--train-mb", type=int, default=4000, help="Pretraining train bytes in MB")
    parser.add_argument("--val-mb", type=int, default=20, help="Pretraining val bytes in MB")
    parser.add_argument("--shard-mb", type=int, default=500, help="Bytes per train shard in MB")
    parser.add_argument("--sft-convs", type=int, default=200_000, help="Max SFT conversations")
    parser.add_argument("--skip-pretrain", action="store_true")
    parser.add_argument("--skip-sft", action="store_true")
    args = parser.parse_args()

    if not args.skip_pretrain:
        prepare_pretrain(
            args.data_root / "pretrain",
            target_train_mb=args.train_mb,
            val_mb=args.val_mb,
            shard_mb=args.shard_mb,
        )
    if not args.skip_sft:
        prepare_sft(
            args.data_root / "sft",
            max_convs=args.sft_convs,
        )


if __name__ == "__main__":
    main()
