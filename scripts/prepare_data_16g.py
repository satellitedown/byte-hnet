"""Fast parallel 16 GB multi-source UTF-8 byte corpus builder for 8-hour RTX 5090 V3 training.

Composition (~16.0 GB total, 100% unique documents, strictly disjoint from val_000.bin):
  - Existing 4.0 GB (hardlinked from data/pretrain/train_000..007.bin: 2.8 GB FineWeb-Edu + 1.2 GB Cosmopedia-v2)
  - +7.0 GB fresh FineWeb-Edu (sample/10BT/003..013, strictly after existing shards) -> 61% total
  - +3.0 GB fresh Cosmopedia-v2 (train-00005..00040, strictly after existing shards) -> 26% total
  - +2.0 GB fresh FineMath-4plus (train-00000..00031, curated math & reasoning) -> 13% total
  - val_000.bin copied byte-for-byte from data/pretrain/val_000.bin for apples-to-apples BPB comparison.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import shutil
import time
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi

from wiimiimodel.tokenizer import ByteTokenizer


def _stream_source_to_shards(
    tag: str,
    repo: str,
    files: list[str],
    out_dir: Path,
    target_mb: int,
    shard_mb: int = 500,
) -> dict:
    tok = ByteTokenizer()
    t0 = time.time()
    urls = [f"https://huggingface.co/datasets/{repo}/resolve/main/{f}" for f in files]
    ds = load_dataset("parquet", data_files=urls, split="train", streaming=True)

    target_bytes = target_mb * 1024 * 1024
    shard_bytes = shard_mb * 1024 * 1024
    written = 0
    shard_idx = 0
    docs = 0
    buf = bytearray()
    bos = bytes([tok.bos_idx])
    eos = bytes([tok.eos_idx])

    for row in ds:
        text = row.get("text") or ""
        if len(text) < 64:
            continue
        raw = text.strip().encode("utf-8", errors="ignore")
        if len(raw) < 64:
            continue
        buf.extend(bos)
        buf.extend(raw)
        buf.extend(eos)
        written += len(raw) + 2
        docs += 1
        if len(buf) >= shard_bytes or written >= target_bytes:
            sp = out_dir / f"train_{tag}_{shard_idx:03d}.bin"
            sp.write_bytes(buf)
            elapsed = time.time() - t0
            print(
                f"[{tag}] wrote {sp.name} ({len(buf)/1e6:.1f} MB) | "
                f"total {written/1e9:.2f}/{target_bytes/1e9:.2f} GB ({written/max(elapsed,1)/1e6:.1f} MB/s)",
                flush=True,
            )
            buf.clear()
            shard_idx += 1
            if written >= target_bytes:
                break

    if buf:
        sp = out_dir / f"train_{tag}_{shard_idx:03d}.bin"
        sp.write_bytes(buf)
        shard_idx += 1

    return {
        "tag": tag,
        "repo": repo,
        "bytes": written,
        "docs": docs,
        "shards": shard_idx,
        "elapsed_sec": round(time.time() - t0, 1),
    }


def main() -> None:
    src_dir = Path("data/pretrain")
    out_dir = Path("data/pretrain_16g")
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("total_train_bytes", 0) >= 15_500_000_000 and (out_dir / "val_000.bin").exists():
            print(f"[16g] Already prepared ({meta['total_train_bytes']/1e9:.2f} GB), skipping.")
            return

    t0 = time.time()
    # 1. Exact same held-out val shard as data/pretrain for apples-to-apples BPB comparison
    val_dst = out_dir / "val_000.bin"
    if not val_dst.exists():
        shutil.copy2(src_dir / "val_000.bin", val_dst)

    # 2. Hardlink existing 4.0 GB disjoint train shards (zero copy, zero disk bloat)
    existing_bytes = 0
    for p in sorted(src_dir.glob("train_*.bin")):
        dst = out_dir / p.name
        if not dst.exists():
            os.link(p, dst)
        existing_bytes += dst.stat().st_size
    print(f"[16g] Linked {existing_bytes/1e9:.2f} GB existing shards + copied val_000.bin.", flush=True)

    # 3. Resolve strictly disjoint parquet shard lists
    api = HfApi()
    fw_files = sorted(
        f for f in api.list_repo_files("HuggingFaceFW/fineweb-edu", repo_type="dataset")
        if f.startswith("sample/10BT/") and f.endswith(".parquet")
    )[3:]  # Skip 000..002 (covers first ~6 GB > existing 2.8 GB + val)
    cosmo_files = sorted(
        f for f in api.list_repo_files("HuggingFaceTB/smollm-corpus", repo_type="dataset")
        if f.startswith("cosmopedia-v2/") and f.endswith(".parquet")
    )[5:45]  # Skip 00000..00004 (covers first ~2.5 GB > existing 1.2 GB + val)
    math_files = sorted(
        f for f in api.list_repo_files("HuggingFaceTB/finemath", repo_type="dataset")
        if f.startswith("finemath-4plus/") and f.endswith(".parquet")
    )[:32]

    jobs = [
        ("fw", "HuggingFaceFW/fineweb-edu", fw_files, 7000),
        ("cosmo", "HuggingFaceTB/smollm-corpus", cosmo_files, 3000),
        ("math", "HuggingFaceTB/finemath", math_files, 2000),
    ]

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        futs = [
            ex.submit(_stream_source_to_shards, tag, repo, files, out_dir, mb)
            for tag, repo, files, mb in jobs
        ]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())

    total_train_bytes = sum(p.stat().st_size for p in out_dir.glob("train_*.bin"))
    meta = {
        "total_train_bytes": total_train_bytes,
        "val_bytes": val_dst.stat().st_size,
        "existing_linked_bytes": existing_bytes,
        "sources": results,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"[16g] COMPLETE in {meta['elapsed_sec']}s: {total_train_bytes/1e9:.2f} GB train "
        f"({len(list(out_dir.glob('train_*.bin')))} shards), {val_dst.stat().st_size/1e6:.1f} MB val.",
        flush=True,
    )


if __name__ == "__main__":
    main()
