"""Fast parallel coding pretraining & SFT byte-shard builder for byte-hnet C4 (565M).

Pretraining mix (default 56,000 MB = ~55 GB for 24h Colab H100 ~1.15x Chinchilla):
  - 45% Curated Source Code (`codeparrot/github-code-clean`, MIT/open, strictly filtered
        to HTML, CSS, JavaScript, TypeScript, Python, Rust, C, C++, GO, Shell, SQL, capped Markdown;
        drops node_modules/minified/binary junk; prepends `<FILE_SEP>path\n`; applies
        native 50% byte-level Fill-in-the-Middle PSM/SPM with mid-identifier + multi-line spans!)
  - 25% Code Web, Tutorials & Docs (`OpenCoder-LLM/opc-fineweb-code-corpus`, MIT)
  - 15% Synthetic & Algorithmic Code (`OpenCoder-LLM/opc-annealing-corpus`, filtered to target langs)
  - 10% Math & Algorithmic Reasoning (`HuggingFaceTB/finemath`, finemath-4plus)
  -  5% Clean English & Textbooks (`HuggingFaceTB/smollm-corpus`, cosmopedia-v2)

Held-out validation (`val_000.bin`): strictly disjoint trailing shards from code + web-code + math.

Coding SFT mix (default 150,000 conversations, max 4096 bytes so single-file HTML pages fit whole):
  - 35% `ise-uiuc/Magicoder-Evol-Instruct-110K` (Python, HTML/CSS/JS, SQL, general code)
  - 20% `ise-uiuc/Magicoder-OSS-Instruct-75K` (filtered to web + Python/Rust/C/C++/Go/Shell)
  - 15% `OpenCoder-LLM/opc-sft-stage2` (educational + evol + package instruct)
  - 15% `nvidia/OpenCodeInstruct` (unit-test verified, average_test_score >= 0.8)
  - 15% `HuggingFaceTB/smol-smoltalk` (clean natural conversation & instruction following)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import time
from pathlib import Path

import numpy as np
from datasets import load_dataset
from huggingface_hub import HfApi

from wiimiimodel.tokenizer import ByteTokenizer

TARGET_CODE_LANGS = frozenset({
    "HTML",
    "CSS",
    "JavaScript",
    "TypeScript",
    "Python",
    "Rust",
    "C",
    "C++",
    "GO",
    "Shell",
    "SQL",
    "Markdown",
})

TARGET_LOWER_LANGS = frozenset({
    "html",
    "css",
    "javascript",
    "js",
    "typescript",
    "ts",
    "jsx",
    "tsx",
    "python",
    "py",
    "rust",
    "rs",
    "c",
    "cpp",
    "c++",
    "go",
    "golang",
    "shell",
    "bash",
    "sh",
    "sql",
    "markdown",
    "md",
    "web",
    "json",
    "yaml",
    "",
})

BAD_PATH_SUBSTRINGS = (
    "node_modules/",
    "bower_components/",
    "vendor/",
    "third_party/",
    "3rdparty/",
    "dist/",
    "build/",
    ".min.",
    "-min.",
    ".bundle.",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    ".pb.",
    ".generated.",
    "jquery",
    "bootstrap.css",
)


def _is_clean_code_file(code: str, path: str = "") -> bool:
    if not code or len(code) < 128 or len(code) > 48_000:
        return False
    low_path = (path or "").lower()
    if any(b in low_path for b in BAD_PATH_SUBSTRINGS):
        return False
    lines = code.splitlines()
    if len(lines) < 4:
        return False
    max_line = max(len(ln) for ln in lines)
    if max_line > 500:
        return False
    avg_line = len(code) / len(lines)
    if avg_line > 140:
        return False
    # Reject base64 blobs / binary dumps / degenerate whitespace
    sample = code[:2048]
    alnum = sum(c.isalnum() for c in sample)
    if alnum / max(len(sample), 1) < 0.30:
        return False
    return True


def _shorten_path(path: str) -> str:
    parts = [p for p in (path or "").replace("\\", "/").split("/") if p]
    if not parts:
        return ""
    return "/".join(parts[-2:]) if len(parts) >= 2 else parts[-1]


def _format_code_doc(
    code: str,
    path: str,
    tok: ByteTokenizer,
    rng: random.Random,
    fim_rate: float = 0.50,
) -> bytes:
    """Format a source code file with optional `<FILE_SEP>path\n` header and native byte-level FIM."""
    short_p = _shorten_path(path)
    header_b = (bytes([tok.file_sep_idx]) + f"{short_p}\n".encode("utf-8", errors="ignore")) if short_p else b""
    body_b = code.strip().encode("utf-8", errors="ignore")
    if len(body_b) < 96:
        return b""

    if fim_rate > 0.0 and len(body_b) >= 180 and rng.random() < fim_rate:
        # 40% line-aligned multi-line span (function/block fill-in), 60% arbitrary byte split (mid-identifier FIM!)
        n = len(body_b)
        if rng.random() < 0.40:
            nl_positions = [i + 1 for i, b in enumerate(body_b) if b == 10]
            if len(nl_positions) >= 6:
                s_idx = rng.randint(1, len(nl_positions) - 3)
                span_lines = rng.randint(1, min(16, len(nl_positions) - s_idx - 1))
                start = nl_positions[s_idx]
                end = nl_positions[s_idx + span_lines]
            else:
                start = rng.randint(int(n * 0.12), int(n * 0.72))
                end = min(n - 16, start + rng.randint(16, max(32, int(n * 0.28))))
        else:
            start = rng.randint(int(n * 0.10), int(n * 0.78))
            span = rng.randint(8, min(1024, max(24, int(n * 0.25))))
            end = min(n - 8, start + span)

        if 8 <= start < end <= n - 4:
            prefix = header_b + body_b[:start]
            middle = body_b[start:end]
            suffix = body_b[end:]
            mode = "psm" if rng.random() < 0.50 else "spm"
            return tok.encode_fim(prefix, suffix, middle, mode=mode, add_bos=True, add_eos=True).tobytes()

    return bytes([tok.bos_idx]) + header_b + body_b + bytes([tok.eos_idx])


def _stream_github_code(
    files: list[str],
    out_dir: Path,
    target_mb: int,
    shard_mb: int = 500,
    fim_rate: float = 0.50,
    seed: int = 42,
    val_out: Path | None = None,
    val_target_bytes: int = 0,
) -> dict:
    tok = ByteTokenizer()
    rng = random.Random(seed)
    t0 = time.time()
    target_bytes = val_target_bytes if val_out is not None else target_mb * 1024 * 1024
    shard_bytes = shard_mb * 1024 * 1024

    # Resume cleanly from any existing train_code_*.bin shards already on disk
    written = 0
    shard_idx = 0
    if val_out is None:
        existing = sorted(out_dir.glob("train_code_*.bin"))
        written = sum(p.stat().st_size for p in existing)
        shard_idx = len(existing)
        if written >= int(target_bytes * 0.98):
            print(f"[code] already complete ({written/1e9:.2f}/{target_bytes/1e9:.2f} GB, {shard_idx} shards), skipping.", flush=True)
            return {"tag": "code", "repo": "codeparrot/github-code-clean", "bytes": written, "docs": 0, "shards": shard_idx, "fim_rate": fim_rate, "resumed": True, "elapsed_sec": 0.0}
        if shard_idx > 0:
            # Skip ahead in file list proportional to shards already written
            skip = min(len(files) - 1, shard_idx * 10)
            files = files[skip:] + files[:skip]
            print(f"[code] resuming from {written/1e9:.2f}/{target_bytes/1e9:.2f} GB (shard {shard_idx:03d})...", flush=True)

    urls = [f"https://huggingface.co/datasets/codeparrot/github-code-clean/resolve/main/{f}" for f in files]
    ds = load_dataset("parquet", data_files=urls, split="train", streaming=True)

    # Cap verbose/header-heavy languages so Web (HTML/CSS/JS/TS) + Python dominate the code mix
    rem_bytes = max(1, target_bytes - written)
    lang_caps = {
        "C": int(rem_bytes * 0.12),
        "C++": int(rem_bytes * 0.12),
        "Markdown": int(rem_bytes * 0.06),
    }
    docs = 0
    lang_bytes: dict[str, int] = {}
    buf = bytearray()

    for row in ds:
        lang = row.get("language") or ""
        if lang not in TARGET_CODE_LANGS:
            continue
        cap = lang_caps.get(lang)
        if cap is not None and lang_bytes.get(lang, 0) >= cap:
            continue
        code = row.get("code") or ""
        path = row.get("path") or ""
        if not _is_clean_code_file(code, path):
            continue
        doc = _format_code_doc(code, path, tok, rng, fim_rate=fim_rate)
        if not doc:
            continue
        buf.extend(doc)
        written += len(doc)
        docs += 1
        lang_bytes[lang] = lang_bytes.get(lang, 0) + len(doc)

        if val_out is not None:
            if written >= target_bytes:
                break
        elif len(buf) >= shard_bytes or written >= target_bytes:
            sp = out_dir / f"train_code_{shard_idx:03d}.bin"
            sp.write_bytes(buf)
            elapsed = time.time() - t0
            print(
                f"[code] wrote {sp.name} ({len(buf)/1e6:.1f} MB) | "
                f"{written/1e9:.2f}/{target_bytes/1e9:.2f} GB ({written/max(elapsed,1)/1e6:.1f} MB/s)",
                flush=True,
            )
            buf.clear()
            shard_idx += 1
            if written >= target_bytes:
                break

    if buf:
        if val_out is not None:
            with val_out.open("ab") as f:
                f.write(buf)
        else:
            sp = out_dir / f"train_code_{shard_idx:03d}.bin"
            sp.write_bytes(buf)
            shard_idx += 1

    return {
        "tag": "code_val" if val_out is not None else "code",
        "repo": "codeparrot/github-code-clean",
        "bytes": written,
        "docs": docs,
        "shards": shard_idx,
        "fim_rate": fim_rate,
        "lang_mb": {k: round(v / 1e6, 1) for k, v in sorted(lang_bytes.items(), key=lambda kv: -kv[1])},
        "elapsed_sec": round(time.time() - t0, 1),
    }


def _iter_jsonl_urls(urls: list[str]):
    """Schema-agnostic streaming JSONL reader (immune to mixed-column PyArrow CastErrors)."""
    import urllib.request

    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "byte-hnet/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                for raw_line in resp:
                    if not raw_line.strip():
                        continue
                    try:
                        yield json.loads(raw_line)
                    except Exception:
                        continue
        except Exception as e:
            print(f"[jsonl] skipping {url.rsplit('/', 1)[-1]}: {type(e).__name__}", flush=True)
            continue


def _stream_text_source(
    tag: str,
    repo: str,
    files: list[str],
    out_dir: Path,
    target_mb: int,
    fmt: str = "parquet",
    shard_mb: int = 500,
    filter_lang: bool = False,
    val_out: Path | None = None,
    val_target_bytes: int = 0,
) -> dict:
    tok = ByteTokenizer()
    t0 = time.time()
    target_bytes = val_target_bytes if val_out is not None else target_mb * 1024 * 1024
    shard_bytes = shard_mb * 1024 * 1024
    written = 0
    shard_idx = 0

    if val_out is None:
        existing = sorted(out_dir.glob(f"train_{tag}_*.bin"))
        written = sum(p.stat().st_size for p in existing)
        shard_idx = len(existing)
        if written >= int(target_bytes * 0.98):
            print(f"[{tag}] already complete ({written/1e9:.2f}/{target_bytes/1e9:.2f} GB, {shard_idx} shards), skipping.", flush=True)
            return {"tag": tag, "repo": repo, "bytes": written, "docs": 0, "shards": shard_idx, "resumed": True, "elapsed_sec": 0.0}
        if shard_idx > 0:
            skip = min(len(files) - 1, shard_idx * 2)
            files = files[skip:] + files[:skip]
            print(f"[{tag}] resuming from {written/1e9:.2f}/{target_bytes/1e9:.2f} GB (shard {shard_idx:03d})...", flush=True)

    urls = [f"https://huggingface.co/datasets/{repo}/resolve/main/{f}" for f in files]
    ds = _iter_jsonl_urls(urls) if fmt == "json" else load_dataset(fmt, data_files=urls, split="train", streaming=True)
    docs = 0
    buf = bytearray()
    bos = bytes([tok.bos_idx])
    eos = bytes([tok.eos_idx])

    for row in ds:
        if filter_lang:
            pl = str(row.get("program_lang") or row.get("lang") or "").strip().lower()
            if pl and pl not in TARGET_LOWER_LANGS and pl != "en":
                continue
        text = row.get("text") or ""
        if len(text) < 80 or len(text) > 64_000:
            continue
        raw = text.strip().encode("utf-8", errors="ignore")
        if len(raw) < 80:
            continue
        buf.extend(bos)
        buf.extend(raw)
        buf.extend(eos)
        written += len(raw) + 2
        docs += 1

        if val_out is not None:
            if written >= target_bytes:
                break
        elif len(buf) >= shard_bytes or written >= target_bytes:
            sp = out_dir / f"train_{tag}_{shard_idx:03d}.bin"
            sp.write_bytes(buf)
            elapsed = time.time() - t0
            print(
                f"[{tag}] wrote {sp.name} ({len(buf)/1e6:.1f} MB) | "
                f"{written/1e9:.2f}/{target_bytes/1e9:.2f} GB ({written/max(elapsed,1)/1e6:.1f} MB/s)",
                flush=True,
            )
            buf.clear()
            shard_idx += 1
            if written >= target_bytes:
                break

    if buf:
        if val_out is not None:
            with val_out.open("ab") as f:
                f.write(buf)
        else:
            sp = out_dir / f"train_{tag}_{shard_idx:03d}.bin"
            sp.write_bytes(buf)
            shard_idx += 1

    return {
        "tag": f"{tag}_val" if val_out is not None else tag,
        "repo": repo,
        "bytes": written,
        "docs": docs,
        "shards": shard_idx,
        "elapsed_sec": round(time.time() - t0, 1),
    }


def prepare_coder_pretrain(
    out_dir: Path,
    train_mb: int = 56_000,
    val_mb: int = 12,
    shard_mb: int = 500,
    fim_rate: float = 0.50,
    seed: int = 42,
    force: bool = False,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    if not force and meta_path.exists() and (out_dir / "val_000.bin").exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("total_train_bytes", 0) >= int(train_mb * 0.95 * 1024 * 1024):
            print(f"[coder-pretrain] Already prepared ({meta['total_train_bytes']/1e9:.2f} GB) in {out_dir}, skipping.")
            return

    t0 = time.time()
    api = HfApi()
    print(f"[coder-pretrain] Resolving open coding dataset shards for {train_mb/1000:.1f} GB target...", flush=True)

    gh_all = sorted(
        f for f in api.list_repo_files("codeparrot/github-code-clean", repo_type="dataset")
        if f.endswith(".parquet")
    )
    opc_web_all = sorted(
        f for f in api.list_repo_files("OpenCoder-LLM/opc-fineweb-code-corpus", repo_type="dataset")
        if f.endswith(".parquet")
    )
    opc_ann_all = sorted(
        f for f in api.list_repo_files("OpenCoder-LLM/opc-annealing-corpus", repo_type="dataset")
        if f.endswith(".jsonl")
    )
    math_all = sorted(
        f for f in api.list_repo_files("HuggingFaceTB/finemath", repo_type="dataset")
        if f.startswith("finemath-4plus/") and f.endswith(".parquet")
    )
    cosmo_all = sorted(
        f for f in api.list_repo_files("HuggingFaceTB/smollm-corpus", repo_type="dataset")
        if f.startswith("cosmopedia-v2/") and f.endswith(".parquet")
    )

    # Strictly disjoint held-out validation shards (trailing shards never touched by train!)
    gh_val, gh_train = gh_all[-6:], gh_all[:-6]
    opc_web_val, opc_web_train = opc_web_all[-4:], opc_web_all[:-4]
    math_val, math_train = math_all[-2:], math_all[:-2]

    # Interleave annealing subdirectories (algorithmic_corpus + synthetic_qa + synthetic_code_snippet)
    rng = random.Random(seed)
    rng.shuffle(opc_ann_all)
    rng.shuffle(gh_train)
    rng.shuffle(opc_web_train)

    val_path = out_dir / "val_000.bin"
    val_total = val_mb * 1024 * 1024
    if not force and val_path.exists() and val_path.stat().st_size >= int(val_total * 0.9):
        print(f"[coder-pretrain] Keeping existing disjoint held-out val ({val_path.stat().st_size/1e6:.1f} MB).", flush=True)
        val_stats = [{"tag": "val_resumed", "bytes": val_path.stat().st_size}]
    else:
        if val_path.exists():
            val_path.unlink()
        print(f"[coder-pretrain] Building strictly disjoint held-out val ({val_mb} MB: 55% code+FIM, 30% web-code, 15% math)...", flush=True)
        val_stats = [
            _stream_github_code(gh_val, out_dir, 0, fim_rate=fim_rate, seed=seed + 999, val_out=val_path, val_target_bytes=int(val_total * 0.55)),
            _stream_text_source("webcode", "OpenCoder-LLM/opc-fineweb-code-corpus", opc_web_val, out_dir, 0, val_out=val_path, val_target_bytes=int(val_total * 0.30)),
            _stream_text_source("math", "HuggingFaceTB/finemath", math_val, out_dir, 0, val_out=val_path, val_target_bytes=int(val_total * 0.15)),
        ]

    # Target MB per source (45% code, 25% web-code, 15% synthetic/algo, 10% math, 5% textbooks)
    mb_code = max(1, int(round(train_mb * 0.45)))
    mb_web = max(1, int(round(train_mb * 0.25)))
    mb_ann = max(1, int(round(train_mb * 0.15)))
    mb_math = max(1, int(round(train_mb * 0.10)))
    mb_eng = max(1, train_mb - mb_code - mb_web - mb_ann - mb_math)

    print(
        f"[coder-pretrain] Streaming 5 parallel sources -> code={mb_code}MB, webcode={mb_web}MB, "
        f"anneal={mb_ann}MB, math={mb_math}MB, cosmo={mb_eng}MB (FIM={fim_rate:.0%})...",
        flush=True,
    )

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        futs = [
            ex.submit(_stream_github_code, gh_train, out_dir, mb_code, shard_mb, fim_rate, seed),
            ex.submit(_stream_text_source, "webcode", "OpenCoder-LLM/opc-fineweb-code-corpus", opc_web_train, out_dir, mb_web, "parquet", shard_mb),
            ex.submit(_stream_text_source, "anneal", "OpenCoder-LLM/opc-annealing-corpus", opc_ann_all, out_dir, mb_ann, "json", shard_mb, True),
            ex.submit(_stream_text_source, "math", "HuggingFaceTB/finemath", math_train, out_dir, mb_math, "parquet", shard_mb),
            ex.submit(_stream_text_source, "cosmo", "HuggingFaceTB/smollm-corpus", cosmo_all, out_dir, mb_eng, "parquet", shard_mb),
        ]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())

    total_train_bytes = sum(p.stat().st_size for p in out_dir.glob("train_*.bin"))
    meta = {
        "recipe": "byte-hnet-c4-coder-v1",
        "fim_rate": fim_rate,
        "total_train_bytes": total_train_bytes,
        "val_bytes": val_path.stat().st_size,
        "num_train_shards": len(list(out_dir.glob("train_*.bin"))),
        "sources": results,
        "val_sources": val_stats,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"[coder-pretrain] COMPLETE in {meta['elapsed_sec']}s: {total_train_bytes/1e9:.2f} GB train "
        f"({meta['num_train_shards']} shards), {meta['val_bytes']/1e6:.1f} MB val.",
        flush=True,
    )


def prepare_coder_sft(
    out_dir: Path,
    max_convs: int = 150_000,
    val_convs: int = 2000,
    max_conv_bytes: int = 4096,
    seed: int = 101,
    force: bool = False,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    if not force and meta_path.exists() and (out_dir / "sft_train_ids.bin").exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("recipe") == "byte-hnet-c4-coder-sft-v1":
            print(f"[coder-sft] Already prepared ({meta['train_convs']:,} train convs) in {out_dir}, skipping.")
            return

    tok = ByteTokenizer()
    rng = random.Random(seed)
    t0 = time.time()
    api = HfApi()

    convs: list[tuple[bytes, bytes]] = []

    def try_add(messages: list[dict[str, str]]) -> bool:
        cleaned = []
        has_asst = False
        for m in messages:
            role = (m.get("role") or "").strip().lower()
            content = (m.get("content") or "").strip()
            if role not in ("system", "user", "assistant") or not content:
                continue
            if role == "assistant":
                has_asst = True
            cleaned.append({"role": role, "content": content})
        if not has_asst or len(cleaned) < 2:
            return False
        ids, mask = tok.encode_chat(cleaned, add_generation_prompt=False, add_bos=True)
        if len(ids) < 24 or len(ids) > max_conv_bytes or int(mask.sum()) < 8:
            return False
        convs.append((ids.tobytes(), mask.tobytes()))
        return True

    n_evol = int(max_convs * 0.35)
    n_oss = int(max_convs * 0.20)
    n_opc2 = int(max_convs * 0.15)
    n_nv = int(max_convs * 0.15)
    n_chat = max_convs - n_evol - n_oss - n_opc2 - n_nv

    counts: dict[str, int] = {}

    # 1. Magicoder-Evol-Instruct-110K (Python, HTML/CSS/JS, SQL, Bash, algorithms)
    print(f"[coder-sft] 1/5 Streaming Magicoder-Evol-Instruct (target {n_evol:,})...", flush=True)
    c = 0
    ds_evol = load_dataset(
        "json",
        data_files=["https://huggingface.co/datasets/ise-uiuc/Magicoder-Evol-Instruct-110K/resolve/main/data-evol_instruct-decontaminated.jsonl"],
        split="train",
        streaming=True,
    )
    for row in ds_evol:
        u = row.get("instruction") or ""
        a = row.get("response") or ""
        if u and a and try_add([{"role": "user", "content": u}, {"role": "assistant", "content": a}]):
            c += 1
            if c >= n_evol:
                break
    counts["magicoder_evol"] = c

    # 2. Magicoder-OSS-Instruct-75K (filtered to web + core target languages)
    print(f"[coder-sft] 2/5 Streaming Magicoder-OSS-Instruct (target {n_oss:,})...", flush=True)
    c = 0
    ds_oss = load_dataset(
        "json",
        data_files=["https://huggingface.co/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K/resolve/main/data-oss_instruct-decontaminated.jsonl"],
        split="train",
        streaming=True,
    )
    for row in ds_oss:
        lang = str(row.get("lang") or "").strip().lower()
        if lang and lang not in TARGET_LOWER_LANGS:
            continue
        u = row.get("problem") or ""
        a = row.get("solution") or ""
        if u and a and try_add([{"role": "user", "content": u}, {"role": "assistant", "content": a}]):
            c += 1
            if c >= n_oss:
                break
    counts["magicoder_oss"] = c

    # 3. OpenCoder-LLM/opc-sft-stage2 (educational, evol, package instruct)
    print(f"[coder-sft] 3/5 Streaming OpenCoder opc-sft-stage2 (target {n_opc2:,})...", flush=True)
    c = 0
    opc2_files = sorted(
        f for f in api.list_repo_files("OpenCoder-LLM/opc-sft-stage2", repo_type="dataset")
        if f.endswith(".parquet")
    )
    for pf in opc2_files:
        if c >= n_opc2:
            break
        url = f"https://huggingface.co/datasets/OpenCoder-LLM/opc-sft-stage2/resolve/main/{pf}"
        ds_p = load_dataset("parquet", data_files=[url], split="train", streaming=True)
        for row in ds_p:
            u = row.get("instruction") or ""
            a = row.get("output") or ""
            if u and a and try_add([{"role": "user", "content": u}, {"role": "assistant", "content": a}]):
                c += 1
                if c >= n_opc2:
                    break
    counts["opc_sft_stage2"] = c

    # 4. nvidia/OpenCodeInstruct (unit-test verified coding solutions!)
    print(f"[coder-sft] 4/5 Streaming nvidia/OpenCodeInstruct (target {n_nv:,}, test_score>=0.8)...", flush=True)
    c = 0
    nv_files = sorted(
        f for f in api.list_repo_files("nvidia/OpenCodeInstruct", repo_type="dataset")
        if f.endswith(".parquet")
    )[:10]
    nv_urls = [f"https://huggingface.co/datasets/nvidia/OpenCodeInstruct/resolve/main/{f}" for f in nv_files]
    ds_nv = load_dataset("parquet", data_files=nv_urls, split="train", streaming=True)
    for row in ds_nv:
        score = row.get("average_test_score")
        if score is not None and float(score) < 0.8:
            continue
        u = row.get("input") or ""
        a = row.get("output") or ""
        if u and a and try_add([{"role": "user", "content": u}, {"role": "assistant", "content": a}]):
            c += 1
            if c >= n_nv:
                break
    counts["nvidia_opencodeinstruct"] = c

    # 5. HuggingFaceTB/smol-smoltalk (natural conversational balance)
    print(f"[coder-sft] 5/5 Streaming smol-smoltalk chat balance (target {n_chat:,})...", flush=True)
    c = 0
    ds_chat = load_dataset("HuggingFaceTB/smol-smoltalk", split="train", streaming=True)
    for row in ds_chat:
        msgs = row.get("messages")
        if msgs and try_add(msgs):
            c += 1
            if c >= n_chat:
                break
    counts["smol_smoltalk"] = c

    # Shuffle deterministically and split held-out val vs train
    rng.shuffle(convs)
    actual_val = min(val_convs, max(100, len(convs) // 50))
    val_items = convs[:actual_val]
    tr_items = convs[actual_val:]

    def _dump(split: str, items: list[tuple[bytes, bytes]]) -> int:
        ids_buf = bytearray()
        mask_buf = bytearray()
        offs = [0]
        for ib, mb in items:
            ids_buf.extend(ib)
            mask_buf.extend(mb)
            offs.append(len(ids_buf))
        (out_dir / f"sft_{split}_ids.bin").write_bytes(ids_buf)
        (out_dir / f"sft_{split}_mask.bin").write_bytes(mask_buf)
        np.save(out_dir / f"sft_{split}_offsets.npy", np.array(offs, dtype=np.int64))
        return len(ids_buf)

    tr_bytes = _dump("train", tr_items)
    val_bytes = _dump("val", val_items)

    meta = {
        "recipe": "byte-hnet-c4-coder-sft-v1",
        "max_conv_bytes": max_conv_bytes,
        "train_convs": len(tr_items),
        "val_convs": len(val_items),
        "train_bytes": tr_bytes,
        "val_bytes": val_bytes,
        "source_counts": counts,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"[coder-sft] COMPLETE in {meta['elapsed_sec']}s: {len(tr_items):,} train ({tr_bytes/1e6:.1f} MB), "
        f"{len(val_items):,} val ({val_bytes/1e6:.1f} MB) | mix={counts}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare C4 coding pretraining & SFT byte shards")
    parser.add_argument("--pretrain-dir", type=Path, default=Path("data/pretrain_coder"))
    parser.add_argument("--sft-dir", type=Path, default=Path("data/sft_coder"))
    parser.add_argument("--train-mb", type=int, default=56_000, help="Pretraining corpus size in MB (56000 = ~55 GB for C4 24h H100)")
    parser.add_argument("--val-mb", type=int, default=12, help="Strictly disjoint held-out validation size in MB")
    parser.add_argument("--shard-mb", type=int, default=500, help="Bytes per .bin shard in MB")
    parser.add_argument("--fim-rate", type=float, default=0.50, help="Fraction of source code files formatted as byte-level FIM")
    parser.add_argument("--sft-convs", type=int, default=150_000, help="Total coding + web + chat SFT conversations")
    parser.add_argument("--max-sft-bytes", type=int, default=4096, help="Max bytes per SFT conversation")
    parser.add_argument("--skip-pretrain", action="store_true")
    parser.add_argument("--skip-sft", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if not args.skip_pretrain:
        prepare_coder_pretrain(
            args.pretrain_dir,
            train_mb=args.train_mb,
            val_mb=args.val_mb,
            shard_mb=args.shard_mb,
            fim_rate=args.fim_rate,
            force=args.force,
        )
    if not args.skip_sft:
        prepare_coder_sft(
            args.sft_dir,
            max_convs=args.sft_convs,
            max_conv_bytes=args.max_sft_bytes,
            force=args.force,
        )


if __name__ == "__main__":
    main()
