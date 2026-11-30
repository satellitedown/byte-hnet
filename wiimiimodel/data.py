"""Fast memory-mapped byte-level data loaders for H-Net pretraining and Chat SFT.

Supports:
- Pretraining: Flat uint8 binary shards of BOS-delimited UTF-8 documents. Packs
  documents tightly into fixed byte budgets with exact per-document cu_seqlens
  so Mamba-2, Router, DeChunk, and Attention never bleed across documents!
- Chat SFT: Packed multi-turn conversations (from smol-smoltalk) with uint8
  input_ids + uint8 assistant-only loss masks and exact per-conversation cu_seqlens.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import numpy as np
import torch

from .tokenizer import ByteTokenizer


def _build_doc_cu_seqlens_from_batch(
    input_ids: np.ndarray,
    bos_idx: int = ByteTokenizer.BOS_IDX,
) -> np.ndarray:
    """Given 2D (B, L) uint8 batch, produce 1D int32 cu_seqlens splitting at every sequence start AND internal BOS."""
    B, L = input_ids.shape
    starts: list[int] = []
    for b in range(B):
        offset = b * L
        starts.append(offset)
        row = input_ids[b]
        # Internal BOS markers strictly after position 0 start a fresh document
        bos_pos = np.flatnonzero(row[1:] == bos_idx) + 1
        for p in bos_pos.tolist():
            starts.append(offset + p)
    starts.append(B * L)
    return np.array(starts, dtype=np.int32)


class MemmapBytePretrainDataset:
    """Zero-copy memory-mapped byte shard dataset with exact document-boundary cu_seqlens."""

    def __init__(
        self,
        data_dir: str | Path,
        split: str = "train",
        seq_len: int = 2048,
        seed: int = 42,
        respect_doc_boundaries: bool = True,
        bos_aligned: bool = False,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.split = split
        self.seq_len = seq_len
        self.respect_doc_boundaries = respect_doc_boundaries
        self.bos_aligned = bos_aligned
        self.shards = sorted(self.data_dir.glob(f"{split}_*.bin"))
        if not self.shards:
            raise FileNotFoundError(f"No shards matching {split}_*.bin in {self.data_dir}")

        self.mmaps = [np.memmap(p, dtype=np.uint8, mode="r") for p in self.shards]
        self.shard_lengths = [len(m) for m in self.mmaps]
        self.total_bytes = sum(self.shard_lengths)
        self.cum_lengths = np.cumsum([0] + self.shard_lengths)
        self.rng = np.random.default_rng(seed)

    def _sample_window(self, start_global: int, length: int) -> np.ndarray:
        """Read `length` contiguous bytes starting at global offset (optionally BOS-aligned)."""
        shard_idx = int(np.searchsorted(self.cum_lengths[1:], start_global, side="right"))
        shard_idx = min(shard_idx, len(self.mmaps) - 1)
        mm = self.mmaps[shard_idx]
        shard_len = len(mm)
        local = start_global - int(self.cum_lengths[shard_idx])
        if self.bos_aligned and shard_len > length:
            # Snap forward to next BOS boundary for clean document starts & fewer split docs
            max_local = shard_len - length
            if local > max_local:
                local = local % max(1, max_local)
            search_end = min(local + 16384, max_local + 1)
            hits = np.flatnonzero(mm[local:search_end] == ByteTokenizer.BOS_IDX)
            if hits.size > 0:
                local = local + int(hits[0])
        if local + length <= shard_len:
            return np.array(mm[local : local + length], dtype=np.uint8)
        # Wrap safely to beginning of shard if near end
        local = max(0, shard_len - length)
        return np.array(mm[local : local + length], dtype=np.uint8)

    def sample_batch(
        self,
        batch_size: int,
        device: torch.device | str = "cuda",
        deterministic_offset: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (x_flat, y_flat, cu_seqlens) for packed next-byte causal LM.

        x_flat: (B * L,) int64 input byte IDs
        y_flat: (B * L,) int64 target byte IDs (with -100 at positions whose next byte is BOS!)
        cu_seqlens: (num_docs + 1,) int32 cumulative document lengths
        """
        L = self.seq_len
        max_start = self.total_bytes - (L + 1)
        assert max_start > 0, f"Dataset too small ({self.total_bytes} bytes) for seq_len={L}"

        if deterministic_offset is not None:
            starts = [
                (deterministic_offset + i * (L + 1)) % max_start
                for i in range(batch_size)
            ]
        else:
            starts = self.rng.integers(0, max_start, size=batch_size).tolist()

        windows = np.stack([self._sample_window(s, L + 1) for s in starts], axis=0)  # (B, L+1)
        x_np = windows[:, :-1]  # (B, L)
        y_np = windows[:, 1:].astype(np.int64)  # (B, L)

        if self.respect_doc_boundaries:
            cu_np = _build_doc_cu_seqlens_from_batch(x_np)
            # Don't predict across document boundaries: where target is BOS, ignore loss!
            y_np[y_np == ByteTokenizer.BOS_IDX] = -100
        else:
            cu_np = np.arange(batch_size + 1, dtype=np.int32) * L

        x_t = torch.from_numpy(x_np.reshape(-1).astype(np.int64)).to(device, non_blocking=True)
        y_t = torch.from_numpy(y_np.reshape(-1)).to(device, non_blocking=True)
        cu_t = torch.from_numpy(cu_np).to(device, non_blocking=True)
        return x_t, y_t, cu_t


class AsyncBatchPrefetcher:
    """Zero-stall background thread + pinned-memory + dedicated CUDA copy-stream prefetcher.

    Preserves exact deterministic `dataset.rng` sequence while overlapping 100% of CPU
    memmap slicing, doc-boundary parsing, and H2D PCIe transfers with GPU compute.
    """

    def __init__(
        self,
        dataset: MemmapBytePretrainDataset,
        batch_size: int,
        device: torch.device | str = "cuda",
        prefetch: int = 3,
    ) -> None:
        import queue
        import threading

        self.dataset = dataset
        self.batch_size = batch_size
        self.device = torch.device(device)
        self._q: queue.Queue = queue.Queue(maxsize=prefetch)
        self._stop = threading.Event()
        self._copy_stream = torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        import queue

        if self.device.type == "cuda" and self.device.index is not None:
            torch.cuda.set_device(self.device)
        while not self._stop.is_set():
            x_cpu, y_cpu, cu_cpu = self.dataset.sample_batch(self.batch_size, device="cpu")
            if self._copy_stream is not None:
                x_pin = x_cpu.pin_memory()
                y_pin = y_cpu.pin_memory()
                cu_pin = cu_cpu.pin_memory()
                with torch.cuda.stream(self._copy_stream):
                    x_g = x_pin.to(self.device, non_blocking=True)
                    y_g = y_pin.to(self.device, non_blocking=True)
                    cu_g = cu_pin.to(self.device, non_blocking=True)
                ev = torch.cuda.Event()
                ev.record(self._copy_stream)
                item = (x_g, y_g, cu_g, ev)
            else:
                item = (x_cpu.to(self.device), y_cpu.to(self.device), cu_cpu.to(self.device), None)
            while not self._stop.is_set():
                try:
                    self._q.put(item, timeout=0.05)
                    break
                except queue.Full:
                    continue

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_g, y_g, cu_g, ev = self._q.get()
        if ev is not None:
            cur = torch.cuda.current_stream(self.device)
            cur.wait_event(ev)
            x_g.record_stream(cur)
            y_g.record_stream(cur)
            cu_g.record_stream(cur)
        return x_g, y_g, cu_g

    def close(self) -> None:
        self._stop.set()
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except Exception:
                break
        self._thread.join(timeout=1.0)


class PackedChatSFTDataset:
    """Memory-mapped packed Chat SFT dataset with assistant-only loss masking and exact conversation cu_seqlens.

    Files created by prepare_data.py:
      - sft_{split}_ids.bin    (uint8)
      - sft_{split}_mask.bin   (uint8: 1 on assistant target bytes, 0 elsewhere)
      - sft_{split}_offsets.npy (int64: start/end offsets of each conversation)
    """

    def __init__(
        self,
        data_dir: str | Path,
        split: str = "train",
        max_seq_len: int = 2048,
        seed: int = 42,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.split = split
        self.max_seq_len = max_seq_len
        self.ids = np.memmap(self.data_dir / f"sft_{split}_ids.bin", dtype=np.uint8, mode="r")
        self.mask = np.memmap(self.data_dir / f"sft_{split}_mask.bin", dtype=np.uint8, mode="r")
        self.offsets = np.load(self.data_dir / f"sft_{split}_offsets.npy")  # (N+1,)
        self.num_conversations = len(self.offsets) - 1
        self.rng = np.random.default_rng(seed)
        self._order = self.rng.permutation(self.num_conversations)
        self._cursor = 0

    def _next_conv_idx(self) -> int:
        if self._cursor >= self.num_conversations:
            self._order = self.rng.permutation(self.num_conversations)
            self._cursor = 0
        idx = int(self._order[self._cursor])
        self._cursor += 1
        return idx

    def sample_packed_batch(
        self,
        target_bytes: int,
        device: torch.device | str = "cuda",
        deterministic_start: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Pack conversations up to ~target_bytes with zero padding and exact cu_seqlens.

        Returns (x_flat, y_flat, cu_seqlens, num_supervised_bytes).
        """
        x_chunks: list[np.ndarray] = []
        y_chunks: list[np.ndarray] = []
        cu: list[int] = [0]
        total = 0
        det_i = deterministic_start

        while total < target_bytes:
            if det_i is not None:
                cidx = det_i % self.num_conversations
                det_i += 1
            else:
                cidx = self._next_conv_idx()

            s = int(self.offsets[cidx])
            e = int(self.offsets[cidx + 1])
            length = e - s
            if length < 4:
                continue
            # Truncate overly long conversations safely to max_seq_len + 1
            if length > self.max_seq_len + 1:
                e = s + self.max_seq_len + 1
                length = self.max_seq_len + 1

            seq_len = length - 1
            if total > 0 and total + seq_len > target_bytes + 512:
                break

            conv_ids = np.array(self.ids[s:e], dtype=np.int64)
            conv_mask = np.array(self.mask[s:e], dtype=np.uint8)

            x = conv_ids[:-1]
            y = conv_ids[1:].copy()
            y_mask = conv_mask[1:]
            y[y_mask == 0] = -100

            x_chunks.append(x)
            y_chunks.append(y)
            total += seq_len
            cu.append(total)

            if total >= target_bytes:
                break

        x_cat = np.concatenate(x_chunks, axis=0)
        y_cat = np.concatenate(y_chunks, axis=0)
        cu_np = np.array(cu, dtype=np.int32)
        sup_bytes = int((y_cat != -100).sum())

        return (
            torch.from_numpy(x_cat).to(device, non_blocking=True),
            torch.from_numpy(y_cat).to(device, non_blocking=True),
            torch.from_numpy(cu_np).to(device, non_blocking=True),
            sup_bytes,
        )
