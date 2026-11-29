"""Pure UTF-8 byte tokenizer with collision-free control bytes for chat & documents.

Valid UTF-8 never contains bytes 0xF5-0xFF (245-255) or 0xC0-0xC1 (192-193).
We follow goombalab/hnet conventions (BOS=254, EOS=255) and use bytes 250-253
for clean, unambiguous multi-turn chat delimiters while keeping vocab_size=256.
"""

from __future__ import annotations

import numpy as np


class ByteTokenizer:
    VOCAB_SIZE = 256

    # Collision-free special control bytes (strictly invalid in valid UTF-8)
    IM_START = 250  # Start of a chat turn: <IM_START>role\ncontent<IM_END>\n
    IM_END = 251    # End of a chat turn
    PAD_IDX = 253
    BOS_IDX = 254   # Document / conversation start (matches goombalab/hnet)
    EOS_IDX = 255   # Document / conversation end (matches goombalab/hnet)

    SPECIAL_BYTES = frozenset({IM_START, IM_END, PAD_IDX, BOS_IDX, EOS_IDX})

    def __init__(self) -> None:
        self.vocab_size = self.VOCAB_SIZE
        self.bos_idx = self.BOS_IDX
        self.eos_idx = self.EOS_IDX
        self.im_start_idx = self.IM_START
        self.im_end_idx = self.IM_END
        self.pad_idx = self.PAD_IDX
        self.dtype = np.uint8

    def encode_text(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> np.ndarray:
        raw = text.encode("utf-8", errors="ignore")
        if add_bos:
            raw = bytes([self.bos_idx]) + raw
        if add_eos:
            raw = raw + bytes([self.eos_idx])
        return np.frombuffer(raw, dtype=np.uint8).copy()

    def encode_chat(
        self,
        messages: list[dict[str, str]],
        add_generation_prompt: bool = False,
        add_bos: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Encode a multi-turn conversation into (input_ids, loss_mask).

        loss_mask[i] == 1 means byte i is predicted as part of an assistant response
        (including its terminating IM_END byte). For causal LM loss aligned with
        targets = input_ids[1:], caller uses loss_mask[1:].
        """
        ids: list[int] = []
        mask: list[int] = []

        if add_bos:
            ids.append(self.bos_idx)
            mask.append(0)

        for msg in messages:
            role = msg["role"].strip().lower()
            content = msg["content"]
            header = bytes([self.im_start_idx]) + f"{role}\n".encode("utf-8")
            body = content.encode("utf-8", errors="ignore")
            footer = bytes([self.im_end_idx]) + b"\n"

            is_assistant = role == "assistant"

            ids.extend(header)
            mask.extend([0] * len(header))

            ids.extend(body)
            mask.extend([1 if is_assistant else 0] * len(body))

            # Predict IM_END when assistant finishes; trailing newline is structural
            ids.append(self.im_end_idx)
            mask.append(1 if is_assistant else 0)
            ids.append(ord("\n"))
            mask.append(0)

        if add_generation_prompt:
            prompt_bytes = bytes([self.im_start_idx]) + b"assistant\n"
            ids.extend(prompt_bytes)
            mask.extend([0] * len(prompt_bytes))

        return np.array(ids, dtype=np.uint8), np.array(mask, dtype=np.uint8)

    def decode(
        self,
        tokens: np.ndarray | list[int] | bytes,
        skip_special: bool = True,
        errors: str = "replace",
    ) -> str:
        if isinstance(tokens, np.ndarray):
            tokens = tokens.tolist()
        if skip_special:
            raw = bytes(b for b in tokens if b not in self.SPECIAL_BYTES)
        else:
            raw = bytes(tokens)
        return raw.decode("utf-8", errors=errors)

    def decode_streaming(self, byte_buf: list[int]) -> tuple[str, list[int]]:
        """Decode complete UTF-8 characters from a byte buffer, keeping trailing partial multi-byte chars."""
        out_parts: list[str] = []
        i = 0
        n = len(byte_buf)
        while i < n:
            b = byte_buf[i]
            if b in self.SPECIAL_BYTES:
                i += 1
                continue
            if b < 0x80:
                out_parts.append(chr(b))
                i += 1
            elif (b & 0xE0) == 0xC0:
                if i + 2 <= n:
                    out_parts.append(bytes(byte_buf[i : i + 2]).decode("utf-8", errors="replace"))
                    i += 2
                else:
                    break
            elif (b & 0xF0) == 0xE0:
                if i + 3 <= n:
                    out_parts.append(bytes(byte_buf[i : i + 3]).decode("utf-8", errors="replace"))
                    i += 3
                else:
                    break
            elif (b & 0xF8) == 0xF0:
                if i + 4 <= n:
                    out_parts.append(bytes(byte_buf[i : i + 4]).decode("utf-8", errors="replace"))
                    i += 4
                else:
                    break
            else:
                # Stray continuation or invalid byte
                i += 1
        return "".join(out_parts), byte_buf[i:]
