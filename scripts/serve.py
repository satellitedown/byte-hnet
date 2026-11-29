"""Lightweight OpenAI-compatible HTTP server for byte-level H-Net (for OMP & local clients).

Endpoints:
  GET  /health
  GET  /v1/models
  POST /v1/chat/completions   (supports both stream=true SSE and stream=false JSON)

Notes for agent harnesses (like Oh My Pi / OMP):
  - Strips giant harness system/developer prompts and tool schemas so the 89M
    byte-level H-Net focuses cleanly on the actual user/assistant conversation
    within its ~1536-byte context window.
  - Serializes GPU inference safely with a lock; uses ~350 MB VRAM in BF16.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import torch

from wiimiimodel.tokenizer import ByteTokenizer
from wiimiimodel.train_utils import load_ckpt, stream_chat_reply


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") in ("text", "input_text"):
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(p for p in parts if p)
    return ""


def _clean_messages_for_hnet(raw_messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Keep clean user/assistant turns; strip harness system/developer/tool overhead."""
    cleaned: list[dict[str, str]] = []
    for m in raw_messages:
        role = str(m.get("role", "")).strip().lower()
        if role not in ("user", "assistant"):
            continue
        text = _extract_text(m.get("content", "")).strip()
        if not text:
            continue
        cleaned.append({"role": role, "content": text})
    if not cleaned:
        cleaned.append({"role": "user", "content": "Hi!"})
    return cleaned


def make_handler(model, tokenizer: ByteTokenizer, model_id: str, lock: threading.Lock, default_temp: float):
    class OpenAIHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            print(f"[wiimii-serve] {self.address_string()} - {fmt % args}", flush=True)

        def _send_json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/health", "/v1/health"):
                self._send_json(200, {"status": "ok", "model": model_id})
                return
            if path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": model_id,
                                "object": "model",
                                "created": int(time.time()),
                                "owned_by": "wiimiimodel",
                            }
                        ],
                    },
                )
                return
            self._send_json(404, {"error": {"message": f"Not found: {path}"}})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path != "/v1/chat/completions":
                self._send_json(404, {"error": {"message": f"Not found: {path}"}})
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(raw_body.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": {"message": f"Invalid JSON: {exc}"}})
                return

            raw_msgs = req.get("messages", [])
            messages = _clean_messages_for_hnet(raw_msgs)
            stream = bool(req.get("stream", False))
            stream_opts = req.get("stream_options") or {}
            include_usage = bool(stream_opts.get("include_usage", False))

            temp = req.get("temperature")
            temperature = default_temp if temp is None else max(0.0, min(1.5, float(temp)))
            top_p = float(req.get("top_p", 0.9))
            req_max = req.get("max_tokens") or req.get("max_completion_tokens") or 128
            # Convert requested token budget (~4.5 B/tok) safely into byte cap
            max_new_bytes = max(32, min(640, int(int(req_max) * 4)))

            prompt_ids, _ = tokenizer.encode_chat(messages, add_generation_prompt=True, add_bos=True)
            prompt_tokens_est = max(1, len(prompt_ids) // 4)
            req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())
            req_model = str(req.get("model") or model_id)

            if not stream:
                with lock:
                    chunks = list(
                        stream_chat_reply(
                            model,
                            messages,
                            tokenizer,
                            max_new_bytes=max_new_bytes,
                            temperature=temperature,
                            top_p=top_p,
                        )
                    )
                text = "".join(chunks).strip()
                comp_tokens_est = max(1, len(text.encode("utf-8")) // 4)
                self._send_json(
                    200,
                    {
                        "id": req_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": req_model,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": text},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": prompt_tokens_est,
                            "completion_tokens": comp_tokens_est,
                            "total_tokens": prompt_tokens_est + comp_tokens_est,
                        },
                    },
                )
                return

            # SSE streaming response
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.close_connection = True

            def _send_sse(obj: dict) -> None:
                data = f"data: {json.dumps(obj)}\n\n".encode("utf-8")
                self.wfile.write(data)
                self.wfile.flush()

            # Initial role delta
            _send_sse(
                {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req_model,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                }
            )

            out_bytes = 0
            try:
                with lock:
                    for piece in stream_chat_reply(
                        model,
                        messages,
                        tokenizer,
                        max_new_bytes=max_new_bytes,
                        temperature=temperature,
                        top_p=top_p,
                    ):
                        out_bytes += len(piece.encode("utf-8"))
                        _send_sse(
                            {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": req_model,
                                "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                            }
                        )
            except (BrokenPipeError, ConnectionResetError):
                return

            comp_tokens_est = max(1, out_bytes // 4)
            _send_sse(
                {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req_model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
            )
            if include_usage:
                _send_sse(
                    {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req_model,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": prompt_tokens_est,
                            "completion_tokens": comp_tokens_est,
                            "total_tokens": prompt_tokens_est + comp_tokens_est,
                        },
                    }
                )
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return OpenAIHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenAI-compatible server for WiiMii H-Net")
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/sft/best.pt"))
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8005)
    parser.add_argument("--model-id", type=str, default="wiimii-hnet-89m")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--temperature", type=float, default=0.6)
    args = parser.parse_args()

    print(f"[wiimii-serve] Loading {args.checkpoint} on {args.device}...", flush=True)
    model, ckpt = load_ckpt(args.checkpoint, device=args.device)
    model.eval()
    tok = ByteTokenizer()

    # Warm up one quick tiny generation so first chat reply is instant!
    _ = list(stream_chat_reply(model, [{"role": "user", "content": "Hi"}], tok, max_new_bytes=8, temperature=0.0))
    if args.device.startswith("cuda"):
        vram_mb = torch.cuda.memory_allocated() / (1024 ** 2)
        print(f"[wiimii-serve] Ready ({model.count_parameters()['total']/1e6:.2f}M params, {vram_mb:.1f} MiB VRAM, val_bpb={ckpt.get('val_bpb', 0):.4f})", flush=True)

    lock = threading.Lock()
    handler_cls = make_handler(model, tok, args.model_id, lock, args.temperature)
    server = ThreadingHTTPServer((args.host, args.port), handler_cls)
    print(f"[wiimii-serve] Listening on http://{args.host}:{args.port}/v1 (model={args.model_id})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[wiimii-serve] Shutting down.", flush=True)


if __name__ == "__main__":
    main()
