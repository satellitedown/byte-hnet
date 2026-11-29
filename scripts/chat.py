"""Interactive streaming Chat CLI for byte-level H-Net with live dynamic chunking visualizer.

Commands inside chat:
  /chunks <text>   Visualize Stage 0 & Stage 1 dynamic chunking on any text
  /chunks          Toggle displaying learned chunks after every reply
  /temp <float>    Set sampling temperature (default 0.6)
  /top_p <float>   Set nucleus top-p (default 0.9)
  /reset           Clear conversation history
  /quit            Exit
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from wiimiimodel.model import HNetForCausalLM
from wiimiimodel.tokenizer import ByteTokenizer
from wiimiimodel.train_utils import load_ckpt, stream_chat_reply
from wiimiimodel.visualize import format_chunks_ansi, inspect_chunks


def print_chunk_viz(model: HNetForCausalLM, text: str, tok: ByteTokenizer) -> None:
    info = inspect_chunks(model, text, tok)
    print(f"\n  [Dynamic Chunking on {info['num_bytes']} bytes]")
    for s, (chunks, ratio) in enumerate(zip(info["stage_chunks"], info["stage_ratios"])):
        print(f"  Stage {s} ({len(chunks)} chunks, {ratio:.2f} B/chunk): {format_chunks_ansi(chunks)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with your from-scratch byte-level H-Net")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/sft/best.pt"),
        help="Path to trained checkpoint (.pt)",
    )
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-bytes", type=int, default=512)
    parser.add_argument("--show-chunks", action="store_true")
    parser.add_argument("--prompt", type=str, default=None, help="Run a single non-interactive prompt")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading H-Net from {args.checkpoint} on {device}...")
    model, ckpt = load_ckpt(args.checkpoint, device=device)
    model.eval()
    tok = ByteTokenizer()
    counts = model.count_parameters()
    print(
        f"Loaded {counts['total']/1e6:.2f}M-param {model.config.num_stages}-stage byte-level H-Net "
        f"(val_bpb={ckpt.get('val_bpb', 'n/a'):.4f})."
    )

    if args.prompt is not None:
        msgs = [{"role": "user", "content": args.prompt}]
        reply_parts = []
        for piece in stream_chat_reply(
            model, msgs, tok, max_new_bytes=args.max_bytes, temperature=args.temperature, top_p=args.top_p
        ):
            print(piece, end="", flush=True)
            reply_parts.append(piece)
        print()
        if args.show_chunks:
            print_chunk_viz(model, args.prompt, tok)
        return

    print("Commands: /chunks [text] | /temp <val> | /top_p <val> | /reset | /quit\n")
    messages: list[dict[str, str]] = []
    temp = args.temperature
    top_p = args.top_p
    show_chunks = args.show_chunks

    while True:
        try:
            user_text = input("\n\033[1;36mYou:\033[0m ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if not user_text:
            continue
        if user_text in ("/quit", "/exit"):
            break
        if user_text == "/reset":
            messages.clear()
            print("Conversation cleared.")
            continue
        if user_text.startswith("/temp "):
            temp = float(user_text.split(maxsplit=1)[1])
            print(f"temperature = {temp}")
            continue
        if user_text.startswith("/top_p "):
            top_p = float(user_text.split(maxsplit=1)[1])
            print(f"top_p = {top_p}")
            continue
        if user_text == "/chunks":
            show_chunks = not show_chunks
            print(f"show_chunks = {show_chunks}")
            continue
        if user_text.startswith("/chunks "):
            print_chunk_viz(model, user_text[len("/chunks ") :], tok)
            continue

        messages.append({"role": "user", "content": user_text})
        print("\033[1;32mH-Net:\033[0m ", end="", flush=True)
        reply_parts = []
        for piece in stream_chat_reply(
            model, messages, tok, max_new_bytes=args.max_bytes, temperature=temp, top_p=top_p
        ):
            print(piece, end="", flush=True)
            reply_parts.append(piece)
        print()
        reply = "".join(reply_parts).strip()
        messages.append({"role": "assistant", "content": reply})

        if show_chunks:
            print_chunk_viz(model, user_text, tok)


if __name__ == "__main__":
    main()
