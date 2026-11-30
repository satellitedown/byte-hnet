#!/usr/bin/env python3
"""Interactive terminal dashboard TUI for byte-hnet Local (RTX 5090) & Cloud (Colab H100) training.

Inherits your terminal/Omarchy color theme via curses default colors, zero external deps.
Controls:
  [l] Start / Gracefully stop local RTX 5090 training
  [i] Toggle Auto-Idle local training mode
  [+] / [-] Adjust idle timeout minutes (5, 10, 15, 20, 30, 60)
  [c] Stop local -> upload latest.pt -> launch Colab H100
  [d] Pull Colab checkpoint -> stop VM -> resume locally
  [x] Pull Colab checkpoint -> stop VM (don't start local)
  [p] Prepare 55 GB local coding + FIM corpus & SFT in background
  [u] Refresh Colab CU balance & remote metrics
  [tab] Cycle log view (auto / train / handoff / prep)
  [q] Quit TUI (background training continues uninterrupted)
"""

from __future__ import annotations

import curses
import sys
import time
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from hnet_controller import (  # noqa: E402
    HANDOFF_LOG,
    PREP_LOG,
    TRAIN_LOG,
    get_status,
    set_idle_auto,
    spawn_handoff_worker,
    start_local,
    start_prepare_local_data,
    stop_local,
    tail_lines,
)

SPARK_CHARS = "▁▂▃▄▅▆▇█"
IDLE_PRESETS = [1, 3, 5, 10, 15, 20, 30, 60]


def _bar(frac: float, width: int) -> str:
    width = max(4, width)
    frac = max(0.0, min(1.0, frac))
    filled = int(round(frac * width))
    return "█" * filled + "░" * (width - filled)


def _sparkline(vals: list[float], width: int) -> str:
    if not vals or width < 4:
        return "─" * max(4, min(width, 20))
    pts = vals[-width:]
    lo, hi = min(pts), max(pts)
    span = max(hi - lo, 1e-6)
    out = []
    for v in pts:
        # Invert vertically or normal? Standard loss curve drops left->right so normal height shows drop clearly
        idx = int(round((v - lo) / span * (len(SPARK_CHARS) - 1)))
        idx = max(0, min(len(SPARK_CHARS) - 1, idx))
        out.append(SPARK_CHARS[idx])
    return "".join(out)


def _safe_add(win: curses.window, y: int, x: int, text: str, attr: int = 0) -> None:
    h, w = win.getmaxyx()
    if y < 0 or y >= h or x >= w:
        return
    avail = w - x - 1
    if avail <= 0:
        return
    try:
        win.addnstr(y, x, text, avail, attr)
    except curses.error:
        pass


def _draw_box(win: curses.window, y: int, x: int, h: int, w: int, title: str, border_attr: int, title_attr: int) -> None:
    max_y, max_x = win.getmaxyx()
    if h < 3 or w < 6 or y >= max_y or x >= max_x:
        return
    w = min(w, max_x - x)
    h = min(h, max_y - y)
    top = "┌" + "─" * max(0, w - 2) + "┐"
    bot = "└" + "─" * max(0, w - 2) + "┘"
    _safe_add(win, y, x, top, border_attr)
    _safe_add(win, y + h - 1, x, bot, border_attr)
    for row in range(y + 1, y + h - 1):
        _safe_add(win, row, x, "│", border_attr)
        _safe_add(win, row, x + w - 1, "│", border_attr)
    if title:
        _safe_add(win, y, x + 2, f" {title} ", title_attr)


def _run_tui(stdscr: curses.window) -> None:
    curses.curs_set(0)
    curses.use_default_colors()
    stdscr.nodelay(True)
    stdscr.timeout(150)

    # Color pairs inheriting terminal background (-1)
    curses.init_pair(1, curses.COLOR_GREEN, -1)    # active local / ok
    curses.init_pair(2, curses.COLOR_CYAN, -1)     # cloud / accent
    curses.init_pair(3, curses.COLOR_YELLOW, -1)   # idle-auto / syncing
    curses.init_pair(4, curses.COLOR_RED, -1)      # error / hot
    curses.init_pair(5, curses.COLOR_MAGENTA, -1)  # title / sparkline
    curses.init_pair(6, curses.COLOR_WHITE, -1)    # dim/border

    c_green = curses.color_pair(1) | curses.A_BOLD
    c_cyan = curses.color_pair(2) | curses.A_BOLD
    c_yellow = curses.color_pair(3) | curses.A_BOLD
    c_red = curses.color_pair(4) | curses.A_BOLD
    c_mag = curses.color_pair(5) | curses.A_BOLD
    c_dim = curses.A_DIM
    c_bold = curses.A_BOLD

    log_modes = ["auto", "train", "handoff", "prep"]
    log_mode_idx = 0
    toast = ""
    toast_until = 0.0
    last_poll = 0.0
    st = get_status()

    def set_toast(msg: str) -> None:
        nonlocal toast, toast_until
        toast = msg
        toast_until = time.time() + 5.0

    while True:
        now = time.time()
        if now - last_poll >= 1.5:
            st = get_status()
            last_poll = now

        stdscr.erase()
        H, W = stdscr.getmaxyx()

        # --- Header ---
        mode = st["mode"]
        mode_map = {
            "local": ("● LOCAL RTX 5090", c_green),
            "local-idle": ("◐ LOCAL (AUTO-IDLE)", c_yellow),
            "cloud": (f"☁ CLOUD {st['colab_gpu']}", c_cyan),
            "syncing": (f"⟳ {st['busy_action'] or 'SYNCING'}", c_yellow),
            "preparing": ("⬇ PREPARING DATA", c_cyan),
            "idle": ("○ IDLE", c_dim),
        }
        badge_txt, badge_attr = mode_map.get(mode, ("○ IDLE", c_dim))
        _safe_add(stdscr, 0, 1, f"byte-hnet C4 · 565M Coder", c_mag)
        _safe_add(stdscr, 0, 29, f"[{badge_txt}]", badge_attr)
        clock = time.strftime("%H:%M:%S")
        _safe_add(stdscr, 0, max(1, W - len(clock) - 2), clock, c_dim)
        _safe_add(stdscr, 1, 0, "─" * max(1, W - 1), c_dim)

        # --- Progress Box (rows 2..8) ---
        _draw_box(stdscr, 2, 1, 7, W - 2, "Training Progress (55 GB Target · 262 KB/step Parity)", c_dim, c_bold)
        bar_w = max(12, W - 34)
        pbar = _bar(st["pct"] / 100.0, bar_w)
        _safe_add(stdscr, 3, 3, f"{pbar}  {st['pct']:5.1f}%  ({st['total_gb']:.2f}/{st['target_gb']:.1f} GB)", c_cyan)

        tb = f"{st['train_bpb']:.4f}" if st["train_bpb"] is not None else "n/a"
        vb = f"{st['val_bpb']:.4f}" if st["val_bpb"] is not None else "n/a"
        bvb = f"{st['best_val_bpb']:.4f}" if st["best_val_bpb"] is not None else "n/a"
        comp = f"{st['total_compression']:.2f}x" if st["total_compression"] is not None else "n/a"
        eta = f"{st['eta_hr']:.1f}h" if st["eta_hr"] is not None else "—"
        _safe_add(
            stdscr,
            4,
            3,
            f"Step: {st['step']:,} / {st['max_steps']:,}   Speed: {st['kb_per_sec']:.0f} KB/s ({st['gb_per_hr']:.2f} GB/h)   ETA: {eta}",
            c_bold,
        )
        _safe_add(
            stdscr,
            5,
            3,
            f"train_bpb: {tb}   val_bpb: {vb}   best_val_bpb: {bvb}   chunk_comp: {comp}",
        )
        spark = _sparkline(st.get("bpb_history", []), max(10, W - 24))
        _safe_add(stdscr, 6, 3, f"Loss trend:  ", c_dim)
        _safe_add(stdscr, 6, 16, spark, c_mag)
        ckpt_lbl = "latest.pt ready" if st["has_checkpoint"] else "no checkpoint yet"
        _safe_add(stdscr, 7, 3, f"Config: {st['config']}   Checkpoint: {ckpt_lbl}", c_dim)

        # --- Hardware & Cloud side-by-side (rows 9..15) ---
        mid_x = max(36, W // 2)
        left_w = mid_x - 2
        right_w = max(20, W - mid_x - 1)
        _draw_box(stdscr, 9, 1, 7, left_w, "Local RTX 5090", c_dim, c_green if st["local_running"] else c_bold)
        gpu = st.get("gpu") or {}
        if gpu.get("available"):
            vfrac = gpu["vram_used_gb"] / max(gpu["vram_total_gb"], 1.0)
            vbar = _bar(vfrac, max(8, left_w - 28))
            _safe_add(stdscr, 10, 3, f"GPU:  {gpu['name'][:max(10, left_w - 11)]}")
            _safe_add(stdscr, 11, 3, f"VRAM: {vbar} {gpu['vram_used_gb']:.1f}/{gpu['vram_total_gb']:.0f}G")
            _safe_add(stdscr, 12, 3, f"Util: {gpu['util_pct']:3d}%   Temp: {gpu['temp_c']}°C   Power: {gpu['power_w']}W")
        else:
            _safe_add(stdscr, 10, 3, "GPU: nvidia-smi unavailable", c_dim)
        dinfo = st.get("data") or {}
        d_txt = f"{dinfo.get('gb', 0):.2f} GB ({dinfo.get('shards', 0)} shards)" if dinfo.get("ready") else "NOT PREPARED (press [p])"
        _safe_add(stdscr, 13, 3, f"Data: {d_txt}", c_green if dinfo.get("ready") else c_yellow)
        prec_lbl = str(st.get("local_precision", "bf16")).upper()
        _safe_add(stdscr, 14, 3, f"Batch: {st.get('local_batch_size', 8)}x{st.get('seq_len', 4096)}x{st.get('local_grad_accum', 8)} ({prec_lbl}) | PID: {st['local_pid'] or '—'}", c_dim)

        _draw_box(stdscr, 9, mid_x, 7, right_w, f"Colab Cloud & Drive Sync (0-CU Transfer)", c_dim, c_cyan if st["cloud_active"] else c_bold)
        c_src = f" ({st['cloud_source']})" if st.get("cloud_source") else ""
        c_state = f"ACTIVE{c_src}" if st["cloud_active"] else ("SYNCING" if st["handoff_running"] else "STOPPED")
        _safe_add(stdscr, 10, mid_x + 2, f"Cloud:   {c_state}   GPU: {st['colab_gpu']}", c_cyan if st["cloud_active"] else c_dim)
        cu_b = f"{st['cloud_cu_balance']:.1f} CUs" if st["cloud_cu_balance"] is not None else "press [u] to check"
        cu_r = f" ({st['cloud_cu_rate']:.1f}/hr)" if st["cloud_cu_rate"] is not None else ""
        _safe_add(stdscr, 11, mid_x + 2, f"Balance: {cu_b}{cu_r}")
        drv_txt = "gdrive linked (0-CU sync!)" if st.get("drive_ready") else "run `hnet-ctl drive-auth`"
        _safe_add(stdscr, 12, mid_x + 2, f"Drive:   {drv_txt}", c_green if st.get("drive_ready") else c_yellow)
        if st["busy_action"]:
            _safe_add(stdscr, 13, mid_x + 2, f"Task:    {st['busy_action']}", c_yellow)
        else:
            _safe_add(stdscr, 13, mid_x + 2, f"Sync:    [s] Push Drive  [c] →Cloud  [d] ←Pull+Local", c_dim)
        _safe_add(stdscr, 14, mid_x + 2, f"Note:    Uploads to Drive while H100 is OFF (0 CU)", c_dim)

        # --- Auto-Idle Policy Banner (rows 16..18) ---
        _draw_box(stdscr, 16, 1, 3, W - 2, "Auto-Idle Local Training (Wayland IdleMonitor)", c_dim, c_yellow if st["idle_auto_enabled"] else c_dim)
        idle_lbl = "● ENABLED" if st["idle_auto_enabled"] else "○ DISABLED"
        idle_col = c_green if st["idle_auto_enabled"] else c_dim
        _safe_add(stdscr, 17, 3, idle_lbl, idle_col)
        _safe_add(
            stdscr,
            17,
            16,
            f"Timeout: {st['idle_timeout_min']} min  ([i] toggle, [+/-] adjust)  ·  Auto-saves & pauses on wake; skips if VRAM >10G",
            c_dim if not st["idle_auto_enabled"] else 0,
        )

        # --- Live Log Box (rows 19 .. H-4) ---
        log_h = max(4, H - 22)
        cur_log_mode = log_modes[log_mode_idx]
        if cur_log_mode == "auto":
            if st["handoff_running"] or (HANDOFF_LOG.exists() and st["last_error"]):
                log_path, log_lbl = HANDOFF_LOG, "handoff.log (auto)"
            elif st["prep_running"]:
                log_path, log_lbl = PREP_LOG, "prep.log (auto)"
            else:
                log_path, log_lbl = TRAIN_LOG, "train.log (auto)"
        elif cur_log_mode == "train":
            log_path, log_lbl = TRAIN_LOG, "train.log"
        elif cur_log_mode == "handoff":
            log_path, log_lbl = HANDOFF_LOG, "handoff.log"
        else:
            log_path, log_lbl = PREP_LOG, "prep.log"

        if H >= 23:
            _draw_box(stdscr, 19, 1, log_h, W - 2, f"Live Log: {log_lbl} ([Tab] switch)", c_dim, c_bold)
            lines = tail_lines(log_path, max(1, log_h - 2))
            if not lines:
                _safe_add(stdscr, 20, 3, "(no log output yet)", c_dim)
            else:
                for idx, ln in enumerate(lines[: log_h - 2]):
                    _safe_add(stdscr, 20 + idx, 3, ln[: max(1, W - 6)], c_dim if "ERROR" not in ln else c_red)

        # --- Status Toast + Footer ---
        msg_row = H - 2
        if now < toast_until and toast:
            _safe_add(stdscr, msg_row, 2, f"» {toast}", c_yellow)
        elif st["last_error"]:
            _safe_add(stdscr, msg_row, 2, f"✗ {st['last_error']}", c_red)
        elif st["last_message"]:
            _safe_add(stdscr, msg_row, 2, f"✓ {st['last_message']}", c_green)

        footer = " [l] Local  [i] Auto-Idle  [+/-] Min  [s] Push Drive(0CU)  [c] →Cloud  [d] ←Pull+Local  [x] Pull Only  [u] Refresh  [q] Quit "
        _safe_add(stdscr, H - 1, 0, footer[: max(1, W - 1)], curses.A_REVERSE)
        stdscr.refresh()

        ch = stdscr.getch()
        if ch == -1:
            continue
        if ch in (ord("q"), ord("Q")):
            break
        elif ch in (ord("l"), ord("L")):
            if st["local_running"]:
                set_toast("Sending graceful SIGTERM to local training...")
                stdscr.refresh()
                _, msg = stop_local()
            else:
                _, msg = start_local(idle_triggered=False)
            set_toast(msg)
            last_poll = 0.0
        elif ch in (ord("s"), ord("S")):
            _, msg = spawn_handoff_worker("drive-push")
            set_toast(msg + " (0 CUs burned — watch handoff.log)")
            last_poll = 0.0
        elif ch in (ord("i"), ord("I")):
            nst = set_idle_auto(toggle=True)
            set_toast(nst["last_message"])
            last_poll = 0.0
        elif ch in (ord("+"), ord("=")):
            cur = st["idle_timeout_min"]
            nxt = next((m for m in IDLE_PRESETS if m > cur), IDLE_PRESETS[-1])
            nst = set_idle_auto(enabled=st["idle_auto_enabled"], minutes=nxt)
            set_toast(nst["last_message"])
            last_poll = 0.0
        elif ch in (ord("-"), ord("_")):
            cur = st["idle_timeout_min"]
            prv = next((m for m in reversed(IDLE_PRESETS) if m < cur), IDLE_PRESETS[0])
            nst = set_idle_auto(enabled=st["idle_auto_enabled"], minutes=prv)
            set_toast(nst["last_message"])
            last_poll = 0.0
        elif ch in (ord("c"), ord("C")):
            _, msg = spawn_handoff_worker("switch-to-cloud")
            set_toast(msg + " (watch handoff.log)")
            last_poll = 0.0
        elif ch in (ord("d"), ord("D")):
            _, msg = spawn_handoff_worker("switch-to-local")
            set_toast(msg + " (downloading checkpoint & stopping VM)")
            last_poll = 0.0
        elif ch in (ord("x"), ord("X")):
            _, msg = spawn_handoff_worker("cloud-stop")
            set_toast(msg + " (saving checkpoint & stopping VM)")
            last_poll = 0.0
        elif ch in (ord("p"), ord("P")):
            _, msg = start_prepare_local_data(train_mb=56000, sft_convs=150000)
            set_toast(msg)
            last_poll = 0.0
        elif ch in (ord("u"), ord("U")):
            _, msg = spawn_handoff_worker("cloud-refresh")
            set_toast("Refreshing Colab CU balance & session status...")
            last_poll = 0.0
        elif ch == 9:  # Tab
            log_mode_idx = (log_mode_idx + 1) % len(log_modes)


def main() -> None:
    curses.wrapper(_run_tui)


if __name__ == "__main__":
    main()
