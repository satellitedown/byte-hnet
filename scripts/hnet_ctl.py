#!/usr/bin/env python3
"""Unified CLI controller for byte-hnet local (RTX 5090), Wayland idle-auto, & Colab H100 training.

Used by both the Omarchy top-right bar widget and the interactive terminal dashboard TUI.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Ensure scripts/ is importable even when invoked via ~/.local/bin symlink (zero torch import!)
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from hnet_controller import (  # noqa: E402
    _open_url_browser,
    get_status,
    handle_idle_enter,
    handle_idle_wake,
    load_state,
    refresh_cloud_status,
    run_worker_drive_push,
    run_worker_pull_cloud,
    run_worker_switch_to_cloud,
    set_idle_auto,
    set_local_precision,
    spawn_handoff_worker,
    start_local,
    start_prepare_local_data,
    stop_local,
)


def main() -> None:
    parser = argparse.ArgumentParser(prog="hnet-ctl", description="Control byte-hnet local/cloud training")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("status", help="Print live status")
    p_st.add_argument("--json", action="store_true", dest="as_json")

    p_ls = sub.add_parser("local-start", help="Start local RTX 5090 training")
    p_ls.add_argument("--idle-triggered", action="store_true")
    p_ls.add_argument("--session-minutes", type=float, default=0.0)

    sub.add_parser("local-stop", help="Gracefully save latest.pt and stop local training")
    sub.add_parser("local-toggle", help="Toggle local RTX 5090 training")
    p_pr = sub.add_parser("precision", help="Set local precision (nvfp4 | mxfp8 | bf16)")
    p_pr.add_argument("mode", choices=["nvfp4", "mxfp8", "bf16"])

    sub.add_parser("idle-on", help="Enable auto-idle local training")
    sub.add_parser("idle-off", help="Disable auto-idle local training")
    sub.add_parser("idle-toggle", help="Toggle auto-idle local training")
    p_im = sub.add_parser("idle-minutes", help="Set idle timeout in minutes")
    p_im.add_argument("minutes", type=int)

    sub.add_parser("idle-enter", help="Hook invoked by Wayland IdleMonitor when PC goes idle")
    sub.add_parser("idle-wake", help="Hook invoked by Wayland IdleMonitor when user returns")

    p_sc = sub.add_parser("switch-to-cloud", help="Gracefully stop local, upload latest.pt, start Colab H100")
    p_sc.add_argument("--gpu", type=str, default=None)

    p_sl = sub.add_parser("switch-to-local", help="Stop Colab, download latest.pt, stop VM, and resume locally")
    p_sl.add_argument("--no-start", action="store_true", help="Only pull checkpoint & stop Colab VM")

    sub.add_parser("cloud-stop", help="Gracefully save/download remote checkpoint and stop Colab VM")
    sub.add_parser("cloud-refresh", help="Refresh Colab CU balance & Google Drive live cloud metrics")
    sub.add_parser("drive-auth", help="One-time OAuth link for Google Drive (rclone `gdrive` remote)")
    sub.add_parser("drive-push", help="Zero-CU upload of local latest.pt/best.pt/metrics to Google Drive")
    sub.add_parser("drive-push-data", help="Zero-CU upload of checkpoints + 55 GB coding corpus to Google Drive")
    p_dp = sub.add_parser("drive-pull", help="Zero-CU download of checkpoints from Google Drive")
    p_dp.add_argument("--start-local", action="store_true", help="Resume local 5090 immediately after pulling")
    sub.add_parser("open-colab", help="Open C4 565M Colab H100 notebook in default browser")

    p_prep = sub.add_parser("prepare-data", help="Prepare local coding + FIM pretrain & SFT shards in background")
    p_prep.add_argument("--train-mb", type=int, default=56000)
    p_prep.add_argument("--sft-convs", type=int, default=150000)

    p_wk = sub.add_parser("_worker", help=argparse.SUPPRESS)
    p_wk.add_argument("action", type=str)
    p_wk.add_argument("rest", nargs="*")

    args = parser.parse_args()

    if args.cmd == "status":
        st = get_status()
        if args.as_json:
            print(json.dumps(st))
        else:
            bpb = f"{st['val_bpb']:.4f}" if st["val_bpb"] is not None else "n/a"
            print(
                f"[{st['mode'].upper()}] step {st['step']:,}/{st['max_steps']:,} ({st['pct']:.1f}%) | "
                f"{st['total_gb']:.2f}/{st['target_gb']:.1f} GB | val_bpb={bpb} | "
                f"{st['kb_per_sec']:.0f} KB/s | idle_auto={'ON' if st['idle_auto_enabled'] else 'OFF'} ({st['idle_timeout_min']}m)"
            )
    elif args.cmd == "local-start":
        ok, msg = start_local(idle_triggered=args.idle_triggered, session_minutes=args.session_minutes)
        print(msg)
        if not ok:
            sys.exit(1)
    elif args.cmd == "local-stop":
        _, msg = stop_local()
        print(msg)
    elif args.cmd == "local-toggle":
        st = get_status()
        if st["local_running"]:
            _, msg = stop_local()
        else:
            _, msg = start_local(idle_triggered=False)
        print(msg)
    elif args.cmd == "precision":
        st = set_local_precision(args.mode)
        print(st["last_message"])
    elif args.cmd == "idle-on":
        st = set_idle_auto(enabled=True)
        print(st["last_message"])
    elif args.cmd == "idle-off":
        st = set_idle_auto(enabled=False)
        print(st["last_message"])
    elif args.cmd == "idle-toggle":
        st = set_idle_auto(toggle=True)
        print(st["last_message"])
    elif args.cmd == "idle-minutes":
        st = set_idle_auto(minutes=args.minutes)
        print(st["last_message"])
    elif args.cmd == "idle-enter":
        _, msg = handle_idle_enter()
        print(msg)
    elif args.cmd == "idle-wake":
        _, msg = handle_idle_wake()
        print(msg)
    elif args.cmd == "switch-to-cloud":
        extra = [args.gpu] if args.gpu else []
        ok, msg = spawn_handoff_worker("switch-to-cloud", extra)
        print(msg)
        if not ok:
            sys.exit(1)
    elif args.cmd == "switch-to-local":
        action = "cloud-stop" if args.no_start else "switch-to-local"
        ok, msg = spawn_handoff_worker(action)
        print(msg)
        if not ok:
            sys.exit(1)
    elif args.cmd == "cloud-stop":
        ok, msg = spawn_handoff_worker("cloud-stop")
        print(msg)
        if not ok:
            sys.exit(1)
    elif args.cmd == "cloud-refresh":
        st = refresh_cloud_status()
        print(st.get("last_error") or st.get("last_message"))
    elif args.cmd == "drive-auth":
        import shutil, subprocess
        rc = shutil.which("rclone")
        if not rc:
            print("rclone not installed — run `mise use -g rclone@latest`")
            sys.exit(1)
        print("Launching one-time Google Drive OAuth via rclone (`gdrive` remote)...")
        sys.exit(subprocess.call([rc, "config", "create", "gdrive", "drive", "scope=drive"]))
    elif args.cmd == "drive-push":
        ok, msg = spawn_handoff_worker("drive-push")
        print(msg)
        if not ok:
            sys.exit(1)
    elif args.cmd == "drive-push-data":
        ok, msg = spawn_handoff_worker("drive-push-data")
        print(msg)
        if not ok:
            sys.exit(1)
    elif args.cmd == "drive-pull":
        action = "switch-to-local" if args.start_local else "cloud-stop"
        ok, msg = spawn_handoff_worker(action)
        print(msg)
        if not ok:
            sys.exit(1)
    elif args.cmd == "open-colab":
        st = load_state()
        url = st.get("colab_notebook_url") or "https://colab.research.google.com"
        _open_url_browser(url)
        print(f"Opened {url}")
    elif args.cmd == "prepare-data":
        ok, msg = start_prepare_local_data(train_mb=args.train_mb, sft_convs=args.sft_convs)
        print(msg)
        if not ok:
            sys.exit(1)
    elif args.cmd == "_worker":
        if args.action == "switch-to-cloud":
            run_worker_switch_to_cloud(gpu=args.rest[0] if args.rest else None)
        elif args.action == "switch-to-local":
            run_worker_pull_cloud(start_local_after=True)
        elif args.action == "cloud-stop":
            run_worker_pull_cloud(start_local_after=False)
        elif args.action == "drive-push":
            run_worker_drive_push(include_data=False)
        elif args.action == "drive-push-data":
            run_worker_drive_push(include_data=True)
        elif args.action == "cloud-refresh":
            refresh_cloud_status()


if __name__ == "__main__":
    main()
