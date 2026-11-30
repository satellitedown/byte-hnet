"""Zero-torch unified controller for byte-hnet local (RTX 5090) & cloud (Colab H100) training.

Designed for fast (<30ms) status queries from both the interactive terminal TUI
(`scripts/dashboard_tui.py`) and the native Omarchy top-right bar widget, plus safe
Wayland idle-triggered local training and graceful Local <-> Cloud handoffs.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATE_DIR = Path.home() / ".local" / "state" / "byte-hnet"
STATE_FILE = STATE_DIR / "state.json"
LOCK_FILE = STATE_DIR / "state.lock"
TRAIN_LOG = STATE_DIR / "train.log"
HANDOFF_LOG = STATE_DIR / "handoff.log"
PREP_LOG = STATE_DIR / "prep.log"

DEFAULT_STATE: dict[str, Any] = {
    "project_root": str(PROJECT_ROOT),
    "run_name": "c4_565m_coder",
    "config": "configs/hnet_2stage_565m_coder.json",
    "data_dir": "data/pretrain_coder",
    "sft_dir": "data/sft_coder",
    "out_dir": "runs/pretrain_565m",
    "max_steps": 210000,         # 210,000 * 262,144 B = ~55.05 GB (1.15x Chinchilla for 565M)
    "target_gb": 55.05,
    "seq_len": 4096,
    "local_batch_size": 8,
    "local_grad_accum": 8,       # 8 * 4096 * 8 = 262,144 B/step (~26-28 GB VRAM on RTX 5090)
    "local_precision": "nvfp4",  # "nvfp4" (Blackwell FP4 + BF16 cooldown) | "mxfp8" | "bf16"
    "cloud_batch_size": 16,
    "cloud_grad_accum": 4,       # 16 * 4096 * 4 = 262,144 B/step (exact batch parity!)
    "muon_lr": 0.0055,
    "adam_lr": 7.0e-4,
    "idle_auto_enabled": False,
    "idle_timeout_min": 10,
    "local_pid": None,
    "local_idle_triggered": False,
    "prep_pid": None,
    "handoff_pid": None,
    "busy_action": "",
    "colab_session": "c4-h100",
    "colab_gpu": "H100",
    "colab_notebook_url": "https://colab.research.google.com/github/satellitedown/byte-hnet/blob/main/notebooks/colab_c4_565m_coder.ipynb",
    "drive_remote": "gdrive",
    "drive_root": "byte-hnet-c4",
    "cloud_active": False,
    "cloud_source": "",
    "cloud_cu_balance": None,
    "cloud_cu_rate": None,
    "cloud_last_checked": 0.0,
    "cloud_metrics": {},
    "drive_last_sync": 0.0,
    "last_message": "Ready",
    "last_error": "",
    "updated_at": 0.0,
}


def _ensure_state_dir() -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)


def load_state() -> dict[str, Any]:
    _ensure_state_dir()
    st = dict(DEFAULT_STATE)
    if STATE_FILE.exists():
        try:
            raw = json.loads(STATE_FILE.read_text())
            if isinstance(raw, dict):
                st.update(raw)
        except Exception:
            pass
    return st


def save_state(st: dict[str, Any]) -> None:
    _ensure_state_dir()
    st["updated_at"] = time.time()
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=2) + "\n")
    tmp.replace(STATE_FILE)


def update_state(**updates: Any) -> dict[str, Any]:
    _ensure_state_dir()
    with LOCK_FILE.open("w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        st = load_state()
        st.update(updates)
        save_state(st)
        return st


def _pid_matches(pid: int | None, needle: str) -> bool:
    if not pid or pid <= 1:
        return False
    cmdline = Path(f"/proc/{pid}/cmdline")
    if not cmdline.exists():
        return False
    try:
        raw = cmdline.read_bytes().decode("utf-8", errors="ignore")
        return needle in raw
    except Exception:
        return False


def _notify(title: str, body: str) -> None:
    ns = shutil.which("notify-send")
    if not ns:
        return
    try:
        subprocess.Popen(
            [ns, "-a", "byte-hnet", title, body],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        pass


def query_gpu_stats() -> dict[str, Any]:
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        return {"available": False}
    try:
        out = subprocess.check_output(
            [
                nvsmi,
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=1.5,
            text=True,
        ).strip()
        line = out.splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        return {
            "available": True,
            "name": parts[0],
            "util_pct": int(float(parts[1])),
            "vram_used_gb": round(float(parts[2]) / 1024.0, 1),
            "vram_total_gb": round(float(parts[3]) / 1024.0, 1),
            "temp_c": int(float(parts[4])),
            "power_w": int(float(parts[5])),
        }
    except Exception:
        return {"available": False}


def _rclone_bin() -> str | None:
    return shutil.which("rclone")


def _drive_remote_configured(remote_name: str = "gdrive") -> bool:
    """Fast (<1ms) check whether rclone has `[remote_name]` configured."""
    if not _rclone_bin():
        return False
    cfg_paths = [
        Path.home() / ".config" / "rclone" / "rclone.conf",
        Path.home() / ".rclone.conf",
    ]
    header = f"[{remote_name}]"
    for p in cfg_paths:
        if p.exists():
            try:
                if header in p.read_text(errors="ignore"):
                    return True
            except Exception:
                pass
    return False


def _parse_metrics_lines(lines: list[str]) -> dict[str, Any]:
    res: dict[str, Any] = {
        "step": 0,
        "total_bytes": 0,
        "bytes_per_sec": 0.0,
        "train_bpb": None,
        "val_bpb": None,
        "best_val_bpb": None,
        "total_compression": None,
        "lr_factor": None,
        "elapsed_sec": 0.0,
        "bpb_history": [],
    }
    history: list[float] = []
    best_val: float | None = None
    for ln in lines:
        if not ln.strip():
            continue
        try:
            rec = json.loads(ln)
        except Exception:
            continue
        phase = rec.get("phase")
        if phase == "pretrain":
            res["step"] = int(rec.get("step", res["step"]))
            res["total_bytes"] = int(rec.get("total_bytes", res["total_bytes"]))
            res["bytes_per_sec"] = float(rec.get("bytes_per_sec", res["bytes_per_sec"]))
            tb = rec.get("train_bpb")
            if tb is not None:
                res["train_bpb"] = float(tb)
                history.append(float(tb))
            res["total_compression"] = rec.get("total_compression", res["total_compression"])
            res["lr_factor"] = rec.get("lr_factor", res["lr_factor"])
            res["elapsed_sec"] = float(rec.get("elapsed_sec", res["elapsed_sec"]))
        elif phase == "pretrain_val":
            vb = rec.get("val_bpb")
            if vb is not None:
                vb_f = float(vb)
                res["val_bpb"] = vb_f
                if best_val is None or vb_f < best_val:
                    best_val = vb_f
    res["best_val_bpb"] = best_val
    res["bpb_history"] = history[-48:]
    return res


def _read_local_metrics(out_dir: Path) -> dict[str, Any]:
    metrics_file = out_dir / "metrics.jsonl"
    result: dict[str, Any] = {
        "step": 0,
        "total_bytes": 0,
        "bytes_per_sec": 0.0,
        "train_bpb": None,
        "val_bpb": None,
        "best_val_bpb": None,
        "total_compression": None,
        "lr_factor": None,
        "elapsed_sec": 0.0,
        "bpb_history": [],
        "has_checkpoint": (out_dir / "latest.pt").exists() or (out_dir / "best.pt").exists(),
    }
    if not metrics_file.exists():
        return result
    try:
        size = metrics_file.stat().st_size
        with metrics_file.open("rb") as f:
            if size > 262_144:
                f.seek(size - 262_144)
                f.readline()
            lines = f.read().decode("utf-8", errors="ignore").splitlines()
        parsed = _parse_metrics_lines(lines)
        parsed["has_checkpoint"] = result["has_checkpoint"]
        return parsed
    except Exception:
        return result


def _data_readiness(root: Path, data_rel: str) -> dict[str, Any]:
    ddir = root / data_rel
    if not ddir.exists():
        return {"ready": False, "gb": 0.0, "shards": 0, "has_val": False}
    shards = list(ddir.glob("train_*.bin"))
    total_b = sum(p.stat().st_size for p in shards)
    has_val = (ddir / "val_000.bin").exists()
    return {
        "ready": bool(shards and has_val and total_b > 10_000_000),
        "gb": round(total_b / 1e9, 2),
        "shards": len(shards),
        "has_val": has_val,
    }


def tail_lines(path: Path, n: int = 12) -> list[str]:
    if not path.exists():
        return []
    try:
        size = path.stat().st_size
        with path.open("rb") as f:
            if size > 16384:
                f.seek(size - 16384)
            text = f.read().decode("utf-8", errors="ignore")
        return [ln for ln in text.splitlines() if ln.strip()][-n:]
    except Exception:
        return []


def get_status() -> dict[str, Any]:
    st = load_state()
    root = Path(st.get("project_root") or PROJECT_ROOT)

    local_running = _pid_matches(st.get("local_pid"), "train_pretrain.py")
    prep_running = _pid_matches(st.get("prep_pid"), "prepare_coder_data.py")
    handoff_running = _pid_matches(st.get("handoff_pid"), "hnet_ctl.py")

    dirty = False
    if not local_running and st.get("local_pid") is not None:
        st["local_pid"] = None
        st["local_idle_triggered"] = False
        dirty = True
    if not prep_running and st.get("prep_pid") is not None:
        st["prep_pid"] = None
        dirty = True
    if not handoff_running and st.get("handoff_pid") is not None:
        st["handoff_pid"] = None
        st["busy_action"] = ""
        dirty = True
    if dirty:
        save_state(st)

    local_m = _read_local_metrics(root / st["out_dir"])
    cloud_m = st.get("cloud_metrics") or {}
    # Pick whichever metrics snapshot has the higher step count (cloud when running on cloud)
    if st.get("cloud_active") and int(cloud_m.get("step", 0)) >= int(local_m.get("step", 0)):
        active_m = {**local_m, **cloud_m}
    else:
        active_m = local_m

    max_steps = max(1, int(st.get("max_steps", 210000)))
    step = int(active_m.get("step", 0))
    total_gb = round(float(active_m.get("total_bytes", 0)) / 1e9, 3)
    target_gb = float(st.get("target_gb", 55.05))
    pct = round(min(100.0, (step / max_steps) * 100.0), 2)
    bps = float(active_m.get("bytes_per_sec", 0.0))
    rem_bytes = max(0.0, target_gb * 1e9 - float(active_m.get("total_bytes", 0)))
    eta_hr = round((rem_bytes / bps) / 3600.0, 1) if bps > 1000 else None

    if handoff_running and st.get("busy_action"):
        mode = "syncing"
    elif prep_running:
        mode = "preparing"
    elif local_running:
        mode = "local-idle" if st.get("local_idle_triggered") else "local"
    elif st.get("cloud_active"):
        mode = "cloud"
    else:
        mode = "idle"

    gpu = query_gpu_stats()
    data_info = _data_readiness(root, st["data_dir"])

    return {
        "mode": mode,
        "run_name": st["run_name"],
        "config": st["config"],
        "step": step,
        "max_steps": max_steps,
        "pct": pct,
        "total_gb": total_gb,
        "target_gb": target_gb,
        "bytes_per_sec": round(bps, 1),
        "kb_per_sec": round(bps / 1000.0, 1),
        "gb_per_hr": round(bps * 3600.0 / 1e9, 2),
        "eta_hr": eta_hr,
        "train_bpb": active_m.get("train_bpb"),
        "val_bpb": active_m.get("val_bpb"),
        "best_val_bpb": active_m.get("best_val_bpb"),
        "total_compression": active_m.get("total_compression"),
        "lr_factor": active_m.get("lr_factor"),
        "bpb_history": active_m.get("bpb_history", []),
        "has_checkpoint": local_m.get("has_checkpoint", False),
        "local_running": local_running,
        "local_pid": st.get("local_pid"),
        "local_batch_size": int(st.get("local_batch_size", 8)),
        "local_grad_accum": int(st.get("local_grad_accum", 8)),
        "local_precision": str(st.get("local_precision", "bf16")),
        "seq_len": int(st.get("seq_len", 4096)),
        "local_idle_triggered": bool(st.get("local_idle_triggered")),
        "idle_auto_enabled": bool(st.get("idle_auto_enabled")),
        "idle_timeout_min": int(st.get("idle_timeout_min", 10)),
        "prep_running": prep_running,
        "handoff_running": handoff_running,
        "busy_action": st.get("busy_action") or "",
        "colab_session": st.get("colab_session", "c4-h100"),
        "colab_gpu": st.get("colab_gpu", "H100"),
        "cloud_active": bool(st.get("cloud_active")),
        "cloud_source": st.get("cloud_source") or "",
        "cloud_cu_balance": st.get("cloud_cu_balance"),
        "cloud_cu_rate": st.get("cloud_cu_rate"),
        "cloud_last_checked": st.get("cloud_last_checked", 0.0),
        "colab_installed": shutil.which("colab") is not None,
        "rclone_installed": _rclone_bin() is not None,
        "drive_ready": _drive_remote_configured(st.get("drive_remote", "gdrive")),
        "drive_remote": st.get("drive_remote", "gdrive"),
        "drive_last_sync": st.get("drive_last_sync", 0.0),
        "gpu": gpu,
        "data": data_info,
        "last_message": st.get("last_message", ""),
        "last_error": st.get("last_error", ""),
    }


def _uv_python(root: Path) -> list[str]:
    venv_py = root / ".venv" / "bin" / "python"
    if venv_py.exists():
        return [str(venv_py)]
    uv = shutil.which("uv")
    if uv:
        return [uv, "run", "python"]
    return ["python3"]


def start_local(idle_triggered: bool = False, session_minutes: float = 0.0) -> tuple[bool, str]:
    st = load_state()
    root = Path(st.get("project_root") or PROJECT_ROOT)
    if _pid_matches(st.get("local_pid"), "train_pretrain.py"):
        return False, "Local training is already running"
    if _pid_matches(st.get("handoff_pid"), "hnet_ctl.py"):
        return False, f"Busy: {st.get('busy_action') or 'syncing'}"
    if st.get("cloud_active"):
        return False, "Cloud session is active — pull cloud checkpoint first"

    data_info = _data_readiness(root, st["data_dir"])
    if not data_info["ready"]:
        msg = f"Coding dataset not prepared in {st['data_dir']} (press [p] to prepare)"
        update_state(last_error=msg)
        return False, msg

    if idle_triggered:
        gpu = query_gpu_stats()
        if gpu.get("available") and float(gpu.get("vram_used_gb", 0.0)) > 10.0:
            msg = f"Skipped idle-start: GPU already using {gpu['vram_used_gb']} GB VRAM"
            update_state(last_message=msg)
            return False, msg

    out_dir = root / st["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    latest = out_dir / "latest.pt"

    cmd = _uv_python(root) + [
        str(root / "scripts" / "train_pretrain.py"),
        "--config", str(root / st["config"]),
        "--data-dir", str(root / st["data_dir"]),
        "--out-dir", str(out_dir),
        "--max-steps", str(int(st["max_steps"])),
        "--batch-size", str(int(st["local_batch_size"])),
        "--seq-len", str(int(st["seq_len"])),
        "--grad-accum", str(int(st["local_grad_accum"])),
        "--muon-lr", str(float(st["muon_lr"])),
        "--adam-lr", str(float(st["adam_lr"])),
        "--ns-steps", "4",
        "--fp32-master",
        "--cooldown-schedule", "sqrt",
        "--warmup-frac", "0.03",
        "--cooldown-frac", "0.25",
        "--min-lr-frac", "0.0",
        "--eval-interval-sec", "600",
        "--ckpt-interval-sec", "1800",
        "--probe-mode", "code",
    ]
    prec = str(st.get("local_precision", "bf16")).lower()
    if prec == "nvfp4":
        cmd.extend(["--nvfp4-main", "--nvfp4-bf16-cooldown", "--no-mxfp8-main", "--no-mxfp8-all"])
    elif prec == "mxfp8":
        cmd.extend(["--mxfp8-main", "--mxfp8-bf16-cooldown", "--no-nvfp4-main", "--no-nvfp4-all"])
    else:
        cmd.extend(["--no-nvfp4-main", "--no-nvfp4-all", "--no-mxfp8-main", "--no-mxfp8-all"])
    if session_minutes > 0:
        cmd.extend(["--session-minutes", str(session_minutes)])
    if latest.exists():
        cmd.extend(["--resume", str(latest)])

    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONUNBUFFERED"] = "1"

    _ensure_state_dir()
    log_f = TRAIN_LOG.open("a")
    log_f.write(f"\n=== [{time.strftime('%Y-%m-%d %H:%M:%S')}] START LOCAL (idle={idle_triggered}) ===\n")
    log_f.flush()
    proc = subprocess.Popen(
        cmd,
        cwd=str(root),
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    log_f.close()

    msg = "Auto-started local 5090 training (PC idle)" if idle_triggered else "Started local RTX 5090 training"
    update_state(
        local_pid=proc.pid,
        local_idle_triggered=idle_triggered,
        last_message=msg,
        last_error="",
    )
    _notify("byte-hnet", msg)
    return True, msg


def stop_local(wait_sec: float = 30.0, reason: str = "manual") -> tuple[bool, str]:
    st = load_state()
    pid = st.get("local_pid")
    if not _pid_matches(pid, "train_pretrain.py"):
        update_state(local_pid=None, local_idle_triggered=False)
        return True, "Local training is not running"

    assert pid is not None
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        update_state(local_pid=None, local_idle_triggered=False)
        return True, "Local training already exited"

    deadline = time.time() + wait_sec
    while time.time() < deadline:
        if not _pid_matches(pid, "train_pretrain.py"):
            break
        time.sleep(0.25)

    if _pid_matches(pid, "train_pretrain.py"):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        msg = f"Force-stopped local training ({reason})"
    else:
        msg = f"Saved latest.pt & stopped local training ({reason})"

    update_state(local_pid=None, local_idle_triggered=False, last_message=msg, last_error="")
    _notify("byte-hnet", msg)
    return True, msg


def handle_idle_enter() -> tuple[bool, str]:
    st = load_state()
    if not st.get("idle_auto_enabled"):
        return False, "Auto-idle disabled"
    if _pid_matches(st.get("local_pid"), "train_pretrain.py"):
        return False, "Already training locally"
    if st.get("cloud_active"):
        return False, "Cloud training active; skipping local idle start"
    return start_local(idle_triggered=True)


def handle_idle_wake() -> tuple[bool, str]:
    st = load_state()
    if not st.get("local_idle_triggered"):
        return False, "No idle-triggered training active"
    if not _pid_matches(st.get("local_pid"), "train_pretrain.py"):
        update_state(local_pid=None, local_idle_triggered=False)
        return False, "Idle-triggered process already finished"
    return stop_local(wait_sec=25.0, reason="PC active")


def set_local_precision(precision: str) -> dict[str, Any]:
    prec = precision.strip().lower()
    if prec not in ("nvfp4", "mxfp8", "bf16"):
        raise ValueError(f"Unsupported precision '{precision}'; choose nvfp4, mxfp8, or bf16")
    msg = f"Local precision set to {prec.upper()}"
    return update_state(local_precision=prec, last_message=msg, last_error="")


def set_idle_auto(enabled: bool | None = None, minutes: int | None = None, toggle: bool = False) -> dict[str, Any]:
    st = load_state()
    cur_en = bool(st.get("idle_auto_enabled"))
    if toggle:
        new_en = not cur_en
    elif enabled is not None:
        new_en = bool(enabled)
    else:
        new_en = cur_en
    new_min = int(st.get("idle_timeout_min", 10)) if minutes is None else max(1, min(120, int(minutes)))
    msg = f"Auto-idle {'ON' if new_en else 'OFF'} ({new_min}m)"
    return update_state(idle_auto_enabled=new_en, idle_timeout_min=new_min, last_message=msg)


def start_prepare_local_data(train_mb: int = 56000, sft_convs: int = 150000) -> tuple[bool, str]:
    st = load_state()
    root = Path(st.get("project_root") or PROJECT_ROOT)
    if _pid_matches(st.get("prep_pid"), "prepare_coder_data.py"):
        return False, "Local data preparation is already running"

    cmd = _uv_python(root) + [
        str(root / "scripts" / "prepare_coder_data.py"),
        "--pretrain-dir", str(root / st["data_dir"]),
        "--sft-dir", str(root / st["sft_dir"]),
        "--train-mb", str(train_mb),
        "--sft-convs", str(sft_convs),
        "--max-sft-bytes", str(int(st["seq_len"])),
    ]
    _ensure_state_dir()
    log_f = PREP_LOG.open("a")
    log_f.write(f"\n=== [{time.strftime('%Y-%m-%d %H:%M:%S')}] PREPARE LOCAL CODER DATA ({train_mb} MB) ===\n")
    log_f.flush()
    proc = subprocess.Popen(
        cmd,
        cwd=str(root),
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    log_f.close()
    msg = f"Preparing {train_mb/1000:.0f} GB coding corpus + SFT in background"
    update_state(prep_pid=proc.pid, last_message=msg, last_error="")
    return True, msg


def _log_handoff(line: str) -> None:
    _ensure_state_dir()
    with HANDOFF_LOG.open("a") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] {line}\n")


def _run_cmd(cmd: list[str], timeout: float = 300.0, stdin_text: str | None = None) -> tuple[int, str]:
    p = subprocess.run(
        cmd,
        input=stdin_text,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout,
    )
    return p.returncode, (p.stdout or "").strip()


def _colab_exec(colab: str, sess: str, code: str, timeout: float = 120.0) -> tuple[int, str]:
    exec_to = "0" if timeout > 180 else str(int(timeout))
    return _run_cmd([colab, "exec", "-s", sess, "--timeout", exec_to], timeout=timeout, stdin_text=code)


def _open_url_browser(url: str) -> None:
    opener = shutil.which("xdg-open")
    if not opener:
        return
    try:
        subprocess.Popen([opener, url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    except Exception:
        pass


def _drive_run_path(st: dict[str, Any]) -> str:
    return f"{st.get('drive_remote', 'gdrive')}:{st.get('drive_root', 'byte-hnet-c4')}/runs/pretrain_565m"


def _drive_data_path(st: dict[str, Any]) -> str:
    return f"{st.get('drive_remote', 'gdrive')}:{st.get('drive_root', 'byte-hnet-c4')}/data"


def _rclone_push_checkpoints(st: dict[str, Any], root: Path) -> bool:
    """Zero-CU-waste resumable upload of latest.pt/best.pt/metrics.jsonl to Google Drive."""
    rc_bin = _rclone_bin()
    if not rc_bin or not _drive_remote_configured(st.get("drive_remote", "gdrive")):
        return False
    local_out = root / st["out_dir"]
    files = [f for f in ("latest.pt", "best.pt", "metrics.jsonl", "config.json") if (local_out / f).exists()]
    if not files:
        _log_handoff("No local checkpoints to push to Drive yet.")
        return True
    dest = _drive_run_path(st)
    for fname in files:
        src = local_out / fname
        size_mb = src.stat().st_size / 1e6
        update_state(busy_action=f"Drive push: {fname} ({size_mb:.0f} MB, 0 CU)...")
        _log_handoff(f"rclone copyto {fname} ({size_mb:.1f} MB) -> {dest}/{fname}")
        rc, out = _run_cmd(
            [
                rc_bin, "copyto", str(src), f"{dest}/{fname}",
                "--drive-chunk-size", "64M",
                "--retries", "5",
                "--low-level-retries", "10",
            ],
            timeout=3600.0,
        )
        if rc != 0:
            raise RuntimeError(f"rclone push {fname} failed: {out[-200:]}")
    update_state(drive_last_sync=time.time())
    _log_handoff("Drive checkpoint push complete (0 CUs burned).")
    return True


def _rclone_pull_checkpoints(st: dict[str, Any], root: Path) -> bool:
    """Zero-CU-waste resumable download of latest.pt/best.pt/metrics.jsonl from Google Drive."""
    rc_bin = _rclone_bin()
    if not rc_bin or not _drive_remote_configured(st.get("drive_remote", "gdrive")):
        return False
    local_out = root / st["out_dir"]
    local_out.mkdir(parents=True, exist_ok=True)
    src_base = _drive_run_path(st)
    pulled_any = False
    for fname in ("latest.pt", "best.pt", "metrics.jsonl", "config.json"):
        update_state(busy_action=f"Drive pull: {fname} (0 CU)...")
        rc, out = _run_cmd(
            [
                rc_bin, "copyto", f"{src_base}/{fname}", str(local_out / fname),
                "--retries", "4",
            ],
            timeout=3600.0,
        )
        if rc == 0:
            pulled_any = True
            _log_handoff(f"Pulled {fname} from Drive -> {local_out / fname}")
        else:
            _log_handoff(f"Skipped {fname} on Drive (not present or error: {out[-100:]})")
    if pulled_any:
        update_state(drive_last_sync=time.time())
    return pulled_any


def _poll_drive_metrics(st: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Read Drive metrics.jsonl (<1s, 0 CUs) to live-track browser Colab H100 runs in TUI/bar."""
    rc_bin = _rclone_bin()
    if not rc_bin or not _drive_remote_configured(st.get("drive_remote", "gdrive")):
        return False, {}
    mpath = f"{_drive_run_path(st)}/metrics.jsonl"
    # Check file modification time via rclone lsjson
    rc_ls, out_ls = _run_cmd([rc_bin, "lsjson", mpath], timeout=15.0)
    if rc_ls != 0 or not out_ls.startswith("["):
        return False, {}
    try:
        items = json.loads(out_ls)
        if not items:
            return False, {}
        mod_str = str(items[0].get("ModTime") or "")
        size = int(items[0].get("Size") or 0)
    except Exception:
        return False, {}

    # Check if updated within last 15 minutes (indicating live Colab browser run)
    is_recent = False
    if mod_str:
        try:
            from datetime import datetime, timezone
            ts = datetime.fromisoformat(mod_str.replace("Z", "+00:00")).timestamp()
            is_recent = (time.time() - ts) < 900.0
        except Exception:
            pass

    cmd = [rc_bin, "cat", mpath]
    if size > 131072:
        cmd.extend(["--offset", str(size - 131072)])
    rc_cat, out_cat = _run_cmd(cmd, timeout=20.0)
    if rc_cat != 0 or not out_cat:
        return False, {}
    lines = out_cat.splitlines()
    if size > 131072 and len(lines) > 1:
        lines = lines[1:]
    parsed = _parse_metrics_lines(lines)
    return is_recent, parsed


def refresh_cloud_status() -> dict[str, Any]:
    """Query Colab CLI for CU balance + session liveness AND Google Drive for live browser-run metrics."""
    st = load_state()
    colab = shutil.which("colab")
    cu_bal = st.get("cloud_cu_balance")
    cu_rate = st.get("cloud_cu_rate")
    cloud_active = False
    cloud_source = ""
    cloud_metrics = st.get("cloud_metrics") or {}
    err_msg = ""

    if colab:
        rc_u, out_u = _run_cmd([colab, "usage"], timeout=20.0)
        if rc_u == 0:
            m_bal = re.search(r"(?:balance|available|remaining)[^\d]*([\d,]+(?:\.\d+)?)", out_u, re.I)
            if not m_bal:
                m_bal = re.search(r"([\d,]+(?:\.\d+)?)\s*(?:CU|compute units?)", out_u, re.I)
            if m_bal:
                cu_bal = float(m_bal.group(1).replace(",", ""))
            m_rate = re.search(r"([\d.]+)\s*(?:CU|units?)\s*/\s*h", out_u, re.I)
            if m_rate:
                cu_rate = float(m_rate.group(1))
            if cu_rate and cu_rate > 0.5:
                cloud_active = True
                cloud_source = "colab-browser"
        else:
            err_msg = "Colab CLI not signed in — run `colab usage` once"

        sess = st.get("colab_session", "c4-h100")
        rc_s, out_s = _run_cmd([colab, "status", "-s", sess], timeout=20.0)
        if rc_s == 0 and ("not found" not in out_s.lower()):
            cloud_active = True
            cloud_source = "colab-cli"
            probe_py = (
                "import pathlib; p = pathlib.Path('/content/byte-hnet/runs/pretrain_565m/metrics.jsonl'); "
                "print('\\n'.join(p.read_text().splitlines()[-48:]) if p.exists() else '')"
            )
            rc_m, out_m = _colab_exec(colab, sess, probe_py, timeout=25.0)
            if rc_m == 0 and out_m:
                parsed = _parse_metrics_lines(out_m.splitlines())
                if parsed.get("step", 0) > 0:
                    cloud_metrics = parsed

    # Also poll Google Drive metrics.jsonl (0 CUs! Works with browser Colab H100 runs!)
    drive_recent, drive_m = _poll_drive_metrics(st)
    if drive_m.get("step", 0) >= int(cloud_metrics.get("step", 0)):
        cloud_metrics = drive_m
    if drive_recent and not _pid_matches(st.get("local_pid"), "train_pretrain.py"):
        cloud_active = True
        cloud_source = cloud_source or "drive-live"

    src_lbl = f"ACTIVE ({cloud_source})" if cloud_active else "stopped"
    return update_state(
        cloud_active=cloud_active,
        cloud_source=cloud_source,
        cloud_cu_balance=cu_bal,
        cloud_cu_rate=cu_rate,
        cloud_metrics=cloud_metrics,
        cloud_last_checked=time.time(),
        last_message=f"Cloud refreshed: {src_lbl}" + (f" · {cu_bal:.0f} CUs" if cu_bal is not None else ""),
        last_error=err_msg,
    )


def spawn_handoff_worker(action: str, extra_args: list[str] | None = None) -> tuple[bool, str]:
    st = load_state()
    if _pid_matches(st.get("handoff_pid"), "hnet_ctl.py"):
        return False, f"Handoff already in progress: {st.get('busy_action')}"
    root = Path(st.get("project_root") or PROJECT_ROOT)
    cmd = ["python3", str(root / "scripts" / "hnet_ctl.py"), "_worker", action] + (extra_args or [])
    _ensure_state_dir()
    proc = subprocess.Popen(
        cmd,
        cwd=str(root),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    update_state(handoff_pid=proc.pid, busy_action=action, last_message=f"Started {action}...", last_error="")
    return True, f"Started {action}"


def run_worker_drive_push(include_data: bool = False) -> None:
    st = load_state()
    root = Path(st.get("project_root") or PROJECT_ROOT)
    try:
        _log_handoff(f"=== DRIVE PUSH (0 CU, include_data={include_data}) ===")
        if not _drive_remote_configured(st.get("drive_remote", "gdrive")):
            raise RuntimeError("Drive not linked — run `hnet-ctl drive-auth` once in a terminal")
        if _pid_matches(st.get("local_pid"), "train_pretrain.py"):
            update_state(busy_action="Stopping local 5090...")
            stop_local(wait_sec=35.0, reason="pushing to Drive")
        _rclone_push_checkpoints(st, root)
        if include_data:
            rc_bin = _rclone_bin()
            assert rc_bin is not None
            for sub in (st["data_dir"], st["sft_dir"]):
                src = root / sub
                if src.exists():
                    update_state(busy_action=f"Drive push: {src.name} (0 CU)...")
                    _log_handoff(f"rclone copy {src} -> {_drive_data_path(st)}/{src.name}")
                    rc, out = _run_cmd(
                        [rc_bin, "copy", str(src), f"{_drive_data_path(st)}/{src.name}", "--transfers", "4", "--drive-chunk-size", "64M"],
                        timeout=7200.0,
                    )
                    if rc != 0:
                        raise RuntimeError(f"Drive data push failed: {out[-200:]}")
        msg = "Synced checkpoint to Google Drive (0 CUs burned!)"
        update_state(busy_action="", handoff_pid=None, last_message=msg, last_error="")
        _notify("byte-hnet Drive Sync", msg)
    except Exception as exc:
        err = str(exc)
        _log_handoff(f"ERROR: {err}")
        update_state(busy_action="", handoff_pid=None, last_error=err)
        _notify("byte-hnet Drive Error", err[:140])


def run_worker_switch_to_cloud(gpu: str | None = None) -> None:
    """Zero-CU-waste Local -> Cloud handoff:
    1. Gracefully stops local RTX 5090 & saves latest.pt.
    2. Uploads latest.pt to Google Drive FIRST while H100 is OFF (0 CUs burned!).
    3. Attempts Colab CLI H100 launch (40s cap); if Google's CLI 503 gateway bug triggers,
       opens the Colab H100 notebook directly in your browser ready for 1-click resume!
    """
    st = load_state()
    root = Path(st.get("project_root") or PROJECT_ROOT)
    colab = shutil.which("colab")
    sess = st.get("colab_session", "c4-h100")
    target_gpu = gpu or st.get("colab_gpu", "H100")
    drive_ok = _drive_remote_configured(st.get("drive_remote", "gdrive"))

    try:
        _log_handoff(f"=== SWITCH TO CLOUD ({target_gpu}, drive_sync={drive_ok}) ===")
        # 1. Gracefully stop local training if active
        if _pid_matches(st.get("local_pid"), "train_pretrain.py"):
            update_state(busy_action="Stopping local 5090...")
            _log_handoff("Stopping local RTX 5090 training cleanly...")
            stop_local(wait_sec=35.0, reason="switching to cloud")

        # 2. Push checkpoint to Google Drive BEFORE spinning up any paid GPU (0 CUs burned!)
        if drive_ok:
            _rclone_push_checkpoints(st, root)

        # 3. Try Colab CLI H100 provisioning (capped at 45s so Google's 30s 503 bug never stalls)
        cli_ready = False
        if colab:
            rc_st, _ = _run_cmd([colab, "status", "-s", sess], timeout=15.0)
            if rc_st == 0:
                cli_ready = True
            else:
                update_state(busy_action=f"Allocating Colab {target_gpu}...")
                _log_handoff(f"Trying colab new -s {sess} --gpu {target_gpu} (45s cap)...")
                try:
                    rc_new, out_new = _run_cmd([colab, "new", "-s", sess, "--gpu", target_gpu], timeout=45.0)
                    _log_handoff(out_new[-300:])
                    cli_ready = rc_new == 0
                except subprocess.TimeoutExpired:
                    _log_handoff("Colab CLI hit upstream 30s 503 gateway timeout -> falling back to browser notebook.")
                    cli_ready = False

        if not cli_ready:
            url = st.get("colab_notebook_url") or "https://colab.research.google.com"
            _open_url_browser(url)
            if drive_ok:
                msg = "Checkpoint synced to Drive (0 CUs)! Opened Colab notebook — click Run on Cell 4."
            else:
                msg = "Colab CLI 503 -> Opened notebook. Run `hnet-ctl drive-auth` once for 0-CU Drive sync."
            update_state(busy_action="", handoff_pid=None, last_message=msg, last_error="")
            _notify("byte-hnet → Colab H100", msg)
            return

        # 4. Headless CLI path (when Google's /tun/m/assign succeeds)
        update_state(busy_action="Setting up repo on Colab...")
        setup_py = (
            "import os, subprocess, pathlib\n"
            "repo = pathlib.Path('/content/byte-hnet')\n"
            "if not repo.exists():\n"
            "    subprocess.run(['git', 'clone', 'https://github.com/satellitedown/byte-hnet.git', str(repo)], check=True)\n"
            "else:\n"
            "    subprocess.run(['git', '-C', str(repo), 'pull', '--ff-only'], check=True)\n"
            "subprocess.run(['pip', 'install', '-q', 'einops', 'datasets', 'huggingface-hub', 'pyarrow', 'safetensors', 'tqdm'], check=True)\n"
            "subprocess.run(['pip', 'install', '-q', '-e', str(repo), '--no-deps'], check=True)\n"
            "pathlib.Path('/content/byte-hnet/runs/pretrain_565m').mkdir(parents=True, exist_ok=True)\n"
            "print('REMOTE_SETUP_OK')\n"
        )
        rc_set, out_set = _colab_exec(colab, sess, setup_py, timeout=300.0)
        _log_handoff(out_set[-500:])
        if rc_set != 0:
            raise RuntimeError(f"Remote setup failed: {out_set[-200:]}")

        # Upload checkpoint directly only if Drive wasn't already used
        local_ckpt = root / st["out_dir"] / "latest.pt"
        if not drive_ok and local_ckpt.exists():
            update_state(busy_action="Uploading latest.pt to Colab...")
            rc_up, out_up = _run_cmd(
                [colab, "upload", "-s", sess, str(local_ckpt), "/content/byte-hnet/runs/pretrain_565m/latest.pt"],
                timeout=1800.0,
            )
            if rc_up != 0:
                raise RuntimeError(f"Checkpoint upload failed: {out_up[-200:]}")

        update_state(busy_action=f"Launching {target_gpu} training...")
        bs = int(st["cloud_batch_size"])
        ga = int(st["cloud_grad_accum"])
        max_steps = int(st["max_steps"])
        seq_len = int(st["seq_len"])
        launch_py = f"""
import os, pathlib, subprocess
os.chdir('/content/byte-hnet')
data_dir = pathlib.Path('/content/data_coder/pretrain_coder')
drive_data = pathlib.Path('/content/drive/MyDrive/byte-hnet-c4/data/pretrain_coder')
if not (data_dir / 'val_000.bin').exists():
    if (drive_data / 'val_000.bin').exists():
        data_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['rsync', '-ah', str(drive_data.parent) + '/', str(data_dir.parent) + '/'], check=True)
    else:
        subprocess.run(['python', 'scripts/prepare_coder_data.py', '--pretrain-dir', str(data_dir), '--skip-sft', '--train-mb', '56000'], check=True)
out_dir = pathlib.Path('/content/drive/MyDrive/byte-hnet-c4/runs/pretrain_565m') if pathlib.Path('/content/drive/MyDrive').exists() else pathlib.Path('/content/byte-hnet/runs/pretrain_565m')
out_dir.mkdir(parents=True, exist_ok=True)
cmd = [
    'python', 'scripts/train_pretrain.py',
    '--config', '{st["config"]}',
    '--data-dir', str(data_dir),
    '--out-dir', str(out_dir),
    '--max-steps', '{max_steps}',
    '--session-minutes', '1410',
    '--batch-size', '{bs}',
    '--seq-len', '{seq_len}',
    '--grad-accum', '{ga}',
    '--muon-lr', '{st["muon_lr"]}',
    '--adam-lr', '{st["adam_lr"]}',
    '--ns-steps', '4',
    '--fp32-master',
    '--cooldown-schedule', 'sqrt',
    '--warmup-frac', '0.03',
    '--cooldown-frac', '0.25',
    '--min-lr-frac', '0.0',
    '--eval-interval-sec', '300',
    '--ckpt-interval-sec', '1800',
    '--probe-mode', 'code',
]
ckpt = out_dir / 'latest.pt'
if ckpt.exists():
    cmd.extend(['--resume', str(ckpt)])
env = os.environ.copy()
env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
env['PYTHONUNBUFFERED'] = '1'
logf = open('/content/hnet_train.log', 'a')
p = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
pathlib.Path('/content/hnet_train.pid').write_text(str(p.pid))
print('CLOUD_TRAIN_PID=' + str(p.pid))
"""
        rc_l, out_l = _colab_exec(colab, sess, launch_py, timeout=3600.0)
        _log_handoff(out_l[-500:])
        if rc_l != 0:
            raise RuntimeError(f"Cloud launch failed: {out_l[-200:]}")

        msg = f"Cloud {target_gpu} training live (session={sess})"
        update_state(
            cloud_active=True,
            cloud_source="colab-cli",
            colab_gpu=target_gpu,
            busy_action="",
            handoff_pid=None,
            last_message=msg,
            last_error="",
        )
        _notify("byte-hnet Cloud", msg)
    except Exception as exc:
        err = str(exc)
        _log_handoff(f"ERROR: {err}")
        update_state(busy_action="", handoff_pid=None, last_error=err)
        _notify("byte-hnet Cloud Error", err[:140])


def run_worker_pull_cloud(start_local_after: bool = False) -> None:
    """Zero-CU-waste Cloud -> Local pull:
    1. If a CLI Colab VM is active, gracefully saves remote latest.pt and stops the VM FIRST.
    2. Pulls latest.pt/best.pt/metrics.jsonl from Google Drive (0 CUs!) if configured,
       or directly from the CLI VM if Drive isn't linked.
    3. Optionally resumes local RTX 5090 immediately at that exact step!
    """
    st = load_state()
    root = Path(st.get("project_root") or PROJECT_ROOT)
    colab = shutil.which("colab")
    sess = st.get("colab_session", "c4-h100")
    drive_ok = _drive_remote_configured(st.get("drive_remote", "gdrive"))

    try:
        _log_handoff(f"=== PULL CLOUD -> LOCAL (drive={drive_ok}, start_local={start_local_after}) ===")
        cli_alive = False
        if colab:
            rc_st, _ = _run_cmd([colab, "status", "-s", sess], timeout=15.0)
            cli_alive = rc_st == 0

        if cli_alive and colab:
            update_state(busy_action="Saving remote checkpoint...")
            stop_py = (
                "import os, signal, time, pathlib\n"
                "pf = pathlib.Path('/content/hnet_train.pid')\n"
                "if pf.exists():\n"
                "    pid = int(pf.read_text().strip())\n"
                "    try:\n"
                "        os.kill(pid, signal.SIGTERM)\n"
                "        for _ in range(90):\n"
                "            if not pathlib.Path(f'/proc/{pid}').exists(): break\n"
                "            time.sleep(0.5)\n"
                "    except ProcessLookupError: pass\n"
                "print('REMOTE_STOPPED')\n"
            )
            rc_sp, out_sp = _colab_exec(colab, sess, stop_py, timeout=90.0)
            _log_handoff(out_sp[-300:])

            if not drive_ok:
                local_out = root / st["out_dir"]
                local_out.mkdir(parents=True, exist_ok=True)
                for fname in ("latest.pt", "best.pt", "metrics.jsonl"):
                    update_state(busy_action=f"Downloading {fname}...")
                    rc_dl, out_dl = _run_cmd(
                        [colab, "download", "-s", sess, f"/content/byte-hnet/runs/pretrain_565m/{fname}", str(local_out / fname)],
                        timeout=1800.0,
                    )
                    _log_handoff(f"download {fname}: rc={rc_dl} {out_dl[-120:]}")

            update_state(busy_action="Stopping Colab VM...")
            rc_kill, out_kill = _run_cmd([colab, "stop", "-s", sess], timeout=60.0)
            _log_handoff(f"colab stop: rc={rc_kill} {out_kill}")

        if drive_ok:
            pulled = _rclone_pull_checkpoints(st, root)
            if not pulled and not cli_alive:
                raise RuntimeError("No checkpoint found on Google Drive yet (`gdrive:byte-hnet-c4/runs/pretrain_565m`)")
        elif not cli_alive:
            raise RuntimeError("No active CLI Colab session and Drive not linked — run `hnet-ctl drive-auth` once")

        update_state(
            cloud_active=False,
            cloud_source="",
            busy_action="",
            handoff_pid=None,
            last_message="Pulled latest.pt from Drive (0 CUs!) & ready locally",
            last_error="",
        )
        _notify("byte-hnet", "Pulled checkpoint (0 CUs) & ready locally")

        if start_local_after:
            start_local(idle_triggered=False)
    except Exception as exc:
        err = str(exc)
        _log_handoff(f"ERROR: {err}")
        update_state(busy_action="", handoff_pid=None, last_error=err)
        _notify("byte-hnet Pull Error", err[:140])
