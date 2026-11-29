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
    "local_batch_size": 4,
    "local_grad_accum": 16,      # 4 * 4096 * 16 = 262,144 B/step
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
    "cloud_active": False,
    "cloud_cu_balance": None,
    "cloud_cu_rate": None,
    "cloud_last_checked": 0.0,
    "cloud_metrics": {},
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
        # Read tail efficiently (last 256 KB covers thousands of steps)
        size = metrics_file.stat().st_size
        with metrics_file.open("rb") as f:
            if size > 262_144:
                f.seek(size - 262_144)
                f.readline()  # discard partial first line
            lines = f.read().decode("utf-8", errors="ignore").splitlines()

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
                result["step"] = int(rec.get("step", result["step"]))
                result["total_bytes"] = int(rec.get("total_bytes", result["total_bytes"]))
                result["bytes_per_sec"] = float(rec.get("bytes_per_sec", result["bytes_per_sec"]))
                tb = rec.get("train_bpb")
                if tb is not None:
                    result["train_bpb"] = float(tb)
                    history.append(float(tb))
                result["total_compression"] = rec.get("total_compression", result["total_compression"])
                result["lr_factor"] = rec.get("lr_factor", result["lr_factor"])
                result["elapsed_sec"] = float(rec.get("elapsed_sec", result["elapsed_sec"]))
            elif phase == "pretrain_val":
                vb = rec.get("val_bpb")
                if vb is not None:
                    vb_f = float(vb)
                    result["val_bpb"] = vb_f
                    if best_val is None or vb_f < best_val:
                        best_val = vb_f
        result["best_val_bpb"] = best_val
        result["bpb_history"] = history[-48:]
    except Exception:
        pass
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
        "local_idle_triggered": bool(st.get("local_idle_triggered")),
        "idle_auto_enabled": bool(st.get("idle_auto_enabled")),
        "idle_timeout_min": int(st.get("idle_timeout_min", 10)),
        "prep_running": prep_running,
        "handoff_running": handoff_running,
        "busy_action": st.get("busy_action") or "",
        "colab_session": st.get("colab_session", "c4-h100"),
        "colab_gpu": st.get("colab_gpu", "H100"),
        "cloud_active": bool(st.get("cloud_active")),
        "cloud_cu_balance": st.get("cloud_cu_balance"),
        "cloud_cu_rate": st.get("cloud_cu_rate"),
        "cloud_last_checked": st.get("cloud_last_checked", 0.0),
        "colab_installed": shutil.which("colab") is not None,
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
        "--eval-interval-sec", "300",
        "--ckpt-interval-sec", "900",
        "--probe-mode", "code",
    ]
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


def refresh_cloud_status() -> dict[str, Any]:
    """Query colab CLI for CU balance, session liveness, and remote metrics."""
    st = load_state()
    colab = shutil.which("colab")
    if not colab:
        return update_state(last_error="colab CLI not installed (uv tool install google-colab-cli)")

    cu_bal = st.get("cloud_cu_balance")
    cu_rate = st.get("cloud_cu_rate")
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
    else:
        return update_state(
            cloud_last_checked=time.time(),
            last_error="Colab CLI not signed in yet — run `colab usage` once in a terminal",
        )

    sess = st.get("colab_session", "c4-h100")
    rc_s, out_s = _run_cmd([colab, "status", "-s", sess], timeout=20.0)
    cloud_active = rc_s == 0 and ("not found" not in out_s.lower())
    cloud_metrics = st.get("cloud_metrics") or {}

    if cloud_active:
        probe_py = (
            "import json, pathlib; p = pathlib.Path('/content/byte-hnet/runs/pretrain_565m/metrics.jsonl'); "
            "lines = [l for l in p.read_text().splitlines() if l.strip()] if p.exists() else []; "
            "print(lines[-1] if lines else '{}')"
        )
        rc_m, out_m = _colab_exec(colab, sess, probe_py, timeout=25.0)
        if rc_m == 0:
            for ln in reversed(out_m.splitlines()):
                ln = ln.strip()
                if ln.startswith("{") and ln.endswith("}"):
                    try:
                        rec = json.loads(ln)
                        if "step" in rec:
                            cloud_metrics = rec
                            break
                    except Exception:
                        pass

    return update_state(
        cloud_active=cloud_active,
        cloud_cu_balance=cu_bal,
        cloud_cu_rate=cu_rate,
        cloud_metrics=cloud_metrics,
        cloud_last_checked=time.time(),
        last_message=f"Colab refreshed ({'ACTIVE' if cloud_active else 'stopped'})",
        last_error="",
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


def run_worker_switch_to_cloud(gpu: str | None = None) -> None:
    st = load_state()
    root = Path(st.get("project_root") or PROJECT_ROOT)
    colab = shutil.which("colab")
    sess = st.get("colab_session", "c4-h100")
    target_gpu = gpu or st.get("colab_gpu", "H100")

    try:
        _log_handoff(f"=== SWITCH TO CLOUD ({target_gpu}, session={sess}) ===")
        if not colab:
            raise RuntimeError("colab CLI not found — run `uv tool install google-colab-cli`")

        # 1. Gracefully stop local training if active
        if _pid_matches(st.get("local_pid"), "train_pretrain.py"):
            update_state(busy_action="Stopping local 5090...")
            _log_handoff("Stopping local RTX 5090 training cleanly...")
            stop_local(wait_sec=35.0, reason="switching to cloud")

        # 2. Verify Colab auth
        update_state(busy_action="Checking Colab auth...")
        rc, out = _run_cmd([colab, "sessions"], timeout=25.0)
        if rc != 0:
            raise RuntimeError("Colab CLI not authenticated — run `colab usage` once in terminal to sign in.")

        # 3. Provision Colab GPU session if not running
        rc_st, _ = _run_cmd([colab, "status", "-s", sess], timeout=20.0)
        if rc_st != 0:
            update_state(busy_action=f"Provisioning Colab {target_gpu}...")
            _log_handoff(f"Provisioning new Colab {target_gpu} VM ({sess})...")
            rc_new, out_new = _run_cmd([colab, "new", "-s", sess, "--gpu", target_gpu], timeout=120.0)
            _log_handoff(out_new)
            if rc_new != 0 and target_gpu == "H100":
                _log_handoff("H100 unavailable; retrying with A100...")
                target_gpu = "A100"
                rc_new, out_new = _run_cmd([colab, "new", "-s", sess, "--gpu", "A100", "--high-mem"], timeout=120.0)
                _log_handoff(out_new)
            if rc_new != 0:
                raise RuntimeError(f"Failed to allocate Colab GPU: {out_new[:200]}")

        # 4. Clone/update repo + lightweight deps on remote VM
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

        # 5. Upload local latest.pt if present
        local_ckpt = root / st["out_dir"] / "latest.pt"
        if local_ckpt.exists():
            update_state(busy_action="Uploading latest.pt to Colab...")
            _log_handoff(f"Uploading {local_ckpt} ({local_ckpt.stat().st_size/1e9:.2f} GB)...")
            rc_up, out_up = _run_cmd(
                [colab, "upload", "-s", sess, str(local_ckpt), "/content/byte-hnet/runs/pretrain_565m/latest.pt"],
                timeout=1800.0,
            )
            _log_handoff(out_up[-300:])
            if rc_up != 0:
                raise RuntimeError(f"Checkpoint upload failed: {out_up[-200:]}")

        # 6. Prepare remote coding corpus if missing, then launch background training on H100/A100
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
cmd = [
    'python', 'scripts/train_pretrain.py',
    '--config', '{st["config"]}',
    '--data-dir', str(data_dir),
    '--out-dir', '/content/byte-hnet/runs/pretrain_565m',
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
ckpt = pathlib.Path('/content/byte-hnet/runs/pretrain_565m/latest.pt')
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
    st = load_state()
    root = Path(st.get("project_root") or PROJECT_ROOT)
    colab = shutil.which("colab")
    sess = st.get("colab_session", "c4-h100")

    try:
        _log_handoff(f"=== PULL FROM CLOUD & STOP VM (session={sess}, start_local={start_local_after}) ===")
        if not colab:
            raise RuntimeError("colab CLI not found")

        # 1. Gracefully signal remote train_pretrain.py so it saves latest.pt cleanly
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

        # 2. Download latest.pt, best.pt, metrics.jsonl
        local_out = root / st["out_dir"]
        local_out.mkdir(parents=True, exist_ok=True)
        for fname in ("latest.pt", "best.pt", "metrics.jsonl"):
            update_state(busy_action=f"Downloading {fname}...")
            rc_dl, out_dl = _run_cmd(
                [colab, "download", "-s", sess, f"/content/byte-hnet/runs/pretrain_565m/{fname}", str(local_out / fname)],
                timeout=1800.0,
            )
            _log_handoff(f"download {fname}: rc={rc_dl} {out_dl[-120:]}")

        # 3. Stop Colab VM immediately so zero idle CUs burn!
        update_state(busy_action="Stopping Colab VM...")
        rc_kill, out_kill = _run_cmd([colab, "stop", "-s", sess], timeout=60.0)
        _log_handoff(f"colab stop: rc={rc_kill} {out_kill}")

        update_state(
            cloud_active=False,
            busy_action="",
            handoff_pid=None,
            last_message="Downloaded checkpoint & stopped Colab VM",
            last_error="",
        )
        _notify("byte-hnet", "Downloaded cloud checkpoint & stopped Colab VM")

        if start_local_after:
            start_local(idle_triggered=False)
    except Exception as exc:
        err = str(exc)
        _log_handoff(f"ERROR: {err}")
        update_state(busy_action="", handoff_pid=None, last_error=err)
        _notify("byte-hnet Pull Error", err[:140])
