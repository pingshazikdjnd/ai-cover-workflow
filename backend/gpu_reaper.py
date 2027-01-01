from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

from backend import config as cfg_mod

_STATE_LOCK = threading.Lock()
_MAX_REAPER_LOG_BYTES = 1024 * 1024


def read_gpu_state() -> dict[str, Any]:
    """Reads persistent Colab GPU state ledger from GPU_STATE_PATH safely."""
    path = cfg_mod.GPU_STATE_PATH
    with _STATE_LOCK:
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}


def write_gpu_state(
    *,
    gpu_active: Optional[bool] = None,
    session_name: Optional[str] = None,
    reaper_started_ts: Optional[float] = None,
    clear_reaper: bool = False,
    observed_gpu_rates: Optional[dict[str, float]] = None,
) -> dict[str, Any]:
    """Atomically merges updates into GPU_STATE_PATH without touching .tmp_uploads."""
    path = cfg_mod.GPU_STATE_PATH
    with _STATE_LOCK:
        cur: dict[str, Any] = {}
        if path.exists():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    cur = loaded
            except Exception:
                cur = {}

        if gpu_active is not None:
            cur["gpu_active"] = bool(gpu_active)
        elif "gpu_active" not in cur:
            cur["gpu_active"] = False

        if session_name is not None:
            cur["session_name"] = str(session_name).strip() or "ai-cover"
        elif "session_name" not in cur:
            cur["session_name"] = "ai-cover"

        cur["updated_at"] = time.time()

        if clear_reaper:
            cur["reaper_started_ts"] = 0.0
        elif reaper_started_ts is not None:
            cur["reaper_started_ts"] = float(reaper_started_ts)
        elif "reaper_started_ts" not in cur:
            cur["reaper_started_ts"] = 0.0

        if observed_gpu_rates is not None:
            existing_rates = cur.get("observed_gpu_rates")
            merged_rates: dict[str, float] = {}
            if isinstance(existing_rates, dict):
                for k, v in existing_rates.items():
                    if isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
                        merged_rates[k.strip().upper()] = float(v)
            for k, v in observed_gpu_rates.items():
                if isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
                    clean_k = k.strip().upper()
                    if clean_k and clean_k != "CPU":
                        merged_rates[clean_k] = float(v)
            cur["observed_gpu_rates"] = merged_rates

        tmp_path = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path.write_text(json.dumps(cur, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp_path, path)
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass
        return cur


def _append_reaper_log(message: str) -> None:
    log_path = cfg_mod.GPU_REAPER_LOG_PATH
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if log_path.exists() and log_path.stat().st_size > _MAX_REAPER_LOG_BYTES:
            log_path.write_text("", encoding="utf-8")
        with log_path.open("a", encoding="utf-8", errors="replace") as fp:
            fp.write(f"[{ts}] {message.rstrip()}\n")
    except Exception:
        pass


def spawn_detached_gpu_reaper(session_name: Optional[str] = None) -> Optional[subprocess.Popen[Any]]:
    """Spawns a console-detached short-lived reaper process to run `colab stop` safely."""
    clean_session = (session_name or "").strip()
    if not clean_session:
        try:
            clean_session = cfg_mod.load_config().session_name
        except Exception:
            clean_session = "ai-cover"
    clean_session = clean_session or "ai-cover"

    write_gpu_state(
        gpu_active=True,
        session_name=clean_session,
        reaper_started_ts=time.time(),
    )

    log_path = cfg_mod.GPU_REAPER_LOG_PATH
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if log_path.exists() and log_path.stat().st_size > _MAX_REAPER_LOG_BYTES:
        try:
            log_path.write_text("", encoding="utf-8")
        except Exception:
            pass

    if cfg_mod.is_frozen():
        cmd = [sys.executable, "--gpu-reaper", "--session", clean_session]
    else:
        cmd = [sys.executable, "-m", "backend.gpu_reaper", "--session", clean_session]
    kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "close_fds": True,
        "cwd": str(cfg_mod.PROJECT_ROOT),
    }
    if os.name == "nt":
        kwargs["creationflags"] = (
            getattr(subprocess, "CREATE_NO_WINDOW", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        )
    else:
        kwargs["start_new_session"] = True

    log_fp = None
    try:
        log_fp = log_path.open("a", encoding="utf-8", errors="replace")
        log_fp.write(
            f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
            f"Spawning detached GPU reaper for session={clean_session}\n"
        )
        log_fp.flush()
        kwargs["stdout"] = log_fp
        kwargs["stderr"] = subprocess.STDOUT
        return subprocess.Popen(cmd, **kwargs)
    except Exception as exc:
        _append_reaper_log(f"Failed to spawn detached GPU reaper: {exc}")
        write_gpu_state(clear_reaper=True)
        return None
    finally:
        if log_fp is not None:
            try:
                log_fp.close()
            except Exception:
                pass


def run_reaper(session_name: Optional[str] = None, *, timeout: float = 30.0) -> int:
    """Runs synchronous `colab stop -s <session>` once, updates state/log, and returns exit code."""
    from backend.colab_manager import ColabManager
    from backend.jobs import LogHub

    cfg = cfg_mod.load_config()
    state = read_gpu_state()
    ledger_session = (
        str(state.get("session_name") or "").strip()
        if state.get("gpu_active")
        else ""
    )
    target_session = (
        (session_name or "").strip()
        or ledger_session
        or (cfg.session_name or "").strip()
        or "ai-cover"
    )

    mgr = ColabManager(LogHub())
    try:
        colab_cmd = mgr._resolve_colab_cmd()
        env = mgr._build_env(cfg)
    except FileNotFoundError as exc:
        _append_reaper_log(f"colab binary not found for session={target_session}: {exc}")
        write_gpu_state(gpu_active=False, session_name=target_session, clear_reaper=True)
        return 0
    except Exception as exc:
        _append_reaper_log(f"Failed to prepare colab environment for session={target_session}: {exc}")
        write_gpu_state(session_name=target_session, clear_reaper=True)
        return 1

    _append_reaper_log(f"Executing: colab stop -s {target_session}")
    try:
        res = subprocess.run(
            [*colab_cmd, "stop", "-s", target_session],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
        )
        raw_out = (res.stdout or b"").decode("utf-8", errors="replace").strip()
        low_out = raw_out.lower()
        already_gone = any(
            tok in low_out for tok in ("not found", "no active session", "does not exist")
        )
        _append_reaper_log(
            f"colab stop finished (exit={res.returncode}) for session={target_session}"
            + (f": {raw_out[-400:]}" if raw_out else "")
        )
        if res.returncode == 0 or already_gone:
            write_gpu_state(gpu_active=False, session_name=target_session, clear_reaper=True)
            return 0
        write_gpu_state(session_name=target_session, clear_reaper=True)
        return res.returncode
    except subprocess.TimeoutExpired:
        _append_reaper_log(f"colab stop timed out after {timeout:.0f}s for session={target_session}")
        write_gpu_state(session_name=target_session, clear_reaper=True)
        return 124
    except Exception as exc:
        _append_reaper_log(f"colab stop raised exception for session={target_session}: {exc}")
        write_gpu_state(session_name=target_session, clear_reaper=True)
        return 1


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Short-lived Colab GPU reaper")
    parser.add_argument("--session", default="", help="Colab session name to stop")
    args = parser.parse_args(argv)
    run_reaper(args.session or None)
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass
    os._exit(0)


if __name__ == "__main__":
    main()
