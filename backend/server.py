from __future__ import annotations

import asyncio
from collections import Counter
import inspect
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
import zipfile
import zlib
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal, Optional

try:
    import anyio
except ImportError:  # pragma: no cover
    anyio = None  # type: ignore[assignment]

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError
from starlette.datastructures import Headers

from backend.colab_manager import ColabManager, _redact_sensitive_text
from backend.drive_manager import AUDIO_EXTS, DriveManager, parse_drive_folder_id, parse_drive_folder_ref, validate_local_target_dir
from backend.gpu_reaper import read_gpu_state, spawn_detached_gpu_reaper
from backend.hf_manager import EPOCH_RE, inspect_hf_repo, normalize_hf_repo_identity, parse_hf_url, suggest_hf_repo_name
from backend.config import (
    AppConfig,
    COLAB_SCRIPTS_DIR,
    DOWNLOADS_DIR,
    FRONTEND_DIR,
    HFModelRepoItem,
    MAX_HF_MODEL_REPOS,
    UPLOAD_TMP_DIR,
    auto_fill_hf_repo_name,
    consume_config_warning,
    load_config,
    save_config,
    update_download_dir,
    validate_uvr_stem_tag,
)
from backend.jobs import JobState, LogHub
from backend.proc_utils import kill_pid_tree_sync, kill_proc_tree_async

def _disable_windows_quick_edit() -> None:
    """Prevents accidental clicks in cmd.exe from pausing stdout and freezing uvicorn."""
    if os.name != "nt":
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        STD_INPUT_HANDLE = -10
        ENABLE_QUICK_EDIT_MODE = 0x0040
        ENABLE_EXTENDED_FLAGS = 0x0080
        h_in = kernel32.GetStdHandle(STD_INPUT_HANDLE)
        if not h_in or h_in == -1:
            return
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(h_in, ctypes.byref(mode)):
            new_mode = (mode.value & ~ENABLE_QUICK_EDIT_MODE) | ENABLE_EXTENDED_FLAGS
            kernel32.SetConsoleMode(h_in, new_mode)
    except Exception:
        pass


def _cleanup_upload_tmp_dir() -> None:
    if not UPLOAD_TMP_DIR.exists():
        return
    for p in UPLOAD_TMP_DIR.iterdir():
        try:
            if p.is_file() or p.is_symlink():
                p.unlink(missing_ok=True)
            elif p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
        except Exception:
            pass


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _cancel_in_progress, _cancel_done_event, _session_stop_in_progress, _grouping_in_progress, _pick_folder_proc
    global _shutdown_triggered, _last_activity_ts, _no_client_idle_since, _idle_warning_stage, _idle_reaper_task
    _disable_windows_quick_edit()
    _register_windows_console_handler()
    hub.reset_shutdown()
    _cancel_in_progress = False
    _cancel_done_event = None
    _session_stop_in_progress = False
    _grouping_in_progress = False
    _pick_folder_proc = None
    _shutdown_triggered = False
    _last_activity_ts = time.monotonic()
    _no_client_idle_since = None
    _idle_warning_stage = 0
    _active_drive_read_tasks.clear()
    loop = asyncio.get_running_loop()
    saved_signal_handlers: dict[int, Any] = {}
    if threading.current_thread() is threading.main_thread():
        for sig_name in ("SIGINT", "SIGTERM"):
            sig = getattr(signal, sig_name, None)
            if sig is None:
                continue
            try:
                prev_handler = signal.getsignal(sig)
                saved_signal_handlers[sig] = prev_handler

                def _make_sig_handler(orig_handler: Any):
                    def _handler(signum: int, frame: Any) -> Any:
                        try:
                            if not loop.is_closed():
                                loop.call_soon_threadsafe(hub.close)
                        except Exception:
                            pass
                        if callable(orig_handler):
                            return orig_handler(signum, frame)
                        if orig_handler == signal.SIG_DFL and signum == signal.SIGINT:
                            raise KeyboardInterrupt()
                        return None

                    return _handler

                signal.signal(sig, _make_sig_handler(prev_handler))
            except (ValueError, OSError):
                pass
    load_config()
    cfg_warn = consume_config_warning()
    if cfg_warn:
        hub.log(cfg_warn, level="error")
    # Clean leftover temp uploads from any previous abrupt shutdown
    _cleanup_upload_tmp_dir()
    _idle_reaper_task = asyncio.create_task(_idle_reaper_loop())
    if os.environ.get("AI_COVER_OPEN_BROWSER") == "1":
        url = os.environ.get("AI_COVER_URL", "http://127.0.0.1:8765")

        async def _open_browser_soon() -> None:
            await asyncio.sleep(0.35)
            try:
                if os.name == "nt":
                    os.startfile(url)
                else:
                    webbrowser.open(url)
            except Exception:
                pass

        asyncio.create_task(_open_browser_soon())
    try:
        yield
    finally:
        hub.close()
        if threading.current_thread() is threading.main_thread():
            for sig, prev_handler in saved_signal_handlers.items():
                try:
                    signal.signal(sig, prev_handler)
                except (ValueError, OSError):
                    pass
        if _idle_reaper_task is not None and not _idle_reaper_task.done():
            _idle_reaper_task.cancel()
            try:
                await asyncio.wait_for(_idle_reaper_task, timeout=1.0)
            except (asyncio.CancelledError, Exception):
                pass
        _idle_reaper_task = None
        try:
            await asyncio.gather(
                colab.cancel_active(),
                gdrive.cancel_active(),
                return_exceptions=True,
            )
        except Exception:
            pass
        for bg_task in (
            getattr(colab, "_bg_status_task", None),
            getattr(gdrive, "_bg_status_task", None),
            getattr(colab, "_auth_reader_task", None),
            getattr(gdrive, "_auth_reader_task", None),
        ):
            if bg_task is not None and not bg_task.done():
                bg_task.cancel()
        active_task = hub._active_task
        if active_task is not None and not active_task.done():
            active_task.cancel()
            try:
                await asyncio.wait_for(active_task, timeout=2.0)
            except Exception:
                pass
        _cancel_in_progress = False
        if _cancel_done_event is not None:
            _cancel_done_event.set()
            _cancel_done_event = None
        if _pick_folder_proc is not None:
            try:
                await kill_proc_tree_async(_pick_folder_proc, hub=hub)
            except Exception:
                pass
            _pick_folder_proc = None
        _session_stop_in_progress = False
        _grouping_in_progress = False
        _cleanup_upload_tmp_dir()
        _emergency_shutdown_sync("lifespan_exit")


_LOCAL_HOST_RE = re.compile(r"^(127\.0\.0\.1|localhost)(:\d+)?\Z", re.IGNORECASE)
_LOCAL_ORIGIN_RE = re.compile(r"^https?://(127\.0\.0\.1|localhost)(:\d+)?\Z", re.IGNORECASE)


class LocalOriginGuardMiddleware:
    """Pure ASGI middleware guarding Host/Origin/CSRF without wrapping receive() or breaking is_disconnected()."""

    def __init__(self, asgi_app: Any) -> None:
        self.app = asgi_app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        host = (headers.get("host") or "").strip()
        if not _LOCAL_HOST_RE.fullmatch(host):
            resp = JSONResponse(status_code=403, content={"detail": "Forbidden host header"})
            await resp(scope, receive, send)
            return

        method = str(scope.get("method") or "GET").upper()
        if method not in ("GET", "HEAD", "OPTIONS"):
            if "origin" in headers:
                origin = (headers.get("origin") or "").strip()
                if not _LOCAL_ORIGIN_RE.fullmatch(origin):
                    resp = JSONResponse(status_code=403, content={"detail": "Forbidden origin header"})
                    await resp(scope, receive, send)
                    return
            if (headers.get("x-requested-with") or "").strip() != "ai-cover-console":
                resp = JSONResponse(
                    status_code=403,
                    content={"detail": "Missing or invalid X-Requested-With header"},
                )
                await resp(scope, receive, send)
                return

        await self.app(scope, receive, send)


app = FastAPI(title="AI Cover Workflow Console", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$",
    allow_methods=["GET", "POST", "PUT", "OPTIONS"],
    allow_headers=["*"],
)
app.add_middleware(LocalOriginGuardMiddleware)

hub = LogHub()
colab = ColabManager(hub)
gdrive = DriveManager(hub)
_pick_folder_lock = asyncio.Lock()
_pick_folder_proc: Optional[asyncio.subprocess.Process] = None
_job_lock = asyncio.Lock()
_cancel_in_progress: bool = False
_cancel_done_event: Optional[asyncio.Event] = None
_session_stop_in_progress: bool = False
_grouping_in_progress: bool = False
_shutdown_lock = threading.Lock()
_shutdown_triggered: bool = False
_console_ctrl_handler_ref: Any = None
_console_handler_registered: bool = False
_last_activity_ts: float = time.monotonic()
_no_client_idle_since: Optional[float] = None
_idle_warning_stage: int = 0
_idle_reaper_task: Optional[asyncio.Task[Any]] = None
_last_mismatch_log_pair: Optional[tuple[int, str, str]] = None
_active_drive_read_tasks: dict[str, tuple[asyncio.Task[Any], list[bool], asyncio.Event]] = {}


def touch_activity() -> None:
    """Resets the GPU idle countdown timer and dismisses active idle warnings."""
    global _last_activity_ts, _no_client_idle_since, _idle_warning_stage
    _last_activity_ts = time.monotonic()
    _no_client_idle_since = None
    if _idle_warning_stage != 0:
        _idle_warning_stage = 0
        hub.emit_event("gpu_idle_cleared", {})


def _emergency_shutdown_sync(reason: str = "shutdown") -> None:
    """Idempotently kills active local subprocess trees and stops online Colab GPU via detached reaper."""
    global _shutdown_triggered
    with _shutdown_lock:
        if _shutdown_triggered:
            return
        _shutdown_triggered = True

    try:
        colab.kill_active_procs_sync()
    except Exception:
        pass
    try:
        gdrive.kill_active_procs_sync()
    except Exception:
        pass
    try:
        if _pick_folder_proc is not None and _pick_folder_proc.returncode is None:
            kill_pid_tree_sync(getattr(_pick_folder_proc, "pid", None))
    except Exception:
        pass

    try:
        state = read_gpu_state()
    except Exception:
        state = {}
    try:
        cfg = load_config()
    except Exception:
        cfg = None

    gpu_needed = bool(colab.gpu_active or state.get("gpu_active"))
    if not gpu_needed:
        return

    now = time.time()
    last_reaper_ts = float(state.get("reaper_started_ts") or 0.0)
    if last_reaper_ts > 0.0 and (now - last_reaper_ts) < 35.0:
        return

    ledger_session = (
        str(state.get("session_name") or "").strip()
        if state.get("gpu_active")
        else ""
    )
    session_name = (
        (getattr(colab, "active_session_name", None) or "").strip()
        or ledger_session
        or (cfg.session_name if cfg is not None else "")
        or "ai-cover"
    )
    proc = None
    try:
        proc = spawn_detached_gpu_reaper(session_name)
    except Exception:
        proc = None
    if proc is not None:
        try:
            proc.wait(timeout=3.0)
        except Exception:
            pass


def _register_windows_console_handler() -> None:
    """Registers a Windows SetConsoleCtrlHandler callback kept alive at module scope."""
    global _console_ctrl_handler_ref, _console_handler_registered
    if os.name != "nt" or _console_handler_registered:
        return
    try:
        import ctypes
        from ctypes import wintypes

        HANDLER_ROUTINE = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)

        def _ctrl_handler(ctrl_type: int) -> bool:
            if ctrl_type in (2, 5, 6):
                try:
                    _emergency_shutdown_sync(f"win_ctrl_{ctrl_type}")
                except Exception:
                    pass
                return False
            return False

        ref = HANDLER_ROUTINE(_ctrl_handler)
        if ctypes.windll.kernel32.SetConsoleCtrlHandler(ref, True):
            _console_ctrl_handler_ref = ref
            _console_handler_registered = True
    except Exception:
        pass


def _cfg_for_active_stop(cfg: AppConfig, *, stop_all: bool = False) -> AppConfig:
    """Uses the currently active Colab session name unless stop_all is requested."""
    active_sess = (getattr(colab, "active_session_name", None) or "").strip()
    if not stop_all and active_sess and active_sess != cfg.session_name:
        return cfg.model_copy(update={"session_name": active_sess})
    return cfg


async def _stop_idle_session_safely(cfg: AppConfig, reason: str, warn_msg: str) -> bool:
    global _session_stop_in_progress
    async with _job_lock:
        if (
            hub.active_job_id is not None
            or _cancel_in_progress
            or _session_stop_in_progress
            or _grouping_in_progress
            or colab._mount_in_progress
            or not colab.gpu_active
        ):
            return False
        _session_stop_in_progress = True
    try:
        hub.log(warn_msg, level="warn")
        await colab.stop_session(_cfg_for_active_stop(cfg))
        if colab.gpu_active:
            hub.log("释放 Colab GPU 请求返回但会话仍处于活跃状态，稍后将继续重试停机。", level="warn")
            return False
        hub.emit_event("gpu_idle_stopped", {"reason": reason})
        return True
    except Exception as exc:
        hub.log(f"自动释放 Colab GPU 遇到异常（稍后重试）：{exc}", level="warn")
        return False
    finally:
        async with _job_lock:
            _session_stop_in_progress = False


async def _idle_reaper_tick(now: Optional[float] = None) -> None:
    global _last_activity_ts, _no_client_idle_since, _idle_warning_stage
    now_ts = time.monotonic() if now is None else now
    is_busy = (
        hub.active_job_id is not None
        or _cancel_in_progress
        or _session_stop_in_progress
        or _grouping_in_progress
        or colab._mount_in_progress
    )
    if is_busy or not colab.gpu_active:
        _last_activity_ts = now_ts
        _no_client_idle_since = None
        if _idle_warning_stage != 0:
            _idle_warning_stage = 0
            hub.emit_event("gpu_idle_cleared", {})
        return

    cfg = load_config()
    if cfg.no_client_timeout_minutes > 0:
        if len(hub._subscribers) == 0:
            if _no_client_idle_since is None:
                _no_client_idle_since = now_ts
            elif (now_ts - _no_client_idle_since) >= cfg.no_client_timeout_minutes * 60.0:
                stopped = await _stop_idle_session_safely(
                    cfg,
                    "no_client_timeout",
                    f"检测到已连续 {cfg.no_client_timeout_minutes} 分钟无网页控制台连接且 GPU 闲置，正在自动释放 Colab GPU...",
                )
                after_ts = time.monotonic() if now is None else now_ts
                if stopped:
                    _last_activity_ts = after_ts
                    _no_client_idle_since = None
                    _idle_warning_stage = 0
                else:
                    _no_client_idle_since = after_ts - max(0.0, cfg.no_client_timeout_minutes * 60.0 - 30.0)
                    _idle_warning_stage = 2
                return
        else:
            _no_client_idle_since = None

    if cfg.idle_timeout_minutes > 0:
        remaining = cfg.idle_timeout_minutes * 60.0 - (now_ts - _last_activity_ts)
        if remaining <= 0:
            stopped = await _stop_idle_session_safely(
                cfg,
                "idle_timeout",
                f"Colab GPU 已连续闲置满 {cfg.idle_timeout_minutes} 分钟无操作，正在自动释放以防止空转扣费...",
            )
            after_ts = time.monotonic() if now is None else now_ts
            if stopped:
                _last_activity_ts = after_ts
                _no_client_idle_since = None
                _idle_warning_stage = 0
            else:
                _last_activity_ts = after_ts - max(0.0, cfg.idle_timeout_minutes * 60.0 - 30.0)
                _idle_warning_stage = 2
            return
        if remaining <= 180.0:
            rem_sec = max(1, int(remaining))
            if _idle_warning_stage == 0:
                _idle_warning_stage = 1
                hub.log(
                    f"Colab GPU 已长时间闲置，将在 {rem_sec} 秒后自动释放（在网页操作或点击顶部确认可重置倒计时）。",
                    level="warn",
                )
            elif _idle_warning_stage == 1 and remaining <= 60.0:
                _idle_warning_stage = 2
                hub.log(
                    f"Colab GPU 将在 {rem_sec} 秒后自动释放，如仍需使用请立即在网页续期。",
                    level="warn",
                )
            hub.emit_event("gpu_idle_warning", {"remaining_sec": rem_sec})
        elif _idle_warning_stage != 0:
            _idle_warning_stage = 0
            hub.emit_event("gpu_idle_cleared", {})


async def _idle_reaper_loop(interval: float = 1.0) -> None:
    while True:
        await asyncio.sleep(interval)
        try:
            await _idle_reaper_tick()
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

WIN_ILLEGAL_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
WIN_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def _sanitize_local_subfolder(name: str) -> str:
    safe = WIN_ILLEGAL_CHARS_RE.sub("_", name).strip(" .")
    if not safe:
        safe = "batch"
    if safe.upper() in WIN_RESERVED_NAMES:
        safe = f"_{safe}"
    return safe


def _supports_kwarg(fn: Callable[..., Any], kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (ValueError, TypeError):
        return False
    return any(
        p.kind == inspect.Parameter.VAR_KEYWORD or p.name == kwarg_name
        for p in sig.parameters.values()
    )


def _copy_upload_sync(
    src_file: Any,
    dst_path: Path,
    cancel_event: Optional[threading.Event] = None,
) -> None:
    try:
        with dst_path.open("wb") as out_fp:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise RuntimeError("upload staging cancelled")
                chunk = src_file.read(524288)
                if not chunk:
                    break
                out_fp.write(chunk)
                if cancel_event is not None and cancel_event.is_set():
                    raise RuntimeError("upload staging cancelled")
    except Exception:
        dst_path.unlink(missing_ok=True)
        raise

APPLIO_BUILT_IN_PRESETS = {
    "Music": {
        "label": "Music（内置音乐预设）",
        "pitch": 0,
        "index_rate": 0.75,
        "rms_mix_rate": 0.25,
        "protect": 0.33,
    },
    "Default": {
        "label": "Default（默认）",
        "pitch": 0,
        "index_rate": 0.75,
        "rms_mix_rate": 1.0,
        "protect": 0.5,
    },
    "Good for Anything": {
        "label": "Good for Anything（通用）",
        "pitch": 0,
        "index_rate": 0.65,
        "rms_mix_rate": 0.5,
        "protect": 0.33,
    },
}

APPLIO_FORMANT_PRESETS = {
    "none": {
        "label": "默认（不开共振峰转换）",
        "formant_shifting": False,
        "formant_qfrency": 1.0,
        "formant_timbre": 1.0,
    },
    "m2f": {
        "label": "M to F（男转女共振峰）",
        "formant_shifting": True,
        "formant_qfrency": 1.0,
        "formant_timbre": 1.2,
    },
    "f2m": {
        "label": "F to M（女转男共振峰）",
        "formant_shifting": True,
        "formant_qfrency": 1.0,
        "formant_timbre": 0.8,
    },
    "custom": {
        "label": "自定义共振峰",
        "formant_shifting": True,
        "formant_qfrency": 1.0,
        "formant_timbre": 1.0,
    },
}

UVR_MODEL_CHOICES = {
    "stage1": [
        {
            "id": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
            "label": "BS-Roformer-Viperx-1297（推荐默认）",
        },
    ],
    "stage2": [
        {
            "id": "bs_roformer_karaoke_anvuew.ckpt",
            "label": "BS Roformer | Karaoke by anvuew（推荐默认）",
        },
        {
            "id": "mel_band_roformer_karaoke_gabox_v2.ckpt",
            "label": "MelBand Roformer | Karaoke by Gabox v2",
        },
    ],
    "stage3": [
        {
            "id": "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt",
            "label": "MelBand Roformer | De-Reverb by anvuew（推荐默认）",
        },
        {
            "id": "dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt",
            "label": "MelBand Roformer | De-Reverb Less Aggressive by anvuew",
        },
    ],
}


class AuthSubmitRequest(BaseModel):
    value: str = ""
    auto: bool = False
    prompt_id: str = ""


class SessionStartRequest(BaseModel):
    gpu_type: Optional[Literal["T4", "L4", "A100", "H100", "CPU"]] = None
    high_mem: Optional[bool] = None
    mount_drive: bool = True


class UVRRunRequest(BaseModel):
    batch_name: str
    overwrite: bool = False
    stages: list[int] = Field(default_factory=lambda: [1, 2, 3])
    auto_stop: Optional[bool] = None


class GenderGroupRequest(BaseModel):
    batch_name: str
    assignments: dict[str, Literal["male", "female", "unassigned"]]


class ApplioGroupConfig(BaseModel):
    group: Literal["female", "male"]
    enabled: bool = True
    pth_path: str = ""
    index_path: str = ""
    preset_name: str = "Music"
    formant_preset: Literal["none", "m2f", "f2m", "custom"] = "none"
    pitch: int = 0
    index_rate: float = 0.75
    rms_mix_rate: float = 0.25
    protect: float = 0.33
    f0_method: str = "rmvpe"
    export_format: Literal["WAV", "FLAC", "MP3"] = "WAV"
    embedder_model: str = "contentvec"
    formant_shifting: bool = False
    formant_qfrency: float = 1.0
    formant_timbre: float = 1.0
    f0_autotune: bool = False
    f0_autotune_strength: float = 1.0
    proposed_pitch: bool = False
    proposed_pitch_threshold: float = 155.0


class ApplioRunRequest(BaseModel):
    batch_name: str
    groups: list[ApplioGroupConfig]
    overwrite: bool = False
    append_model_name: bool = False
    auto_stop: Optional[bool] = None


class DownloadBatchRequest(BaseModel):
    batch_name: str
    target_dir: Optional[str] = None
    create_batch_subfolder: bool = True
    open_folder: bool = True


class HFInspectRequest(BaseModel):
    repo_url: str


class HFImportRequest(BaseModel):
    repo_url: str
    folder_name: str
    files: list[str]
    revision: str = "main"
    extract_zips: bool = True
    overwrite: bool = False
    auto_stop: bool = False
    save_to_repos: bool = False
    repo_name: str = ""


class PickFolderRequest(BaseModel):
    initial_dir: Optional[str] = None
    save_as_default: bool = True


class OpenDriveFolderRequest(BaseModel):
    kind: Literal["music", "music_batch", "dereverb_batch", "output_batch"]
    batch_name: str = ""
    create_if_missing: bool = False


class ArchiveLooseMusicRequest(BaseModel):
    batch_name: str
    filenames: Optional[list[str]] = None


class ImportDriveFolderRequest(BaseModel):
    folder_url: str
    batch_name: str


def _ensure_not_busy(*, allow_pending_auth: bool = False) -> None:
    if _cancel_in_progress:
        raise HTTPException(
            status_code=409,
            detail="正在取消并清理上一个任务，请等待清理完成后再启动新任务。",
        )
    if _session_stop_in_progress:
        raise HTTPException(
            status_code=409,
            detail="正在释放 Colab GPU 会话，请稍候完成后再试。",
        )
    if _grouping_in_progress:
        raise HTTPException(
            status_code=409,
            detail="正在保存男女声分组（Google Drive 云端移动中），请稍候完成后再试。",
        )
    if getattr(colab, "_mount_in_progress", False):
        raise HTTPException(
            status_code=409,
            detail="正在挂载 Google Drive，请稍候完成后再试。",
        )
    if not allow_pending_auth and (
        gdrive.pending_auth is not None
        or getattr(gdrive, "_auth_starting", 0) > 0
        or (gdrive._auth_proc is not None and gdrive._auth_proc.returncode is None)
        or colab.pending_auth is not None
        or getattr(colab, "_auth_starting", 0) > 0
        or (
            colab._auth_proc is not None
            and colab._auth_proc.returncode is None
            and not getattr(colab, "_mount_in_progress", False)
        )
    ):
        raise HTTPException(
            status_code=409,
            detail="当前正在等待 Google 授权，请先完成或取消授权后再启动任务。",
        )
    if hub.active_job_id is not None:
        active = hub.jobs.get(hub.active_job_id)
        if active and active.status == "running":
            raise HTTPException(
                status_code=409,
                detail=f"已有任务正在运行：{active.title}，请等待完成或先点击停止。",
            )


def _attach_job_runner(
    job: JobState,
    coro_factory: Callable[[str], Awaitable[Any]],
    *,
    cleanup: Optional[Callable[[], None]] = None,
) -> dict[str, Any]:
    async def _runner() -> None:
        try:
            res = await coro_factory(job.id)
            if not hub.is_cancelling(job.id):
                if hub.is_cancelled(job.id):
                    hub.finish_job(job.id, status="cancelled", error="用户手动终止")
                else:
                    hub.finish_job(job.id, status="succeeded", result=res)
        except asyncio.CancelledError:
            if not hub.is_cancelling(job.id):
                hub.finish_job(job.id, status="cancelled", error="用户手动终止")
        except Exception as exc:
            if not hub.is_cancelling(job.id):
                if hub.is_cancelled(job.id):
                    hub.finish_job(job.id, status="cancelled", error="用户手动终止")
                else:
                    hub.finish_job(job.id, status="failed", error=str(exc))
        finally:
            if cleanup is not None:
                try:
                    cleanup()
                except Exception:
                    pass

    task = asyncio.create_task(_runner())
    hub.attach_task(job.id, task)
    return job.to_summary()


def _launch_job(
    kind: str,
    title: str,
    coro_factory: Callable[[str], Awaitable[Any]],
    *,
    cleanup: Optional[Callable[[], None]] = None,
) -> dict[str, Any]:
    job = hub.create_job(kind, title)
    return _attach_job_runner(job, coro_factory, cleanup=cleanup)


def _masked_config_payload(cfg: AppConfig) -> tuple[dict[str, Any], bool]:
    has_secret = bool((cfg.rclone_client_secret or "").strip())
    data = cfg.model_dump()
    data["rclone_client_secret"] = ""
    return data, has_secret


@app.get("/api/config")
async def get_config() -> dict[str, Any]:
    cfg = load_config()
    masked_cfg, has_secret = _masked_config_payload(cfg)
    return {
        "config": masked_cfg,
        "has_rclone_client_secret": has_secret,
        "applio_presets": APPLIO_BUILT_IN_PRESETS,
        "formant_presets": APPLIO_FORMANT_PRESETS,
        "uvr_model_choices": UVR_MODEL_CHOICES,
    }


@app.put("/api/config")
async def update_config(new_cfg: AppConfig) -> dict[str, Any]:
    touch_activity()
    proxy = (new_cfg.proxy_url or "").strip()
    if proxy and not proxy.lower().startswith(("http://", "https://")):
        raise HTTPException(
            status_code=400,
            detail="本地代理请填写完整 HTTP/HTTPS 地址（如 http://127.0.0.1:7897），或留空直连。",
        )
    new_cfg.proxy_url = proxy
    f = new_cfg.folders
    folder_values = (
        f.drive_root,
        f.music_dir,
        f.vocal_sep_dir,
        f.deharmony_dir,
        f.dereverb_dir,
        f.output_dir,
        f.applio_backup_dir,
    )
    if any(not str(v or "").strip("/") or not str(v or "").strip() for v in folder_values):
        raise HTTPException(status_code=400, detail="Google Drive 各阶段目录名不能为空，请填写有效文件夹名。")
    try:
        new_cfg.uvr.stage1_stem_tag = validate_uvr_stem_tag(new_cfg.uvr.stage1_stem_tag, "阶段 1（人声分离）")
        new_cfg.uvr.stage2_stem_tag = validate_uvr_stem_tag(new_cfg.uvr.stage2_stem_tag, "阶段 2（去和声）")
        new_cfg.uvr.stage3_stem_tag = validate_uvr_stem_tag(new_cfg.uvr.stage3_stem_tag, "阶段 3（去混响）")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    download_dir_raw = (new_cfg.download_dir or "").strip()
    if download_dir_raw:
        try:
            validate_local_target_dir(download_dir_raw)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        new_cfg.download_dir = download_dir_raw
    else:
        new_cfg.download_dir = ""
    if len(new_cfg.hf_model_repos) > MAX_HF_MODEL_REPOS:
        raise HTTPException(
            status_code=400,
            detail=f"保存的模型仓库数量不能超过 {MAX_HF_MODEL_REPOS} 条。",
        )
    seen_repo_ids: set[str] = set()
    for idx, item in enumerate(new_cfg.hf_model_repos, start=1):
        clean_url = (item.url or "").strip()
        if not clean_url:
            raise HTTPException(status_code=400, detail=f"第 {idx} 条模型仓库地址不能为空。")
        try:
            parse_hf_url(clean_url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"第 {idx} 条模型仓库地址无效：{exc}")
        norm_id = normalize_hf_repo_identity(clean_url)
        if norm_id in seen_repo_ids:
            raise HTTPException(status_code=400, detail=f"存在重复的模型仓库地址：{clean_url}")
        seen_repo_ids.add(norm_id)
        item.url = clean_url
    if not new_cfg.hf_model_repos:
        new_cfg.hf_model_repo = ""
    else:
        cur_default = (new_cfg.hf_model_repo or "").strip()
        cur_norm = normalize_hf_repo_identity(cur_default) if cur_default else ""
        matched_repo = next(
            (
                it
                for it in new_cfg.hf_model_repos
                if it.url == cur_default or (cur_norm and normalize_hf_repo_identity(it.url) == cur_norm)
            ),
            None,
        )
        new_cfg.hf_model_repo = matched_repo.url if matched_repo else new_cfg.hf_model_repos[0].url
    old_cfg = load_config()
    new_cfg.rclone_client_id = (new_cfg.rclone_client_id or "").strip()
    incoming_secret = (new_cfg.rclone_client_secret or "").strip()
    if not new_cfg.rclone_client_id:
        new_cfg.rclone_client_secret = ""
    elif not incoming_secret:
        new_cfg.rclone_client_secret = old_cfg.rclone_client_secret
    else:
        new_cfg.rclone_client_secret = incoming_secret

    if bool(new_cfg.rclone_client_id) != bool(new_cfg.rclone_client_secret):
        raise HTTPException(
            status_code=400,
            detail="自定义 rclone Client ID 与 Client Secret 必须同时填写或同时留空。",
        )

    saved = save_config(new_cfg)
    creds_changed = (
        old_cfg.rclone_client_id != saved.rclone_client_id
        or old_cfg.rclone_client_secret != saved.rclone_client_secret
    )
    oauth_state = gdrive._read_remote_oauth_state(saved)
    reauth_required = bool(creds_changed and oauth_state.get("oauth_reauth_pending"))
    drive_settings_changed = (
        old_cfg.proxy_url != saved.proxy_url
        or old_cfg.rclone_remote != saved.rclone_remote
        or old_cfg.rclone_client_id != saved.rclone_client_id
        or old_cfg.rclone_client_secret != saved.rclone_client_secret
        or old_cfg.folders != saved.folders
    )
    if drive_settings_changed:
        gdrive.invalidate_cache()
        if (
            old_cfg.rclone_remote != saved.rclone_remote
            or old_cfg.folders != saved.folders
        ):
            if hasattr(gdrive, "bump_workspace_epoch"):
                gdrive.bump_workspace_epoch()
    if old_cfg.session_name != saved.session_name or old_cfg.folders.drive_root != saved.folders.drive_root:
        colab.drive_mounted = False
    if (
        old_cfg.proxy_url != saved.proxy_url
        or old_cfg.session_name != saved.session_name
        or old_cfg.folders.drive_root != saved.folders.drive_root
    ):
        colab.invalidate_status_cache()
    if old_cfg.proxy_url != saved.proxy_url or old_cfg.gpu_type != saved.gpu_type:
        colab.invalidate_quota_cache()
    hub.log("配置已保存。", level="success")
    if reauth_required:
        hub.log(
            "检测到自定义 Google Drive Client ID / Secret 已变更，请重新点击顶部【云盘授权】以使新凭据生效。",
            level="warn",
        )
    masked_cfg, has_secret = _masked_config_payload(saved)
    return {
        "config": masked_cfg,
        "has_rclone_client_secret": has_secret,
        "reauth_required": reauth_required,
    }


@app.get("/api/status")
async def get_status(fast: bool = True, force: bool = False) -> dict[str, Any]:
    cfg = load_config()
    use_fast = fast and not force
    colab_task = colab.get_account_status(cfg, force=force, fast=use_fast)
    drive_task = gdrive.get_status(cfg, force=force, fast=use_fast)
    colab_res, drive_res = await asyncio.gather(colab_task, drive_task, return_exceptions=True)

    if isinstance(colab_res, Exception):
        status = {
            "installed": colab.is_installed(),
            "logged_in": False,
            "email": None,
            "session_active": False,
            "drive_mounted": False,
            "pending_auth": colab.pending_auth or gdrive.pending_auth,
            "error": str(colab_res),
            "gpu_active": colab.gpu_active,
            "orphan_detected": colab.orphan_detected,
            "orphan_endpoints": list(getattr(colab, "orphan_endpoints", []) or []),
        }
    else:
        status = colab_res
        status["pending_auth"] = colab.pending_auth or gdrive.pending_auth
        status["gpu_active"] = colab.gpu_active
        status["orphan_detected"] = colab.orphan_detected
        status["orphan_endpoints"] = list(getattr(colab, "orphan_endpoints", []) or [])

    global _last_mismatch_log_pair
    if isinstance(drive_res, Exception):
        try:
            oauth_meta = gdrive._read_remote_oauth_state(cfg)
        except Exception:
            oauth_meta = {
                "oauth_mode": "unlinked",
                "using_custom_client_id": False,
                "oauth_reauth_pending": False,
            }
        status["gdrive"] = {
            "installed": gdrive.is_installed(),
            "connected": False,
            "error": str(drive_res),
            **oauth_meta,
        }
    else:
        status["gdrive"] = drive_res

    drive_info = status.get("gdrive") or {}
    drive_email = str(drive_info.get("email") or "").strip()
    colab_email = str(status.get("email") or "").strip()
    account_mismatch = bool(
        drive_info.get("connected")
        and status.get("logged_in")
        and drive_email
        and colab_email
        and drive_email.lower() != colab_email.lower()
    )
    status["account_mismatch"] = account_mismatch
    if account_mismatch:
        pair = (id(hub), drive_email.lower(), colab_email.lower())
        if _last_mismatch_log_pair != pair:
            _last_mismatch_log_pair = pair
            hub.log(
                f"⚠️ 账号不一致警告：Google 云盘当前授权为 {drive_email}，但 Colab 当前登录为 {colab_email}！请改为同一 Google 账号，否则 Colab 将找不到你的云盘文件。",
                level="warn",
            )
    else:
        if (
            not status.get("checking")
            and not drive_info.get("checking")
            and not status.get("error")
            and not drive_info.get("error")
            and (
                not drive_info.get("connected")
                or not status.get("logged_in")
                or (drive_email and colab_email)
            )
        ):
            _last_mismatch_log_pair = None

    active_job = hub.last_job_summary()
    return {
        "status": status,
        "active_job": active_job,
        "recent_jobs": hub.recent_jobs(8),
    }


@app.get("/api/colab/quota")
async def get_colab_quota(force: bool = False) -> dict[str, Any]:
    cfg = load_config()
    try:
        return await colab.get_quota_info(cfg, force=force)
    except Exception as exc:
        target_gpu = (cfg.gpu_type or "T4").strip().upper() or "T4"
        return {
            "available": False,
            "tier": "unknown",
            "balance_cu": 0.0,
            "free_tokens": None,
            "free_cu": None,
            "effective_cu": None,
            "consumption_rate_hourly": 0.0,
            "assignments_count": 0,
            "eligible_gpus": [],
            "ineligible_gpus": [],
            "target_gpu": target_gpu,
            "target_gpu_eligible": None,
            "next_refill_ts": None,
            "estimated_hours": None,
            "estimate_mode": "none",
            "estimate_rate_used": None,
            "updated_at": time.time(),
            "reason": "probe_failed",
            "error": _redact_sensitive_text(str(exc) or type(exc).__name__),
        }


@app.post("/api/tools/install-rclone")
async def install_rclone_tool() -> dict[str, Any]:
    async with _job_lock:
        _ensure_not_busy()
        cfg = load_config()

        async def _work(job_id: str) -> dict[str, Any]:
            return await gdrive.install_rclone(cfg, job_id=job_id)

        summary = _launch_job("install", "自动下载官方 rclone 到 bin/", _work)
    return {"ok": True, "job": summary}


@app.post("/api/tools/install-colab")
async def install_colab_tool() -> dict[str, Any]:
    async with _job_lock:
        _ensure_not_busy()
        cfg = load_config()

        async def _work(job_id: str) -> dict[str, Any]:
            return await colab.install_colab_cli(cfg, job_id=job_id)

        summary = _launch_job("install", "自动安装 google-colab-cli", _work)
    return {"ok": True, "job": summary}


@app.post("/api/drive/auth")
async def drive_auth() -> dict[str, Any]:
    async with _job_lock:
        if _cancel_in_progress or _session_stop_in_progress or _grouping_in_progress or hub.active_job_id is not None or colab._mount_in_progress:
            raise HTTPException(
                status_code=409,
                detail="当前有任务正在运行或正在挂载 Google Drive，请等待完成后再授权或切换云盘账号。",
            )
        if (
            colab.pending_auth is not None
            or getattr(colab, "_auth_starting", 0) > 0
            or (
                colab._auth_proc is not None
                and colab._auth_proc.returncode is None
                and not getattr(colab, "_mount_in_progress", False)
            )
        ):
            raise HTTPException(
                status_code=409,
                detail="当前正在等待 Colab 账号授权，请先完成或取消当前授权后再进行云盘授权。",
            )
        gdrive._auth_starting = getattr(gdrive, "_auth_starting", 0) + 1
    cfg = load_config()
    try:
        can_commit = lambda: not (
            _cancel_in_progress
            or _session_stop_in_progress
            or _grouping_in_progress
            or hub.active_job_id is not None
            or colab._mount_in_progress
        )
        if _supports_kwarg(gdrive.start_auth, "can_commit_token"):
            return await gdrive.start_auth(cfg, can_commit_token=can_commit)
        return await gdrive.start_auth(cfg)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        gdrive._auth_starting = max(0, getattr(gdrive, "_auth_starting", 1) - 1)


@app.post("/api/auth/login")
async def auth_login(force_relogin: bool = False) -> dict[str, Any]:
    async with _job_lock:
        if _cancel_in_progress or _session_stop_in_progress or _grouping_in_progress or hub.active_job_id is not None or colab._mount_in_progress:
            raise HTTPException(
                status_code=409,
                detail="当前有任务正在运行或正在挂载 Google Drive，请等待完成后再登录/切号。",
            )
        if (
            gdrive.pending_auth is not None
            or getattr(gdrive, "_auth_starting", 0) > 0
            or (gdrive._auth_proc is not None and gdrive._auth_proc.returncode is None)
        ):
            raise HTTPException(
                status_code=409,
                detail="当前正在等待 Google Drive 授权，请先完成或取消当前授权后再登录 Colab。",
            )
        colab._auth_starting = getattr(colab, "_auth_starting", 0) + 1
    cfg = load_config()
    try:
        if force_relogin:
            try:
                await colab.logout(cfg)
            except FileNotFoundError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
            except TimeoutError as exc:
                raise HTTPException(status_code=504, detail=str(exc))
            except RuntimeError as exc:
                msg_low = str(exc).lower()
                if not any(
                    tok in msg_low
                    for tok in (
                        "not logged in",
                        "not authenticated",
                        "not signed in",
                        "already logged out",
                        "no credentials",
                        "unauthenticated",
                        "未登录",
                    )
                ):
                    raise HTTPException(status_code=502, detail=str(exc))
        return await colab.start_oauth_login(cfg)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except TimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc))
    finally:
        colab._auth_starting = max(0, getattr(colab, "_auth_starting", 1) - 1)


@app.post("/api/auth/submit")
async def auth_submit(req: AuthSubmitRequest) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if _supports_kwarg(colab.submit_auth_input, "auto"):
        kwargs["auto"] = req.auto
    if _supports_kwarg(colab.submit_auth_input, "prompt_id"):
        kwargs["prompt_id"] = req.prompt_id
    return await colab.submit_auth_input(req.value, **kwargs)


@app.post("/api/auth/cancel")
async def cancel_auth() -> dict[str, Any]:
    pending = colab.pending_auth or gdrive.pending_auth
    if pending and pending.get("kind") == "drive":
        return await cancel_job()
    k1, k2 = await asyncio.gather(
        colab.cancel_auth(),
        gdrive.cancel_auth(),
    )
    return {"ok": True, "killed": bool(k1 or k2)}


@app.post("/api/auth/logout")
async def auth_logout() -> dict[str, Any]:
    async with _job_lock:
        _ensure_not_busy()
        colab._auth_starting = getattr(colab, "_auth_starting", 0) + 1
    cfg = load_config()
    try:
        msg = await colab.logout(cfg)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except TimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    finally:
        colab._auth_starting = max(0, getattr(colab, "_auth_starting", 1) - 1)
    return {"ok": True, "message": msg}


@app.post("/api/session/start")
async def session_start(req: SessionStartRequest) -> dict[str, Any]:
    touch_activity()
    async with _job_lock:
        _ensure_not_busy()
        cfg = load_config()

        async def _work(job_id: str) -> dict[str, Any]:
            await colab.start_session(cfg, gpu_type=req.gpu_type, high_mem=req.high_mem, job_id=job_id)
            if req.mount_drive and not hub.is_cancelled(job_id):
                await colab.mount_drive(cfg, job_id=job_id)
            return {"mounted": colab.drive_mounted}

        summary = _launch_job("session", f"启动 Colab ({req.gpu_type or cfg.gpu_type}) 并挂载云盘", _work)
    return {"ok": True, "job": summary}


@app.post("/api/session/mount")
async def session_mount() -> dict[str, Any]:
    touch_activity()
    async with _job_lock:
        _ensure_not_busy()
        cfg = load_config()

        async def _work(job_id: str) -> dict[str, Any]:
            return await colab.mount_drive(cfg, job_id=job_id)

        summary = _launch_job("mount", "挂载 Google Drive", _work)
    return {"ok": True, "job": summary}


@app.post("/api/session/stop")
async def session_stop(stop_all: bool = False) -> dict[str, Any]:
    global _session_stop_in_progress
    touch_activity()
    async with _job_lock:
        _ensure_not_busy(allow_pending_auth=True)
        _session_stop_in_progress = True
        cfg = load_config()
    try:
        msg = await colab.stop_session(_cfg_for_active_stop(cfg, stop_all=stop_all), stop_all=stop_all)
        touch_activity()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except TimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    finally:
        async with _job_lock:
            _session_stop_in_progress = False
    return {"ok": True, "message": msg}


@app.post("/api/session/keepalive")
async def session_keepalive() -> dict[str, Any]:
    touch_activity()
    colab.acknowledge_orphan()
    return {"ok": True}


@app.post("/api/jobs/cancel")
async def cancel_job() -> dict[str, Any]:
    global _cancel_in_progress, _cancel_done_event
    touch_activity()
    wait_event: Optional[asyncio.Event] = None
    job_id: Optional[str] = None
    exec_session: Optional[str] = None
    old_task: Optional[asyncio.Task[Any]] = None
    async with _job_lock:
        if _cancel_in_progress and _cancel_done_event is not None:
            wait_event = _cancel_done_event
        else:
            _cancel_in_progress = True
            _cancel_done_event = asyncio.Event()
            cfg = load_config()
            exec_session = colab._active_exec_session
            job_id, old_task = hub.begin_cancel_active_job()

    if wait_event is not None:
        try:
            await asyncio.wait_for(wait_event.wait(), timeout=65.0)
        except asyncio.TimeoutError:
            pass
        return {"ok": True, "killed": True}

    killed = bool(job_id) or (old_task is not None and not old_task.done())
    try:
        async def _do_cleanup() -> bool:
            colab_cancel_coro = (
                colab.cancel_active(cfg, exec_session=exec_session)
                if _supports_kwarg(colab.cancel_active, "exec_session")
                else colab.cancel_active(cfg)
            )
            k1, k2 = await asyncio.gather(
                colab_cancel_coro,
                gdrive.cancel_active(),
                return_exceptions=True,
            )
            did_kill = (k1 is True) or (k2 is True)
            if old_task is not None and not old_task.done():
                try:
                    await old_task
                except (asyncio.CancelledError, Exception):
                    pass
            return did_kill

        try:
            did_kill = await asyncio.wait_for(_do_cleanup(), timeout=65.0)
            killed = killed or did_kill
        except asyncio.TimeoutError:
            hub.log("取消任务等待清理超时（65s），强制释放任务锁。", level="warn", job_id=job_id)
    finally:
        async with _job_lock:
            if job_id:
                hub.finish_job(job_id, status="cancelled", error="用户手动终止")
            _cancel_in_progress = False
            if _cancel_done_event is not None:
                _cancel_done_event.set()
                _cancel_done_event = None
    return {"ok": True, "killed": killed}


async def _run_cancellable_drive_read(
    request: Request,
    coro: Any,
    *,
    cancel_detail: str,
    supersede_key: Optional[str] = None,
    cleanup_timeout: float = 5.0,
) -> dict[str, Any]:
    """Runs a Drive read coroutine, cancelling it on client disconnect or superseding request."""
    loop = asyncio.get_running_loop()
    if supersede_key:
        prev = _active_drive_read_tasks.get(supersede_key)
        if prev is not None:
            prev_task, prev_superseded, prev_cancel_event = prev
            if not prev_task.done() and prev_task.get_loop() is loop:
                prev_superseded[0] = True
                prev_cancel_event.set()

    task = asyncio.create_task(coro)
    superseded = [False]
    cancel_event = asyncio.Event()
    if supersede_key:
        _active_drive_read_tasks[supersede_key] = (task, superseded, cancel_event)
    disconnected = False
    cancel_sent = False

    def _cancel_task_once() -> None:
        nonlocal cancel_sent
        if not cancel_sent and not task.done():
            cancel_sent = True
            task.cancel()

    async def _watch_disconnect() -> None:
        nonlocal disconnected
        while not task.done():
            try:
                if await request.is_disconnected():
                    disconnected = True
                    cancel_event.set()
                    return
            except asyncio.CancelledError:
                raise
            except Exception:
                return
            await asyncio.sleep(0.05)

    watcher = asyncio.create_task(_watch_disconnect())
    cancel_waiter = asyncio.create_task(cancel_event.wait())
    try:
        done, _pending = await asyncio.wait(
            {task, cancel_waiter},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if cancel_waiter in done or disconnected or superseded[0]:
            _cancel_task_once()
            await _wait_task_handle_release(task, cleanup_timeout)
            raise HTTPException(status_code=499, detail=cancel_detail)
        res = task.result()
        if await request.is_disconnected():
            disconnected = True
            raise HTTPException(status_code=499, detail=cancel_detail)
        return res
    except asyncio.CancelledError:
        _cancel_task_once()
        await _wait_task_handle_release(task, cleanup_timeout)
        if disconnected or superseded[0]:
            raise HTTPException(status_code=499, detail=cancel_detail)
        raise
    finally:
        if supersede_key and _active_drive_read_tasks.get(supersede_key) == (task, superseded, cancel_event):
            _active_drive_read_tasks.pop(supersede_key, None)
        for helper_task in (watcher, cancel_waiter):
            if not helper_task.done():
                helper_task.cancel()
            helper_task.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)
        if disconnected or superseded[0] or not task.done():
            task.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)


def _scoped_supersede_key(request: Request, base_key: str) -> Optional[str]:
    headers = getattr(request, "headers", None)
    raw_cid = (headers.get("x-client-id") or "").strip() if headers is not None else ""
    if raw_cid:
        return f"{base_key}:{raw_cid[:64]}"
    return None


@app.get("/api/drive/batches")
async def list_drive_batches(request: Request, manual: bool = False) -> dict[str, Any]:
    cfg = load_config()
    try:
        coro = (
            gdrive.list_batches(cfg, manual=manual)
            if _supports_kwarg(gdrive.list_batches, "manual")
            else gdrive.list_batches(cfg)
        )
        return await _run_cancellable_drive_read(
            request,
            coro,
            cancel_detail="刷新批次列表请求已取消",
            supersede_key=_scoped_supersede_key(request, "list_batches"),
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/drive/batch-detail")
async def get_drive_batch_detail(request: Request, batch_name: str, manual: bool = False) -> dict[str, Any]:
    clean_batch = _validate_single_folder_name(batch_name, "批次文件夹名")
    cfg = load_config()
    try:
        coro = (
            gdrive.get_batch_detail(cfg, clean_batch, manual=manual)
            if _supports_kwarg(gdrive.get_batch_detail, "manual")
            else gdrive.get_batch_detail(cfg, clean_batch)
        )
        return await _run_cancellable_drive_read(
            request,
            coro,
            cancel_detail="读取批次详情请求已取消",
            supersede_key=_scoped_supersede_key(request, "batch_detail"),
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


def _drive_workspace_key(cfg: AppConfig) -> tuple[str, str, int]:
    """Returns a workspace ownership key identifying the active Drive remote, music dir, and auth epoch."""
    return (
        (cfg.rclone_remote or "gdrive").strip(),
        cfg.folders.music_dir.strip("/"),
        getattr(gdrive, "_auth_epoch", 0),
    )


def _save_last_batch_if_same_workspace(start_workspace: tuple[str, str, int], batch_name: str) -> bool:
    """Persists last_batch only if the current workspace still matches start_workspace."""
    cfg_latest = load_config()
    if _drive_workspace_key(cfg_latest) != start_workspace:
        return False
    cfg_latest.last_batch = batch_name
    save_config(cfg_latest)
    return True


@app.post("/api/drive/open-folder")
async def open_drive_folder(req: OpenDriveFolderRequest) -> dict[str, Any]:
    touch_activity()
    cfg = load_config()
    start_workspace = _drive_workspace_key(cfg)
    remote = cfg.rclone_remote or "gdrive"
    if not gdrive._has_remote(remote):
        raise HTTPException(status_code=400, detail="请先完成 Google 云盘授权")
    f = cfg.folders
    create_flag = False
    clean_batch = ""
    if req.kind == "music":
        remote_subpath = f.music_dir.strip("/")
        create_flag = bool(req.create_if_missing)
    else:
        clean_batch = _validate_single_folder_name(req.batch_name, "批次文件夹名")
        if req.kind == "music_batch":
            remote_subpath = f"{f.music_dir.strip('/')}/{clean_batch}"
            create_flag = bool(req.create_if_missing)
        elif req.kind == "dereverb_batch":
            remote_subpath = f"{f.dereverb_dir.strip('/')}/{clean_batch}"
        else:
            remote_subpath = f"{f.output_dir.strip('/')}/{clean_batch}"
    try:
        res = await gdrive.resolve_folder_url(cfg, remote_subpath, create_if_missing=create_flag)
        if create_flag and (not res.get("exists") or not str(res.get("folder_id") or "").strip()):
            raise HTTPException(
                status_code=400,
                detail=f"目录 `{remote_subpath}` 已尝试创建，但尚未解析到 Google Drive 目录 ID，请稍后重试。",
            )
        if req.kind == "music_batch" and create_flag:
            last_batch_updated = _save_last_batch_if_same_workspace(start_workspace, clean_batch)
            hub.log(f"已准备 Google Drive 云盘上传目录：{remote_subpath}/", level="info")
            return {**res, "last_batch_updated": last_batch_updated}
        return res
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/drive/archive-loose-music")
async def archive_loose_music(req: ArchiveLooseMusicRequest) -> dict[str, Any]:
    global _grouping_in_progress
    touch_activity()
    async with _job_lock:
        _ensure_not_busy()
        clean_batch = _validate_single_folder_name(req.batch_name, "批次文件夹名")
        cfg = load_config()
        start_workspace = _drive_workspace_key(cfg)
        _grouping_in_progress = True
    try:
        res = await gdrive.archive_loose_music(cfg, clean_batch, req.filenames)
        last_batch_updated = _save_last_batch_if_same_workspace(start_workspace, clean_batch)
        hub.log(
            f"已将 {res['moved_count']} 首散落原曲云端归档至 `{cfg.folders.music_dir.strip('/')}/{clean_batch}/`。",
            level="success",
        )
        return {**res, "last_batch_updated": last_batch_updated}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        async with _job_lock:
            _grouping_in_progress = False


@app.post("/api/drive/import-folder")
async def import_drive_folder(req: ImportDriveFolderRequest) -> dict[str, Any]:
    touch_activity()
    async with _job_lock:
        _ensure_not_busy()
        clean_batch = _validate_single_folder_name(req.batch_name, "批次文件夹名")
        try:
            parse_drive_folder_ref(req.folder_url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        cfg = load_config()
        start_workspace = _drive_workspace_key(cfg)
        if not gdrive._has_remote(cfg.rclone_remote or "gdrive"):
            raise HTTPException(status_code=400, detail="请先完成 Google 云盘授权")

        async def _work(job_id: str) -> dict[str, Any]:
            res = await gdrive.import_drive_folder(cfg, req.folder_url, clean_batch, job_id=job_id)
            last_batch_updated = _save_last_batch_if_same_workspace(start_workspace, clean_batch)
            return {**res, "last_batch_updated": last_batch_updated}

        summary = _launch_job("upload", f"云端复制导入：{clean_batch}", _work)
    return {"ok": True, "job": summary}


def _validate_single_folder_name(raw_name: str, label: str = "文件夹名") -> str:
    clean = raw_name.strip("/")
    if not clean.strip() or clean.strip() in (".", ".."):
        raise HTTPException(status_code=400, detail=f"{label}不能为空或为 . / ..")
    if "/" in clean or "\\" in clean or ".." in clean or ":" in clean:
        raise HTTPException(status_code=400, detail=f"{label}不能包含斜杠、冒号或 ..")
    return clean


def _shield_cancel_scope():
    if anyio is not None:
        return anyio.CancelScope(shield=True)
    return nullcontext()


def _cleanup_tmp_items(items: list[dict[str, str]]) -> None:
    for item in items:
        try:
            Path(item["local_path"]).unlink(missing_ok=True)
        except Exception:
            pass


async def _wait_task_handle_release(task: asyncio.Future[Any], timeout: float) -> Any:
    """Waits up to timeout for a background thread task to finish and release OS file handles."""
    deadline = time.monotonic() + max(0.0, timeout)
    cur = asyncio.current_task()
    with _shield_cancel_scope():
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or task.done():
                break
            try:
                return await asyncio.wait_for(asyncio.shield(task), timeout=remaining)
            except asyncio.CancelledError:
                if cur is not None and hasattr(cur, "uncancel") and cur.cancelling() > 0:
                    cur.uncancel()
                continue
            except Exception:
                return None
    if task.done() and not task.cancelled():
        try:
            return task.result()
        except Exception:
            return None
    return None


async def _await_thread_cancel_safe(
    func: Callable[..., Any],
    *args: Any,
    cancel_event: Optional[threading.Event] = None,
    on_cancel_result: Optional[Callable[[Any], None]] = None,
    timeout: float = 5.0,
) -> Any:
    """Runs blocking staging work in a worker thread and signals cooperative cancel before waiting."""
    if cancel_event is not None and _supports_kwarg(func, "cancel_event"):
        task = asyncio.ensure_future(asyncio.to_thread(func, *args, cancel_event=cancel_event))
    else:
        task = asyncio.ensure_future(asyncio.to_thread(func, *args))
    try:
        return await asyncio.shield(task)
    except RuntimeError:
        if cancel_event is not None and cancel_event.is_set():
            raise asyncio.CancelledError()
        raise
    except asyncio.CancelledError as cancel_exc:
        if cancel_event is not None:
            cancel_event.set()
        res = await _wait_task_handle_release(task, timeout)
        if not task.done():
            task.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)
        if res is not None and on_cancel_result is not None:
            try:
                on_cancel_result(res)
            except Exception:
                pass
        raise cancel_exc


async def _await_staging_with_disconnect(
    request: Request,
    staging_task: asyncio.Task[Any],
    cancel_event: threading.Event,
    disconnect_event: threading.Event,
) -> Any:
    """Monitors client TCP disconnect during staging so browser refresh/close aborts worker threads promptly."""

    async def _watch_disconnect() -> None:
        while not staging_task.done():
            try:
                if await request.is_disconnected():
                    disconnect_event.set()
                    cancel_event.set()
                    if not staging_task.done():
                        staging_task.cancel()
                    return
            except asyncio.CancelledError:
                raise
            except Exception:
                return
            await asyncio.sleep(0.05)

    watcher = asyncio.create_task(_watch_disconnect())
    try:
        res = await staging_task
        if disconnect_event.is_set() or await request.is_disconnected():
            disconnect_event.set()
            cancel_event.set()
            raise asyncio.CancelledError()
        return res
    finally:
        if not watcher.done():
            watcher.cancel()
        watcher.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)


async def _handle_staging_cancel(
    job_id: str,
    staging_task: asyncio.Task[Any],
    saved_items: list[dict[str, str]],
    cancel_event: threading.Event,
    disconnect_event: threading.Event,
    cancel_detail: str,
) -> None:
    """Completes handle-release wait and temp cleanup on cancel/disconnect, raising HTTP 409 only when HTTP should terminate."""
    cancel_event.set()
    if not staging_task.done():
        staging_task.cancel()
    cancelled_by_job_api = hub.is_cancelling(job_id) or hub.is_cancelled(job_id)
    with _shield_cancel_scope():
        try:
            await _wait_task_handle_release(staging_task, timeout=5.0)
        finally:
            _cleanup_tmp_items(saved_items)
            async with _job_lock:
                if not hub.is_cancelling(job_id):
                    err_msg = "客户端断开连接" if disconnect_event.is_set() else "用户手动终止"
                    hub.finish_job(job_id, status="cancelled", error=err_msg)
    if cancelled_by_job_api or disconnect_event.is_set():
        raise HTTPException(status_code=409, detail=cancel_detail)


def _sanitize_model_prefix_part(part: str) -> str:
    cleaned = WIN_ILLEGAL_CHARS_RE.sub("_", part).strip(" .")
    return cleaned or "dir"


def _extract_model_zip_sync(
    zip_path: Path,
    tmp_dir: Path,
    used_names: Optional[set[str]] = None,
    source_prefix: str = "",
    cancel_event: Optional[threading.Event] = None,
) -> list[dict[str, str]]:
    extracted: list[dict[str, str]] = []
    names_seen = used_names if used_names is not None else set()
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            candidates: list[tuple[zipfile.ZipInfo, list[str], str, str]] = []
            for info in zf.infolist():
                if info.is_dir():
                    continue
                member_path = info.filename.replace("\\", "/")
                parts = [p for p in member_path.split("/") if p and p != "."]
                if not parts or any(p == ".." or p.startswith((".", "__MACOSX")) for p in parts):
                    continue
                orig_name = Path(parts[-1]).name
                ext = Path(orig_name).suffix.lower()
                if ext in (".pth", ".index"):
                    candidates.append((info, parts[:-1], orig_name, ext))

            non_d_pths = [c for c in candidates if c[3] == ".pth" and not c[2].startswith(("D_", "f0D"))]
            kept = [
                c for c in candidates
                if not (c[3] == ".pth" and non_d_pths and c[2].startswith(("D_", "f0D")))
            ]
            counts = Counter(c[2].lower() for c in kept)
            colliding_names = {name for name, cnt in counts.items() if cnt > 1}
            colliding_dirs = {
                tuple(c[1]) for c in kept if c[1] and c[2].lower() in colliding_names
            }

            for info, parent_parts, orig_name, ext in kept:
                if cancel_event is not None and cancel_event.is_set():
                    raise RuntimeError("upload staging cancelled")
                parent_prefix = "_".join(_sanitize_model_prefix_part(p) for p in parent_parts) if parent_parts else ""
                fallback = _sanitize_model_prefix_part(source_prefix) if source_prefix else ""
                prefix = parent_prefix or fallback
                force_prefix = orig_name.lower() in colliding_names or tuple(parent_parts) in colliding_dirs
                target_name = f"{prefix}__{orig_name}" if (force_prefix and prefix) else orig_name
                if target_name.lower() in names_seen and prefix and not (force_prefix and prefix):
                    target_name = f"{prefix}__{orig_name}"
                if target_name.lower() in names_seen:
                    p_obj = Path(target_name)
                    idx = 2
                    while True:
                        cand = f"{p_obj.stem}_{idx}{p_obj.suffix}"
                        if cand.lower() not in names_seen:
                            target_name = cand
                            break
                        idx += 1
                names_seen.add(target_name.lower())

                local_tmp = tmp_dir / f"{uuid.uuid4().hex}{ext}"
                try:
                    with zf.open(info) as src_fp, local_tmp.open("wb") as out_fp:
                        while True:
                            if cancel_event is not None and cancel_event.is_set():
                                raise RuntimeError("upload staging cancelled")
                            chunk = src_fp.read(524288)
                            if not chunk:
                                break
                            out_fp.write(chunk)
                            if cancel_event is not None and cancel_event.is_set():
                                raise RuntimeError("upload staging cancelled")
                except Exception:
                    local_tmp.unlink(missing_ok=True)
                    raise
                extracted.append({"local_path": str(local_tmp), "original_name": target_name})
    except Exception:
        _cleanup_tmp_items(extracted)
        raise
    return extracted


@app.post("/api/drive/upload")
async def upload_to_batch(
    request: Request,
    batch_name: str = Form(...),
    files: list[UploadFile] = File(...),
) -> dict[str, Any]:
    touch_activity()
    async with _job_lock:
        _ensure_not_busy()
        clean_batch = _validate_single_folder_name(batch_name, "批次文件夹名")
        if not files:
            raise HTTPException(status_code=400, detail="请至少选择一首歌曲")

        file_specs: list[tuple[UploadFile, str, str]] = []
        for f in files:
            orig_name = Path(f.filename or f"song_{uuid.uuid4().hex[:6]}.wav").name
            if not orig_name or orig_name in (".", ".."):
                raise HTTPException(status_code=400, detail="上传文件名无效")
            ext = Path(orig_name).suffix.lower()
            if ext not in AUDIO_EXTS:
                raise HTTPException(
                    status_code=400,
                    detail=f"不支持的音视频文件格式：{orig_name}",
                )
            file_specs.append((f, orig_name, ext))

        cfg = load_config()
        cfg.last_batch = clean_batch
        save_config(cfg)

        job = hub.create_job(
            "upload",
            f"Google Drive 直传 {len(file_specs)} 首到 music/{clean_batch}",
        )
        saved_items: list[dict[str, str]] = []
        cancel_event = threading.Event()

        async def _stage_files() -> None:
            try:
                UPLOAD_TMP_DIR.mkdir(parents=True, exist_ok=True)
                for f_obj, orig_name, ext in file_specs:
                    if cancel_event.is_set() or hub.is_cancelled(job.id):
                        raise asyncio.CancelledError()
                    local_tmp = UPLOAD_TMP_DIR / f"{uuid.uuid4().hex}{ext}"
                    saved_items.append({"local_path": str(local_tmp), "original_name": orig_name})
                    await _await_thread_cancel_safe(
                        _copy_upload_sync,
                        f_obj.file,
                        local_tmp,
                        cancel_event=cancel_event,
                    )
                    if cancel_event.is_set() or hub.is_cancelled(job.id):
                        raise asyncio.CancelledError()
            except asyncio.CancelledError:
                cancel_event.set()
                raise

        staging_task = asyncio.create_task(_stage_files())
        hub.attach_task(job.id, staging_task)

    disconnect_event = threading.Event()
    try:
        await _await_staging_with_disconnect(request, staging_task, cancel_event, disconnect_event)
    except asyncio.CancelledError as cancel_exc:
        await _handle_staging_cancel(
            job.id, staging_task, saved_items, cancel_event, disconnect_event, "上传任务已取消"
        )
        raise cancel_exc
    except HTTPException as exc:
        _cleanup_tmp_items(saved_items)
        async with _job_lock:
            if not hub.is_cancelling(job.id):
                hub.finish_job(job.id, status="failed", error=str(exc.detail))
        raise
    except Exception as exc:
        _cleanup_tmp_items(saved_items)
        async with _job_lock:
            if not hub.is_cancelling(job.id):
                hub.finish_job(job.id, status="failed", error=str(exc))
        raise HTTPException(status_code=500, detail=str(exc))

    async def _work(job_id: str) -> dict[str, Any]:
        return await gdrive.upload_files(cfg, clean_batch, saved_items, job_id=job_id)

    async with _job_lock:
        if hub.is_cancelling(job.id) or hub.is_cancelled(job.id) or job.status != "running":
            _cleanup_tmp_items(saved_items)
            if not hub.is_cancelling(job.id):
                hub.finish_job(job.id, status="cancelled", error="用户手动终止")
            raise HTTPException(status_code=409, detail="上传任务已取消")
        summary = _attach_job_runner(
            job,
            _work,
            cleanup=lambda: _cleanup_tmp_items(saved_items),
        )
    return {"ok": True, "job": summary}


@app.post("/api/drive/upload-model")
async def upload_model_to_drive(
    request: Request,
    folder_name: str = Form(""),
    files: list[UploadFile] = File(...),
) -> dict[str, Any]:
    touch_activity()
    async with _job_lock:
        _ensure_not_busy()
        if not files:
            raise HTTPException(status_code=400, detail="请至少选择一个 .pth、.index 或 .zip 模型文件")

        file_specs: list[tuple[UploadFile, str, str]] = []
        for f in files:
            orig_name = Path(f.filename or "").name
            ext = Path(orig_name).suffix.lower()
            if ext not in (".pth", ".index", ".zip"):
                raise HTTPException(
                    status_code=400,
                    detail=f"不支持的模型文件格式：{orig_name or '未知'}（仅支持 .pth / .index / .zip）",
                )
            file_specs.append((f, orig_name, ext))

        raw_folder_input = folder_name.strip()
        if raw_folder_input:
            _validate_single_folder_name(_sanitize_local_subfolder(raw_folder_input), "模型文件夹名")

        cfg = load_config()
        backup_dir = cfg.folders.applio_backup_dir.strip("/")
        initial_title = (
            f"暂存并直传模型到 {backup_dir}/{raw_folder_input}"
            if raw_folder_input
            else f"暂存并直传模型到 {backup_dir}"
        )
        job = hub.create_job("upload_model", initial_title)
        saved_items: list[dict[str, str]] = []
        used_model_names: set[str] = set()
        cancel_event = threading.Event()

        async def _stage_models() -> str:
            try:
                UPLOAD_TMP_DIR.mkdir(parents=True, exist_ok=True)
                for f_obj, orig_name, ext in file_specs:
                    if cancel_event.is_set() or hub.is_cancelled(job.id):
                        raise asyncio.CancelledError()
                    local_tmp = UPLOAD_TMP_DIR / f"{uuid.uuid4().hex}{ext}"
                    if ext == ".zip":
                        try:
                            await _await_thread_cancel_safe(
                                _copy_upload_sync,
                                f_obj.file,
                                local_tmp,
                                cancel_event=cancel_event,
                            )
                            if cancel_event.is_set() or hub.is_cancelled(job.id):
                                raise asyncio.CancelledError()
                            try:
                                extracted = await _await_thread_cancel_safe(
                                    _extract_model_zip_sync,
                                    local_tmp,
                                    UPLOAD_TMP_DIR,
                                    used_model_names,
                                    Path(orig_name).stem,
                                    cancel_event=cancel_event,
                                    on_cancel_result=_cleanup_tmp_items,
                                )
                            except (zipfile.BadZipFile, zlib.error, RuntimeError) as exc:
                                if cancel_event.is_set() or hub.is_cancelled(job.id):
                                    raise asyncio.CancelledError()
                                raise HTTPException(
                                    status_code=400,
                                    detail=f"压缩包损坏、加密或格式无效（{orig_name}）：{exc}",
                                )
                        finally:
                            try:
                                local_tmp.unlink(missing_ok=True)
                            except Exception:
                                pass
                        if not extracted:
                            raise HTTPException(status_code=400, detail=f"压缩包 {orig_name} 中未找到 .pth 或 .index 文件")
                        saved_items.extend(extracted)
                    else:
                        target_name = orig_name
                        if target_name.lower() in used_model_names:
                            p_obj = Path(orig_name)
                            idx = 2
                            while True:
                                cand = f"{p_obj.stem}_{idx}{p_obj.suffix}"
                                if cand.lower() not in used_model_names:
                                    target_name = cand
                                    break
                                idx += 1
                        used_model_names.add(target_name.lower())
                        saved_items.append({"local_path": str(local_tmp), "original_name": target_name})
                        await _await_thread_cancel_safe(
                            _copy_upload_sync,
                            f_obj.file,
                            local_tmp,
                            cancel_event=cancel_event,
                        )
                    if cancel_event.is_set() or hub.is_cancelled(job.id):
                        raise asyncio.CancelledError()

                raw_folder = raw_folder_input
                if not raw_folder:
                    first_pth = next(
                        (it["original_name"] for it in saved_items if it["original_name"].lower().endswith(".pth")),
                        saved_items[0]["original_name"],
                    )
                    stem = Path(first_pth).stem
                    raw_folder = EPOCH_RE.sub("", stem).strip("_- ") or stem
                return _validate_single_folder_name(_sanitize_local_subfolder(raw_folder), "模型文件夹名")
            except asyncio.CancelledError:
                cancel_event.set()
                raise

        staging_task = asyncio.create_task(_stage_models())
        hub.attach_task(job.id, staging_task)

    disconnect_event = threading.Event()
    try:
        clean_folder = await _await_staging_with_disconnect(
            request, staging_task, cancel_event, disconnect_event
        )
    except asyncio.CancelledError as cancel_exc:
        await _handle_staging_cancel(
            job.id, staging_task, saved_items, cancel_event, disconnect_event, "上传模型任务已取消"
        )
        raise cancel_exc
    except HTTPException as exc:
        _cleanup_tmp_items(saved_items)
        async with _job_lock:
            if not hub.is_cancelling(job.id):
                hub.finish_job(job.id, status="failed", error=str(exc.detail))
        raise
    except Exception as exc:
        _cleanup_tmp_items(saved_items)
        async with _job_lock:
            if not hub.is_cancelling(job.id):
                hub.finish_job(job.id, status="failed", error=str(exc))
        raise HTTPException(status_code=500, detail=str(exc))

    async def _work(job_id: str) -> dict[str, Any]:
        return await gdrive.upload_model_files(cfg, clean_folder, saved_items, job_id=job_id)

    async with _job_lock:
        if hub.is_cancelling(job.id) or hub.is_cancelled(job.id) or job.status != "running":
            _cleanup_tmp_items(saved_items)
            if not hub.is_cancelling(job.id):
                hub.finish_job(job.id, status="cancelled", error="用户手动终止")
            raise HTTPException(status_code=409, detail="上传模型任务已取消")
        job.title = f"直传模型到 {backup_dir}/{clean_folder}（{len(saved_items)} 个文件）"
        hub.emit_event("job", job.to_summary())
        summary = _attach_job_runner(
            job,
            _work,
            cleanup=lambda: _cleanup_tmp_items(saved_items),
        )
    return {"ok": True, "job": summary, "folder_name": clean_folder}


async def _verify_remote_and_auto_stop(
    cfg: AppConfig,
    remote_dir: str,
    written_files: list[dict[str, Any]],
    *,
    auto_stop: bool,
    stop_log_msg: str,
    job_id: str,
    verify_without_stop: bool = False,
) -> None:
    has_written = bool(written_files)
    remote_name = cfg.rclone_remote or "gdrive"
    can_verify = gdrive.is_installed() and gdrive._has_remote(remote_name)

    if not auto_stop:
        if verify_without_stop and has_written and can_verify and not hub.is_cancelled(job_id):
            await gdrive.wait_for_remote_files(
                cfg, remote_dir, written_files, timeout=15.0, interval=2.0, job_id=job_id
            )
        return

    if hub.is_cancelled(job_id):
        return

    if has_written:
        if not can_verify:
            hub.log(
                "本地 rclone 未安装或未授权 Google Drive，无法核验新写入文件是否已在云盘服务端落盘；为防 FUSE 缓存未同步丢歌，已保留 Colab 运行时，请确认云盘后手动释放 GPU。",
                level="warn",
                job_id=job_id,
            )
            return
        if remote_dir.strip("/"):
            dir_count = 1
        else:
            dir_count = len(
                {
                    (rel.rsplit("/", 1)[0] if "/" in rel else "")
                    for item in written_files
                    for rel in [str(item.get("rel_path") or "").replace("\\", "/").strip("/")]
                    if rel
                }
            )
        verify_timeout = min(240.0, 180.0 + 15.0 * max(0, dir_count - 1))
        verified = await gdrive.wait_for_remote_files(
            cfg, remote_dir, written_files, timeout=verify_timeout, job_id=job_id
        )
        if not verified:
            if not hub.is_cancelled(job_id):
                hub.log(
                    "等待 Google Drive 服务端落盘核验超时（文件可能仍在 FUSE 后台同步）；为防丢歌已保留 Colab 运行时，请确认云盘文件齐备后手动释放 GPU。",
                    level="warn",
                    job_id=job_id,
                )
            return

    if not hub.is_cancelled(job_id):
        hub.log(stop_log_msg, job_id=job_id)
        try:
            await colab.stop_session(cfg)
        except Exception as exc:
            hub.log(
                f"任务已完成并确认落盘，但自动释放 Colab GPU 失败，请手动释放或等待空闲守护重试：{exc}",
                level="warn",
                job_id=job_id,
            )


@app.post("/api/uvr/run")
async def run_uvr(req: UVRRunRequest) -> dict[str, Any]:
    touch_activity()
    async with _job_lock:
        _ensure_not_busy()
        clean_batch = _validate_single_folder_name(req.batch_name, "批次文件夹名")

        cfg = load_config()
        cfg.last_batch = clean_batch
        save_config(cfg)
        auto_stop = cfg.auto_stop_after_uvr if req.auto_stop is None else req.auto_stop

        async def _work(job_id: str) -> dict[str, Any]:
            await colab.ensure_ready(cfg, need_gpu=True, job_id=job_id)
            res = await colab.exec_json_script(
                cfg,
                COLAB_SCRIPTS_DIR / "run_uvr_pipeline.py",
                {
                    "folders": cfg.folders.model_dump(),
                    "uvr": cfg.uvr.model_dump(),
                    "batch_name": clean_batch,
                    "overwrite": req.overwrite,
                    "stages": req.stages,
                },
                job_id=job_id,
                stream_logs=True,
            )
            written_files = res.get("written_files") or []
            outer_written_files = res.get("outer_written_files") or []
            verify_files = list(written_files) + list(outer_written_files)
            await _verify_remote_and_auto_stop(
                cfg,
                "",
                verify_files,
                auto_stop=auto_stop,
                stop_log_msg="分离完成，云盘落盘核验通过，按设置自动释放 Colab GPU 运行时...",
                job_id=job_id,
            )
            return res

        summary = _launch_job("uvr", f"三段 UVR 分离：{clean_batch}", _work)
    return {"ok": True, "job": summary}


@app.get("/api/drive/dry-vocals")
async def list_dry_vocals(batch_name: str) -> dict[str, Any]:
    clean_batch = _validate_single_folder_name(batch_name, "批次文件夹名")
    cfg = load_config()
    try:
        return await gdrive.list_dry_vocals(cfg, clean_batch)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/drive/group-gender")
async def apply_gender_grouping(req: GenderGroupRequest) -> dict[str, Any]:
    global _grouping_in_progress
    touch_activity()
    async with _job_lock:
        _ensure_not_busy()
        clean_batch = _validate_single_folder_name(req.batch_name, "批次文件夹名")
        cfg = load_config()
        _grouping_in_progress = True
    try:
        res = await gdrive.apply_gender_grouping(cfg, clean_batch, req.assignments)
        hub.log(
            f"Google Drive 云端秒移分组完成（{clean_batch}）：女声 {res['counts']['female']} 首，男声 {res['counts']['male']} 首。",
            level="success",
        )
        return res
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        async with _job_lock:
            _grouping_in_progress = False


@app.get("/api/applio/models")
async def list_applio_models(force: bool = False) -> dict[str, Any]:
    cfg = load_config()
    try:
        return await gdrive.list_applio_models(cfg, force=force)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/hf/inspect")
async def inspect_hf_models(req: HFInspectRequest) -> dict[str, Any]:
    touch_activity()
    cfg = load_config()
    try:
        result = await inspect_hf_repo(cfg, req.repo_url)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    suggested_name = (result.get("suggested_repo_name") or "").strip()
    auto_filled = False
    if suggested_name:
        try:
            auto_filled, updated_cfg = auto_fill_hf_repo_name(req.repo_url, suggested_name)
        except Exception as exc:
            hub.log(f"自动补填仓库备注名保存失败（不影响本次模型解析）：{exc}", level="warn")
            result["auto_fill_error"] = str(exc)
        else:
            if auto_filled:
                result["auto_filled_repo_name"] = True
                result["hf_model_repos"] = [item.model_dump() for item in updated_cfg.hf_model_repos]
    if not auto_filled:
        result["auto_filled_repo_name"] = False
    return result


@app.post("/api/hf/suggest-name")
async def suggest_hf_models_name(req: HFInspectRequest) -> dict[str, Any]:
    touch_activity()
    cfg = load_config()
    try:
        return await suggest_hf_repo_name(cfg, req.repo_url)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/applio/import-hf")
async def import_hf_models(req: HFImportRequest) -> dict[str, Any]:
    touch_activity()
    async with _job_lock:
        _ensure_not_busy()
        try:
            ref = parse_hf_url(req.repo_url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        clean_folder = _validate_single_folder_name(req.folder_name, "模型文件夹名")
        raw_files = [str(f) for f in req.files if str(f).strip()]
        clean_files: list[str] = []
        for raw in raw_files:
            if raw.startswith("/") or raw.endswith("/") or "\\" in raw:
                raise HTTPException(status_code=400, detail=f"非法仓库文件路径：{raw}")
            parts = raw.split("/")
            if any(part in ("..", ".") or not part for part in parts):
                raise HTTPException(status_code=400, detail=f"非法仓库文件路径：{raw}")
            if Path(raw).suffix.lower() not in (".pth", ".index", ".zip"):
                raise HTTPException(status_code=400, detail=f"仅支持下载 .pth / .index / .zip 文件：{raw}")
            clean_files.append(raw)
        if not clean_files:
            raise HTTPException(status_code=400, detail="请至少选择一个要下载的 .pth / .index / .zip 文件")

        cfg = load_config()
        clean_repo_url = req.repo_url.strip()
        clean_repo_name = (req.repo_name or "").replace("\r", " ").replace("\n", " ").strip()[:64]
        repo_saved = False
        repo_name_updated = False
        if req.save_to_repos and clean_repo_url:
            try:
                new_item = HFModelRepoItem(name=clean_repo_name, url=clean_repo_url)
            except (ValidationError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=f"模型仓库地址格式无效：{exc}")
            norm_target = normalize_hf_repo_identity(new_item.url)
            matched_existing = next(
                (it for it in cfg.hf_model_repos if normalize_hf_repo_identity(it.url) == norm_target),
                None,
            )
            if matched_existing is None:
                if len(cfg.hf_model_repos) < MAX_HF_MODEL_REPOS:
                    cfg.hf_model_repos.append(new_item)
                    if not (cfg.hf_model_repo or "").strip():
                        cfg.hf_model_repo = new_item.url
                    save_config(cfg)
                    repo_saved = True
                else:
                    hub.log(
                        f"已保存的模型仓库列表已达上限 ({MAX_HF_MODEL_REPOS} 条)，未自动追加：{new_item.url}",
                        level="warn",
                    )
            else:
                cfg_dirty = False
                if not (matched_existing.name or "").strip() and new_item.name:
                    matched_existing.name = new_item.name
                    repo_name_updated = True
                    cfg_dirty = True
                if not (cfg.hf_model_repo or "").strip():
                    cfg.hf_model_repo = matched_existing.url
                    cfg_dirty = True
                if cfg_dirty:
                    save_config(cfg)
        revision = (req.revision or ref.revision or "main").strip()
        backup_dir = cfg.folders.applio_backup_dir.strip("/")

        async def _work(job_id: str) -> dict[str, Any]:
            await colab.ensure_ready(cfg, need_gpu=False, job_id=job_id)
            res = await colab.exec_json_script(
                cfg,
                COLAB_SCRIPTS_DIR / "hf_download.py",
                {
                    "repo_id": ref.repo_id,
                    "revision": revision,
                    "folder_name": clean_folder,
                    "files": clean_files,
                    "folders": cfg.folders.model_dump(),
                    "extract_zips": req.extract_zips,
                    "overwrite": req.overwrite,
                },
                job_id=job_id,
                stream_logs=True,
            )
            gdrive.invalidate_cache()
            written_files = res.get("written_files") or [
                {"rel_path": str(name), "size": None} for name in (res.get("saved_files") or [])
            ]
            remote_dir = f"{backup_dir}/{clean_folder}"
            await _verify_remote_and_auto_stop(
                cfg,
                remote_dir,
                written_files,
                auto_stop=req.auto_stop,
                stop_log_msg="模型拉取完成，云盘落盘核验通过，按设置释放 Colab 运行时...",
                job_id=job_id,
                verify_without_stop=True,
            )
            gdrive.invalidate_cache()
            return res

        summary = _launch_job(
            "hf_import",
            f"Colab 拉取 HF 模型到 {backup_dir}/{clean_folder}",
            _work,
        )
    return {
        "ok": True,
        "job": summary,
        "hf_model_repo": cfg.hf_model_repo,
        "hf_model_repos": [item.model_dump() for item in cfg.hf_model_repos],
        "repo_saved": repo_saved,
        "repo_name_updated": repo_name_updated,
    }


@app.post("/api/applio/run")
async def run_applio(req: ApplioRunRequest) -> dict[str, Any]:
    touch_activity()
    async with _job_lock:
        _ensure_not_busy()
        clean_batch = _validate_single_folder_name(req.batch_name, "批次文件夹名")

        enabled_groups = [g for g in req.groups if g.enabled]
        if not enabled_groups:
            raise HTTPException(status_code=400, detail="请至少启用男声或女声中的一个批次")
        for g in enabled_groups:
            if not g.pth_path:
                label = "女声" if g.group == "female" else "男声"
                raise HTTPException(status_code=400, detail=f"请先为【{label}批】选择 AI 翻唱模型")

        cfg = load_config()
        cfg.last_batch = clean_batch
        for g in enabled_groups:
            if g.group == "female" and g.pth_path:
                cfg.last_female_model = g.pth_path
            elif g.group == "male" and g.pth_path:
                cfg.last_male_model = g.pth_path
        save_config(cfg)
        auto_stop = cfg.auto_stop_after_applio if req.auto_stop is None else req.auto_stop

        async def _work(job_id: str) -> dict[str, Any]:
            await colab.ensure_ready(cfg, need_gpu=True, job_id=job_id)
            res = await colab.exec_json_script(
                cfg,
                COLAB_SCRIPTS_DIR / "run_applio_batch.py",
                {
                    "folders": cfg.folders.model_dump(),
                    "batch_name": clean_batch,
                    "groups": [g.model_dump() for g in enabled_groups],
                    "overwrite": req.overwrite,
                    "append_model_name": req.append_model_name,
                },
                job_id=job_id,
                stream_logs=True,
            )
            written_files = res.get("written_files") or []
            remote_dir = f"{cfg.folders.output_dir.strip('/')}/{clean_batch}"
            await _verify_remote_and_auto_stop(
                cfg,
                remote_dir,
                written_files,
                auto_stop=auto_stop,
                stop_log_msg="批量翻唱完成，云盘落盘核验通过，按设置自动释放 Colab GPU 运行时...",
                job_id=job_id,
            )
            return res

        summary = _launch_job("applio", f"Applio 批量翻唱：{clean_batch}", _work)
    return {"ok": True, "job": summary}


@app.get("/api/drive/outputs")
async def list_outputs(batch_name: str) -> dict[str, Any]:
    clean_batch = _validate_single_folder_name(batch_name, "批次文件夹名")
    cfg = load_config()
    try:
        return await gdrive.list_outputs(cfg, clean_batch)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/local/pick-folder")
async def pick_local_folder(req: PickFolderRequest) -> dict[str, Any]:
    """Opens a native Windows folder selection dialog on top of the browser."""
    global _pick_folder_proc
    if _pick_folder_lock.locked():
        raise HTTPException(status_code=409, detail="文件夹选择窗口已打开，请先完成或关闭当前选择框。")

    async with _pick_folder_lock:
        cfg = load_config()
        raw_init = (req.initial_dir or cfg.download_dir or str(DOWNLOADS_DIR)).strip()
        init_dir = str(Path.home())
        if raw_init:
            try:
                cand_init = validate_local_target_dir(raw_init)
                if await asyncio.to_thread(cand_init.is_dir):
                    init_dir = str(cand_init)
            except ValueError:
                pass

        child_env = os.environ.copy()
        child_env["PYTHONUTF8"] = "1"
        child_env["PYTHONIOENCODING"] = "utf-8"
        if getattr(sys, "frozen", False):
            picker_cmd = [sys.executable, "--pick-folder", init_dir]
        elif sys.platform == "darwin":
            applescript = (
                'on run argv\n'
                '  set initDir to POSIX file (item 1 of argv)\n'
                '  try\n'
                '    set chosenFolder to choose folder with prompt "选择翻唱成品保存目录" default location initDir\n'
                '    return POSIX path of chosenFolder\n'
                '  on error number -128\n'
                '    return ""\n'
                '  end try\n'
                'end run'
            )
            picker_cmd = ["osascript", "-e", applescript, init_dir]
        else:
            script = (
                "import json, sys, tkinter as tk\n"
                "from tkinter import filedialog\n"
                "root = tk.Tk()\n"
                "root.withdraw()\n"
                "root.attributes('-topmost', True)\n"
                "root.update()\n"
                "chosen = filedialog.askdirectory(title='选择翻唱成品保存目录', initialdir=sys.argv[1])\n"
                "root.destroy()\n"
                "print(json.dumps({'path': chosen or ''}, ensure_ascii=True))\n"
            )
            picker_cmd = [sys.executable, "-c", script, init_dir]
        proc = await asyncio.create_subprocess_exec(
            *picker_cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=child_env,
        )
        _pick_folder_proc = proc
        try:
            out_bytes, err_bytes = await asyncio.wait_for(proc.communicate(), timeout=300.0)
        except asyncio.TimeoutError:
            await kill_proc_tree_async(proc, hub=hub)
            raise HTTPException(status_code=408, detail="等待选择文件夹超时，请重试。")
        except asyncio.CancelledError:
            with _shield_cancel_scope():
                await kill_proc_tree_async(proc, hub=hub)
            raise
        finally:
            if _pick_folder_proc is proc:
                _pick_folder_proc = None

        if proc.returncode != 0:
            raise HTTPException(
                status_code=500,
                detail=f"无法打开系统文件夹选择框：{err_bytes.decode('utf-8', errors='replace')[:200]}",
            )
        raw_out = out_bytes.decode("utf-8", errors="replace").strip()
        if raw_out.startswith("{"):
            data = json.loads(raw_out or "{}")
            chosen = (data.get("path") or "").strip()
        else:
            chosen = raw_out
        if chosen:
            try:
                validated_chosen = validate_local_target_dir(chosen)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
            chosen = str(validated_chosen)
            if req.save_as_default:
                update_download_dir(chosen)
        return {"ok": True, "path": chosen, "cancelled": not bool(chosen)}


@app.post("/api/drive/download")
async def download_outputs(req: DownloadBatchRequest) -> dict[str, Any]:
    touch_activity()
    async with _job_lock:
        _ensure_not_busy()
        cfg = load_config()
        clean_batch = _validate_single_folder_name(req.batch_name, "批次文件夹名")

        base_dir_str = (req.target_dir or cfg.download_dir or str(DOWNLOADS_DIR)).strip()
        try:
            base_path = validate_local_target_dir(base_dir_str)
            safe_sub = _sanitize_local_subfolder(clean_batch)
            dest_root = validate_local_target_dir(
                (base_path / safe_sub) if req.create_batch_subfolder else base_path
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        if base_dir_str and base_dir_str != cfg.download_dir:
            cfg.download_dir = base_dir_str
            save_config(cfg)

        async def _work(job_id: str) -> dict[str, Any]:
            res = await gdrive.download_outputs(cfg, clean_batch, dest_root, job_id=job_id)
            hub.log(f"全部成品已下载到本地（{res['file_count']} 首）：{dest_root}", level="success", job_id=job_id)
            if req.open_folder and not hub.is_cancelled(job_id):
                resolved_dest = str(dest_root.resolve())
                if os.name == "nt":
                    subprocess.Popen(["explorer", resolved_dest])
                elif sys.platform == "darwin":
                    subprocess.Popen(["open", resolved_dest])
                else:
                    subprocess.Popen(["xdg-open", resolved_dest])
            return res

        summary = _launch_job("download", f"Google Drive 高速直下成品：{clean_batch}", _work)
    return {"ok": True, "job": summary, "dest_dir": str(dest_root)}


@app.get("/api/logs/recent")
async def recent_logs(limit: int = 300) -> dict[str, Any]:
    return {"logs": hub.recent_logs(limit)}


@app.get("/api/events")
async def stream_events(request: Request) -> StreamingResponse:
    async def event_gen():
        if getattr(hub, "_closing", False) or await request.is_disconnected():
            return
        hello = {
            "type": "hello",
            "pending_auth": colab.pending_auth or gdrive.pending_auth,
        }
        yield f"data: {json.dumps(hello, ensure_ascii=False)}\n\n"
        async for item in hub.subscribe():
            if await request.is_disconnected():
                break
            if item is None:
                yield ": ping\n\n"
            else:
                yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")
