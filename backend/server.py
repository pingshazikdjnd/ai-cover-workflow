from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import uuid
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.colab_manager import ColabManager
from backend.drive_manager import AUDIO_EXTS, DriveManager
from backend.hf_manager import EPOCH_RE, inspect_hf_repo, parse_hf_url
from backend.config import (
    AppConfig,
    COLAB_SCRIPTS_DIR,
    DOWNLOADS_DIR,
    FRONTEND_DIR,
    UPLOAD_TMP_DIR,
    consume_config_warning,
    load_config,
    save_config,
)
from backend.jobs import LogHub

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


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _disable_windows_quick_edit()
    load_config()
    cfg_warn = consume_config_warning()
    if cfg_warn:
        hub.log(cfg_warn, level="error")
    # Clean leftover temp uploads from any previous abrupt shutdown
    if UPLOAD_TMP_DIR.exists():
        for p in UPLOAD_TMP_DIR.iterdir():
            try:
                if p.is_file():
                    p.unlink(missing_ok=True)
            except Exception:
                pass
    if os.environ.get("AI_COVER_OPEN_BROWSER") == "1" and os.name == "nt":
        url = os.environ.get("AI_COVER_URL", "http://127.0.0.1:8765")

        async def _open_browser_soon() -> None:
            await asyncio.sleep(0.35)
            try:
                os.startfile(url)
            except Exception:
                pass

        asyncio.create_task(_open_browser_soon())
    yield


app = FastAPI(title="AI Cover Workflow Console", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$",
    allow_methods=["GET", "POST", "PUT", "OPTIONS"],
    allow_headers=["*"],
)

hub = LogHub()
colab = ColabManager(hub)
gdrive = DriveManager(hub)
_pick_folder_lock = asyncio.Lock()
_upload_staging_lock = asyncio.Lock()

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


def _copy_upload_sync(src_file: Any, dst_path: Path) -> None:
    with dst_path.open("wb") as out_fp:
        shutil.copyfileobj(src_file, out_fp)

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


class PickFolderRequest(BaseModel):
    initial_dir: Optional[str] = None
    save_as_default: bool = True


def _ensure_not_busy() -> None:
    if hub.active_job_id is not None:
        active = hub.jobs.get(hub.active_job_id)
        if active and active.status == "running":
            raise HTTPException(
                status_code=409,
                detail=f"已有任务正在运行：{active.title}，请等待完成或先点击停止。",
            )


def _launch_job(
    kind: str,
    title: str,
    coro_factory: Callable[[str], Awaitable[Any]],
    *,
    cleanup: Optional[Callable[[], None]] = None,
) -> dict[str, Any]:
    job = hub.create_job(kind, title)

    async def _runner() -> None:
        try:
            res = await coro_factory(job.id)
            if hub.is_cancelled(job.id):
                hub.finish_job(job.id, status="cancelled", error="用户手动终止")
            else:
                hub.finish_job(job.id, status="succeeded", result=res)
        except asyncio.CancelledError:
            hub.finish_job(job.id, status="cancelled", error="用户手动终止")
        except Exception as exc:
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


@app.get("/api/config")
async def get_config() -> dict[str, Any]:
    cfg = load_config()
    return {
        "config": cfg.model_dump(),
        "applio_presets": APPLIO_BUILT_IN_PRESETS,
        "formant_presets": APPLIO_FORMANT_PRESETS,
        "uvr_model_choices": UVR_MODEL_CHOICES,
    }


@app.put("/api/config")
async def update_config(new_cfg: AppConfig) -> dict[str, Any]:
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
    old_cfg = load_config()
    saved = save_config(new_cfg)
    drive_settings_changed = (
        old_cfg.proxy_url != saved.proxy_url
        or old_cfg.rclone_remote != saved.rclone_remote
        or old_cfg.rclone_client_id != saved.rclone_client_id
        or old_cfg.rclone_client_secret != saved.rclone_client_secret
        or old_cfg.folders != saved.folders
    )
    if drive_settings_changed:
        gdrive.invalidate_cache()
    if old_cfg.proxy_url != saved.proxy_url or old_cfg.session_name != saved.session_name:
        colab.invalidate_status_cache()
    hub.log("配置已保存。", level="success")
    return {"config": saved.model_dump()}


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
        }
    else:
        status = colab_res
        status["pending_auth"] = colab.pending_auth or gdrive.pending_auth

    if isinstance(drive_res, Exception):
        status["gdrive"] = {"installed": gdrive.is_installed(), "connected": False, "error": str(drive_res)}
    else:
        status["gdrive"] = drive_res

    active_job = hub.last_job_summary()
    return {
        "status": status,
        "active_job": active_job,
        "recent_jobs": hub.recent_jobs(8),
    }


@app.post("/api/tools/install-rclone")
async def install_rclone_tool() -> dict[str, Any]:
    _ensure_not_busy()
    cfg = load_config()

    async def _work(job_id: str) -> dict[str, Any]:
        return await gdrive.install_rclone(cfg, job_id=job_id)

    summary = _launch_job("install", "自动下载官方 rclone 到 bin/", _work)
    return {"ok": True, "job": summary}


@app.post("/api/tools/install-colab")
async def install_colab_tool() -> dict[str, Any]:
    _ensure_not_busy()
    cfg = load_config()

    async def _work(job_id: str) -> dict[str, Any]:
        return await colab.install_colab_cli(cfg, job_id=job_id)

    summary = _launch_job("install", "自动安装 google-colab-cli", _work)
    return {"ok": True, "job": summary}


@app.post("/api/drive/auth")
async def drive_auth() -> dict[str, Any]:
    cfg = load_config()
    try:
        return await gdrive.start_auth(cfg)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/auth/login")
async def auth_login() -> dict[str, Any]:
    cfg = load_config()
    try:
        return await colab.start_oauth_login(cfg)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/auth/submit")
async def auth_submit(req: AuthSubmitRequest) -> dict[str, Any]:
    return await colab.submit_auth_input(req.value)


@app.post("/api/auth/logout")
async def auth_logout() -> dict[str, Any]:
    cfg = load_config()
    try:
        msg = await colab.logout(cfg)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"ok": True, "message": msg}


@app.post("/api/session/start")
async def session_start(req: SessionStartRequest) -> dict[str, Any]:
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
    _ensure_not_busy()
    cfg = load_config()

    async def _work(job_id: str) -> dict[str, Any]:
        return await colab.mount_drive(cfg, job_id=job_id)

    summary = _launch_job("mount", "挂载 Google Drive", _work)
    return {"ok": True, "job": summary}


@app.post("/api/session/stop")
async def session_stop(stop_all: bool = False) -> dict[str, Any]:
    _ensure_not_busy()
    cfg = load_config()
    try:
        msg = await colab.stop_session(cfg, stop_all=stop_all)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"ok": True, "message": msg}


@app.post("/api/jobs/cancel")
async def cancel_job() -> dict[str, Any]:
    cfg = load_config()
    cancelled = hub.cancel_active_job("用户手动终止")
    k1 = await colab.cancel_active(cfg)
    k2 = await gdrive.cancel_active()
    return {"ok": True, "killed": cancelled or k1 or k2}


@app.get("/api/drive/batches")
async def list_drive_batches() -> dict[str, Any]:
    cfg = load_config()
    try:
        return await gdrive.list_batches(cfg)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/drive/batch-detail")
async def get_drive_batch_detail(batch_name: str) -> dict[str, Any]:
    clean_batch = _validate_single_folder_name(batch_name, "批次文件夹名")
    cfg = load_config()
    try:
        return await gdrive.get_batch_detail(cfg, clean_batch)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


def _validate_single_folder_name(raw_name: str, label: str = "文件夹名") -> str:
    clean = raw_name.strip("/")
    if not clean.strip() or clean.strip() in (".", ".."):
        raise HTTPException(status_code=400, detail=f"{label}不能为空或为 . / ..")
    if "/" in clean or "\\" in clean or ".." in clean or ":" in clean:
        raise HTTPException(status_code=400, detail=f"{label}不能包含斜杠、冒号或 ..")
    return clean


def _cleanup_tmp_items(items: list[dict[str, str]]) -> None:
    for item in items:
        try:
            Path(item["local_path"]).unlink(missing_ok=True)
        except Exception:
            pass


def _extract_model_zip_sync(zip_path: Path, tmp_dir: Path) -> list[dict[str, str]]:
    extracted: list[dict[str, str]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        candidates = []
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
                candidates.append((info, orig_name, ext))

        non_d_pths = [c for c in candidates if c[2] == ".pth" and not c[1].startswith(("D_", "f0D"))]
        for info, orig_name, ext in candidates:
            if ext == ".pth" and non_d_pths and orig_name.startswith(("D_", "f0D")):
                continue
            local_tmp = tmp_dir / f"{uuid.uuid4().hex}{ext}"
            with zf.open(info) as src_fp, local_tmp.open("wb") as out_fp:
                shutil.copyfileobj(src_fp, out_fp)
            extracted.append({"local_path": str(local_tmp), "original_name": orig_name})
    return extracted


@app.post("/api/drive/upload")
async def upload_to_batch(
    batch_name: str = Form(...),
    files: list[UploadFile] = File(...),
) -> dict[str, Any]:
    if _upload_staging_lock.locked():
        raise HTTPException(status_code=409, detail="已有文件正在暂存准备上传，请稍候。")
    async with _upload_staging_lock:
        _ensure_not_busy()
        clean_batch = _validate_single_folder_name(batch_name, "批次文件夹名")
        if not files:
            raise HTTPException(status_code=400, detail="请至少选择一首歌曲")

        cfg = load_config()
        cfg.last_batch = clean_batch
        save_config(cfg)

        UPLOAD_TMP_DIR.mkdir(parents=True, exist_ok=True)
        saved_items: list[dict[str, str]] = []
        try:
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
                local_tmp = UPLOAD_TMP_DIR / f"{uuid.uuid4().hex}{ext}"
                await asyncio.to_thread(_copy_upload_sync, f.file, local_tmp)
                saved_items.append({"local_path": str(local_tmp), "original_name": orig_name})
        except Exception:
            _cleanup_tmp_items(saved_items)
            raise

        async def _work(job_id: str) -> dict[str, Any]:
            return await gdrive.upload_files(cfg, clean_batch, saved_items, job_id=job_id)

        summary = _launch_job(
            "upload",
            f"Google Drive 直传 {len(saved_items)} 首到 music/{clean_batch}",
            _work,
            cleanup=lambda: _cleanup_tmp_items(saved_items),
        )
        return {"ok": True, "job": summary}


@app.post("/api/drive/upload-model")
async def upload_model_to_drive(
    folder_name: str = Form(""),
    files: list[UploadFile] = File(...),
) -> dict[str, Any]:
    if _upload_staging_lock.locked():
        raise HTTPException(status_code=409, detail="已有文件正在暂存准备上传，请稍候。")
    async with _upload_staging_lock:
        _ensure_not_busy()
        if not files:
            raise HTTPException(status_code=400, detail="请至少选择一个 .pth、.index 或 .zip 模型文件")

        UPLOAD_TMP_DIR.mkdir(parents=True, exist_ok=True)
        saved_items: list[dict[str, str]] = []
        try:
            for f in files:
                orig_name = Path(f.filename or "").name
                ext = Path(orig_name).suffix.lower()
                if ext not in (".pth", ".index", ".zip"):
                    raise HTTPException(
                        status_code=400,
                        detail=f"不支持的模型文件格式：{orig_name or '未知'}（仅支持 .pth / .index / .zip）",
                    )
                local_tmp = UPLOAD_TMP_DIR / f"{uuid.uuid4().hex}{ext}"
                await asyncio.to_thread(_copy_upload_sync, f.file, local_tmp)
                if ext == ".zip":
                    try:
                        extracted = await asyncio.to_thread(_extract_model_zip_sync, local_tmp, UPLOAD_TMP_DIR)
                    except zipfile.BadZipFile:
                        raise HTTPException(status_code=400, detail=f"压缩包损坏或格式无效：{orig_name}")
                    finally:
                        local_tmp.unlink(missing_ok=True)
                    if not extracted:
                        raise HTTPException(status_code=400, detail=f"压缩包 {orig_name} 中未找到 .pth 或 .index 文件")
                    saved_items.extend(extracted)
                else:
                    saved_items.append({"local_path": str(local_tmp), "original_name": orig_name})

            raw_folder = folder_name.strip()
            if not raw_folder:
                first_pth = next(
                    (it["original_name"] for it in saved_items if it["original_name"].lower().endswith(".pth")),
                    saved_items[0]["original_name"],
                )
                stem = Path(first_pth).stem
                raw_folder = EPOCH_RE.sub("", stem).strip("_- ") or stem
            clean_folder = _validate_single_folder_name(_sanitize_local_subfolder(raw_folder), "模型文件夹名")
        except Exception:
            _cleanup_tmp_items(saved_items)
            raise

        cfg = load_config()
        backup_dir = cfg.folders.applio_backup_dir.strip("/")

        async def _work(job_id: str) -> dict[str, Any]:
            return await gdrive.upload_model_files(cfg, clean_folder, saved_items, job_id=job_id)

        summary = _launch_job(
            "upload_model",
            f"直传模型到 {backup_dir}/{clean_folder}（{len(saved_items)} 个文件）",
            _work,
            cleanup=lambda: _cleanup_tmp_items(saved_items),
        )
        return {"ok": True, "job": summary, "folder_name": clean_folder}


@app.post("/api/uvr/run")
async def run_uvr(req: UVRRunRequest) -> dict[str, Any]:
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
        if auto_stop and not hub.is_cancelled(job_id):
            hub.log("分离完成，按设置自动释放 Colab GPU 运行时...", job_id=job_id)
            await colab.stop_session(cfg)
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
    clean_batch = _validate_single_folder_name(req.batch_name, "批次文件夹名")
    cfg = load_config()
    try:
        res = await gdrive.apply_gender_grouping(cfg, clean_batch, req.assignments)
        hub.log(
            f"Google Drive 云端秒移分组完成（{clean_batch}）：女声 {res['counts']['female']} 首，男声 {res['counts']['male']} 首。",
            level="success",
        )
        return res
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/applio/models")
async def list_applio_models(force: bool = False) -> dict[str, Any]:
    cfg = load_config()
    try:
        return await gdrive.list_applio_models(cfg, force=force)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/hf/inspect")
async def inspect_hf_models(req: HFInspectRequest) -> dict[str, Any]:
    cfg = load_config()
    try:
        return await inspect_hf_repo(cfg, req.repo_url)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/applio/import-hf")
async def import_hf_models(req: HFImportRequest) -> dict[str, Any]:
    _ensure_not_busy()
    try:
        ref = parse_hf_url(req.repo_url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    clean_folder = _validate_single_folder_name(req.folder_name, "模型文件夹名")
    clean_files = [str(f).strip("/") for f in req.files if str(f).strip("/")]
    if not clean_files:
        raise HTTPException(status_code=400, detail="请至少选择一个要下载的 .pth / .index / .zip 文件")
    for rel in clean_files:
        if ".." in rel or rel.startswith("/") or "\\" in rel:
            raise HTTPException(status_code=400, detail=f"非法仓库文件路径：{rel}")
        if Path(rel).suffix.lower() not in (".pth", ".index", ".zip"):
            raise HTTPException(status_code=400, detail=f"仅支持下载 .pth / .index / .zip 文件：{rel}")

    cfg = load_config()
    cfg.hf_model_repo = req.repo_url.strip()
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
        if gdrive.is_installed() and gdrive._has_remote(cfg.rclone_remote or "gdrive"):
            for _attempt in range(3):
                if hub.is_cancelled(job_id):
                    break
                try:
                    scanned = await gdrive.list_applio_models(cfg, force=True)
                    if any(m.get("folder") == clean_folder for m in scanned.get("models") or []):
                        break
                except Exception:
                    pass
                await asyncio.sleep(1.5)
        if req.auto_stop and not hub.is_cancelled(job_id):
            hub.log("模型拉取完成，按设置释放 Colab 运行时...", job_id=job_id)
            await colab.stop_session(cfg)
        return res

    summary = _launch_job(
        "hf_import",
        f"Colab 拉取 HF 模型到 {backup_dir}/{clean_folder}",
        _work,
    )
    return {"ok": True, "job": summary}


@app.post("/api/applio/run")
async def run_applio(req: ApplioRunRequest) -> dict[str, Any]:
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
        if auto_stop and not hub.is_cancelled(job_id):
            hub.log("批量翻唱完成，按设置自动释放 Colab GPU 运行时...", job_id=job_id)
            await colab.stop_session(cfg)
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
    if _pick_folder_lock.locked():
        raise HTTPException(status_code=409, detail="文件夹选择窗口已打开，请先完成或关闭当前选择框。")

    async with _pick_folder_lock:
        cfg = load_config()
        init_dir = (req.initial_dir or cfg.download_dir or str(DOWNLOADS_DIR)).strip()
        if not Path(init_dir).is_dir():
            init_dir = str(Path.home())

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
        child_env = os.environ.copy()
        child_env["PYTHONUTF8"] = "1"
        child_env["PYTHONIOENCODING"] = "utf-8"
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            script,
            init_dir,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=child_env,
        )
        try:
            out_bytes, err_bytes = await asyncio.wait_for(proc.communicate(), timeout=300.0)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            raise HTTPException(status_code=408, detail="等待选择文件夹超时，请重试。")

        if proc.returncode != 0:
            raise HTTPException(
                status_code=500,
                detail=f"无法打开系统文件夹选择框：{err_bytes.decode('utf-8', errors='replace')[:200]}",
            )
        data = json.loads(out_bytes.decode("utf-8", errors="replace").strip() or "{}")
        chosen = (data.get("path") or "").strip()
        if chosen:
            chosen = str(Path(chosen))
            if req.save_as_default:
                cfg.download_dir = chosen
                save_config(cfg)
        return {"ok": True, "path": chosen, "cancelled": not bool(chosen)}


@app.post("/api/drive/download")
async def download_outputs(req: DownloadBatchRequest) -> dict[str, Any]:
    _ensure_not_busy()
    cfg = load_config()
    clean_batch = _validate_single_folder_name(req.batch_name, "批次文件夹名")

    base_dir_str = (req.target_dir or cfg.download_dir or str(DOWNLOADS_DIR)).strip()
    if base_dir_str and base_dir_str != cfg.download_dir:
        cfg.download_dir = base_dir_str
        save_config(cfg)

    base_path = Path(base_dir_str)
    safe_sub = _sanitize_local_subfolder(clean_batch)
    dest_root = (base_path / safe_sub) if req.create_batch_subfolder else base_path

    async def _work(job_id: str) -> dict[str, Any]:
        res = await gdrive.download_outputs(cfg, clean_batch, dest_root, job_id=job_id)
        hub.log(f"全部成品已下载到本地（{res['file_count']} 首）：{dest_root}", level="success", job_id=job_id)
        if req.open_folder and os.name == "nt" and not hub.is_cancelled(job_id):
            subprocess.Popen(["explorer", str(dest_root.resolve())])
        return res

    summary = _launch_job("download", f"Google Drive 高速直下成品：{clean_batch}", _work)
    return {"ok": True, "job": summary, "dest_dir": str(dest_root)}


@app.get("/api/logs/recent")
async def recent_logs(limit: int = 300) -> dict[str, Any]:
    return {"logs": hub.recent_logs(limit)}


@app.get("/api/events")
async def stream_events() -> StreamingResponse:
    async def event_gen():
        hello = {
            "type": "hello",
            "pending_auth": colab.pending_auth or gdrive.pending_auth,
        }
        yield f"data: {json.dumps(hello, ensure_ascii=False)}\n\n"
        async for item in hub.subscribe():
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
