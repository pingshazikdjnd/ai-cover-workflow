from __future__ import annotations

import json
import os
import re
import shutil
import sys
import threading
import uuid
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

SAFE_IDENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
DEFAULT_HF_MODEL_REPO = "https://huggingface.co/nigeiwoguolai/mingqiannailv/tree/main"
DEFAULT_HF_MODEL_REPOS: tuple[dict[str, str], ...] = (
    {
        "name": "明前奶绿",
        "url": "https://huggingface.co/nigeiwoguolai/mingqiannailv/tree/main",
    },
    {
        "name": "恬豆发芽了-营业",
        "url": "https://huggingface.co/nigeiwoguolai/tian_dou_fa_ya_le_ying_ye/tree/main",
    },
    {
        "name": "恬豆发芽了-豆姐 v2",
        "url": "https://huggingface.co/nigeiwoguolai/tiandoufayaledoujie_v2/tree/main",
    },
)
MAX_HF_MODEL_REPOS = 50

def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def _is_dir_writable(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / f".write_test_{os.getpid()}_{uuid.uuid4().hex}.tmp"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except Exception:
        return False


def _resolve_resource_root() -> Path:
    if is_frozen():
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass).resolve()
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def _resolve_data_root() -> Path:
    override = (os.environ.get("AI_COVER_DATA_DIR") or "").strip()
    if override:
        return Path(override).expanduser().resolve()
    if not is_frozen():
        return Path(__file__).resolve().parent.parent
    if sys.platform == "darwin":
        return (Path.home() / "Library" / "Application Support" / "AICoverWorkflow").resolve()
    if os.name == "nt":
        exe_dir = Path(sys.executable).resolve().parent
        if _is_dir_writable(exe_dir):
            return exe_dir
        local_app = (os.environ.get("LOCALAPPDATA") or "").strip()
        base = Path(local_app) if local_app else (Path.home() / "AppData" / "Local")
        return (base / "AICoverWorkflow").resolve()
    xdg = (os.environ.get("XDG_DATA_HOME") or "").strip()
    base = Path(xdg) if xdg else (Path.home() / ".local" / "share")
    return (base / "ai-cover-workflow").resolve()


RESOURCE_ROOT = _resolve_resource_root()
DATA_ROOT = _resolve_data_root()
PROJECT_ROOT = DATA_ROOT
CONFIG_PATH = DATA_ROOT / "config.json"
DOWNLOADS_DIR = DATA_ROOT / "downloads"
UPLOAD_TMP_DIR = DATA_ROOT / ".tmp_uploads"
COLAB_SCRIPTS_DIR = RESOURCE_ROOT / "colab_scripts"
FRONTEND_DIR = RESOURCE_ROOT / "frontend"
BUNDLED_BIN_DIR = RESOURCE_ROOT / "bin"
RCLONE_BIN = DATA_ROOT / "bin" / ("rclone.exe" if os.name == "nt" else "rclone")
RCLONE_CONF = DATA_ROOT / "rclone.conf"
GPU_STATE_PATH = DATA_ROOT / ".gpu_state.json"
GPU_REAPER_LOG_PATH = DATA_ROOT / ".gpu_reaper.log"


class DriveFolderConfig(BaseModel):
    drive_root: str = "/content/drive/MyDrive"
    music_dir: str = "music"
    vocal_sep_dir: str = "Vocal and Instrumental Separation"
    deharmony_dir: str = "De-harmony"
    dereverb_dir: str = "De-reverb"
    output_dir: str = "推理后音频"
    applio_backup_dir: str = "ApplioBackup"

    @model_validator(mode="after")
    def _normalize_paths(self) -> "DriveFolderConfig":
        self.drive_root = "/" + self.drive_root.strip().strip("/")
        for field_name in (
            "music_dir",
            "vocal_sep_dir",
            "deharmony_dir",
            "dereverb_dir",
            "output_dir",
            "applio_backup_dir",
        ):
            val = getattr(self, field_name).strip().strip("/")
            if not val or val in (".", "..") or ".." in val or "\\" in val:
                raise ValueError(f"无效的 Google Drive 目录名: {field_name}={getattr(self, field_name)!r}")
            setattr(self, field_name, val)
        return self


def normalize_uvr_stem_tag(v: str) -> str:
    s = v.strip()
    if len(s) >= 2 and (
        (s.startswith("(") and s.endswith(")"))
        or (s.startswith("（") and s.endswith("）"))
    ):
        s = s[1:-1].strip()
    return s


def validate_uvr_stem_tag(v: str, stage_label: str) -> str:
    if not isinstance(v, str):
        raise ValueError(f"{stage_label}保留标签必须是字符串")
    if any(ord(ch) < 32 for ch in v):
        raise ValueError(f"{stage_label}保留标签不能包含换行或控制字符")
    cleaned = normalize_uvr_stem_tag(v)
    if not cleaned:
        return ""
    if len(cleaned) > 64:
        raise ValueError(f"{stage_label}保留标签长度不能超过 64 个字符")
    if "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        raise ValueError(f"{stage_label}保留标签不能包含路径分隔符（/、\\）或 ..")
    if any(ch in cleaned for ch in ("(", ")", "（", "）")):
        raise ValueError(f"{stage_label}保留标签无需填写括号（请直接填写标签名，如 Vocals 或 noreverb）")
    return cleaned


class UVRModelsConfig(BaseModel):
    stage1_vocal_model: str = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
    stage2_karaoke_model: str = "bs_roformer_karaoke_anvuew.ckpt"
    stage3_dereverb_model: str = "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt"
    output_format: Literal["WAV", "FLAC", "MP3"] = "WAV"
    stage1_discard_filtered: bool = False
    stage2_discard_filtered: bool = False
    stage3_discard_filtered: bool = False
    stage1_stem_tag: str = ""
    stage2_stem_tag: str = ""
    stage3_stem_tag: str = ""

    @field_validator("stage1_stem_tag", "stage2_stem_tag", "stage3_stem_tag", mode="before")
    @classmethod
    def _normalize_stem_tag(cls, v: object) -> str:
        if v is None:
            return ""
        if not isinstance(v, str):
            raise ValueError("UVR 保留标签必须是字符串")
        if any(ord(ch) < 32 for ch in v):
            return v
        return normalize_uvr_stem_tag(v)


class HFModelRepoItem(BaseModel):
    name: str = ""
    url: str

    @field_validator("name")
    @classmethod
    def _validate_name(cls, v: str) -> str:
        if not isinstance(v, str):
            raise ValueError("仓库备注名必须是字符串")
        if "\r" in v or "\n" in v:
            raise ValueError("仓库备注名不能包含换行符 (\\r 或 \\n)")
        cleaned = v.strip()
        if len(cleaned) > 64:
            raise ValueError("仓库备注名长度不能超过 64 个字符")
        return cleaned

    @field_validator("url")
    @classmethod
    def _validate_url(cls, v: str) -> str:
        if not isinstance(v, str):
            raise ValueError("仓库地址必须是字符串")
        if "\r" in v or "\n" in v:
            raise ValueError("仓库地址不能包含换行符 (\\r 或 \\n)")
        cleaned = v.strip()
        if len(cleaned) > 512:
            raise ValueError("仓库地址长度不能超过 512 个字符")
        return cleaned


class AppConfig(BaseModel):
    proxy_url: str = ""
    rclone_remote: str = "gdrive"
    rclone_client_id: str = ""
    rclone_client_secret: str = ""
    session_name: str = "ai-cover"
    gpu_type: Literal["T4", "L4", "A100", "H100", "CPU"] = "T4"
    high_mem: bool = False
    auto_stop_after_uvr: bool = False
    auto_stop_after_applio: bool = True
    idle_timeout_minutes: int = Field(default=15, ge=0, le=1440)
    no_client_timeout_minutes: int = Field(default=5, ge=0, le=1440)
    folders: DriveFolderConfig = Field(default_factory=DriveFolderConfig)
    uvr: UVRModelsConfig = Field(default_factory=UVRModelsConfig)
    last_batch: str = ""
    last_female_model: str = ""
    last_male_model: str = ""
    hf_model_repo: str = DEFAULT_HF_MODEL_REPO
    hf_model_repos: list[HFModelRepoItem] = Field(default_factory=list)
    download_dir: str = str(DOWNLOADS_DIR)

    @model_validator(mode="before")
    @classmethod
    def _migrate_hf_model_repos(cls, data):
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "hf_model_repos" not in out:
            if "hf_model_repo" not in out:
                out["hf_model_repos"] = [dict(item) for item in DEFAULT_HF_MODEL_REPOS]
            else:
                raw_default = out.get("hf_model_repo")
                default_url = raw_default.strip() if isinstance(raw_default, str) else ""
                if isinstance(raw_default, str):
                    out["hf_model_repo"] = default_url
                out["hf_model_repos"] = [{"name": "", "url": default_url}] if default_url else []
        return out

    @model_validator(mode="after")
    def _sync_hf_model_repo_default(self) -> "AppConfig":
        from backend.hf_manager import normalize_hf_repo_identity

        valid_items = [item for item in self.hf_model_repos if (item.url or "").strip()]
        if not valid_items:
            self.hf_model_repo = ""
            return self
        cur_url = (self.hf_model_repo or "").strip()
        cur_norm = normalize_hf_repo_identity(cur_url) if cur_url else ""
        matched = next(
            (
                item
                for item in valid_items
                if item.url == cur_url or (cur_norm and normalize_hf_repo_identity(item.url) == cur_norm)
            ),
            None,
        )
        self.hf_model_repo = matched.url if matched else valid_items[0].url
        return self

    @field_validator("session_name", "rclone_remote")
    @classmethod
    def _validate_safe_ident(cls, v: str, info) -> str:
        if not isinstance(v, str) or not SAFE_IDENT_RE.fullmatch(v):
            raise ValueError(
                f"{info.field_name} 只能以字母或数字开头，长度 1~64，且仅允许字母、数字、点、下划线或连字符: {v!r}"
            )
        return v

    @field_validator("rclone_client_id", "rclone_client_secret")
    @classmethod
    def _validate_no_newline(cls, v: str, info) -> str:
        if not isinstance(v, str):
            raise ValueError(f"{info.field_name} 必须是字符串")
        if "\r" in v or "\n" in v:
            raise ValueError(f"{info.field_name} 不能包含换行符 (\\r 或 \\n)")
        return v


_CONFIG_LOAD_WARNING: Optional[str] = None
_CONFIG_LOCK = threading.Lock()


def consume_config_warning() -> Optional[str]:
    global _CONFIG_LOAD_WARNING
    msg = _CONFIG_LOAD_WARNING
    _CONFIG_LOAD_WARNING = None
    return msg


def _save_config_unlocked(cfg: AppConfig) -> AppConfig:
    payload = json.dumps(cfg.model_dump(), ensure_ascii=False, indent=2)
    tmp_path = CONFIG_PATH.with_name(f".{CONFIG_PATH.name}.{uuid.uuid4().hex}.tmp")
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tmp_path.open("w", encoding="utf-8", newline="\n") as fp:
            fp.write(payload)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_path, CONFIG_PATH)
    finally:
        tmp_path.unlink(missing_ok=True)
    return cfg


def _load_config_from_disk_unlocked() -> AppConfig:
    global _CONFIG_LOAD_WARNING
    try:
        raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            raw = dict(raw)
            if "hf_model_repos" in raw:
                raw_repos = raw["hf_model_repos"]
                if isinstance(raw_repos, list):
                    cleaned_repos = []
                    for entry in raw_repos:
                        try:
                            cleaned_repos.append(HFModelRepoItem.model_validate(entry).model_dump())
                        except Exception:
                            continue
                    raw["hf_model_repos"] = cleaned_repos
                else:
                    raw.pop("hf_model_repos", None)
            if "hf_model_repos" not in raw:
                raw_default = raw.get("hf_model_repo")
                if isinstance(raw_default, str) and raw_default.strip():
                    try:
                        HFModelRepoItem.model_validate({"name": "", "url": raw_default})
                    except Exception:
                        raw["hf_model_repo"] = ""
                        raw["hf_model_repos"] = []
        return AppConfig.model_validate(raw)
    except Exception as exc:
        bak_path = CONFIG_PATH.with_name("config.json.bak")
        try:
            if CONFIG_PATH.exists() and CONFIG_PATH.stat().st_size > 0:
                shutil.copyfile(CONFIG_PATH, bak_path)
        except Exception:
            pass
        _CONFIG_LOAD_WARNING = (
            f"读取 config.json 失败（已保留原文件并备份为 config.json.bak），"
            f"当前临时使用默认配置：{exc}"
        )
        return AppConfig()


def load_config() -> AppConfig:
    with _CONFIG_LOCK:
        if CONFIG_PATH.exists():
            return _load_config_from_disk_unlocked()
        cfg = AppConfig()
        return _save_config_unlocked(cfg)


def save_config(cfg: AppConfig) -> AppConfig:
    with _CONFIG_LOCK:
        return _save_config_unlocked(cfg)


def auto_fill_hf_repo_name(repo_url: str, suggested_name: str) -> tuple[bool, AppConfig]:
    """Atomically fills a blank remark name for an already-saved HF repo without overwriting manual names."""
    from backend.hf_manager import normalize_hf_repo_identity

    clean_name = (suggested_name or "").strip()
    norm_target = normalize_hf_repo_identity(repo_url)
    with _CONFIG_LOCK:
        if not CONFIG_PATH.exists():
            return False, AppConfig()
        cfg = _load_config_from_disk_unlocked()
        if not clean_name or not norm_target:
            return False, cfg
        changed = False
        for item in cfg.hf_model_repos:
            if normalize_hf_repo_identity(item.url) == norm_target:
                if not (item.name or "").strip():
                    try:
                        validated = HFModelRepoItem(name=clean_name, url=item.url)
                    except Exception:
                        return False, cfg
                    if validated.name:
                        item.name = validated.name
                        changed = True
                break
        if changed:
            _save_config_unlocked(cfg)
        return changed, cfg


def update_download_dir(download_dir: str) -> AppConfig:
    """Atomically updates only download_dir on the latest on-disk config."""
    with _CONFIG_LOCK:
        cfg = _load_config_from_disk_unlocked() if CONFIG_PATH.exists() else AppConfig()
        cfg.download_dir = download_dir
        return _save_config_unlocked(cfg)
