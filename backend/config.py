from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.json"
DOWNLOADS_DIR = PROJECT_ROOT / "downloads"
UPLOAD_TMP_DIR = PROJECT_ROOT / ".tmp_uploads"
COLAB_SCRIPTS_DIR = PROJECT_ROOT / "colab_scripts"
FRONTEND_DIR = PROJECT_ROOT / "frontend"
RCLONE_BIN = PROJECT_ROOT / "bin" / "rclone.exe"
RCLONE_CONF = PROJECT_ROOT / "rclone.conf"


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


class UVRModelsConfig(BaseModel):
    stage1_vocal_model: str = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
    stage2_karaoke_model: str = "bs_roformer_karaoke_anvuew.ckpt"
    stage3_dereverb_model: str = "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt"
    output_format: Literal["WAV", "FLAC", "MP3"] = "WAV"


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
    folders: DriveFolderConfig = Field(default_factory=DriveFolderConfig)
    uvr: UVRModelsConfig = Field(default_factory=UVRModelsConfig)
    last_batch: str = ""
    last_female_model: str = ""
    last_male_model: str = ""
    hf_model_repo: str = "https://huggingface.co/nigeiwoguolai/mingqiannailv/tree/main"
    download_dir: str = str(DOWNLOADS_DIR)


_CONFIG_LOAD_WARNING: Optional[str] = None


def consume_config_warning() -> Optional[str]:
    global _CONFIG_LOAD_WARNING
    msg = _CONFIG_LOAD_WARNING
    _CONFIG_LOAD_WARNING = None
    return msg


def load_config() -> AppConfig:
    global _CONFIG_LOAD_WARNING
    if CONFIG_PATH.exists():
        try:
            raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            return AppConfig.model_validate(raw)
        except Exception as exc:
            bak_path = CONFIG_PATH.with_name("config.json.bak")
            try:
                shutil.copyfile(CONFIG_PATH, bak_path)
            except Exception:
                pass
            _CONFIG_LOAD_WARNING = (
                f"读取 config.json 失败（已保留原文件并备份为 config.json.bak），"
                f"当前临时使用默认配置：{exc}"
            )
            return AppConfig()
    cfg = AppConfig()
    save_config(cfg)
    return cfg


def save_config(cfg: AppConfig) -> AppConfig:
    CONFIG_PATH.write_text(
        json.dumps(cfg.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return cfg
