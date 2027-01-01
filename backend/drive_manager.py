from __future__ import annotations

import asyncio
import collections
import configparser
import datetime
import hashlib
import http.client
import json
import os
import platform
import posixpath
import re
import shutil
import socket
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
import zlib
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from backend import config as cfg_mod
from backend.config import AppConfig, PROJECT_ROOT, RCLONE_BIN, RCLONE_CONF
from backend.jobs import LogHub
from backend.proc_utils import kill_pid_tree_sync, kill_proc_tree_async, wait_proc_safe

AUDIO_EXTS = {
    ".wav",
    ".mp3",
    ".flac",
    ".m4a",
    ".ogg",
    ".aac",
    ".opus",
    ".wma",
    ".mp4",
    ".mkv",
    ".webm",
}
ARCHIVE_EXTS = {".zip", ".rar", ".7z", ".tar", ".gz"}
_DRIVE_FOLDER_ID_RE = re.compile(r"^[A-Za-z0-9_-]{10,128}$")
_DRIVE_BARE_FOLDER_ID_RE = re.compile(r"^[A-Za-z0-9_-]{18,128}$")
_DRIVE_RESOURCE_KEY_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
SKIP_MODEL_DIRS = {
    ".ipynb_checkpoints",
    "__pycache__",
    "reference",
    "mute",
    "mute_spin",
    "mute_spin-v2",
}
EPOCH_SUFFIX_RE = re.compile(r"(?:^|[_-])(\d+)e(?:_(\d+)s)?(?=[_.-]|$)", re.IGNORECASE)
RCLONE_AUTH_URL_RE = re.compile(r"http://127\.0\.0\.1:\d+/auth\S+")
TOKEN_BLOCK_RE = re.compile(r"--->\s*(\{[\s\S]*?\})\s*<---End paste")
RCLONE_STATS_RE = re.compile(
    r"INFO\s*:\s*([0-9.]+\s*\w+\s*/\s*[0-9.]+\s*\w+),\s*(\d+)%,\s*([^,]+),\s*ETA\s*(\S+)"
)
RCLONE_LOG_LINE_RE = re.compile(
    r"^\d{4}/\d{2}/\d{2}\s+\d{2}:\d{2}:\d{2}\s+(DEBUG|INFO|NOTICE|WARNING|ERROR|CRITICAL)\s*: ?(.*)$"
)
RCLONE_TIMESTAMP_PREFIX_RE = re.compile(r"^\d{4}/\d{2}/\d{2}\s+\d{2}:\d{2}:\d{2}\s+(.*)$")
RCLONE_SIZE_PAIR_RE = re.compile(
    r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([A-Za-z]+)\s*/\s*([0-9]+(?:\.[0-9]+)?)\s*([A-Za-z]+)\s*$"
)
RCLONE_LOW_LEVEL_RETRY_RE = re.compile(r"low level retry\s+(\d+/\d+)", re.IGNORECASE)
RCLONE_COPIED_RE = re.compile(r"^(.+?):\s+Copied\s*\(")
_LSJSON_DIR_NOT_FOUND_RE = re.compile(
    r"(?:directory not found|"
    r"error\s+(?:in\s+listjson|listing)\s*:[^\n]*\bnot found\b|"
    r"failed to lsjson\s*:[^\n]*\b(?:directory|object)\s+not found\b)",
    re.IGNORECASE,
)


def _summarize_rclone_error(err: str, limit: int = 400) -> str:
    """Extracts concise non-debug error details from verbose (-vv) rclone stderr output."""
    raw = (err or "").strip()
    if not raw:
        return ""
    non_debug: list[str] = []
    fatal_lines: list[str] = []
    in_debug = False
    in_fatal_block = False
    for raw_line in raw.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        low = line.lower()
        if "finishing with parameters" in low or "starting with parameters" in low:
            in_debug = True
            in_fatal_block = False
            continue
        m_log = RCLONE_LOG_LINE_RE.match(line)
        if m_log:
            lvl, _msg = m_log.groups()
            if lvl == "DEBUG":
                in_debug = True
                in_fatal_block = False
                continue
            in_debug = False
            is_fatal = lvl in ("ERROR", "CRITICAL") or "failed to " in low
            in_fatal_block = is_fatal
        elif RCLONE_TIMESTAMP_PREFIX_RE.match(line):
            in_debug = False
            is_fatal = "failed to " in low or "error " in low or "critical" in low
            in_fatal_block = is_fatal
        elif in_debug:
            continue
        else:
            is_fatal = in_fatal_block or "failed to " in low or "error " in low
        if RCLONE_STATS_RE.search(line) or "copied (new)" in low or "copied (replaced" in low:
            continue
        non_debug.append(line)
        if is_fatal:
            fatal_lines.append(line)

    chosen = fatal_lines if fatal_lines else non_debug
    if not chosen:
        return raw[-limit:]
    joined = "\n".join(chosen)
    if len(joined) > limit:
        return joined[-limit:]
    return joined
_RCLONE_SIZE_UNITS: dict[str, int] = {
    "b": 1,
    "byte": 1,
    "bytes": 1,
    "k": 1024,
    "kib": 1024,
    "kb": 1000,
    "m": 1024**2,
    "mib": 1024**2,
    "mb": 1000**2,
    "g": 1024**3,
    "gib": 1024**3,
    "gb": 1000**3,
    "t": 1024**4,
    "tib": 1024**4,
    "tb": 1000**4,
    "p": 1024**5,
    "pib": 1024**5,
    "pb": 1000**5,
}
SUBPROC_LIMIT = 1024 * 1024
_RCLONE_WIN_LOCAL_TRANS = str.maketrans('<>:"/\\|?*', '＜＞：＂／＼｜？＊')


def _escape_rclone_win_local_name(name: str) -> str:
    """Mirrors rclone Windows local-encoding escapes for matching downloaded files."""
    escaped_chars: list[str] = []
    for ch in name.translate(_RCLONE_WIN_LOCAL_TRANS):
        code = ord(ch)
        if code < 32:
            escaped_chars.append(chr(0x2400 + code))
        elif code == 0x7F:
            escaped_chars.append("\u2421")
        else:
            escaped_chars.append(ch)
    escaped = "".join(escaped_chars)
    if escaped.endswith(" "):
        escaped = escaped[:-1] + "\u2420"
    elif escaped.endswith("."):
        escaped = escaped[:-1] + "\uff0e"
    return escaped


def _parse_rclone_size_pair(transferred: str) -> Optional[tuple[int, int]]:
    """Parses rclone transferred strings like '99.762 MiB / 125.643 MiB' into byte counts."""
    m = RCLONE_SIZE_PAIR_RE.match(transferred)
    if not m:
        return None
    done_num, done_unit, tot_num, tot_unit = m.groups()
    done_mul = _RCLONE_SIZE_UNITS.get(done_unit.lower())
    tot_mul = _RCLONE_SIZE_UNITS.get(tot_unit.lower())
    if done_mul is None or tot_mul is None:
        return None
    return int(round(float(done_num) * done_mul)), int(round(float(tot_num) * tot_mul))


class _RcloneStreamTracker:
    """Filters -vv rclone stderr noise while surfacing client_id, rate-limit, and retry-inflation logs."""

    def __init__(
        self,
        hub: LogHub,
        *,
        job_id: Optional[str],
        progress_range: Optional[tuple[int, int]],
        progress_prefix: str,
        expected_bytes: Optional[int],
        client_id_warned_jobs: list[str],
        anon_client_warn_state: Optional[list[float]] = None,
        shared_rate_warn_state: Optional[list[float]] = None,
        ignore_dir_not_found: bool = False,
        single_file: bool = True,
        operation: str = "transfer",
    ) -> None:
        self.hub = hub
        self.job_id = job_id
        self.progress_range = progress_range
        self.progress_prefix = progress_prefix
        self.expected_bytes = expected_bytes if expected_bytes and expected_bytes > 0 else None
        self._client_id_warned_jobs = client_id_warned_jobs
        self._anon_client_warn_state = anon_client_warn_state
        self._shared_rate_warn_state = shared_rate_warn_state
        self.ignore_dir_not_found = ignore_dir_not_found
        self.single_file = single_file
        self.operation = operation
        self._in_debug_block = False
        self._last_retry_round_logged = 1
        self._last_rate_warn_ts = -1e9
        self._last_retry_tag = ""
        self._last_done_bytes = 0
        self._last_total_bytes = 0
        self._round_start_done = 0
        self._multi_retry_warned = False
        self.copied_files: set[str] = set()

    def clone(self, *, ignore_dir_not_found: Optional[bool] = None) -> "_RcloneStreamTracker":
        return _RcloneStreamTracker(
            self.hub,
            job_id=self.job_id,
            progress_range=self.progress_range,
            progress_prefix=self.progress_prefix,
            expected_bytes=self.expected_bytes,
            client_id_warned_jobs=self._client_id_warned_jobs,
            anon_client_warn_state=self._anon_client_warn_state,
            shared_rate_warn_state=self._shared_rate_warn_state,
            ignore_dir_not_found=self.ignore_dir_not_found if ignore_dir_not_found is None else ignore_dir_not_found,
            single_file=self.single_file,
            operation=self.operation,
        )

    def _prefix(self) -> str:
        return f"{self.progress_prefix} " if self.progress_prefix else ""

    def _warn_shared_client_id(self) -> None:
        if self.job_id:
            if self.job_id in self._client_id_warned_jobs:
                return
            self._client_id_warned_jobs.append(self.job_id)
            if len(self._client_id_warned_jobs) > 64:
                del self._client_id_warned_jobs[:-64]
        elif self._anon_client_warn_state is not None:
            now = time.monotonic()
            if (now - self._anon_client_warn_state[0]) < 60.0:
                return
            self._anon_client_warn_state[0] = now
        self.hub.log(
            "⚠️ 当前使用 rclone 公共共享 Google Drive client_id，高峰期极易触发 403 限流导致速度极慢或反复重传；建议在右上角 ⚙ 设置填写个人 Desktop OAuth Client ID 后重新授权云盘。",
            level="warn",
            job_id=self.job_id,
        )

    def _handle_debug_msg(self, msg: str) -> None:
        lower = msg.lower()
        is_retry = "low level retry" in lower or "reopening on read failure" in lower
        is_rate = any(
            kw in lower
            for kw in ("rate limited", "ratelimit", "quota", "error 403", "error 429", "too many requests")
        )
        if not (is_retry or is_rate):
            return
        m_retry = RCLONE_LOW_LEVEL_RETRY_RE.search(msg)
        retry_tag = m_retry.group(1) if m_retry else ""
        now = time.monotonic()
        if self._shared_rate_warn_state is not None:
            if (now - self._shared_rate_warn_state[0]) < 10.0:
                return
            self._shared_rate_warn_state[0] = now
        elif not self.single_file:
            if (now - self._last_rate_warn_ts) < 10.0:
                return
            self._last_rate_warn_ts = now
        else:
            if not ((retry_tag and retry_tag != self._last_retry_tag) or (now - self._last_rate_warn_ts >= 10.0)):
                return
            self._last_rate_warn_ts = now
            if retry_tag:
                self._last_retry_tag = retry_tag
        detail_tag = f"（第 {retry_tag} 次低层重试）" if retry_tag else ""
        if is_rate:
            if self.operation == "list":
                self.hub.log(
                    f"⚠️ {self._prefix()}Google Drive 触发接口限流，rclone 正在退避重试{detail_tag}；读取目录较慢属正常限流等待。建议在右上角 ⚙ 设置填写个人 OAuth Client ID。",
                    level="warn",
                    job_id=self.job_id,
                )
            elif self.single_file:
                self.hub.log(
                    f"⚠️ {self._prefix()}Google Drive 触发接口限流，rclone 正在退避重试{detail_tag}；若进度累计体积翻倍属同一文件重传叠加，并非额外文件。建议在右上角 ⚙ 设置填写个人 OAuth Client ID。",
                    level="warn",
                    job_id=self.job_id,
                )
            else:
                self.hub.log(
                    f"⚠️ {self._prefix()}Google Drive 触发接口限流，rclone 正在退避重试{detail_tag}；若下载进度累计体积偏高属多文件并发重试叠加，并非额外下载其他文件。建议在右上角 ⚙ 设置填写个人 OAuth Client ID。",
                    level="warn",
                    job_id=self.job_id,
                )
        else:
            if self.operation == "list":
                self.hub.log(
                    f"⚠️ {self._prefix()}读取云盘遇到网络波动或连接中断，rclone 正在自动重试{detail_tag}。",
                    level="warn",
                    job_id=self.job_id,
                )
            else:
                self.hub.log(
                    f"⚠️ {self._prefix()}传输遇到网络波动或连接中断，rclone 正在自动重试{detail_tag}。",
                    level="warn",
                    job_id=self.job_id,
                )

    def _map_pct(self, pct: int) -> int:
        if self.progress_range is None:
            return pct
        lo, hi = self.progress_range
        return int(lo + (hi - lo) * (pct / 100.0))

    def _handle_stats(self, m_stat: re.Match[str]) -> None:
        transferred, pct_str, speed, eta = m_stat.groups()
        pct_val = int(pct_str)
        if self.expected_bytes is not None:
            parsed = _parse_rclone_size_pair(transferred)
            if parsed is not None:
                done_bytes, total_bytes = parsed
                if total_bytes > self.expected_bytes * 1.05 + 4096:
                    if not self.single_file:
                        if not self._multi_retry_warned:
                            self._multi_retry_warned = True
                            expected_mb = self.expected_bytes / (1024 * 1024)
                            total_part = transferred.split("/", 1)[1].strip() if "/" in transferred else transferred
                            self.hub.log(
                                f"⚠️ {self._prefix()}检测到多文件下载触发 rclone 重试，累计统计（{total_part}）高于待下载总大小（{expected_mb:.1f} MB）属重试叠加计数，并非下载了额外文件。",
                                level="warn",
                                job_id=self.job_id,
                            )
                        self._last_done_bytes = done_bytes
                        self._last_total_bytes = total_bytes
                    else:
                        if self._last_total_bytes == 0:
                            self._round_start_done = max(0, total_bytes - self.expected_bytes)
                        elif total_bytes > self._last_total_bytes + 4096:
                            self._round_start_done = self._last_done_bytes
                        self._last_done_bytes = done_bytes
                        self._last_total_bytes = total_bytes
                        retry_round = max(2, round(total_bytes / self.expected_bytes))
                        current_done = max(0, done_bytes - self._round_start_done)
                        round_pct = max(0, min(100, int(round((current_done * 100) / self.expected_bytes))))
                        expected_mb = self.expected_bytes / (1024 * 1024)
                        current_mb = min(expected_mb, current_done / (1024 * 1024))
                        total_part = transferred.split("/", 1)[1].strip() if "/" in transferred else transferred
                        if retry_round > self._last_retry_round_logged:
                            self._last_retry_round_logged = retry_round
                            self.hub.log(
                                f"⚠️ {self._prefix()}检测到 rclone 正在第 {retry_round} 轮重传（本文件实际 {expected_mb:.1f} MB，累计统计 {total_part} 为重传叠加计数，并非额外上传其他文件）。",
                                level="warn",
                                job_id=self.job_id,
                            )
                        self.hub.emit_progress(
                            self.job_id,
                            percent=self._map_pct(round_pct),
                            detail=(
                                f"{self._prefix()}第 {retry_round} 轮重传 ({round_pct}%) · "
                                f"{current_mb:.1f} / {expected_mb:.1f} MB（累计统计 {transferred}）· "
                                f"{speed.strip()} · 剩余 {eta}"
                            ),
                        )
                        return
                self._last_done_bytes = done_bytes
                self._last_total_bytes = total_bytes

        self.hub.emit_progress(
            self.job_id,
            percent=self._map_pct(pct_val),
            detail=f"{self._prefix()}{transferred} ({pct_str}%) · {speed.strip()} · 剩余 {eta}",
        )

    def handle_line(self, line: str) -> None:
        if not line.strip():
            return
        lvl = ""
        msg = line
        m_log = RCLONE_LOG_LINE_RE.match(line)
        if m_log:
            lvl, msg = m_log.groups()
            if lvl == "DEBUG":
                self._in_debug_block = True
                self._handle_debug_msg(msg)
                return
            self._in_debug_block = False
        elif RCLONE_TIMESTAMP_PREFIX_RE.match(line):
            self._in_debug_block = False
        elif self._in_debug_block:
            return

        if self.ignore_dir_not_found and _LSJSON_DIR_NOT_FOUND_RE.search(line):
            return

        if "shared Google Drive client_id" in line:
            self._warn_shared_client_id()
            return
        m_stat = RCLONE_STATS_RE.search(line)
        if m_stat:
            self._handle_stats(m_stat)
            return
        if lvl == "INFO":
            m_copied = RCLONE_COPIED_RE.match(msg)
            if m_copied:
                copied_name = m_copied.group(1)
                if copied_name:
                    self.copied_files.add(copied_name)
                return
        if "Copied (new)" in line or "Copied (replaced" in line:
            return
        lower_line = line.lower()
        if lvl in ("ERROR", "CRITICAL") or "failed to " in lower_line:
            log_lvl = "error"
        elif lvl == "WARNING" or (lvl == "NOTICE" and "error" in lower_line):
            log_lvl = "warn"
        else:
            log_lvl = "info"
        self.hub.log(line, level=log_lvl, job_id=self.job_id)


def _diagnose_drive_error(err: str, *, using_custom_client: bool = False) -> str:
    """Translates common Google Drive OAuth / API errors into actionable Chinese hints."""
    low = (err or "").lower()
    if not low.strip():
        return ""
    if any(
        tok in low
        for tok in (
            "accessnotconfigured",
            "drive api has not been used",
            "has not been used in project",
        )
    ):
        return "Google Cloud 项目尚未启用 Google Drive API，请前往 Google Cloud Console 启用后重试。"
    if "redirect_uri_mismatch" in low:
        return "OAuth 客户端类型配置错误（可能建成了 Web 应用），请创建“桌面应用 (Desktop app)”类型的 OAuth 客户端。"
    if "invalid_client" in low or "unauthorized_client" in low:
        return "自定义 Google Drive Client ID / Secret 不匹配或有误，请重新导入桌面端 OAuth JSON 后保存并重新授权。"
    if "invalid_grant" in low or "token has been expired or revoked" in low:
        msg = "Google Drive 授权令牌已失效，请重新点击【云盘授权】。"
        if using_custom_client:
            msg += " 若自建 OAuth 应用停留在 Testing（测试）模式，令牌会每 7 天过期，建议在 Google Auth Platform → Audience 点击 Publish App（发布应用）。"
        return msg
    return ""


def parse_drive_folder_ref(raw: str) -> tuple[str, str]:
    """Extracts and validates a Google Drive (folder_id, resource_key) from a URL or bare ID."""
    clean = str(raw or "").strip()
    if not clean:
        raise ValueError("Google Drive 文件夹链接或 ID 不能为空。")
    if _DRIVE_BARE_FOLDER_ID_RE.fullmatch(clean):
        return clean, ""
    parsed = urllib.parse.urlparse(clean if "://" in clean else f"https://{clean}")
    host = (parsed.hostname or "").lower()
    if host not in ("drive.google.com", "docs.google.com"):
        raise ValueError("请输入有效的 Google Drive 文件夹链接（例如 https://drive.google.com/drive/folders/...）或文件夹 ID。")
    resource_key = ""
    q_pairs = urllib.parse.parse_qsl(parsed.query or "", keep_blank_values=True)
    for key, val in q_pairs:
        if key.lower() == "resourcekey":
            cand_rk = val.strip()
            if not cand_rk:
                continue
            if not _DRIVE_RESOURCE_KEY_RE.fullmatch(cand_rk):
                raise ValueError("Google Drive 文件夹链接中的 resourcekey 参数格式无效。")
            if not resource_key:
                resource_key = cand_rk
    m_path = re.search(r"/folders/([A-Za-z0-9_-]{10,128})(?:[/?#]|$)", parsed.path or "", re.IGNORECASE)
    if m_path:
        return m_path.group(1), resource_key
    qs = urllib.parse.parse_qs(parsed.query or "")
    for val in qs.get("id") or []:
        cand = val.strip()
        if _DRIVE_FOLDER_ID_RE.fullmatch(cand):
            return cand, resource_key
    raise ValueError("无法从该链接解析 Google Drive 文件夹 ID，请确认复制的是文件夹分享链接。")


def parse_drive_folder_id(raw: str) -> str:
    """Extracts and validates a Google Drive folder ID from a URL or bare ID."""
    folder_id, _ = parse_drive_folder_ref(raw)
    return folder_id


def _is_audio_name(name: str) -> bool:
    return Path(name).suffix.lower() in AUDIO_EXTS


_WIN_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")
_INVALID_WIN_TAIL_CHARS = set(':*?"<>|')
_WIN_RESERVED_SEGMENTS = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def validate_local_target_dir(raw_dir: str | Path) -> Path:
    """Validates a local output directory, rejecting UNC shares, schemes, and path traversal."""
    raw = str(raw_dir).strip()
    if not raw or any(ord(ch) < 32 for ch in raw):
        raise ValueError("本地保存目录不能为空或包含非法控制字符。")
    if re.match(r"^[\\/]{2}", raw) or raw.startswith("\\??\\") or "://" in raw:
        raise ValueError(f"不允许使用 UNC 网络路径或协议路径作为本地保存目录：{raw}")
    segments = [seg for seg in re.split(r"[\\/]+", raw) if seg]
    if ".." in segments:
        raise ValueError(f"本地保存目录不能包含越界路径段 (..)：{raw}")

    is_win_drive = bool(_WIN_DRIVE_PREFIX_RE.match(raw))
    if is_win_drive:
        if len(raw) < 3 or raw[2] not in ("\\", "/"):
            raise ValueError(f"不允许使用缺少根目录分隔符的盘符相对路径：{raw}")
        tail = raw[2:]
        check_segments = segments[1:]
    else:
        if raw.startswith("\\"):
            raise ValueError(f"不允许使用未指定盘符的根反斜杠路径：{raw}")
        tail = raw
        check_segments = segments

    if any(ch in _INVALID_WIN_TAIL_CHARS for ch in tail):
        raise ValueError(f"本地保存目录包含非法路径字符：{raw}")
    for seg in check_segments:
        base_seg = seg.rstrip(" .").split(".")[0].upper()
        if base_seg in _WIN_RESERVED_SEGMENTS:
            raise ValueError(f"本地保存目录包含系统保留名称 ({seg})：{raw}")

    p = Path(raw)
    is_abs = is_win_drive or raw.startswith("/")
    if not is_abs:
        project_root = PROJECT_ROOT.resolve()
        resolved = (project_root / p).resolve()
        if not resolved.is_relative_to(project_root):
            raise ValueError(f"相对保存目录超出项目根目录范围：{raw}")
    else:
        resolved = p.resolve()

    if re.match(r"^[\\/]{2}", str(resolved)):
        raise ValueError(f"解析后的本地保存目录指向 UNC 网络路径：{raw}")
    return resolved


class DriveManager:
    """Direct Google Drive operations powered by bundled project-local rclone.exe (0 GPU required)."""

    def __init__(self, hub: LogHub) -> None:
        self.hub = hub
        self._active_proc: Optional[asyncio.subprocess.Process] = None
        self._auth_proc: Optional[asyncio.subprocess.Process] = None
        self.pending_auth: Optional[dict[str, Any]] = None
        self._status_cache: Optional[tuple[float, dict[str, Any]]] = None
        self._last_failed_status: Optional[tuple[float, dict[str, Any]]] = None
        self._models_cache: Optional[tuple[float, dict[str, Any]]] = None
        self._bg_status_task: Optional[asyncio.Task[Any]] = None
        self._auth_reader_task: Optional[asyncio.Task[Any]] = None
        self._token_refresh_lock = asyncio.Lock()
        self._auth_lock = asyncio.Lock()
        self._auth_starting: int = 0
        self._last_token_refresh_fail_ts: float = 0.0
        self._live_procs: set[asyncio.subprocess.Process] = set()
        self._client_id_warned_jobs: list[str] = []
        self._anon_client_warn_state: list[float] = [-1e9]
        self._status_token_fp: str = ""
        self._cache_epoch: int = 0
        self._auth_epoch: int = 0

    def _make_anon_tracker(
        self,
        progress_prefix: str = "",
        *,
        shared_rate_warn_state: Optional[list[float]] = None,
        ignore_dir_not_found: bool = False,
        operation: str = "list",
    ) -> _RcloneStreamTracker:
        return _RcloneStreamTracker(
            self.hub,
            job_id=None,
            progress_range=None,
            progress_prefix=progress_prefix,
            expected_bytes=None,
            client_id_warned_jobs=self._client_id_warned_jobs,
            anon_client_warn_state=self._anon_client_warn_state,
            shared_rate_warn_state=shared_rate_warn_state,
            ignore_dir_not_found=ignore_dir_not_found,
            operation=operation,
        )

    def _read_remote_token_fingerprint(self, remote: str) -> str:
        if not RCLONE_CONF.exists():
            return ""
        cp = configparser.ConfigParser(interpolation=None)
        try:
            cp.read(RCLONE_CONF, encoding="utf-8")
            raw_token = cp.get(remote, "token", fallback="").strip()
            if not raw_token:
                return ""
            tok = json.loads(raw_token)
            if isinstance(tok, dict):
                rt = str(tok.get("refresh_token") or "").strip()
                if rt:
                    return hashlib.sha256(f"rt:{rt}".encode("utf-8")).hexdigest()
                at = str(tok.get("access_token") or "").strip()
                if at:
                    return hashlib.sha256(f"at:{at}".encode("utf-8")).hexdigest()
            return hashlib.sha256(f"raw:{raw_token}".encode("utf-8")).hexdigest()
        except Exception:
            return ""

    def _read_remote_access_token(self, remote: str) -> str:
        if not RCLONE_CONF.exists():
            return ""
        cp = configparser.ConfigParser(interpolation=None)
        try:
            cp.read(RCLONE_CONF, encoding="utf-8")
            raw_token = cp.get(remote, "token", fallback="").strip()
            if not raw_token:
                return ""
            return str(json.loads(raw_token).get("access_token") or "").strip()
        except Exception:
            return ""

    def _read_remote_token_expiry(self, remote: str) -> str:
        if not RCLONE_CONF.exists():
            return ""
        cp = configparser.ConfigParser(interpolation=None)
        try:
            cp.read(RCLONE_CONF, encoding="utf-8")
            raw_token = cp.get(remote, "token", fallback="").strip()
            if not raw_token:
                return ""
            return str(json.loads(raw_token).get("expiry") or "").strip()
        except Exception:
            return ""

    def _read_remote_token_state(self, remote: str) -> tuple[str, str]:
        return (
            self._read_remote_access_token(remote),
            self._read_remote_token_expiry(remote),
        )

    def _read_remote_oauth_state(self, cfg: AppConfig) -> dict[str, Any]:
        """Returns non-secret OAuth status comparing active rclone.conf credentials with config.json."""
        remote = cfg.rclone_remote or "gdrive"
        has_token = self._has_remote(remote)
        conf_cid = ""
        conf_csec = ""
        if RCLONE_CONF.exists():
            cp = configparser.ConfigParser(interpolation=None)
            try:
                cp.read(RCLONE_CONF, encoding="utf-8")
                if cp.has_section(remote):
                    conf_cid = cp.get(remote, "client_id", fallback="").strip()
                    conf_csec = cp.get(remote, "client_secret", fallback="").strip()
            except Exception:
                pass
        if not has_token:
            return {
                "oauth_mode": "unlinked",
                "using_custom_client_id": False,
                "oauth_reauth_pending": False,
            }
        using_custom = bool(conf_cid and conf_csec)
        cfg_cid = (cfg.rclone_client_id or "").strip()
        cfg_csec = (cfg.rclone_client_secret or "").strip()
        if cfg_cid and cfg_csec:
            exp_cid, exp_csec = cfg_cid, cfg_csec
        elif not cfg_cid and not cfg_csec:
            exp_cid, exp_csec = "", ""
        else:
            return {
                "oauth_mode": "pending_reauth",
                "using_custom_client_id": using_custom,
                "oauth_reauth_pending": True,
            }
        if conf_cid != exp_cid or conf_csec != exp_csec:
            return {
                "oauth_mode": "pending_reauth",
                "using_custom_client_id": using_custom,
                "oauth_reauth_pending": True,
            }
        return {
            "oauth_mode": "custom_active" if using_custom else "shared_active",
            "using_custom_client_id": using_custom,
            "oauth_reauth_pending": False,
        }

    async def _fetch_drive_user_email(self, cfg: AppConfig) -> Optional[str]:
        remote = cfg.rclone_remote or "gdrive"
        access_token = self._read_remote_access_token(remote)
        if not access_token:
            return None
        proxy = (cfg.proxy_url or "").strip()
        if proxy and not proxy.lower().startswith(("http://", "https://")):
            return None

        def _query() -> Optional[str]:
            handlers: list[Any] = [
                urllib.request.ProxyHandler({"http": proxy, "https": proxy} if proxy else {})
            ]
            opener = urllib.request.build_opener(*handlers)
            req = urllib.request.Request(
                "https://www.googleapis.com/drive/v3/about?fields=user(emailAddress,displayName)",
                headers={
                    "Authorization": f"Bearer {access_token}",
                    "User-Agent": "ai-cover-workflow/0.1",
                },
            )
            with opener.open(req, timeout=8.0) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            user = payload.get("user") if isinstance(payload, dict) else None
            if isinstance(user, dict):
                email = str(user.get("emailAddress") or "").strip()
                return email or None
            return None

        backoffs = (0.5, 1.2)
        for attempt in range(len(backoffs) + 1):
            try:
                return await asyncio.to_thread(_query)
            except urllib.error.HTTPError as exc:
                retryable = exc.code in (403, 429) or 500 <= exc.code < 600
                try:
                    exc.close()
                except Exception:
                    pass
                if not retryable or attempt >= len(backoffs):
                    return None
            except (urllib.error.URLError, TimeoutError, socket.timeout):
                if attempt >= len(backoffs):
                    return None
            except Exception:
                return None
            await asyncio.sleep(backoffs[attempt])
        return None

    def _preferred_rclone_bin(self) -> Path:
        bin_name = "rclone.exe" if platform.system() == "Windows" else "rclone"
        return RCLONE_BIN.with_name(bin_name)

    def _bundled_rclone_bin(self) -> Path:
        bin_name = "rclone.exe" if platform.system() == "Windows" else "rclone"
        return cfg_mod.BUNDLED_BIN_DIR / bin_name

    def is_installed(self) -> bool:
        preferred = self._preferred_rclone_bin()
        bundled = self._bundled_rclone_bin()
        return (
            preferred.exists()
            or RCLONE_BIN.exists()
            or bundled.exists()
            or bool(shutil.which("rclone"))
        )

    def _resolve_rclone(self) -> str:
        preferred = self._preferred_rclone_bin()
        if preferred.exists():
            return str(preferred)
        if RCLONE_BIN.exists():
            return str(RCLONE_BIN)
        bundled = self._bundled_rclone_bin()
        if bundled.exists():
            return str(bundled)
        found = shutil.which("rclone")
        if found:
            return found
        raise FileNotFoundError(
            f"未找到 {preferred.name}（期望路径：{preferred}）。请点击顶部【一键下载官方 rclone】或手动放入 bin 目录。"
        )

    async def install_rclone(self, cfg: AppConfig, *, job_id: Optional[str] = None) -> dict[str, Any]:
        """Downloads official rclone binary for the current OS into project bin/ with live progress."""
        sys_name = platform.system()
        platform_map = {
            "Windows": ("windows", "rclone.exe"),
            "Darwin": ("osx", "rclone"),
            "Linux": ("linux", "rclone"),
        }
        if sys_name not in platform_map:
            raise RuntimeError(
                f"当前系统 ({sys_name or os.name}) 暂不支持自动下载 rclone，请通过 brew install rclone 或系统包管理器安装。"
            )
        os_slug, bin_name = platform_map[sys_name]
        machine = platform.machine().lower()
        arch = "arm64" if ("arm" in machine or "aarch64" in machine) else "amd64"
        url = f"https://downloads.rclone.org/rclone-current-{os_slug}-{arch}.zip"
        gh_api_url = "https://api.github.com/repos/rclone/rclone/releases/latest"
        gh_asset_re = re.compile(rf"^rclone-v[^/]+-{re.escape(os_slug)}-{re.escape(arch)}\.zip$", re.IGNORECASE)
        zip_magic = b"PK\x03\x04"
        download_headers = {
            "User-Agent": "Mozilla/5.0 (compatible; ai-cover-workflow/0.1; +https://github.com/rclone/rclone)",
            "Accept": "application/zip, application/octet-stream;q=0.9, */*;q=0.8",
        }
        target_bin = RCLONE_BIN.with_name(bin_name)
        proxy = (cfg.proxy_url or "").strip()
        if proxy and not proxy.lower().startswith(("http://", "https://")):
            raise RuntimeError("自动下载仅支持 HTTP/HTTPS 代理（如 http://127.0.0.1:7897），请先在右上角 ⚙ 设置中修改代理。")

        self.hub.log(f"正在从官方源下载 rclone ({os_slug}/{arch})：{url}", job_id=job_id)
        target_bin.parent.mkdir(parents=True, exist_ok=True)
        loop = asyncio.get_running_loop()

        class _DownloadCancelledError(RuntimeError):
            pass

        class _RemoteDownloadError(RuntimeError):
            pass

        class _InvalidZipDownloadError(RuntimeError):
            pass

        class _FallbackResolveError(RuntimeError):
            pass

        def _check_cancelled() -> None:
            if self.hub.is_cancelled(job_id):
                raise _DownloadCancelledError("下载已取消")

        def _extract_content_type(headers: Any) -> str:
            if not headers:
                return ""
            raw_ct = headers.get("Content-Type") or headers.get("content-type") or ""
            return str(raw_ct).split(";", 1)[0].strip().lower()

        def _parse_content_length(headers: Any) -> int:
            if not headers:
                return 0
            raw_cl = headers.get("Content-Length") or headers.get("content-length")
            if raw_cl is None:
                return 0
            try:
                val = int(str(raw_cl).strip())
                return val if val > 0 else 0
            except (TypeError, ValueError):
                return 0

        def _validate_content_type(content_type: str) -> None:
            if not content_type:
                return
            bad_types = (
                "application/json",
                "application/xml",
                "application/xhtml+xml",
                "application/problem+json",
            )
            if content_type.startswith("text/") or content_type in bad_types or "html" in content_type:
                raise _InvalidZipDownloadError(
                    f"服务器返回了非 ZIP 响应（Content-Type: {content_type}），可能被 Cloudflare 或网络代理拦截"
                )

        def _is_allowed_github_release_url(dl_url: str) -> bool:
            parsed = urllib.parse.urlparse(dl_url)
            if parsed.scheme.lower() != "https":
                return False
            host = (parsed.hostname or "").lower()
            if host == "github.com":
                return parsed.path.startswith("/rclone/rclone/releases/download/")
            return host in (
                "objects.githubusercontent.com",
                "release-assets.githubusercontent.com",
                "github-releases.githubusercontent.com",
            )

        def _download_zip_and_extract(opener: urllib.request.OpenerDirector, download_url: str, source_label: str) -> str:
            _check_cancelled()
            req = urllib.request.Request(download_url, headers=download_headers)
            with tempfile.TemporaryDirectory() as tmp_dir:
                zip_path = Path(tmp_dir) / "rclone.zip"
                try:
                    resp = opener.open(req, timeout=45)
                except (urllib.error.HTTPError, urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
                    raise _RemoteDownloadError(str(exc)) from exc

                with resp:
                    headers = getattr(resp, "headers", None)
                    _validate_content_type(_extract_content_type(headers))
                    total = _parse_content_length(headers)
                    done = 0
                    last_emit = 0.0
                    head = bytearray()
                    with zip_path.open("wb") as out_fp:
                        while True:
                            _check_cancelled()
                            try:
                                chunk = resp.read(262144)
                            except (urllib.error.HTTPError, urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
                                raise _RemoteDownloadError(str(exc)) from exc
                            if not chunk:
                                break
                            if len(head) < 4:
                                need = 4 - len(head)
                                head.extend(chunk[:need])
                                if len(head) >= 4 and bytes(head[:4]) != zip_magic:
                                    raise _InvalidZipDownloadError(
                                        "下载内容不是有效的 ZIP 文件（文件头魔数非 PK\\x03\\x04，可能被 Cloudflare 拦截或返回了错误页）"
                                    )
                            out_fp.write(chunk)
                            done += len(chunk)
                            now = time.monotonic()
                            if now - last_emit >= 0.4 or (total and done >= total):
                                last_emit = now
                                mb_done = done / (1024 * 1024)
                                if total > 0:
                                    pct = min(95, int(done * 95 / total))
                                    mb_tot = total / (1024 * 1024)
                                    detail = f"下载 {source_label} rclone.zip：{mb_done:.1f} / {mb_tot:.1f} MB ({pct}%)"
                                else:
                                    pct = None
                                    detail = f"下载 {source_label} rclone.zip：{mb_done:.1f} MB"
                                loop.call_soon_threadsafe(
                                    lambda p=pct, d=detail: self.hub.emit_progress(job_id, percent=p, detail=d)
                                )
                    if done < 4 or bytes(head[:4]) != zip_magic:
                        raise _InvalidZipDownloadError(
                            "下载内容不完整或不是有效的 ZIP 文件（缺少 PK\\x03\\x04 文件头）"
                        )

                _check_cancelled()
                loop.call_soon_threadsafe(
                    lambda: self.hub.emit_progress(job_id, percent=96, detail=f"正在解压 {bin_name} 到 bin 目录...")
                )
                try:
                    zf = zipfile.ZipFile(zip_path, "r")
                except zipfile.BadZipFile as exc:
                    raise _InvalidZipDownloadError(f"下载的文件不是合法的 ZIP 压缩包（{exc}）") from exc

                with zf:
                    suffix = f"/{bin_name.lower()}"
                    exe_entry = next(
                        (
                            n
                            for n in zf.namelist()
                            if not n.endswith("/") and (n.lower().endswith(suffix) or n.lower() == bin_name.lower())
                        ),
                        None,
                    )
                    if not exe_entry:
                        raise _InvalidZipDownloadError(f"官方压缩包中未找到 {bin_name}")
                    tmp_exe = target_bin.with_name(f".{bin_name}.tmp")
                    try:
                        try:
                            src_fp = zf.open(exe_entry)
                        except _DownloadCancelledError:
                            raise
                        except (zipfile.BadZipFile, zlib.error, EOFError, RuntimeError) as exc:
                            raise _InvalidZipDownloadError(f"压缩包解压失败（{exc}）") from exc
                        with src_fp, tmp_exe.open("wb") as dst_fp:
                            while True:
                                _check_cancelled()
                                try:
                                    buf = src_fp.read(262144)
                                except (zipfile.BadZipFile, zlib.error, EOFError) as exc:
                                    raise _InvalidZipDownloadError(f"压缩包内容损坏（{exc}）") from exc
                                if not buf:
                                    break
                                dst_fp.write(buf)
                        if bin_name != "rclone.exe":
                            os.chmod(tmp_exe, 0o755)
                        _check_cancelled()
                        tmp_exe.replace(target_bin)
                    except Exception:
                        tmp_exe.unlink(missing_ok=True)
                        raise
            return str(target_bin)

        def _resolve_github_release_url(opener: urllib.request.OpenerDirector) -> str:
            _check_cancelled()
            req = urllib.request.Request(
                gh_api_url,
                headers={
                    "User-Agent": download_headers["User-Agent"],
                    "Accept": "application/vnd.github+json",
                },
            )
            try:
                with opener.open(req, timeout=25) as resp:
                    raw = resp.read()
            except (urllib.error.HTTPError, urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
                raise _RemoteDownloadError(str(exc)) from exc
            try:
                payload = json.loads(raw.decode("utf-8", errors="replace"))
            except ValueError as exc:
                raise _FallbackResolveError("GitHub Releases API 返回了非法的 JSON 响应") from exc
            assets = payload.get("assets") if isinstance(payload, dict) else None
            if not isinstance(assets, list):
                raise _FallbackResolveError("GitHub Releases API 返回格式异常")
            for asset in assets:
                if not isinstance(asset, dict):
                    continue
                name = str(asset.get("name") or "")
                dl_url = str(asset.get("browser_download_url") or "")
                if gh_asset_re.match(name) and _is_allowed_github_release_url(dl_url):
                    return dl_url
            raise _FallbackResolveError(f"未在 GitHub Releases 中找到匹配 {os_slug}/{arch} 的官方 rclone 压缩包")

        def _download_and_extract() -> str:
            handlers: list[Any] = []
            if proxy:
                handlers.append(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
            else:
                # Bypass broken system ALL_PROXY/socks5h if user chose direct connection
                handlers.append(urllib.request.ProxyHandler({}))
            opener = urllib.request.build_opener(*handlers)

            try:
                return _download_zip_and_extract(opener, url, "官方")
            except _DownloadCancelledError:
                raise
            except (_InvalidZipDownloadError, _RemoteDownloadError) as primary_exc:
                _check_cancelled()
                loop.call_soon_threadsafe(
                    lambda err=str(primary_exc): self.hub.log(
                        f"rclone 官方源下载失败（{err}），尝试切换 GitHub Releases 备用源...",
                        level="warn",
                        job_id=job_id,
                    )
                )
                try:
                    fallback_url = _resolve_github_release_url(opener)
                    _check_cancelled()
                    loop.call_soon_threadsafe(
                        lambda u=fallback_url: self.hub.log(
                            f"正在从 GitHub Releases 备用源下载 rclone：{u}",
                            job_id=job_id,
                        )
                    )
                    return _download_zip_and_extract(opener, fallback_url, "GitHub Releases")
                except _DownloadCancelledError:
                    raise
                except (_InvalidZipDownloadError, _RemoteDownloadError, _FallbackResolveError) as fallback_exc:
                    raise RuntimeError(
                        f"下载 rclone 失败：官方源（{primary_exc}）；GitHub Releases 备用源（{fallback_exc}）。"
                        f"请检查右上角 ⚙ 设置中的 HTTP/HTTPS 代理配置，或手动从 https://github.com/rclone/rclone/releases "
                        f"下载 {os_slug}-{arch} 压缩包并将 {bin_name} 放入 bin 目录。"
                    ) from fallback_exc

        exe_path = await asyncio.to_thread(_download_and_extract)
        self.invalidate_cache()
        rc, ver_out, _ = await self._run_rclone(cfg, ["version"], timeout=15.0)
        ver_line = (ver_out.splitlines()[0].strip() if rc == 0 and ver_out.strip() else "rclone")
        self.hub.log(f"rclone 安装完成：{ver_line} ({exe_path})", level="success", job_id=job_id)
        self.hub.emit_event("status_refresh", {})
        return {"ok": True, "path": exe_path, "version": ver_line}

    def _build_env(self, cfg: AppConfig) -> dict[str, str]:
        env = os.environ.copy()
        env["NO_PROXY"] = "127.0.0.1,localhost"
        env["no_proxy"] = "127.0.0.1,localhost"
        for k in ("ALL_PROXY", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
            env.pop(k, None)
        proxy = (cfg.proxy_url or "").strip()
        if proxy and proxy.lower().startswith(("http://", "https://")):
            env["HTTP_PROXY"] = proxy
            env["HTTPS_PROXY"] = proxy
            env["http_proxy"] = proxy
            env["https_proxy"] = proxy
        return env

    def _base_args(self, cfg: AppConfig) -> list[str]:
        return [
            self._resolve_rclone(),
            "--config",
            str(RCLONE_CONF),
        ]

    def _has_remote(self, remote_name: str) -> bool:
        if not RCLONE_CONF.exists():
            return False
        cp = configparser.ConfigParser(interpolation=None)
        try:
            cp.read(RCLONE_CONF, encoding="utf-8")
            return cp.has_section(remote_name) and bool(cp.get(remote_name, "token", fallback="").strip())
        except Exception:
            return False

    def _write_remote_token(self, cfg: AppConfig, token_json: str) -> None:
        cp = configparser.ConfigParser(interpolation=None)
        if RCLONE_CONF.exists():
            cp.read(RCLONE_CONF, encoding="utf-8")
        section = cfg.rclone_remote or "gdrive"
        if not cp.has_section(section):
            cp.add_section(section)
        cp.set(section, "type", "drive")
        if not cp.has_option(section, "scope") or not cp.get(section, "scope", fallback="").strip():
            cp.set(section, "scope", "drive")
        cp.set(section, "token", token_json.strip())
        if not cp.has_option(section, "team_drive"):
            cp.set(section, "team_drive", "")
        client_id = (cfg.rclone_client_id or "").strip()
        client_secret = (cfg.rclone_client_secret or "").strip()
        if client_id and client_secret:
            cp.set(section, "client_id", client_id)
            cp.set(section, "client_secret", client_secret)
        else:
            cp.remove_option(section, "client_id")
            cp.remove_option(section, "client_secret")

        RCLONE_CONF.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(RCLONE_CONF.parent),
            prefix=f".{RCLONE_CONF.name}.",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fp:
                cp.write(fp)
                fp.flush()
                os.fsync(fp.fileno())
            for attempt in range(5):
                try:
                    os.replace(tmp_path, RCLONE_CONF)
                    break
                except (PermissionError, OSError):
                    if attempt >= 4:
                        raise
                    time.sleep(0.05 * (attempt + 1))
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        self._auth_epoch += 1
        self.invalidate_cache()

    def _token_needs_refresh(self, remote: str, leeway_sec: float = 9.0) -> bool:
        if not RCLONE_CONF.exists():
            return False
        cp = configparser.ConfigParser(interpolation=None)
        try:
            cp.read(RCLONE_CONF, encoding="utf-8")
            raw_token = cp.get(remote, "token", fallback="").strip()
            if not raw_token:
                return False
            token_data = json.loads(raw_token)
            expiry_raw = str(token_data.get("expiry") or "").strip()
            if not expiry_raw:
                return False
            m_exp = re.match(
                r"^(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2})(?:\.(\d+))?(Z|[+-]\d{2}:?\d{2})?$",
                expiry_raw,
            )
            if not m_exp:
                return False
            base_part, frac_part, tz_part = m_exp.groups()
            iso_str = base_part
            if frac_part:
                iso_str += "." + frac_part[:6]
            if tz_part == "Z" or not tz_part:
                iso_str += "+00:00"
            else:
                if len(tz_part) == 5 and ":" not in tz_part:
                    tz_part = f"{tz_part[:3]}:{tz_part[3:]}"
                iso_str += tz_part
            exp_dt = datetime.datetime.fromisoformat(iso_str)
            if exp_dt.tzinfo is None:
                exp_dt = exp_dt.replace(tzinfo=datetime.timezone.utc)
            remaining = (exp_dt - datetime.datetime.now(datetime.timezone.utc)).total_seconds()
            return remaining < leeway_sec
        except Exception:
            return False

    async def _ensure_fresh_token(self, cfg: AppConfig, *, cooldown_sec: float = 20.0) -> None:
        remote = cfg.rclone_remote or "gdrive"
        if (
            self._last_token_refresh_fail_ts > 0
            and (time.monotonic() - self._last_token_refresh_fail_ts) < cooldown_sec
        ):
            return
        if not self._token_needs_refresh(remote):
            return
        async with self._token_refresh_lock:
            if (
                self._last_token_refresh_fail_ts > 0
                and (time.monotonic() - self._last_token_refresh_fail_ts) < cooldown_sec
            ):
                return
            if not self._token_needs_refresh(remote):
                return
            before_state = self._read_remote_token_state(remote)
            try:
                rc, _out, err = await self._exec_rclone(
                    cfg, ["about", f"{remote}:", "--json"], timeout=35.0
                )
                after_state = self._read_remote_token_state(remote)
                token_advanced = after_state != before_state
                if rc != 0 or not token_advanced:
                    self._last_token_refresh_fail_ts = time.monotonic()
                else:
                    self._last_token_refresh_fail_ts = 0.0
            except asyncio.CancelledError:
                raise
            except Exception:
                self._last_token_refresh_fail_ts = time.monotonic()

    async def _run_rclone(
        self,
        cfg: AppConfig,
        extra_args: list[str],
        *,
        timeout: Optional[float] = 60.0,
        stream_stderr: bool = False,
        job_id: Optional[str] = None,
        track_as_job: bool = False,
        progress_range: Optional[tuple[int, int]] = None,
        progress_prefix: str = "",
        expected_bytes: Optional[int] = None,
        stream_tracker: Optional[_RcloneStreamTracker] = None,
        single_file: bool = True,
    ) -> tuple[int, str, str]:
        if extra_args and extra_args[0] not in ("version", "authorize", "config", "about"):
            await self._ensure_fresh_token(cfg)
        return await self._exec_rclone(
            cfg,
            extra_args,
            timeout=timeout,
            stream_stderr=stream_stderr,
            job_id=job_id,
            track_as_job=track_as_job,
            progress_range=progress_range,
            progress_prefix=progress_prefix,
            expected_bytes=expected_bytes,
            stream_tracker=stream_tracker,
            single_file=single_file,
        )

    async def _exec_rclone(
        self,
        cfg: AppConfig,
        extra_args: list[str],
        *,
        timeout: Optional[float] = 60.0,
        stream_stderr: bool = False,
        job_id: Optional[str] = None,
        track_as_job: bool = False,
        progress_range: Optional[tuple[int, int]] = None,
        progress_prefix: str = "",
        expected_bytes: Optional[int] = None,
        stream_tracker: Optional[_RcloneStreamTracker] = None,
        single_file: bool = True,
    ) -> tuple[int, str, str]:
        cmd = self._base_args(cfg) + extra_args
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=self._build_env(cfg),
            limit=SUBPROC_LIMIT,
        )
        if track_as_job:
            self._active_proc = proc
        self._live_procs.add(proc)

        stdout_chunks: list[bytes] = []
        stderr_tail: collections.deque[tuple[int, str]] = collections.deque(maxlen=400)
        stderr_priority: collections.deque[tuple[int, str]] = collections.deque(maxlen=120)
        stderr_in_debug = False
        stderr_seq = 0
        tracker = stream_tracker or (
            _RcloneStreamTracker(
                self.hub,
                job_id=job_id,
                progress_range=progress_range,
                progress_prefix=progress_prefix,
                expected_bytes=expected_bytes,
                client_id_warned_jobs=self._client_id_warned_jobs,
                anon_client_warn_state=self._anon_client_warn_state,
                single_file=single_file,
            )
            if stream_stderr
            else None
        )

        async def _read_stdout() -> None:
            assert proc.stdout is not None
            while True:
                chunk = await proc.stdout.read(65536)
                if not chunk:
                    break
                stdout_chunks.append(chunk)

        async def _read_stderr() -> None:
            nonlocal stderr_in_debug, stderr_seq
            assert proc.stderr is not None
            while True:
                raw = await proc.stderr.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                idx = stderr_seq
                stderr_seq += 1
                stderr_tail.append((idx, line))
                if line.strip():
                    low = line.lower()
                    m_log = RCLONE_LOG_LINE_RE.match(line)
                    keep_priority = False
                    if m_log:
                        lvl, _ = m_log.groups()
                        stderr_in_debug = lvl == "DEBUG"
                        keep_priority = lvl in ("ERROR", "CRITICAL", "WARNING", "NOTICE")
                    elif RCLONE_TIMESTAMP_PREFIX_RE.match(line):
                        stderr_in_debug = False
                        keep_priority = True
                    elif not stderr_in_debug:
                        keep_priority = not (
                            RCLONE_STATS_RE.search(line)
                            or "copied (new)" in low
                            or "copied (replaced" in low
                        )
                    if keep_priority and "finishing with parameters" not in low:
                        stderr_priority.append((idx, line))
                if tracker is not None:
                    tracker.handle_line(line)

        try:
            task = asyncio.gather(_read_stdout(), _read_stderr())
            if timeout is not None:
                await asyncio.wait_for(task, timeout=timeout)
            else:
                await task
            rc = await wait_proc_safe(proc, hub=self.hub)
            tail_items = list(stderr_tail)
            if stderr_seq > len(tail_items):
                while tail_items and not RCLONE_TIMESTAMP_PREFIX_RE.match(tail_items[0][1]):
                    tail_items.pop(0)
            merged_stderr = sorted({**dict(stderr_priority), **dict(tail_items)}.items())
            return (
                rc,
                b"".join(stdout_chunks).decode("utf-8", errors="replace"),
                "\n".join(ln for _, ln in merged_stderr),
            )
        except asyncio.CancelledError:
            await kill_proc_tree_async(proc, hub=self.hub)
            raise
        except asyncio.TimeoutError:
            await kill_proc_tree_async(proc, hub=self.hub)
            raise TimeoutError(f"rclone 命令超时: {' '.join(extra_args[:4])}")
        finally:
            self._live_procs.discard(proc)
            if track_as_job and self._active_proc is proc:
                self._active_proc = None

    def kill_active_procs_sync(self) -> bool:
        """Synchronously kills any active/auth/preview rclone subprocesses by PID."""
        candidates: list[Optional[asyncio.subprocess.Process]] = [self._active_proc, self._auth_proc]
        for _ in range(3):
            try:
                candidates.extend(list(self._live_procs))
                break
            except RuntimeError:
                candidates = [self._active_proc, self._auth_proc]
        seen_pids: set[int] = set()
        for p in candidates:
            if p is None or p.returncode is not None:
                continue
            pid = getattr(p, "pid", None)
            if pid:
                seen_pids.add(pid)
        killed = False
        for pid in seen_pids:
            if kill_pid_tree_sync(pid):
                killed = True
        self._active_proc = None
        self._auth_proc = None
        self._live_procs.clear()
        return killed or bool(seen_pids)

    async def cancel_auth(self) -> bool:
        """Cancels only the interactive rclone authorize process without touching active transfer jobs."""
        proc = self._auth_proc
        killed = False
        if proc is not None and proc is not self._active_proc:
            killed = await kill_proc_tree_async(proc, hub=self.hub)
            if self._auth_proc is proc:
                self._auth_proc = None
        self.pending_auth = None
        self.hub.emit_event("auth_prompt", None)
        return killed

    async def cancel_active(self) -> bool:
        tasks = [kill_proc_tree_async(self._active_proc, hub=self.hub)]
        if self._auth_proc is not None and self._auth_proc is not self._active_proc:
            tasks.append(kill_proc_tree_async(self._auth_proc, hub=self.hub))
        results = await asyncio.gather(*tasks, return_exceptions=True)
        killed = any(r is True for r in results)
        self.pending_auth = None
        self.hub.emit_event("auth_prompt", None)
        return killed

    def bump_workspace_epoch(self) -> None:
        self._auth_epoch += 1

    def invalidate_cache(self) -> None:
        self._cache_epoch += 1
        self._status_cache = None
        self._last_failed_status = None
        self._models_cache = None
        self._last_token_refresh_fail_ts = 0.0
        self._status_token_fp = ""

    async def get_status(
        self,
        cfg: AppConfig,
        *,
        force: bool = False,
        fast: bool = False,
    ) -> dict[str, Any]:
        remote = cfg.rclone_remote or "gdrive"

        def _with_oauth(payload: dict[str, Any]) -> dict[str, Any]:
            payload.update(self._read_remote_oauth_state(cfg))
            return payload

        if not self.is_installed():
            self._status_cache = None
            self._last_failed_status = None
            return _with_oauth({
                "installed": False,
                "connected": False,
                "remote": remote,
                "auth_epoch": self._auth_epoch,
                "token_fp": "",
                "pending_auth": self.pending_auth,
                "message": "未检测到 rclone，请点击一键自动下载官方 rclone",
            })
        if not force and self._status_cache and (time.time() - self._status_cache[0]) < 300.0:
            cached = dict(self._status_cache[1])
            if cached.get("remote") == remote:
                cached["installed"] = True
                cached["checking"] = False
                cached["pending_auth"] = self.pending_auth
                cached["auth_epoch"] = self._auth_epoch
                if not cached.get("token_fp"):
                    cached["token_fp"] = (self._status_token_fp or self._read_remote_token_fingerprint(remote))[:16]
                return _with_oauth(cached)

        if not self._has_remote(remote):
            self._status_cache = None
            self._last_failed_status = None
            return _with_oauth({
                "installed": True,
                "connected": False,
                "remote": remote,
                "auth_epoch": self._auth_epoch,
                "token_fp": "",
                "pending_auth": self.pending_auth,
                "message": "尚未授权直连 Google Drive",
            })

        if not force and self._last_failed_status and (time.time() - self._last_failed_status[0]) < 15.0:
            failed_cached = dict(self._last_failed_status[1])
            failed_cached["pending_auth"] = self.pending_auth
            failed_cached["auth_epoch"] = self._auth_epoch
            failed_cached.setdefault("token_fp", self._read_remote_token_fingerprint(remote)[:16])
            return _with_oauth(failed_cached)

        if fast and not force:
            if self._bg_status_task is None or self._bg_status_task.done():
                async def _warm_drive() -> None:
                    try:
                        await self.get_status(cfg, force=True, fast=False)
                        self.hub.emit_event("status_refresh", {})
                    except Exception:
                        pass

                self._bg_status_task = asyncio.create_task(_warm_drive())
            return _with_oauth({
                "installed": True,
                "connected": False,
                "remote": remote,
                "auth_epoch": self._auth_epoch,
                "token_fp": self._read_remote_token_fingerprint(remote)[:16],
                "free_gb": None,
                "checking": True,
                "pending_auth": self.pending_auth,
            })

        for _attempt in range(2):
            if not self._has_remote(remote):
                if self._status_cache is not None and self._status_cache[1].get("remote") == remote:
                    self._status_cache = None
                    self._status_token_fp = ""
                self._last_failed_status = None
                return _with_oauth({
                    "installed": True,
                    "connected": False,
                    "remote": remote,
                    "auth_epoch": self._auth_epoch,
                    "token_fp": "",
                    "pending_auth": self.pending_auth,
                    "message": "尚未授权直连 Google Drive",
                })
            epoch = self._cache_epoch
            auth_epoch_snap = self._auth_epoch
            prev_cache = self._status_cache[1] if self._status_cache else None
            prev_token_fp = self._status_token_fp
            token_fp = self._read_remote_token_fingerprint(remote)
            oauth_snap = self._read_remote_oauth_state(cfg)
            try:
                if self._token_needs_refresh(remote):
                    async with self._token_refresh_lock:
                        rc, out, err = await self._run_rclone(cfg, ["about", f"{remote}:", "--json"], timeout=35.0)
                else:
                    rc, out, err = await self._run_rclone(cfg, ["about", f"{remote}:", "--json"], timeout=35.0)
                if rc != 0:
                    post_token_fp = self._read_remote_token_fingerprint(remote)
                    token_ok = not post_token_fp or not token_fp or post_token_fp == token_fp
                    if _attempt == 0 and (epoch != self._cache_epoch or not token_ok):
                        continue
                    low_err = err.lower()
                    diag_msg = _diagnose_drive_error(
                        err,
                        using_custom_client=bool(oauth_snap.get("using_custom_client_id")),
                    )
                    is_auth_err = any(
                        k in low_err
                        for k in (
                            "invalid_grant",
                            "token expired",
                            "token has been expired or revoked",
                            "unauthorized",
                            "401",
                            "invalid_client",
                            "redirect_uri_mismatch",
                            "accessnotconfigured",
                            "drive api has not been used",
                            "has not been used in project",
                        )
                    )
                    if (
                        not is_auth_err
                        and epoch == self._cache_epoch
                        and token_ok
                        and self._status_cache is not None
                        and self._status_cache[1].get("remote") == remote
                        and self._has_remote(remote)
                    ):
                        # Transient proxy blip after a previous successful check: keep cached status with warning
                        fallback = dict(self._status_cache[1])
                        fallback["installed"] = True
                        fallback["connected"] = True
                        fallback["warning"] = diag_msg or _summarize_rclone_error(err, 200) or err[-200:]
                        fallback["pending_auth"] = self.pending_auth
                        fallback["auth_epoch"] = auth_epoch_snap
                        fallback.setdefault("token_fp", (self._status_token_fp or token_fp)[:16])
                        return _with_oauth(fallback)
                    if epoch == self._cache_epoch:
                        self._status_cache = None
                        self._status_token_fp = ""
                    err_res = _with_oauth({
                        "installed": True,
                        "connected": False,
                        "remote": remote,
                        "auth_epoch": auth_epoch_snap,
                        "token_fp": token_fp[:16],
                        "pending_auth": self.pending_auth,
                        "error": diag_msg or _summarize_rclone_error(err, 300) or "rclone 无法连接 Google Drive，请检查代理或网络。",
                    })
                    if epoch == self._cache_epoch:
                        self._last_failed_status = (time.time(), err_res)
                    return err_res
                info = json.loads(out)
                total_gb = round(info.get("total", 0) / (1024**3), 1)
                used_gb = round(info.get("used", 0) / (1024**3), 1)
                free_gb = round(info.get("free", 0) / (1024**3), 1)
                drive_email = await self._fetch_drive_user_email(cfg)
                post_token_fp = self._read_remote_token_fingerprint(remote)
                token_ok = not post_token_fp or not token_fp or post_token_fp == token_fp
                if epoch != self._cache_epoch or not token_ok:
                    if _attempt == 0:
                        continue
                    return _with_oauth({
                        "installed": True,
                        "connected": True,
                        "remote": remote,
                        "email": drive_email,
                        "token_fp": token_fp[:16],
                        "auth_epoch": auth_epoch_snap,
                        "total_gb": total_gb,
                        "used_gb": used_gb,
                        "free_gb": free_gb,
                        "pending_auth": self.pending_auth,
                    })
                effective_fp = post_token_fp or token_fp
                if (
                    not drive_email
                    and prev_cache is not None
                    and prev_cache.get("remote") == remote
                    and token_fp
                    and prev_token_fp == token_fp
                    and prev_cache.get("email")
                ):
                    drive_email = str(prev_cache.get("email") or "").strip() or None
                res = _with_oauth({
                    "installed": True,
                    "connected": True,
                    "remote": remote,
                    "email": drive_email,
                    "token_fp": effective_fp[:16],
                    "auth_epoch": auth_epoch_snap,
                    "total_gb": total_gb,
                    "used_gb": used_gb,
                    "free_gb": free_gb,
                    "pending_auth": self.pending_auth,
                })
                now = time.time()
                cache_ts = now if drive_email else (now - 270.0)
                self._status_cache = (cache_ts, res)
                self._status_token_fp = effective_fp
                self._last_failed_status = None
                return res
            except Exception as exc:
                post_token_fp = self._read_remote_token_fingerprint(remote)
                token_ok = not post_token_fp or not token_fp or post_token_fp == token_fp
                if _attempt == 0 and (epoch != self._cache_epoch or not token_ok):
                    continue
                diag_msg = _diagnose_drive_error(
                    str(exc),
                    using_custom_client=bool(oauth_snap.get("using_custom_client_id")),
                )
                if (
                    epoch == self._cache_epoch
                    and token_ok
                    and self._status_cache is not None
                    and self._status_cache[1].get("remote") == remote
                    and self._has_remote(remote)
                ):
                    fallback = dict(self._status_cache[1])
                    fallback["installed"] = True
                    fallback["connected"] = True
                    fallback["warning"] = diag_msg or str(exc)
                    fallback["pending_auth"] = self.pending_auth
                    fallback["auth_epoch"] = auth_epoch_snap
                    fallback.setdefault("token_fp", (self._status_token_fp or token_fp)[:16])
                    return _with_oauth(fallback)
                err_res = _with_oauth({
                    "installed": True,
                    "connected": False,
                    "remote": remote,
                    "auth_epoch": auth_epoch_snap,
                    "token_fp": token_fp[:16],
                    "pending_auth": self.pending_auth,
                    "error": diag_msg or str(exc),
                })
                if epoch == self._cache_epoch:
                    self._last_failed_status = (time.time(), err_res)
                return err_res

    async def start_auth(
        self,
        cfg: AppConfig,
        *,
        timeout: float = 300.0,
        can_commit_token: Optional[Callable[[], bool]] = None,
    ) -> dict[str, Any]:
        """Launches `rclone authorize drive` so the user clicks Allow once in browser (no copy-paste)."""
        url_event = asyncio.Event()
        holder: dict[str, Any] = {"url": None}

        async with self._auth_lock:
            old_proc = self._auth_proc
            old_task = self._auth_reader_task
            if old_proc and old_proc.returncode is None:
                await kill_proc_tree_async(old_proc, hub=self.hub)
            if old_task is not None and not old_task.done():
                try:
                    await asyncio.wait_for(asyncio.shield(old_task), timeout=1.0)
                except Exception:
                    pass

            cmd = [self._resolve_rclone(), "authorize", "--", "drive"]
            using_custom = bool(cfg.rclone_client_id.strip() and cfg.rclone_client_secret.strip())
            if using_custom:
                cmd.extend([cfg.rclone_client_id.strip(), cfg.rclone_client_secret.strip()])

            self.hub.log("正在启动 Google Drive 直连授权（浏览器将自动打开）...", level="info")
            auth_env = self._build_env(cfg)
            auth_env["RCLONE_CONFIG"] = str(RCLONE_CONF)
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                env=auth_env,
                limit=SUBPROC_LIMIT,
            )
            self._auth_proc = proc
            self._live_procs.add(proc)

            async def _reader() -> None:
                collected: list[str] = []
                try:
                    assert proc.stdout is not None
                    while True:
                        raw = await asyncio.wait_for(proc.stdout.readline(), timeout=timeout)
                        if not raw:
                            break
                        text = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                        collected.append(text)
                        m = RCLONE_AUTH_URL_RE.search(text)
                        if m and not holder["url"]:
                            holder["url"] = m.group(0)
                            auth_msg = "请在弹出的浏览器页面选择对应的 Google 账号并点击“允许”（看到 Success! 即自动完成，无需复制授权码）。"
                            if using_custom:
                                auth_msg += (
                                    "\n\n提示：当前使用自备 OAuth 凭据。若 Google 弹出「Google 尚未验证此应用」，"
                                    "请点击左下角「高级」→「继续前往」，并在权限页务必勾选 Google 云端硬盘全部读写权限。"
                                )
                            self.pending_auth = {
                                "kind": "rclone",
                                "url": holder["url"],
                                "message": auth_msg,
                                "custom_oauth": using_custom,
                            }
                            self.hub.emit_event("auth_prompt", self.pending_auth)
                            url_event.set()
                    rc = await wait_proc_safe(proc, hub=self.hub)
                    full = "\n".join(collected)
                    is_current = self._auth_proc is proc
                    if rc == 0:
                        m_tok = TOKEN_BLOCK_RE.search(full)
                        if m_tok and is_current:
                            async with self._token_refresh_lock:
                                allowed = (
                                    can_commit_token()
                                    if can_commit_token is not None
                                    else (self.hub.active_job_id is None)
                                )
                                if allowed and self._auth_proc is proc:
                                    stale_procs = [
                                        p
                                        for p in list(self._live_procs)
                                        if p is not proc and getattr(p, "returncode", None) is None
                                    ]
                                    if stale_procs:
                                        await asyncio.gather(
                                            *(kill_proc_tree_async(p, hub=self.hub) for p in stale_procs),
                                            return_exceptions=True,
                                        )
                                        for p in stale_procs:
                                            self._live_procs.discard(p)
                                    self._write_remote_token(cfg, m_tok.group(1))
                                    self.hub.log("Google Drive 直连授权成功！现在无需开 GPU 即可直接读写云盘。", level="success")
                                    self.hub.emit_event("status_refresh", {})
                                elif not allowed:
                                    self.hub.log(
                                        "检测到当前仍有任务正在运行或挂载云盘，已拒绝写入新的 Google Drive 授权令牌以免账号混用。",
                                        level="error",
                                    )
                        elif not m_tok:
                            self.hub.log("授权结束但未解析到令牌，请重试。", level="error")
                    elif is_current:
                        tail = " | ".join(ln.strip() for ln in collected[-3:] if ln.strip())
                        low_full = full.lower()
                        if any(
                            tok in low_full
                            for tok in (
                                "address already in use",
                                "only one usage of each socket address",
                            )
                        ) or re.search(
                            r"(?:bind|listen)[^\n]*53682|53682[^\n]*(?:bind|address already in use)",
                            low_full,
                        ):
                            self.hub.log(
                                f"Google Drive 授权失败：本地回调端口 127.0.0.1:53682 被其他进程占用，请先关闭占用该端口的程序后再试。"
                                + (f" ({tail})" if tail else ""),
                                level="error",
                            )
                        else:
                            diag_msg = _diagnose_drive_error(full, using_custom_client=using_custom)
                            if diag_msg:
                                self.hub.log(
                                    f"Google Drive 授权失败：{diag_msg}" + (f" ({tail})" if tail else ""),
                                    level="error",
                                )
                            else:
                                self.hub.log(
                                    f"Google Drive 授权未完成 (exit={rc}){': ' + tail if tail else ''}",
                                    level="warn",
                                )
                except asyncio.TimeoutError:
                    self.hub.log(f"Google Drive 授权等待超时（{timeout:.0f}s），已终止授权进程。", level="warn")
                    await kill_proc_tree_async(proc, hub=self.hub)
                except asyncio.CancelledError:
                    await kill_proc_tree_async(proc, hub=self.hub)
                    raise
                except Exception as exc:
                    self.hub.log(f"Google Drive 授权监听异常：{exc}", level="error")
                    await kill_proc_tree_async(proc, hub=self.hub)
                finally:
                    self._live_procs.discard(proc)
                    if self._auth_proc is proc:
                        self._auth_proc = None
                        self.pending_auth = None
                        self.hub.emit_event("auth_prompt", None)
                        self.hub.emit_event("status_refresh", {})
                    url_event.set()

            self._auth_reader_task = asyncio.create_task(_reader())

        try:
            await asyncio.wait_for(url_event.wait(), timeout=15.0)
        except asyncio.TimeoutError:
            pass
        return {"ok": True, "url": holder["url"], "pending_auth": self.pending_auth}

    async def _lsjson(
        self,
        cfg: AppConfig,
        remote_subpath: str,
        *,
        recursive: bool = False,
        max_depth: Optional[int] = None,
        dirs_only: bool = False,
        files_only: bool = False,
        extra_flags: Optional[list[str]] = None,
        stream_tracker: Optional[_RcloneStreamTracker] = None,
        timeout: float = 90.0,
    ) -> list[dict[str, Any]]:
        remote = cfg.rclone_remote or "gdrive"
        clean_sub = remote_subpath.strip("/")
        target = f"{remote}:{clean_sub}" if clean_sub else f"{remote}:"
        args = ["lsjson", target, "--no-mimetype", "--checkers", "4"]
        if recursive:
            args.append("--recursive")
        if max_depth is not None:
            args.extend(["--max-depth", str(max_depth)])
        if dirs_only:
            args.append("--dirs-only")
        if files_only:
            args.append("--files-only")
        if extra_flags:
            args.extend(extra_flags)
        if stream_tracker is not None:
            args.append("-vv")
        tracker = (
            stream_tracker.clone(ignore_dir_not_found=True)
            if stream_tracker is not None
            else None
        )
        rc, out, err = await self._run_rclone(
            cfg,
            args,
            timeout=timeout,
            stream_stderr=(tracker is not None),
            stream_tracker=tracker,
        )
        if rc != 0:
            if _LSJSON_DIR_NOT_FOUND_RE.search(err or ""):
                return []
            raise RuntimeError(f"读取云盘目录失败 ({remote_subpath}): {_summarize_rclone_error(err, 400)}")
        out = out.strip()
        return json.loads(out) if out else []

    async def _gather_cancel_on_error(self, *coros: Any) -> list[Any]:
        tasks = [asyncio.create_task(c) for c in coros]
        try:
            return await asyncio.gather(*tasks)
        except BaseException:
            pending = [t for t in tasks if not t.done()]
            for t in pending:
                t.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            for t in tasks:
                if t.done() and not t.cancelled():
                    t.exception()
            raise

    async def list_batches(self, cfg: AppConfig, *, manual: bool = False) -> dict[str, Any]:
        """Fast lightweight batch listing (dirs-only across music/De-reverb/output to avoid Drive rate limits)."""
        f = cfg.folders
        t0 = time.monotonic()
        rate_warn_state = [-1e9]
        prefix = "刷新云盘批次 ·"
        m_tracker = (
            self._make_anon_tracker(prefix, shared_rate_warn_state=rate_warn_state, ignore_dir_not_found=True)
            if manual
            else None
        )
        d_tracker = (
            self._make_anon_tracker(prefix, shared_rate_warn_state=rate_warn_state, ignore_dir_not_found=True)
            if manual
            else None
        )
        o_tracker = (
            self._make_anon_tracker(prefix, shared_rate_warn_state=rate_warn_state, ignore_dir_not_found=True)
            if manual
            else None
        )
        if manual:
            self.hub.log("正在刷新 Google Drive 云盘批次列表（music/、De-reverb/、推理后音频/）...", level="info")
        try:
            m_items, d_dirs, o_dirs = await self._gather_cancel_on_error(
                self._lsjson(cfg, f.music_dir, dirs_only=False, extra_flags=["--no-modtime"], stream_tracker=m_tracker),
                self._lsjson(cfg, f.dereverb_dir, dirs_only=True, extra_flags=["--no-modtime"], stream_tracker=d_tracker),
                self._lsjson(cfg, f.output_dir, dirs_only=True, extra_flags=["--no-modtime"], stream_tracker=o_tracker),
            )
        except asyncio.CancelledError:
            if manual:
                self.hub.log("已取消刷新云盘批次列表的请求（已被新请求取代或客户端已断开）。", level="info")
            raise
        except Exception as exc:
            if manual:
                self.hub.log(f"刷新云盘批次列表失败（耗时 {time.monotonic() - t0:.1f}s）：{exc}", level="error")
            raise

        m_set = {x["Name"] for x in m_items if x.get("IsDir") and x.get("Name") and not x["Name"].startswith(".")}
        loose_music_files = sorted(
            [
                {
                    "name": x["Name"],
                    "size_mb": round(max(0, int(x.get("Size") or 0)) / (1024 * 1024), 2),
                }
                for x in m_items
                if not x.get("IsDir")
                and x.get("Name")
                and not x["Name"].startswith(".")
                and _is_audio_name(x["Name"])
            ],
            key=lambda item: item["name"].lower(),
        )
        d_set = {x["Name"] for x in d_dirs if x.get("Name") and not x["Name"].startswith(".")}
        o_set = {x["Name"] for x in o_dirs if x.get("Name") and not x["Name"].startswith(".")}
        all_names = sorted(m_set | d_set | o_set, key=lambda s: s.lower())

        batches = []
        for name in all_names:
            batches.append(
                {
                    "name": name,
                    "has_music": name in m_set,
                    "has_dereverb": name in d_set,
                    "has_output": name in o_set,
                    "music_count": 1 if name in m_set else 0,
                    "vocal_count": 1 if name in d_set else 0,
                    "deharmony_count": 1 if name in d_set else 0,
                    "dereverb_total": 1 if name in d_set else 0,
                    "dereverb_unassigned": 1 if name in d_set else 0,
                    "dereverb_male": 0,
                    "dereverb_female": 0,
                    "output_count": 1 if name in o_set else 0,
                    "summary_only": True,
                }
            )
        if manual:
            dt = time.monotonic() - t0
            loose_note = f"；检测到 {f.music_dir.strip('/')}/ 根目录有 {len(loose_music_files)} 首未归档散落音频" if loose_music_files else ""
            self.hub.log(
                f"云盘批次列表刷新完成：共 {len(batches)} 个批次（耗时 {dt:.1f}s）{loose_note}。",
                level="success" if batches else "info",
            )
        return {
            "ok": True,
            "source": "rclone_direct",
            "batches": batches,
            "loose_music_files": loose_music_files,
            "loose_music_count": len(loose_music_files),
        }

    async def get_batch_detail(
        self,
        cfg: AppConfig,
        batch_name: str,
        *,
        manual: bool = False,
    ) -> dict[str, Any]:
        """Exact counts (all 3 UVR stages + dry vocals + outputs) for the ONE selected batch."""
        f = cfg.folders
        clean = batch_name.strip("/")
        t0 = time.monotonic()
        rate_warn_state = [-1e9]
        prefix = f"读取批次「{clean}」·"

        def _mk_tracker() -> Optional[_RcloneStreamTracker]:
            return (
                self._make_anon_tracker(
                    prefix,
                    shared_rate_warn_state=rate_warn_state,
                    ignore_dir_not_found=True,
                )
                if manual
                else None
            )

        if manual:
            self.hub.log(f"正在读取云盘批次「{clean}」详情（原曲 / 分离阶段 / 干音 / 成品）...", level="info")
        sem = asyncio.Semaphore(3)

        async def _guarded(factory: Any) -> Any:
            async with sem:
                return await factory()

        try:
            m_items, v_items, h_items, d_res, o_res = await self._gather_cancel_on_error(
                _guarded(lambda: self._lsjson(cfg, f"{f.music_dir.strip('/')}/{clean}", files_only=False, extra_flags=["--no-modtime"], stream_tracker=_mk_tracker())),
                _guarded(lambda: self._lsjson(cfg, f"{f.vocal_sep_dir.strip('/')}/{clean}", files_only=True, extra_flags=["--no-modtime"], stream_tracker=_mk_tracker())),
                _guarded(lambda: self._lsjson(cfg, f"{f.deharmony_dir.strip('/')}/{clean}", files_only=True, extra_flags=["--no-modtime"], stream_tracker=_mk_tracker())),
                _guarded(lambda: self.list_dry_vocals(cfg, clean, stream_tracker=_mk_tracker())),
                _guarded(lambda: self.list_outputs(cfg, clean, stream_tracker=_mk_tracker())),
            )
        except asyncio.CancelledError:
            if manual:
                self.hub.log(f"已取消读取批次「{clean}」详情的请求（已被新请求取代或客户端已断开）。", level="info")
            raise
        except Exception as exc:
            if manual:
                self.hub.log(f"读取批次「{clean}」详情失败（耗时 {time.monotonic() - t0:.1f}s）：{exc}", level="error")
            raise
        music_files = [x for x in m_items if not x.get("IsDir") and _is_audio_name(x.get("Name", ""))]
        music_subdirs = sorted(
            {
                x["Name"]
                for x in m_items
                if x.get("IsDir") and x.get("Name") and not x["Name"].startswith(".")
            },
            key=lambda s: s.lower(),
        )
        music_archives = sorted(
            {
                x["Name"]
                for x in m_items
                if not x.get("IsDir")
                and x.get("Name")
                and Path(x["Name"]).suffix.lower() in ARCHIVE_EXTS
            },
            key=lambda s: s.lower(),
        )
        vocal_files = [x for x in v_items if _is_audio_name(x.get("Name", ""))]
        deharm_files = [x for x in h_items if _is_audio_name(x.get("Name", ""))]
        dry_files = d_res["files"]
        out_files = o_res["files"]
        male_cnt = sum(1 for x in dry_files if x["group"] == "male")
        female_cnt = sum(1 for x in dry_files if x["group"] == "female")
        un_cnt = sum(1 for x in dry_files if x["group"] == "unassigned")
        if manual:
            dt = time.monotonic() - t0
            self.hub.log(
                f"批次「{clean}」详情加载完成：原曲 {len(music_files)} 首 · 干音 {len(dry_files)} 首 · 成品 {len(out_files)} 首（耗时 {dt:.1f}s）。",
                level="info",
            )
        return {
            "ok": True,
            "batch": {
                "name": clean,
                "music_count": len(music_files),
                "music_subdirs": music_subdirs,
                "music_archives": music_archives,
                "vocal_count": len(vocal_files),
                "deharmony_count": len(deharm_files),
                "dereverb_total": len(dry_files),
                "dereverb_unassigned": un_cnt,
                "dereverb_male": male_cnt,
                "dereverb_female": female_cnt,
                "output_count": len(out_files),
                "summary_only": False,
            },
            "dry_vocals": dry_files,
            "outputs": out_files,
            "output_dir": o_res["output_dir"],
        }

    async def resolve_folder_url(
        self,
        cfg: AppConfig,
        remote_subpath: str,
        *,
        create_if_missing: bool = False,
    ) -> dict[str, Any]:
        """Resolves a Google Drive web folder URL by Folder ID, optionally creating it via rclone mkdir."""
        remote = cfg.rclone_remote or "gdrive"
        clean_sub = remote_subpath.strip("/")
        using_custom = bool(self._read_remote_oauth_state(cfg).get("using_custom_client_id"))
        if create_if_missing and clean_sub:
            rc_mk, _, err_mk = await self._run_rclone(
                cfg,
                ["mkdir", f"{remote}:{clean_sub}"],
                timeout=45.0,
            )
            if rc_mk != 0:
                diag_mk = _diagnose_drive_error(err_mk, using_custom_client=using_custom)
                raise RuntimeError(
                    f"创建 Google Drive 目录失败 ({clean_sub}): {diag_mk or _summarize_rclone_error(err_mk, 300)}"
                )

        fallback_url = "https://drive.google.com/drive/my-drive"
        target = f"{remote}:{clean_sub}" if clean_sub else f"{remote}:"
        rc_stat, out_stat, err_stat = await self._run_rclone(
            cfg,
            ["lsjson", "--stat", "--no-mimetype", "--no-modtime", target],
            timeout=45.0,
        )
        if rc_stat == 0 and out_stat.strip():
            try:
                parsed = json.loads(out_stat.strip())
                if isinstance(parsed, list):
                    parsed = parsed[0] if parsed else {}
                if isinstance(parsed, dict):
                    folder_id = str(parsed.get("ID") or "").strip()
                    if folder_id and parsed.get("IsDir", True):
                        return {
                            "ok": True,
                            "exists": True,
                            "remote_path": clean_sub,
                            "folder_id": folder_id,
                            "url": f"https://drive.google.com/drive/folders/{folder_id}",
                        }
            except ValueError:
                pass
        elif rc_stat != 0:
            if _LSJSON_DIR_NOT_FOUND_RE.search(err_stat or ""):
                return {
                    "ok": True,
                    "exists": False,
                    "remote_path": clean_sub,
                    "folder_id": "",
                    "url": fallback_url,
                }
            diag_stat = _diagnose_drive_error(err_stat, using_custom_client=using_custom)
            low_stat = (err_stat or "").lower()
            is_stat_flag_unsupported = any(
                tok in low_stat for tok in ("unknown flag", "flag provided but not defined", "--stat")
            )
            if diag_stat or not is_stat_flag_unsupported:
                raise RuntimeError(
                    f"查询 Google Drive 目录失败 ({clean_sub or '/'}): {diag_stat or _summarize_rclone_error(err_stat, 300)}"
                )

        if not clean_sub:
            return {
                "ok": True,
                "exists": True,
                "remote_path": "",
                "folder_id": "",
                "url": fallback_url,
            }

        parent, _, leaf = clean_sub.rpartition("/")
        items = await self._lsjson(
            cfg,
            parent,
            dirs_only=True,
            extra_flags=["--no-modtime"],
            timeout=45.0,
        )
        matched = next(
            (x for x in items if x.get("IsDir", True) and x.get("Name") == leaf and str(x.get("ID") or "").strip()),
            None,
        )
        if matched is None:
            exists_no_id = any(x.get("IsDir", True) and x.get("Name") == leaf for x in items)
            return {
                "ok": True,
                "exists": exists_no_id,
                "remote_path": clean_sub,
                "folder_id": "",
                "url": fallback_url,
            }
        folder_id = str(matched.get("ID") or "").strip()
        return {
            "ok": True,
            "exists": True,
            "remote_path": clean_sub,
            "folder_id": folder_id,
            "url": f"https://drive.google.com/drive/folders/{folder_id}",
        }

    async def archive_loose_music(
        self,
        cfg: AppConfig,
        batch_name: str,
        filenames: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        """Moves loose audio files from music/ root into music/<batch_name>/ server-side without overwriting."""
        remote = cfg.rclone_remote or "gdrive"
        music_dir = cfg.folders.music_dir.strip("/")
        clean_batch = batch_name.strip("/")
        m_items = await self._lsjson(
            cfg,
            music_dir,
            dirs_only=False,
            extra_flags=["--no-modtime"],
            timeout=60.0,
        )
        loose_items = [
            x
            for x in m_items
            if not x.get("IsDir")
            and x.get("Name")
            and not x["Name"].startswith(".")
            and _is_audio_name(x["Name"])
        ]
        if filenames is not None:
            wanted = {str(name) for name in filenames if str(name)}
            selected = [x for x in loose_items if x["Name"] in wanted]
        else:
            selected = loose_items
        if not selected:
            raise RuntimeError(f"{music_dir}/ 根目录当前没有可归档的散落音频文件。")

        name_counts = collections.Counter(x["Name"] for x in selected)
        dup_names = sorted(name for name, cnt in name_counts.items() if cnt > 1)
        if dup_names:
            self.hub.log(
                f"⚠️ Google Drive `{music_dir}/` 根目录存在同名重复文件（{', '.join(dup_names[:5])}），为防止 moveto 误操作已中止归档。",
                level="warn",
            )
            raise RuntimeError(f"{music_dir}/ 根目录存在同名重复文件，为防误操作已中止归档：{', '.join(dup_names[:5])}")

        selected_names = sorted([x["Name"] for x in selected], key=lambda s: s.lower())
        target_dir = f"{music_dir}/{clean_batch}"
        existing_items = await self._lsjson(
            cfg,
            target_dir,
            dirs_only=False,
            extra_flags=["--no-modtime"],
            timeout=60.0,
        )
        existing_names = {x.get("Name") for x in existing_items if x.get("Name")}
        conflicts = [name for name in selected_names if name in existing_names]
        if conflicts:
            raise RuntimeError(
                f"目标批次 `{clean_batch}` 已存在同名文件，为防止覆盖已中止归档：{', '.join(conflicts[:5])}"
            )

        using_custom = bool(self._read_remote_oauth_state(cfg).get("using_custom_client_id"))
        rc_mk, _, err_mk = await self._run_rclone(
            cfg,
            ["mkdir", f"{remote}:{target_dir}"],
            timeout=45.0,
        )
        if rc_mk != 0:
            diag_mk = _diagnose_drive_error(err_mk, using_custom_client=using_custom)
            raise RuntimeError(f"创建目标批次目录失败 ({target_dir}): {diag_mk or _summarize_rclone_error(err_mk, 300)}")

        moved: list[str] = []
        for name in selected_names:
            src = f"{remote}:{music_dir}/{name}"
            dst = f"{remote}:{target_dir}/{name}"
            try:
                rc_mv, _, err_mv = await self._run_rclone(
                    cfg,
                    ["moveto", src, dst, "--immutable", "--retries", "3"],
                    timeout=120.0,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                moved_note = f"（此前已有 {len(moved)} 首移入 {clean_batch}/）" if moved else ""
                raise RuntimeError(
                    f"云盘归档移动异常或超时 ({name} -> {clean_batch}/){moved_note}（当前文件状态请刷新云盘确认）: {exc}"
                ) from exc
            if rc_mv != 0:
                diag_mv = _diagnose_drive_error(err_mv, using_custom_client=using_custom)
                detail = diag_mv or _summarize_rclone_error(err_mv, 300)
                moved_note = f"（此前已有 {len(moved)} 首移入 {clean_batch}/）" if moved else ""
                raise RuntimeError(f"云盘归档移动失败 ({name} -> {clean_batch}/){moved_note}: {detail}")
            moved.append(name)

        return {
            "ok": True,
            "batch_name": clean_batch,
            "moved_count": len(moved),
            "moved_files": moved,
        }

    async def import_drive_folder(
        self,
        cfg: AppConfig,
        folder_url_or_id: str,
        batch_name: str,
        *,
        job_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Server-side copies top-level audio files from any Google Drive folder into music/<batch_name>/."""
        folder_id, resource_key = parse_drive_folder_ref(folder_url_or_id)
        remote = cfg.rclone_remote or "gdrive"
        music_dir = cfg.folders.music_dir.strip("/")
        clean_batch = batch_name.strip("/")
        src = (
            f"{remote},root_folder_id={folder_id},resource_key={resource_key}:"
            if resource_key
            else f"{remote},root_folder_id={folder_id}:"
        )
        dst = f"{remote}:{music_dir}/{clean_batch}"
        using_custom = bool(self._read_remote_oauth_state(cfg).get("using_custom_client_id"))

        self.hub.log(
            f"正在检查 Google Drive 文件夹 ({folder_id}) 顶层音频文件...",
            job_id=job_id,
        )
        rc_ls, out_ls, err_ls = await self._run_rclone(
            cfg,
            ["lsjson", "--max-depth", "1", "--no-mimetype", "--no-modtime", "--", src],
            timeout=60.0,
            job_id=job_id,
            track_as_job=True,
        )
        if self.hub.is_cancelled(job_id):
            raise asyncio.CancelledError()
        if rc_ls != 0:
            diag_ls = _diagnose_drive_error(err_ls, using_custom_client=using_custom)
            raise RuntimeError(f"读取 Google Drive 分享文件夹失败: {diag_ls or _summarize_rclone_error(err_ls, 400)}")

        try:
            top_items = json.loads(out_ls) if out_ls.strip() else []
        except ValueError:
            top_items = []
        if not isinstance(top_items, list):
            top_items = []

        audio_items = [
            x
            for x in top_items
            if isinstance(x, dict)
            and not x.get("IsDir")
            and x.get("Name")
            and not str(x["Name"]).startswith(".")
            and _is_audio_name(str(x["Name"]))
        ]
        if not audio_items:
            has_subdirs = any(
                isinstance(x, dict) and x.get("IsDir") and x.get("Name") and not str(x["Name"]).startswith(".")
                for x in top_items
            )
            has_archives = any(
                isinstance(x, dict)
                and not x.get("IsDir")
                and x.get("Name")
                and Path(str(x["Name"])).suffix.lower() in ARCHIVE_EXTS
                for x in top_items
            )
            if has_subdirs or has_archives:
                raise RuntimeError(
                    "该 Google Drive 文件夹顶层没有可复制的音频文件（检测到子目录或压缩包；当前仅支持复制文件夹顶层音频，不会递归子目录或自动解压）。"
                )
            raise RuntimeError("该 Google Drive 文件夹顶层没有可复制的音频文件（支持常见音频格式：wav/mp3/flac 等）。")

        self.hub.log(
            f"检测到 {len(audio_items)} 首顶层音频，正在从 Google Drive ({folder_id}) 云端复制到 {music_dir}/{clean_batch}/（0 本地流量）...",
            job_id=job_id,
        )
        args = [
            "copy",
            "--max-depth",
            "1",
            "--ignore-case",
            "--server-side-across-configs",
            "--drive-chunk-size",
            "64M",
            "--filter",
            "- .*",
        ]
        for ext in sorted(AUDIO_EXTS):
            args.extend(["--filter", f"+ *{ext}"])
        args.extend(
            [
                "--filter",
                "- *",
                "--retries",
                "3",
                "--stats",
                "2s",
                "--stats-one-line",
                "-vv",
                "--",
                src,
                dst,
            ]
        )
        tracker = _RcloneStreamTracker(
            self.hub,
            job_id=job_id,
            progress_range=None,
            progress_prefix=f"云端复制 {clean_batch} ·",
            expected_bytes=None,
            client_id_warned_jobs=self._client_id_warned_jobs,
            anon_client_warn_state=self._anon_client_warn_state,
            single_file=False,
            operation="transfer",
        )
        rc, _, err = await self._run_rclone(
            cfg,
            args,
            timeout=None,
            stream_stderr=True,
            job_id=job_id,
            track_as_job=True,
            progress_prefix=f"云端复制 {clean_batch} ·",
            stream_tracker=tracker,
            single_file=False,
        )
        if self.hub.is_cancelled(job_id):
            raise asyncio.CancelledError()
        if rc != 0:
            diag_msg = _diagnose_drive_error(
                err,
                using_custom_client=using_custom,
            )
            raise RuntimeError(f"Google Drive 云端复制失败: {diag_msg or _summarize_rclone_error(err, 400)}")
        copied_count = len(tracker.copied_files)
        source_audio_count = len(audio_items)
        if copied_count == 0:
            self.hub.log(
                f"Google Drive 云端复制完成（源目录共 {source_audio_count} 首，目标目录均已存在且一致，本次实际复制 0 首）：{music_dir}/{clean_batch}/",
                level="success",
                job_id=job_id,
            )
        elif copied_count < source_audio_count:
            self.hub.log(
                f"Google Drive 云端复制完成（实际复制 {copied_count} 首，源目录共 {source_audio_count} 首，其余已跳过）：{music_dir}/{clean_batch}/",
                level="success",
                job_id=job_id,
            )
        else:
            self.hub.log(
                f"Google Drive 云端复制完成（共复制 {copied_count} 首）：{music_dir}/{clean_batch}/",
                level="success",
                job_id=job_id,
            )
        return {
            "ok": True,
            "batch_name": clean_batch,
            "folder_id": folder_id,
            "copied_count": copied_count,
            "source_audio_count": source_audio_count,
        }

    async def _upload_items_to_remote_dir(
        self,
        cfg: AppConfig,
        remote_subdir: str,
        items: list[dict[str, str]],
        *,
        job_id: Optional[str] = None,
    ) -> list[str]:
        remote = cfg.rclone_remote or "gdrive"
        clean_sub = remote_subdir.strip("/")
        uploaded: list[str] = []
        total = max(1, len(items))

        for idx, item in enumerate(items, start=1):
            if self.hub.is_cancelled(job_id):
                raise asyncio.CancelledError()
            local_path = Path(item["local_path"])
            orig_name = item["original_name"]
            file_size = local_path.stat().st_size
            mb = round(file_size / (1024 * 1024), 1)
            target = f"{remote}:{clean_sub}/{orig_name}"
            lo = int(((idx - 1) / total) * 100)
            hi = int((idx / total) * 100)
            self.hub.log(
                f"[{idx}/{len(items)}] Google Drive 原生直传: {orig_name} ({mb} MB) -> {clean_sub}/",
                job_id=job_id,
            )
            rc, _, err = await self._run_rclone(
                cfg,
                [
                    "copyto",
                    str(local_path),
                    target,
                    "--drive-chunk-size",
                    "64M",
                    "--retries",
                    "3",
                    "--stats",
                    "1s",
                    "--stats-one-line",
                    "-vv",
                ],
                timeout=None,
                stream_stderr=True,
                job_id=job_id,
                track_as_job=True,
                progress_range=(lo, hi),
                progress_prefix=f"[{idx}/{len(items)}] {orig_name} ·",
                expected_bytes=file_size,
            )
            if self.hub.is_cancelled(job_id):
                raise asyncio.CancelledError()
            if rc != 0:
                raise RuntimeError(f"直传 Google Drive 失败 ({orig_name}): {_summarize_rclone_error(err, 500)}")
            uploaded.append(orig_name)
            self.hub.log(f"[{idx}/{len(items)}] 上传完成: {orig_name}", level="success", job_id=job_id)

        return uploaded

    async def upload_files(
        self,
        cfg: AppConfig,
        batch_name: str,
        items: list[dict[str, str]],
        *,
        job_id: Optional[str] = None,
    ) -> dict[str, Any]:
        music_dir = cfg.folders.music_dir.strip("/")
        clean_batch = batch_name.strip("/")
        uploaded = await self._upload_items_to_remote_dir(
            cfg,
            f"{music_dir}/{clean_batch}",
            items,
            job_id=job_id,
        )
        return {"ok": True, "batch_name": clean_batch, "uploaded": uploaded}

    async def upload_model_files(
        self,
        cfg: AppConfig,
        folder_name: str,
        items: list[dict[str, str]],
        *,
        job_id: Optional[str] = None,
    ) -> dict[str, Any]:
        backup_dir = cfg.folders.applio_backup_dir.strip("/")
        clean_folder = folder_name.strip("/")
        uploaded = await self._upload_items_to_remote_dir(
            cfg,
            f"{backup_dir}/{clean_folder}",
            items,
            job_id=job_id,
        )
        self.invalidate_cache()
        return {"ok": True, "folder_name": clean_folder, "uploaded": uploaded}

    async def list_dry_vocals(
        self,
        cfg: AppConfig,
        batch_name: str,
        *,
        stream_tracker: Optional[_RcloneStreamTracker] = None,
    ) -> dict[str, Any]:
        subpath = f"{cfg.folders.dereverb_dir.strip('/')}/{batch_name.strip('/')}"
        items = await self._lsjson(cfg, subpath, recursive=True, max_depth=2, stream_tracker=stream_tracker)
        files = []
        for it in items:
            if it.get("IsDir") or not _is_audio_name(it.get("Name", "")):
                continue
            rel = it.get("Path", it["Name"])
            parts = rel.split("/")
            if len(parts) == 1:
                grp = "unassigned"
            elif len(parts) == 2 and parts[0] == "女声":
                grp = "female"
            elif len(parts) == 2 and parts[0] == "男声":
                grp = "male"
            else:
                continue
            files.append(
                {
                    "filename": it["Name"],
                    "size_mb": round(it.get("Size", 0) / (1024 * 1024), 2),
                    "group": grp,
                    "rel_path": rel,
                }
            )
        files.sort(key=lambda x: x["filename"].lower())
        return {"ok": True, "batch_name": batch_name, "files": files, "exists": bool(items)}

    async def apply_gender_grouping(
        self,
        cfg: AppConfig,
        batch_name: str,
        assignments: dict[str, str],
    ) -> dict[str, Any]:
        remote = cfg.rclone_remote or "gdrive"
        base = f"{cfg.folders.dereverb_dir.strip('/')}/{batch_name.strip('/')}"
        cur = await self.list_dry_vocals(cfg, batch_name)
        dup_rels: list[str] = []
        seen_rels: set[str] = set()
        by_rel: dict[str, dict[str, Any]] = {}
        for f in cur["files"]:
            rel_p = f["rel_path"]
            if rel_p in seen_rels and rel_p not in dup_rels:
                dup_rels.append(rel_p)
            seen_rels.add(rel_p)
            by_rel[rel_p] = f
        if dup_rels:
            self.hub.log(
                f"⚠️ Google Drive 批次 `{batch_name}` 存在同路径同名重复文件（{', '.join(dup_rels[:5])}），移动前建议清理多余副本以免覆盖或错配。",
                level="warn",
            )
        by_filename: dict[str, list[dict[str, Any]]] = {}
        for f in cur["files"]:
            by_filename.setdefault(f["filename"], []).append(f)
        has_dup_names = any(len(v) > 1 for v in by_filename.values())

        desired: dict[str, str] = {}
        for key, target_group in assignments.items():
            item = by_rel.get(key)
            if item is None:
                matches = by_filename.get(key) or []
                if len(matches) == 1:
                    item = matches[0]
                elif len(matches) > 1:
                    raise ValueError(f"存在多个同名干音文件 ({key})，请使用完整相对路径 rel_path 指定分组。")
                else:
                    continue
            src_rel = item["rel_path"]
            filename = item["filename"]
            if target_group == "male":
                dst_rel = f"男声/{filename}"
            elif target_group == "female":
                dst_rel = f"女声/{filename}"
            else:
                dst_rel = filename
            desired[src_rel] = dst_rel

        pending_moves: list[tuple[str, str]] = []
        moving_srcs: set[str] = set()
        for src_rel, dst_rel in desired.items():
            if src_rel != dst_rel:
                pending_moves.append((src_rel, dst_rel))
                moving_srcs.add(src_rel)

        # Prevent silent overwrites if destination already holds a stationary file or another move's target
        occupied = {rel for rel in by_rel if rel not in moving_srcs}
        seen_dsts: set[str] = set()
        for _src_rel, dst_rel in pending_moves:
            if dst_rel in occupied or dst_rel in seen_dsts:
                raise RuntimeError(f"目标分组已存在同名干音，为防止覆盖已中止移动：{dst_rel}")
            seen_dsts.add(dst_rel)

        # Order moves so freeing a source slot runs before another file moves into it; break cycles via .tmp
        ordered_moves: list[tuple[str, str]] = []
        cycle_temp_origins_rel: dict[str, str] = {}
        remaining = list(pending_moves)
        while remaining:
            active_srcs = {s for s, _d in remaining}
            progressed = False
            next_remaining: list[tuple[str, str]] = []
            for s, d in remaining:
                if d not in active_srcs:
                    ordered_moves.append((s, d))
                    progressed = True
                else:
                    next_remaining.append((s, d))
            if not progressed:
                s0, d0 = remaining[0]
                parent = posixpath.dirname(s0)
                base_name = Path(s0).name
                while True:
                    tmp_name = f"._swap_{uuid.uuid4().hex[:8]}_{base_name}.tmp"
                    temp_rel = f"{parent}/{tmp_name}" if parent else tmp_name
                    if temp_rel not in occupied and temp_rel not in active_srcs and temp_rel not in seen_dsts:
                        break
                cycle_temp_origins_rel[temp_rel] = cycle_temp_origins_rel.get(s0, s0)
                ordered_moves.append((s0, temp_rel))
                remaining[0] = (temp_rel, d0)
                continue
            remaining = next_remaining

        move_tasks = [
            (f"{remote}:{base}/{src_rel}", f"{remote}:{base}/{dst_rel}", src_rel, dst_rel)
            for src_rel, dst_rel in ordered_moves
        ]

        # Execute strictly sequentially so any failure stops immediately without orphan follow-up moves
        completed_moves: list[tuple[str, str]] = []
        temp_origins: dict[str, str] = {}
        for src, dst, src_rel, dst_rel in move_tasks:
            rc, _, err = await self._run_rclone(
                cfg, ["moveto", src, dst, "--retries", "3"], timeout=120.0
            )
            if rc != 0:
                if temp_origins:
                    for done_src, done_dst in reversed(completed_moves):
                        try:
                            rb_rc, _, rb_err = await self._run_rclone(
                                cfg, ["moveto", done_dst, done_src, "--retries", "2"], timeout=60.0
                            )
                            if rb_rc == 0:
                                self.hub.log(
                                    f"云盘分组移动中途失败，已自动回滚: {done_dst} -> {done_src}",
                                    level="warn",
                                )
                            else:
                                leftover = "、".join(temp_origins.keys())
                                self.hub.log(
                                    f"回滚云盘移动失败 ({done_dst} -> {done_src})，为防止覆盖原文件已中止后续回滚，请检查残留临时文件（{leftover}）：{_summarize_rclone_error(rb_err, 200)}",
                                    level="error",
                                )
                                break
                        except Exception as rb_exc:
                            leftover = "、".join(temp_origins.keys())
                            self.hub.log(
                                f"回滚云盘移动异常 ({done_dst} -> {done_src})，为防止覆盖原文件已中止后续回滚，请检查残留临时文件（{leftover}）：{rb_exc}",
                                level="error",
                            )
                            break
                        if done_dst in temp_origins:
                            temp_origins.pop(done_dst, None)
                            if not temp_origins:
                                break
                raise RuntimeError(f"云盘移动失败 ({src} -> {dst}): {_summarize_rclone_error(err, 300)}")
            completed_moves.append((src, dst))
            if dst_rel in cycle_temp_origins_rel:
                temp_origins[dst] = f"{remote}:{base}/{cycle_temp_origins_rel[dst_rel]}"
            temp_origins.pop(src, None)

        updated = await self.list_dry_vocals(cfg, batch_name)
        counts = {
            "male": sum(1 for x in updated["files"] if x["group"] == "male"),
            "female": sum(1 for x in updated["files"] if x["group"] == "female"),
            "unassigned": sum(1 for x in updated["files"] if x["group"] == "unassigned"),
        }
        return {"ok": True, "batch_name": batch_name, "counts": counts, "files": updated["files"]}

    async def list_applio_models(self, cfg: AppConfig, *, force: bool = False) -> dict[str, Any]:
        if not force and self._models_cache and (time.time() - self._models_cache[0]) < 300.0:
            return self._models_cache[1]
        backup_name = cfg.folders.applio_backup_dir.strip("/")
        drive_root = cfg.folders.drive_root.rstrip("/")
        # Single rclone process with strict filter to avoid spawning many parallel processes
        # against rclone's shared Drive client_id rate limiter.
        items = await self._lsjson(
            cfg,
            backup_name,
            recursive=True,
            max_depth=3,
            files_only=True,
            extra_flags=[
                "--ignore-case",
                "--filter", "- mute*/**",
                "--filter", "- reference/**",
                "--filter", "+ *.pth",
                "--filter", "+ *.index",
                "--filter", "- **",
            ],
        )
        by_folder: dict[str, list[dict[str, Any]]] = {}
        for it in items:
            rel = it.get("Path", it["Name"])
            parts = rel.split("/")
            dir_parts = parts[:-1]
            if any(seg.lower() in SKIP_MODEL_DIRS or seg.startswith(".") for seg in dir_parts):
                continue
            folder = "/".join(dir_parts)
            by_folder.setdefault(folder, []).append(it)

        def pick_index(
            folder_items: list[dict[str, Any]],
            pth_stem: str,
            is_root: bool,
            model_count: int,
        ) -> str:
            indexes = sorted(
                [x for x in folder_items if x["Name"].lower().endswith(".index")],
                key=lambda x: x["Name"].lower(),
            )
            if not indexes:
                return ""
            stem_low = pth_stem.lower()
            base_low = EPOCH_SUFFIX_RE.sub("", pth_stem).strip("_- ").lower()
            for x in indexes:
                idx_name_low = x["Name"].lower()
                idx_stem_low = Path(x["Name"]).stem.lower()
                if stem_low in idx_name_low or idx_stem_low in stem_low:
                    return f"{drive_root}/{backup_name}/{x['Path']}"
            if base_low:
                for x in indexes:
                    idx_name_low = x["Name"].lower()
                    idx_stem_low = Path(x["Name"]).stem.lower()
                    if base_low in idx_name_low or idx_stem_low in base_low:
                        return f"{drive_root}/{backup_name}/{x['Path']}"
            if "__" in stem_low:
                parent_prefix = stem_low.split("__", 1)[0] + "__"
                for x in indexes:
                    if x["Name"].lower().startswith(parent_prefix):
                        return f"{drive_root}/{backup_name}/{x['Path']}"
                return ""
            if is_root or model_count != 1:
                return ""
            chosen = next((x for x in indexes if x["Name"].startswith("added_")), indexes[0])
            return f"{drive_root}/{backup_name}/{chosen['Path']}"

        models = []
        for folder in sorted(by_folder.keys(), key=lambda s: s.lower()):
            f_items = by_folder[folder]
            pths = sorted(
                [
                    x
                    for x in f_items
                    if x["Name"].lower().endswith(".pth")
                    and not x["Name"].startswith(("D_", "f0D"))
                ],
                key=lambda x: x.get("ModTime", ""),
                reverse=True,
            )
            if not pths:
                continue
            preferred = [p for p in pths if not p["Name"].startswith(("G_", "f0G"))]
            chosen_list = preferred if preferred else pths
            is_root = folder == ""
            model_count = len(chosen_list)
            for p in chosen_list:
                stem = Path(p["Name"]).stem
                is_train = p["Name"].startswith(("G_", "f0G"))
                base_label = f"{folder} / {p['Name']}" if folder else p["Name"]
                models.append(
                    {
                        "label": f"{base_label} [训练权重]" if is_train else base_label,
                        "folder": folder,
                        "pth_path": f"{drive_root}/{backup_name}/{p['Path']}",
                        "index_path": pick_index(f_items, stem, is_root, model_count),
                        "size_mb": round(p.get("Size", 0) / (1024 * 1024), 1),
                        "is_training_weight": is_train,
                    }
                )

        res = {
            "ok": True,
            "source": "rclone_direct",
            "backup_dir": f"{drive_root}/{backup_name}",
            "models": models,
        }
        self._models_cache = (time.time(), res)
        return res

    async def list_outputs(
        self,
        cfg: AppConfig,
        batch_name: str,
        *,
        stream_tracker: Optional[_RcloneStreamTracker] = None,
    ) -> dict[str, Any]:
        out_name = cfg.folders.output_dir.strip("/")
        subpath = f"{out_name}/{batch_name.strip('/')}"
        items = await self._lsjson(cfg, subpath, recursive=False, stream_tracker=stream_tracker)
        files = []
        for it in items:
            if it.get("IsDir") or not _is_audio_name(it.get("Name", "")):
                continue
            files.append(
                {
                    "filename": it["Name"],
                    "size_bytes": int(it.get("Size", 0) or 0),
                    "size_mb": round(it.get("Size", 0) / (1024 * 1024), 2),
                    "full_path": f"{cfg.folders.drive_root.rstrip('/')}/{subpath}/{it['Name']}",
                }
            )
        files.sort(key=lambda x: x["filename"].lower())
        return {
            "ok": True,
            "batch_name": batch_name,
            "output_dir": f"MyDrive/{subpath}",
            "files": files,
        }

    async def wait_for_remote_files(
        self,
        cfg: AppConfig,
        remote_dir: str,
        expected_files: list[dict[str, Any]],
        *,
        timeout: float = 90.0,
        interval: float = 3.0,
        job_id: Optional[str] = None,
    ) -> bool:
        """Polls `rclone lsjson` until every newly written file is visible on Drive with matching size (and md5)."""
        expected_map: dict[str, tuple[Optional[int], str]] = {}
        for item in expected_files or []:
            rel = str(item.get("rel_path") or "").replace("\\", "/").strip("/")
            if not rel:
                continue
            raw_size = item.get("size")
            exp_size = int(raw_size) if raw_size is not None else None
            exp_md5 = str(item.get("md5") or "").strip().lower()
            expected_map[rel] = (exp_size, exp_md5)
        if not expected_map:
            return True

        pending_map: dict[str, tuple[Optional[int], str]] = dict(expected_map)
        clean_remote_dir = remote_dir.strip("/")
        total_timeout = max(0.0, timeout)
        deadline = time.monotonic() + total_timeout
        attempt = 0

        def _extract_md5(it: dict[str, Any]) -> str:
            hashes = it.get("Hashes")
            if not isinstance(hashes, dict):
                return ""
            raw_md5 = hashes.get("md5")
            if raw_md5 is None:
                raw_md5 = hashes.get("MD5")
            return str(raw_md5 or "").strip().lower()

        def _is_entry_matched(exp_rel: str, entries: Optional[list[tuple[int, str]]]) -> bool:
            if not entries:
                return False
            exp_size, exp_md5 = pending_map[exp_rel]
            for got_size, got_md5 in entries:
                if exp_size is not None and exp_size >= 0:
                    if got_size != exp_size:
                        continue
                elif got_size <= 0:
                    continue
                if exp_md5 and got_md5 != exp_md5:
                    continue
                return True
            return False

        def _ls_timeout(rem_now: float) -> float:
            floor = min(5.0, total_timeout)
            cap = 60.0 if total_timeout > 90.0 else 30.0
            return min(cap, max(floor, rem_now))

        def _is_timeout_or_rate_limit_error(exc: Exception) -> bool:
            if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
                return True
            msg = str(exc or "").lower()
            has_rl_token = any(
                tok in msg
                for tok in (
                    "命令超时",
                    "timed out",
                    "timeout",
                    "ratelimit",
                    "rate limit",
                    "rate_limit",
                    "userratelimitexceeded",
                    "too many requests",
                    "pacer",
                )
            ) or bool(
                re.search(r"\b(?:http|status|error|code)[:\s]*429\b|\b429\s+too\s+many\s+requests\b", msg)
            )
            if not has_rl_token and any(
                tok in msg
                for tok in (
                    "insufficientfilepermissions",
                    "insufficientpermissions",
                    "storagequotaexceeded",
                    "access denied",
                    "invalid_grant",
                )
            ):
                return False
            return has_rl_token

        warned_dups: set[str] = set()
        timeout_or_rl_rounds = 0
        logged_rl_poll_warn = False
        logged_other_poll_warn = False
        last_other_err_msg = ""
        while True:
            if self.hub.is_cancelled(job_id):
                raise asyncio.CancelledError()
            attempt += 1
            round_timeout_or_rl = False
            round_other_err = False

            if clean_remote_dir:
                try:
                    rem_now = max(0.0, deadline - time.monotonic())
                    items = await self._lsjson(
                        cfg,
                        clean_remote_dir,
                        recursive=True,
                        files_only=True,
                        extra_flags=["--no-modtime", "--hash", "--hash-type", "md5"],
                        timeout=_ls_timeout(rem_now),
                    )
                    seen: dict[str, list[tuple[int, str]]] = {}
                    for it in items:
                        if it.get("IsDir"):
                            continue
                        rel = (it.get("Path") or it.get("Name") or "").replace("\\", "/").strip("/")
                        if rel:
                            bucket = seen.setdefault(rel, [])
                            bucket.append((int(it.get("Size", -1)), _extract_md5(it)))
                            if len(bucket) == 2 and rel not in warned_dups:
                                warned_dups.add(rel)
                                self.hub.log(
                                    f"⚠️ Google Drive 同目录存在同名重复文件 `{rel}`，落盘核验将匹配其中符合大小与 MD5 的条目。",
                                    level="warn",
                                    job_id=job_id,
                                )
                    for exp_rel in list(pending_map.keys()):
                        if _is_entry_matched(exp_rel, seen.get(exp_rel)):
                            pending_map.pop(exp_rel, None)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    if _is_timeout_or_rate_limit_error(exc):
                        round_timeout_or_rl = True
                        should_log_warn = not logged_rl_poll_warn
                        logged_rl_poll_warn = True
                    else:
                        round_other_err = True
                        last_other_err_msg = str(exc or "").strip()
                        should_log_warn = not logged_other_poll_warn
                        logged_other_poll_warn = True
                    if should_log_warn:
                        self.hub.log(
                            f"轮询云盘落盘状态遇到临时波动 ({exc})，将继续重试...",
                            level="warn",
                            job_id=job_id,
                        )
            else:
                dir_to_rels: dict[str, list[str]] = {}
                for rel in pending_map:
                    parent = posixpath.dirname(rel).strip("/")
                    dir_to_rels.setdefault(parent, []).append(rel)
                sem = asyncio.Semaphore(3)

                async def _check_sub_dir(dir_idx: int, sub_dir: str, rels: list[str]) -> None:
                    nonlocal logged_rl_poll_warn, logged_other_poll_warn, round_timeout_or_rl, round_other_err, last_other_err_msg
                    async with sem:
                        if self.hub.is_cancelled(job_id):
                            raise asyncio.CancelledError()
                        rem_now = max(0.0, deadline - time.monotonic())
                        if (attempt > 1 or dir_idx > 0) and total_timeout >= 1.0 and rem_now <= 0:
                            return
                        try:
                            items = await self._lsjson(
                                cfg,
                                sub_dir,
                                recursive=False,
                                files_only=True,
                                extra_flags=["--no-modtime", "--hash", "--hash-type", "md5"],
                                timeout=_ls_timeout(rem_now),
                            )
                            seen_dir: dict[str, list[tuple[int, str]]] = {}
                            for it in items:
                                if it.get("IsDir"):
                                    continue
                                item_rel = (it.get("Path") or it.get("Name") or "").replace("\\", "/").strip("/")
                                if not item_rel:
                                    continue
                                full_rel = f"{sub_dir}/{item_rel}" if sub_dir else item_rel
                                bucket = seen_dir.setdefault(full_rel, [])
                                bucket.append((int(it.get("Size", -1)), _extract_md5(it)))
                                if len(bucket) == 2 and full_rel not in warned_dups:
                                    warned_dups.add(full_rel)
                                    self.hub.log(
                                        f"⚠️ Google Drive 同目录存在同名重复文件 `{full_rel}`，落盘核验将匹配其中符合大小与 MD5 的条目。",
                                        level="warn",
                                        job_id=job_id,
                                    )
                            for exp_rel in rels:
                                if _is_entry_matched(exp_rel, seen_dir.get(exp_rel)):
                                    pending_map.pop(exp_rel, None)
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:
                            if _is_timeout_or_rate_limit_error(exc):
                                round_timeout_or_rl = True
                                should_log_warn = not logged_rl_poll_warn
                                logged_rl_poll_warn = True
                            else:
                                round_other_err = True
                                last_other_err_msg = str(exc or "").strip()
                                should_log_warn = not logged_other_poll_warn
                                logged_other_poll_warn = True
                            if should_log_warn:
                                self.hub.log(
                                    f"轮询云盘落盘状态遇到临时波动 ({exc})，将继续重试...",
                                    level="warn",
                                    job_id=job_id,
                                )

                dir_tasks = [
                    asyncio.create_task(_check_sub_dir(idx, sdir, srels))
                    for idx, (sdir, srels) in enumerate(dir_to_rels.items())
                ]
                try:
                    await asyncio.gather(*dir_tasks)
                except asyncio.CancelledError:
                    for dt in dir_tasks:
                        if not dt.done():
                            dt.cancel()
                    await asyncio.gather(*dir_tasks, return_exceptions=True)
                    raise

            if round_timeout_or_rl:
                timeout_or_rl_rounds += 1

            if not pending_map:
                return True

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                rem_dirs = sorted(
                    {
                        (posixpath.dirname(rel).strip("/") or clean_remote_dir or "/")
                        for rel in pending_map
                    }
                )
                dirs_preview = "、".join(rem_dirs[:4]) + (" 等" if len(rem_dirs) > 4 else "")
                is_rl_or_timeout_cause = round_timeout_or_rl or (
                    timeout_or_rl_rounds >= 2 and timeout_or_rl_rounds * 2 >= attempt
                )
                if round_other_err and not round_timeout_or_rl:
                    err_brief = f"：{last_other_err_msg[:120]}" if last_other_err_msg else ""
                    hint = f"（核验期间部分云盘目录查询失败{err_brief}，请查看上方日志）"
                elif is_rl_or_timeout_cause:
                    if not (cfg.rclone_client_id or "").strip():
                        base_hint = "核验期间 rclone 查询频繁超时/限流，公共共享 client_id 可能导致查询慢于实际同步；建议在 ⚙ 设置填写个人 OAuth Client ID"
                    else:
                        base_hint = "核验期间 rclone 查询频繁超时/限流，请检查网络/代理状态或稍后重试"
                    other_suffix = f"；另有目录查询失败：{last_other_err_msg[:120]}" if last_other_err_msg else ""
                    hint = f"（{base_hint}{other_suffix}）"
                else:
                    hint = ""
                self.hub.log(
                    f"仍有 {len(pending_map)} 个新文件未在 {int(round(total_timeout))}s 内确认落盘（目录：{dirs_preview}）{hint}",
                    level="warn",
                    job_id=job_id,
                )
                return False
            if attempt == 1:
                self.hub.log(
                    f"等待 Google Drive 服务端完成落盘同步（{len(pending_map)} 个新文件）...",
                    job_id=job_id,
                )
            await asyncio.sleep(min(max(0.0, interval), remaining))

    async def download_outputs(
        self,
        cfg: AppConfig,
        batch_name: str,
        dest_dir: Path,
        *,
        job_id: Optional[str] = None,
    ) -> dict[str, Any]:
        dest_dir = validate_local_target_dir(dest_dir)
        remote = cfg.rclone_remote or "gdrive"
        out_name = cfg.folders.output_dir.strip("/")
        clean_batch = batch_name.strip("/")
        out_info = await self.list_outputs(cfg, clean_batch)
        remote_files = out_info.get("files") or []
        if not remote_files:
            raise RuntimeError(f"云盘目录 {out_name}/{clean_batch}/ 中暂无可下载的翻唱成品。")

        valid_exts = AUDIO_EXTS | {
            Path(str(f.get("filename") or "")).suffix.lower()
            for f in remote_files
            if f.get("filename")
        }

        def _snapshot_local_audio() -> dict[str, tuple[int, int]]:
            snap: dict[str, tuple[int, int]] = {}
            try:
                for p in dest_dir.iterdir():
                    if not p.is_file() or p.name.endswith(".part"):
                        continue
                    if p.suffix.lower() not in valid_exts:
                        continue
                    try:
                        st = p.stat()
                        snap[p.name] = (st.st_size, st.st_mtime_ns)
                    except OSError:
                        continue
            except OSError:
                pass
            return snap

        src = f"{remote}:{out_name}/{clean_batch}"
        dest_dir.mkdir(parents=True, exist_ok=True)
        before_snap = _snapshot_local_audio()
        self.hub.log(
            f"Google Drive 4 线程高速直下（共 {len(remote_files)} 首）：{out_name}/{clean_batch}/ -> {dest_dir}",
            job_id=job_id,
        )
        expected_bytes = sum(int(f.get("size_bytes") or 0) for f in remote_files) or None
        rc, _, err = await self._run_rclone(
            cfg,
            [
                "copy",
                "--max-depth",
                "1",
                "--transfers",
                "4",
                "--retries",
                "3",
                "--exclude",
                "*.part",
                "--exclude",
                ".*.part",
                "--stats",
                "2s",
                "--stats-one-line",
                "-vv",
                "--",
                src,
                str(dest_dir),
            ],
            timeout=None,
            stream_stderr=True,
            job_id=job_id,
            track_as_job=True,
            expected_bytes=expected_bytes,
            single_file=False,
        )
        if self.hub.is_cancelled(job_id):
            raise asyncio.CancelledError()
        if rc != 0:
            raise RuntimeError(f"从 Google Drive 下载失败: {_summarize_rclone_error(err, 500)}")
        after_snap = _snapshot_local_audio()
        dest_dir_resolved = dest_dir.resolve()
        remote_names = {f["filename"] for f in remote_files if f.get("filename")}
        matched_local: set[str] = set()
        for name in remote_names:
            is_safe_raw = (
                bool(name)
                and name not in (".", "..")
                and not any(ch in name for ch in '<>:"/\\|?*')
                and not any(ord(ch) < 32 for ch in name)
                and not (os.name == "nt" and name.endswith((" ", ".")))
            )
            found_raw = False
            if is_safe_raw:
                try:
                    cand = dest_dir / name
                    if cand.resolve(strict=False).parent == dest_dir_resolved and cand.is_file():
                        matched_local.add(name)
                        found_raw = True
                except OSError:
                    pass
            if found_raw:
                continue
            win_escaped = _escape_rclone_win_local_name(name)
            if win_escaped and win_escaped != name:
                try:
                    cand = dest_dir / win_escaped
                    if cand.resolve(strict=False).parent == dest_dir_resolved and cand.is_file():
                        matched_local.add(win_escaped)
                except OSError:
                    pass
        for fname, meta in after_snap.items():
            if fname not in matched_local and before_snap.get(fname) != meta:
                matched_local.add(fname)
        return {"ok": True, "local_dir": str(dest_dir), "file_count": min(len(remote_files), len(matched_local))}
