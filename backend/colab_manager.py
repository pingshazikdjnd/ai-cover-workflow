from __future__ import annotations

import asyncio
import base64
import importlib.util
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, AsyncIterator, Optional

from backend.config import AppConfig, COLAB_SCRIPTS_DIR
from backend.gpu_reaper import read_gpu_state, write_gpu_state
from backend.jobs import LogHub
from backend.proc_utils import kill_pid_tree_sync, kill_proc_tree_async, wait_proc_safe

URL_RE = re.compile(r"https://accounts\.google\.com/\S+")
JSON_BLOCK_RE = re.compile(r"___JSON_START___\s*(.*?)\s*___JSON_END___", re.DOTALL)
ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
TQDM_BAR_RE = re.compile(r"^(?:([^:\r\n]{1,80}):\s*)?(\d{1,3})%\|[^|\r\n]*\|\s*(.+)$")
HF_PROGRESS_RE = re.compile(r"^HF_PROGRESS\|(\d{1,3})\|(.+)$")
RICH_BOX_PREFIXES = ("┌", "│", "└", "╭", "╰")
SUBPROC_LIMIT = 1024 * 1024
TRANSIENT_NET_ERRORS = (
    "ConnectionResetError",
    "WinError 10054",
    "Connection aborted",
    "ProtocolError",
    "ProxyError",
    "SSLError",
    "EOF occurred in violation of protocol",
    "RemoteDisconnected",
    "ReadTimeout",
    "ConnectTimeout",
    "ConnectionError",
    "handshake operation timed out",
)
WS_CLOSED_ERRORS = (
    "WebSocketConnectionClosedException",
    "Connection is already closed",
    "Connection was lost",
)
FATAL_HUNG_LINE_TOKENS = (
    "RuntimeError: Connection was lost",
    "WebSocketConnectionClosedException",
)


def _strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


_PY_CHAIN_NOISE_PREFIXES = (
    "The above exception was the direct cause",
    "During handling of the above exception",
)


def _extract_clean_error_tail(out: str, max_lines: int = 6) -> str:
    clean_lines = [
        ln.strip()
        for ln in out.splitlines()
        if ln.strip()
        and not ln.lstrip().startswith(RICH_BOX_PREFIXES)
        and not ln.startswith("___JSON_")
        and not ln.strip().startswith(_PY_CHAIN_NOISE_PREFIXES)
    ]
    return "\n".join(clean_lines[-max_lines:]) if clean_lines else out[-400:].strip()


def _colab_network_hint(out: str) -> str:
    compact = re.sub(r"\s+", "", out).lower()
    is_timeout_or_tls = any(
        tok in compact
        for tok in (
            "readtimeout",
            "connecttimeout",
            "handshakeoperationtimedout",
            "sslerror",
            "proxyerror",
        )
    )
    if is_timeout_or_tls and ("colab.dev" in compact or "handshakeoperationtimedout" in compact):
        return (
            "\n提示：连接 Colab GPU 节点 (*.colab.dev) 超时，请检查代理分流规则是否已包含 "
            "colab.dev / prod.r.colab.dev，或切换延迟更低的节点后重试。"
        )
    return ""


def _summarize_error(out: str, rc: int) -> str:
    tail = _extract_clean_error_tail(out)
    return f"远端执行失败 (exit={rc}): {tail}{_colab_network_hint(out)}"


def _summarize_mount_error(out: str, rc: int) -> str:
    tail = _extract_clean_error_tail(out)
    return f"Google Drive 挂载失败 (exit={rc}): {tail}{_colab_network_hint(out)}"


async def _iter_stream_lines(
    stream: asyncio.StreamReader,
    *,
    timeout: Optional[float] = None,
    first_line_timeout: Optional[float] = None,
) -> AsyncIterator[str]:
    """Reads subprocess stdout incrementally, splitting on \\r\\n, \\n, AND \\r without 64KB line crashes."""
    buf = bytearray()
    saw_any = False
    eof = False
    while True:
        while True:
            idx_n = buf.find(b"\n")
            idx_r = buf.find(b"\r")
            if idx_n == -1 and idx_r == -1:
                break
            if idx_n != -1 and (idx_r == -1 or idx_n < idx_r):
                raw_line = bytes(buf[:idx_n])
                del buf[: idx_n + 1]
            else:
                raw_line = bytes(buf[:idx_r])
                if idx_r + 1 < len(buf) and buf[idx_r + 1] == 10:  # \r\n
                    del buf[: idx_r + 2]
                else:
                    del buf[: idx_r + 1]
            saw_any = True
            yield _strip_ansi(raw_line.decode("utf-8", errors="replace"))

        if eof:
            if buf:
                yield _strip_ansi(bytes(buf).decode("utf-8", errors="replace"))
            break

        if len(buf) >= 262144:
            raw_line = bytes(buf)
            buf.clear()
            saw_any = True
            yield _strip_ansi(raw_line.decode("utf-8", errors="replace"))

        wait_sec = timeout
        if not saw_any and first_line_timeout is not None:
            wait_sec = first_line_timeout if wait_sec is None else min(wait_sec, first_line_timeout)

        if wait_sec is not None:
            chunk = await asyncio.wait_for(stream.read(8192), timeout=wait_sec)
        else:
            chunk = await stream.read(8192)
        if not chunk:
            eof = True
        else:
            buf.extend(chunk)


COLAB_CLI_PKG_SPEC = "google-colab-cli>=0.8.1,<0.9.0"

DEFAULT_GPU_HOURLY_RATES: dict[str, float] = {
    "T4": 1.2,
    "L4": 2.0,
    "A100": 11.8,
    "H100": 15.0,
}

_QUOTA_CACHE_TTL = 60.0
_QUOTA_FAIL_CACHE_TTL = 15.0

_TOKEN_REDACT_RE = re.compile(
    r"(?i)((?:authorization|cookie|set-cookie|x-goog-colab-token)\s*[:=]\s*(?:bearer\s+)?|(?:access_token|refresh_token|token)\s*[:=]\s*|\bbearer\s+)[^\s\"',;&]+",
)

_CCU_PROBE_SCRIPT = (
    "import json, os, re, sys\n"
    "def _redact(s):\n"
    "    return re.sub(r'(?i)((?:authorization|cookie|set-cookie|x-goog-colab-token|access_token|refresh_token)\\s*[:=]\\s*(?:bearer\\s+)?|\\bbearer\\s+)[^\\s\"\\',;&]+', r'\\1[REDACTED]', str(s))\n"
    "try:\n"
    "    from google.auth.transport.requests import AuthorizedSession, Request\n"
    "    from google.oauth2.credentials import Credentials\n"
    "    from colab_cli import auth, client\n"
    "except (ImportError, ModuleNotFoundError) as exc:\n"
    "    print(json.dumps({'ok': False, 'reason': 'probe_setup_error', 'error': _redact(exc)}, ensure_ascii=False))\n"
    "    sys.exit(0)\n"
    "try:\n"
    "    creds = None\n"
    "    keyring_err = None\n"
    "    try:\n"
    "        tok_json = auth._get_token_from_keyring()\n"
    "        if tok_json:\n"
    "            creds = Credentials.from_authorized_user_info(json.loads(tok_json))\n"
    "    except Exception as exc:\n"
    "        keyring_err = exc\n"
    "    if not creds and os.path.exists(auth.LEGACY_TOKEN_PATH):\n"
    "        creds = Credentials.from_authorized_user_file(auth.LEGACY_TOKEN_PATH)\n"
    "    if not creds:\n"
    "        if keyring_err is not None:\n"
    "            raise keyring_err\n"
    "        print(json.dumps({'ok': False, 'reason': 'not_logged_in', 'error': '尚未登录 Colab 账号'}, ensure_ascii=False))\n"
    "        sys.exit(0)\n"
    "    if not creds.valid:\n"
    "        if creds.expired and creds.refresh_token:\n"
    "            creds.refresh(Request())\n"
    "        else:\n"
    "            print(json.dumps({'ok': False, 'reason': 'not_logged_in', 'error': 'Colab 登录凭据已失效'}, ensure_ascii=False))\n"
    "            sys.exit(0)\n"
    "    sess = AuthorizedSession(creds)\n"
    "    env = client.Prod()\n"
    "    url = env.domain.rstrip('/') + client.TUN_ENDPOINT + '/ccu-info'\n"
    "    resp = sess.get(\n"
    "        url,\n"
    "        headers={'Accept': 'application/json', 'X-Colab-Client-Agent': 'colab-cli'},\n"
    "        params={'authuser': '0'},\n"
    "        timeout=15,\n"
    "    )\n"
    "    if not resp.ok:\n"
    "        print(json.dumps({'ok': False, 'status_code': resp.status_code, 'error': f'HTTP {resp.status_code} {resp.reason}'}, ensure_ascii=False))\n"
    "        sys.exit(0)\n"
    "    text = resp.text or ''\n"
    "    if text.startswith(\")]}'\"):\n"
    "        text = text.split('\\n', 1)[1] if '\\n' in text else ''\n"
    "    data = json.loads(text)\n"
    "    if not isinstance(data, dict):\n"
    "        raise ValueError('ccu-info response is not a JSON object')\n"
    "    print(json.dumps({'ok': True, 'data': data}, ensure_ascii=False))\n"
    "except Exception as exc:\n"
    "    print(json.dumps({'ok': False, 'error': _redact(exc)}, ensure_ascii=False))\n"
)


def has_bundled_colab_cli() -> bool:
    """Returns True when running frozen with google-colab-cli bundled inside."""
    return bool(getattr(sys, "frozen", False)) and importlib.util.find_spec("colab_cli") is not None


def run_ccu_probe_sync() -> str:
    """Executes the CCU quota probe in-process using bundled colab_cli & google-auth."""
    try:
        from google.auth.transport.requests import AuthorizedSession, Request
        from google.oauth2.credentials import Credentials
        from colab_cli import auth, client
    except (ImportError, ModuleNotFoundError) as exc:
        return json.dumps(
            {"ok": False, "reason": "probe_setup_error", "error": _redact_sensitive_text(str(exc))},
            ensure_ascii=False,
        )
    try:
        creds = None
        keyring_err = None
        try:
            tok_json = auth._get_token_from_keyring()
            if tok_json:
                creds = Credentials.from_authorized_user_info(json.loads(tok_json))
        except Exception as exc:
            keyring_err = exc
        if not creds and os.path.exists(auth.LEGACY_TOKEN_PATH):
            creds = Credentials.from_authorized_user_file(auth.LEGACY_TOKEN_PATH)
        if not creds:
            if keyring_err is not None:
                raise keyring_err
            return json.dumps(
                {"ok": False, "reason": "not_logged_in", "error": "尚未登录 Colab 账号"},
                ensure_ascii=False,
            )
        if not creds.valid:
            if creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                return json.dumps(
                    {"ok": False, "reason": "not_logged_in", "error": "Colab 登录凭据已失效"},
                    ensure_ascii=False,
                )
        sess = AuthorizedSession(creds)
        env = client.Prod()
        url = env.domain.rstrip("/") + client.TUN_ENDPOINT + "/ccu-info"
        resp = sess.get(
            url,
            headers={"Accept": "application/json", "X-Colab-Client-Agent": "colab-cli"},
            params={"authuser": "0"},
            timeout=15,
        )
        if not resp.ok:
            return json.dumps(
                {"ok": False, "status_code": resp.status_code, "error": f"HTTP {resp.status_code} {resp.reason}"},
                ensure_ascii=False,
            )
        text = resp.text or ""
        if text.startswith(")]}'"):
            text = text.split("\n", 1)[1] if "\n" in text else ""
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("ccu-info response is not a JSON object")
        return json.dumps({"ok": True, "data": data}, ensure_ascii=False)
    except Exception as exc:
        return json.dumps({"ok": False, "error": _redact_sensitive_text(str(exc))}, ensure_ascii=False)


class _ColabNotLoggedInError(RuntimeError):
    pass


def _redact_sensitive_text(text: str) -> str:
    return _TOKEN_REDACT_RE.sub(r"\1[REDACTED]", str(text or ""))


def _parse_nonneg_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        num = float(str(val).strip()) if isinstance(val, str) else float(val)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(num) or num < 0:
        return default
    return num


def _parse_nonneg_int(val: Any, default: int = 0) -> int:
    parsed = _parse_opt_int(val)
    if parsed is None or parsed < 0:
        return default
    return parsed


def _parse_opt_int(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return int(val) if math.isfinite(val) else None
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            return int(s)
        except ValueError:
            try:
                f = float(s)
                return int(f) if math.isfinite(f) else None
            except ValueError:
                return None
    return None


def _normalize_gpu_list(val: Any) -> list[str]:
    if not isinstance(val, (list, tuple)):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in val:
        s = str(item or "").strip().upper()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _parse_orphan_endpoints(sessions_text: str) -> list[dict[str, str]]:
    """Extracts unmanaged `[?] <endpoint>` sessions returned by `colab sessions`."""
    orphans: list[dict[str, str]] = []
    seen_eps: set[str] = set()
    for line in (sessions_text or "").splitlines():
        m_orphan = re.match(r"^\s*\[\?\]\s+(\S+)", line)
        if not m_orphan:
            continue
        ep = m_orphan.group(1).strip()
        if not ep or ep in seen_eps:
            continue
        seen_eps.add(ep)
        hw_m = re.search(r"Hardware:\s*([^|]+)", line)
        orphans.append(
            {
                "endpoint": ep,
                "hardware": hw_m.group(1).strip() if hw_m else "",
                "raw": line.strip(),
            }
        )
    return orphans


class ColabManager:
    """Wraps google-colab-cli with proxy handling, interactive auth capture, and live streaming."""

    def __init__(self, hub: LogHub) -> None:
        self.hub = hub
        self._active_proc: Optional[asyncio.subprocess.Process] = None
        self._auth_proc: Optional[asyncio.subprocess.Process] = None
        self._active_exec_session: Optional[str] = None
        self.pending_auth: Optional[dict[str, Any]] = None
        self.drive_mounted: bool = False
        self._mount_in_progress: bool = False
        self._last_drive_auth_submit_auto: bool = False
        self._auth_prompt_seq: int = 0
        self._status_cache: Optional[tuple[float, dict[str, Any]]] = None
        self._status_cache_is_synthetic: bool = False
        self._last_failed_status: Optional[tuple[float, dict[str, Any]]] = None
        self._last_sessions_warn: Optional[tuple[float, dict[str, Any]]] = None
        self._bg_status_task: Optional[asyncio.Task[Any]] = None
        self._auth_reader_task: Optional[asyncio.Task[Any]] = None
        self.gpu_active: bool = False
        self.active_session_name: Optional[str] = None
        self.started_in_this_run: bool = False
        self.orphan_detected: bool = False
        self.orphan_endpoints: list[dict[str, str]] = []
        self._live_procs: set[asyncio.subprocess.Process] = set()
        self._auth_lock = asyncio.Lock()
        self._status_probe_lock = asyncio.Lock()
        self._quota_probe_lock = asyncio.Lock()
        self._auth_starting: int = 0
        self._status_epoch: int = 0
        self._quota_epoch: int = 0
        self._quota_cache: Optional[tuple[float, dict[str, Any]]] = None
        self._last_failed_quota: Optional[tuple[float, dict[str, Any]]] = None
        self._quota_account_email: str = ""
        self._colab_python_cache: Optional[str] = None
        self._observed_gpu_rates: dict[str, float] = {}

    def _mark_gpu_state(
        self,
        active: bool,
        *,
        session_name: Optional[str] = None,
        started_here: Optional[bool] = None,
        orphan: Optional[bool] = None,
    ) -> None:
        self._status_epoch += 1
        self.gpu_active = bool(active)
        if active:
            clean_sess = (session_name or "").strip()
            if clean_sess:
                self.active_session_name = clean_sess
        else:
            self.active_session_name = None
        if started_here is not None:
            self.started_in_this_run = started_here
        if orphan is not None:
            self.orphan_detected = orphan
        try:
            write_gpu_state(gpu_active=bool(active), session_name=session_name)
        except Exception:
            pass

    def acknowledge_orphan(self) -> None:
        if self.orphan_detected or self.gpu_active:
            self.started_in_this_run = True
        self.orphan_detected = bool(self.orphan_endpoints)

    def _resolve_running_session_name(
        self,
        cfg: AppConfig,
        preferred: Optional[str] = None,
    ) -> str:
        """Resolves the actual target session, preserving active_session_name across config renames."""
        pref = (preferred or "").strip()
        if pref:
            return pref
        active = (self.active_session_name or "").strip()
        if self.gpu_active and active:
            return active
        return (cfg.session_name or "").strip() or "ai-cover"

    def kill_active_procs_sync(self) -> bool:
        """Synchronously kills any active/auth Colab subprocesses by PID."""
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

    def invalidate_status_cache(self) -> None:
        self._status_epoch += 1
        self._status_cache = None
        self._status_cache_is_synthetic = False
        self._last_failed_status = None
        self._last_sessions_warn = None

    def invalidate_quota_cache(self) -> None:
        self._quota_epoch += 1
        self._quota_cache = None
        self._last_failed_quota = None

    def _sync_quota_account_identity(self, *, logged_in: bool, email: Optional[str]) -> None:
        if not logged_in:
            if self._quota_account_email or self._quota_cache is not None:
                self.invalidate_quota_cache()
            self._quota_account_email = ""
            return
        norm_email = (email or "").strip().lower()
        if norm_email:
            if self._quota_account_email and self._quota_account_email != norm_email:
                self.invalidate_quota_cache()
            self._quota_account_email = norm_email

    def _is_resolve_colab_bin_overridden(self) -> bool:
        return (
            "_resolve_colab_bin" in self.__dict__
            or getattr(type(self), "_resolve_colab_bin") is not ColabManager._resolve_colab_bin
        )

    def _resolve_colab_cmd(self) -> list[str]:
        if not self._is_resolve_colab_bin_overridden() and has_bundled_colab_cli():
            return [sys.executable, "--colab-cli"]
        return [self._resolve_colab_bin()]

    def is_installed(self) -> bool:
        if has_bundled_colab_cli():
            return True
        if shutil.which("colab"):
            return True
        bin_name = "colab.exe" if os.name == "nt" else "colab"
        fallback = Path.home() / ".local" / "bin" / bin_name
        return fallback.exists()

    def _resolve_colab_bin(self) -> str:
        found = shutil.which("colab")
        if found:
            return found
        bin_name = "colab.exe" if os.name == "nt" else "colab"
        fallback = Path.home() / ".local" / "bin" / bin_name
        if fallback.exists():
            return str(fallback)
        raise FileNotFoundError(
            f"未找到 `colab` 命令，请点击顶部【一键安装 colab-cli】或运行 `uv tool install \"{COLAB_CLI_PKG_SPEC}\"`"
        )

    def _resolve_uv_bin(self) -> str:
        found = shutil.which("uv")
        if found:
            return found
        bin_name = "uv.exe" if os.name == "nt" else "uv"
        for candidate in (
            Path.home() / ".local" / "bin" / bin_name,
            Path.home() / ".cargo" / "bin" / bin_name,
        ):
            if candidate.exists():
                return str(candidate)
        raise FileNotFoundError("未找到 `uv` 命令，请先按 README 说明安装 uv 后重试。")

    async def install_colab_cli(self, cfg: AppConfig, *, job_id: Optional[str] = None) -> dict[str, Any]:
        """Installs google-colab-cli via `uv tool install` with live streaming."""
        uv_bin = self._resolve_uv_bin()
        self.hub.log(f"正在通过 uv 安装 {COLAB_CLI_PKG_SPEC} ...", job_id=job_id)
        proc = await asyncio.create_subprocess_exec(
            uv_bin,
            "tool",
            "install",
            COLAB_CLI_PKG_SPEC,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=self._build_env(cfg),
            limit=SUBPROC_LIMIT,
        )
        self._active_proc = proc
        self._live_procs.add(proc)
        lines: list[str] = []
        try:
            assert proc.stdout is not None
            async for text in _iter_stream_lines(proc.stdout, timeout=180.0):
                lines.append(text)
                if text.strip():
                    self.hub.log(text, job_id=job_id)
            rc = await self._wait_proc_safe(proc)
        except asyncio.CancelledError:
            await self._kill_proc_tree_async(proc)
            raise
        except asyncio.TimeoutError:
            await self._kill_proc_tree_async(proc)
            raise TimeoutError("安装 google-colab-cli 超时，请检查网络连接或本地 HTTP 代理。")
        finally:
            self._live_procs.discard(proc)
            if self._active_proc is proc:
                self._active_proc = None

        if rc != 0:
            raise RuntimeError(f"安装 google-colab-cli 失败 (exit={rc}): {' '.join(lines[-4:])}")
        if not self.is_installed():
            exe_hint = "colab.exe" if os.name == "nt" else "colab"
            raise RuntimeError(f"uv 安装完成但未找到 {exe_hint}，请重启控制台或检查 PATH。")
        self._colab_python_cache = None
        self.invalidate_status_cache()
        self.invalidate_quota_cache()
        self.hub.log("google-colab-cli 安装完成！现在可以登录 Google 账号使用 Colab T4 GPU。", level="success", job_id=job_id)
        self.hub.emit_event("status_refresh", {})
        return {"ok": True, "path": self._resolve_colab_bin()}

    def _build_env(self, cfg: AppConfig) -> dict[str, str]:
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["NO_PROXY"] = "127.0.0.1,localhost"
        env["no_proxy"] = "127.0.0.1,localhost"
        # jupyter_kernel_client defaults REQUEST_TIMEOUT to 10s, which often trips
        # TLS handshake / cold-start kernel creation over high-latency proxies.
        raw_req_timeout = (env.get("REQUEST_TIMEOUT") or "").strip()
        try:
            parsed_timeout = float(raw_req_timeout) if raw_req_timeout else 0.0
            if not math.isfinite(parsed_timeout) or parsed_timeout < 30.0:
                env["REQUEST_TIMEOUT"] = "30"
            else:
                # Upstream jupyter_kernel_client parses REQUEST_TIMEOUT with int();
                # normalize float strings (e.g. "60.0" -> "60") so it never crashes.
                env["REQUEST_TIMEOUT"] = str(int(parsed_timeout))
        except ValueError:
            env["REQUEST_TIMEOUT"] = "30"
        for k in ("ALL_PROXY", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
            env.pop(k, None)
        proxy = (cfg.proxy_url or "").strip()
        if proxy and proxy.lower().startswith(("http://", "https://")):
            env["HTTP_PROXY"] = proxy
            env["HTTPS_PROXY"] = proxy
            env["http_proxy"] = proxy
            env["https_proxy"] = proxy
        return env

    def _set_pending_auth(self, payload: Optional[dict[str, Any]]) -> None:
        self.pending_auth = payload
        self.hub.emit_event("auth_prompt", payload)

    async def _run_simple(
        self,
        cfg: AppConfig,
        args: list[str],
        *,
        timeout: Optional[float] = 60.0,
        first_line_timeout: Optional[float] = None,
        stream_logs: bool = False,
        job_id: Optional[str] = None,
        track_as_job: bool = False,
    ) -> tuple[int, str]:
        colab_cmd = self._resolve_colab_cmd()
        proc = await asyncio.create_subprocess_exec(
            *colab_cmd,
            *args,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=self._build_env(cfg),
            limit=SUBPROC_LIMIT,
        )
        if track_as_job:
            self._active_proc = proc
        self._live_procs.add(proc)
        lines: list[str] = []
        in_json_block = False
        saw_any_line = False
        fatal_disconnect = False
        try:
            assert proc.stdout is not None
            async for text in _iter_stream_lines(
                proc.stdout,
                timeout=timeout,
                first_line_timeout=first_line_timeout,
            ):
                saw_any_line = True
                stripped_marker = text.strip()
                if stripped_marker == "___JSON_START___":
                    in_json_block = True
                    lines.append(stripped_marker)
                    continue
                if stripped_marker == "___JSON_END___":
                    in_json_block = False
                    lines.append(stripped_marker)
                    continue
                if not in_json_block:
                    m_hf = HF_PROGRESS_RE.match(text.strip())
                    if m_hf:
                        if stream_logs:
                            self.hub.emit_progress(
                                job_id,
                                percent=int(m_hf.group(1)),
                                detail=m_hf.group(2).strip(),
                            )
                        continue
                    m_tqdm = TQDM_BAR_RE.match(text.strip())
                    if m_tqdm:
                        if stream_logs:
                            lbl = (m_tqdm.group(1) or "处理中").strip()
                            pct = m_tqdm.group(2)
                            stats = m_tqdm.group(3).strip()
                            self.hub.emit_progress(
                                job_id,
                                percent=None,
                                detail=f"{lbl} ({pct}%) · {stats}",
                            )
                        continue
                lines.append(text)
                if (
                    stream_logs
                    and not in_json_block
                    and text
                    and not text.lstrip().startswith(RICH_BOX_PREFIXES)
                ):
                    self.hub.log(text, job_id=job_id)
                if any(tok in text for tok in FATAL_HUNG_LINE_TOKENS):
                    # Upstream colab-cli / jupyter-kernel-client often hangs after printing
                    # "RuntimeError: Connection was lost." due to lingering non-daemon threads.
                    fatal_disconnect = True
                    await asyncio.sleep(1.0)
                    await self._kill_proc_tree_async(proc)
                    break
            rc = await self._wait_proc_safe(proc)
            if fatal_disconnect and rc == 0:
                rc = 1
            return rc, "\n".join(lines)
        except asyncio.CancelledError:
            await self._kill_proc_tree_async(proc)
            raise
        except asyncio.TimeoutError:
            await self._kill_proc_tree_async(proc)
            if not saw_any_line and first_line_timeout is not None:
                return 1, "Connection was lost: remote kernel handshake timed out with no output"
            raise TimeoutError(f"命令超时: colab {' '.join(args[:4])}")
        finally:
            self._live_procs.discard(proc)
            if track_as_job and self._active_proc is proc:
                self._active_proc = None

    async def _wait_proc_safe(
        self,
        proc: Optional[asyncio.subprocess.Process],
        *,
        timeout: float = 5.0,
    ) -> int:
        return await wait_proc_safe(proc, hub=self.hub, timeout=timeout)

    async def _kill_proc_tree_async(
        self,
        proc: Optional[asyncio.subprocess.Process],
        *,
        timeout: float = 5.0,
    ) -> bool:
        return await kill_proc_tree_async(proc, hub=self.hub, timeout=timeout)

    async def _restart_kernel_best_effort(
        self,
        cfg: AppConfig,
        session_name: str,
        *,
        job_id: Optional[str] = None,
    ) -> bool:
        t0 = time.monotonic()
        try:
            rc_rk, out_rk = await self._run_simple(
                cfg,
                ["restart-kernel", "-s", session_name],
                timeout=35.0,
                stream_logs=False,
            )
            if rc_rk == 0:
                return True
            elapsed = time.monotonic() - t0
            if elapsed < 25.0:
                await asyncio.sleep(1.0)
                rc_rk, out_rk = await self._run_simple(
                    cfg,
                    ["restart-kernel", "-s", session_name],
                    timeout=25.0,
                    stream_logs=False,
                )
                if rc_rk == 0:
                    return True
            tail = (out_rk or "").strip()[-160:]
            self.hub.log(
                f"Colab 重启内核未成功（exit={rc_rk}" + (f": {tail}" if tail else "") + "）",
                level="warn",
                job_id=job_id,
            )
            return False
        except Exception as exc:
            self.hub.log(f"Colab 重启内核未成功（{exc}）", level="warn", job_id=job_id)
            return False

    async def cancel_auth(self) -> bool:
        """Cancels only interactive OAuth login without disrupting active mount or execution jobs."""
        proc = self._auth_proc
        killed = False
        if proc is not None and proc is not self._active_proc and not self._mount_in_progress:
            killed = await self._kill_proc_tree_async(proc)
            if self._auth_proc is proc:
                self._auth_proc = None
        if not self._mount_in_progress and (self.pending_auth or {}).get("kind") != "drive":
            self._set_pending_auth(None)
        return killed

    async def cancel_active(
        self,
        cfg: Optional[AppConfig] = None,
        exec_session: Optional[str] = None,
    ) -> bool:
        proc_active = self._active_proc
        proc_auth = self._auth_proc
        target_session = exec_session or self._active_exec_session
        tasks = [self._kill_proc_tree_async(proc_active)]
        if proc_auth is not None and proc_auth is not proc_active:
            tasks.append(self._kill_proc_tree_async(proc_auth))
        results = await asyncio.gather(*tasks, return_exceptions=True)
        killed = any(r is True for r in results)
        self._set_pending_auth(None)
        if killed:
            self.hub.log("已发送终止信号给当前正在执行的 Colab 任务。", level="warn")
        if target_session and cfg is not None:
            self.hub.log(f"正在重启 Colab 内核（{target_session}）以终止远端执行并释放显存...", level="warn")
            ok = await self._restart_kernel_best_effort(cfg, target_session)
            if ok:
                self.hub.log("Colab 远端内核已重置，显存已清理。", level="info")
        return killed

    def _get_cached_status_non_force(self) -> Optional[dict[str, Any]]:
        now = time.time()
        if self._status_cache and (now - self._status_cache[0]) < 60.0:
            cached = dict(self._status_cache[1])
            cached["checking"] = False
            cached["drive_mounted"] = self.drive_mounted and bool(cached.get("session_active"))
            cached["pending_auth"] = self.pending_auth
            cached["gpu_active"] = self.gpu_active
            cached["orphan_detected"] = self.orphan_detected
            cached["orphan_endpoints"] = list(self.orphan_endpoints)
            return cached

        if self._last_failed_status and (now - self._last_failed_status[0]) < 15.0:
            failed_cached = dict(self._last_failed_status[1])
            failed_cached["checking"] = False
            failed_cached["drive_mounted"] = False
            failed_cached["pending_auth"] = self.pending_auth
            failed_cached["gpu_active"] = self.gpu_active
            failed_cached["orphan_detected"] = self.orphan_detected
            failed_cached["orphan_endpoints"] = list(self.orphan_endpoints)
            return failed_cached

        if self._last_sessions_warn and (now - self._last_sessions_warn[0]) < 15.0:
            warn_cached = dict(self._last_sessions_warn[1])
            warn_cached["checking"] = False
            warn_cached["drive_mounted"] = self.drive_mounted and bool(warn_cached.get("session_active"))
            warn_cached["pending_auth"] = self.pending_auth
            warn_cached["gpu_active"] = self.gpu_active
            warn_cached["orphan_detected"] = self.orphan_detected
            warn_cached["orphan_endpoints"] = list(self.orphan_endpoints)
            return warn_cached

        return None

    async def get_account_status(
        self,
        cfg: AppConfig,
        *,
        force: bool = False,
        fast: bool = False,
    ) -> dict[str, Any]:
        if not self.is_installed():
            self._status_cache = None
            self._status_cache_is_synthetic = False
            self._last_failed_status = None
            self._last_sessions_warn = None
            return {
                "installed": False,
                "logged_in": False,
                "checking": False,
                "email": None,
                "expires_in": None,
                "usage": "",
                "session_name": cfg.session_name,
                "session_active": False,
                "session_info": "",
                "session_hardware": "",
                "drive_mounted": False,
                "pending_auth": self.pending_auth,
                "raw_whoami": "",
                "gpu_active": self.gpu_active,
                "orphan_detected": self.orphan_detected,
                "orphan_endpoints": list(self.orphan_endpoints),
            }

        if not force:
            cached_res = self._get_cached_status_non_force()
            if cached_res is not None:
                return cached_res

        if fast and not force:
            if self._bg_status_task is None or self._bg_status_task.done():
                warm_epoch = self._status_epoch

                async def _warm_colab() -> None:
                    try:
                        await self.get_account_status(cfg, force=True, fast=False)
                    except Exception as exc:
                        err_res = {
                            "installed": True,
                            "logged_in": False,
                            "checking": False,
                            "email": None,
                            "expires_in": None,
                            "usage": "",
                            "session_name": cfg.session_name,
                            "session_active": False,
                            "session_info": "",
                            "session_hardware": "",
                            "drive_mounted": False,
                            "pending_auth": self.pending_auth,
                            "raw_whoami": "",
                            "error": str(exc),
                            "orphan_endpoints": list(self.orphan_endpoints),
                        }
                        if warm_epoch == self._status_epoch:
                            self._last_failed_status = (time.time(), err_res)
                        self.hub.log(f"后台检测 Colab 状态失败：{exc}", level="warn")
                    finally:
                        self.hub.emit_event("status_refresh", {})

                self._bg_status_task = asyncio.create_task(_warm_colab())
            return {
                "installed": True,
                "logged_in": False,
                "checking": True,
                "email": None,
                "expires_in": None,
                "usage": "",
                "session_name": cfg.session_name,
                "session_active": False,
                "session_info": "",
                "session_hardware": "",
                "drive_mounted": False,
                "pending_auth": self.pending_auth,
                "raw_whoami": "",
                "gpu_active": self.gpu_active,
                "orphan_detected": self.orphan_detected,
                "orphan_endpoints": list(self.orphan_endpoints),
            }

        async with self._status_probe_lock:
            if not force:
                cached_res = self._get_cached_status_non_force()
                if cached_res is not None:
                    return cached_res

            for _attempt in range(2):
                epoch = self._status_epoch
                try:
                    whoami_res: Any = await self._run_simple(cfg, ["whoami"], timeout=30.0)
                except Exception as exc:
                    whoami_res = exc

                stale = epoch != self._status_epoch
                if isinstance(whoami_res, Exception):
                    if stale and _attempt == 0:
                        continue
                    err_res = {
                        "installed": True,
                        "logged_in": False,
                        "checking": False,
                        "email": None,
                        "expires_in": None,
                        "usage": "",
                        "session_name": cfg.session_name,
                        "session_active": False,
                        "session_info": "",
                        "session_hardware": "",
                        "drive_mounted": False,
                        "pending_auth": self.pending_auth,
                        "raw_whoami": "",
                        "error": str(whoami_res),
                        "gpu_active": self.gpu_active,
                        "orphan_detected": self.orphan_detected,
                        "orphan_endpoints": list(self.orphan_endpoints),
                    }
                    if not stale:
                        self._last_failed_status = (time.time(), err_res)
                    return err_res

                rc, out = whoami_res
                email = None
                expires_in = None
                logged_in = False
                if rc == 0:
                    for line in out.splitlines():
                        sline = line.strip()
                        if sline.startswith("Email:"):
                            email = sline.split(":", 1)[1].strip()
                            logged_in = True
                        elif sline.startswith("Expires in:"):
                            expires_in = sline.split(":", 1)[1].strip()
                else:
                    out_low = (out or "").lower()
                    is_net_or_ws = any(tok.lower() in out_low for tok in TRANSIENT_NET_ERRORS) or any(
                        tok.lower() in out_low for tok in WS_CLOSED_ERRORS
                    )
                    is_unauth_prompt = any(
                        tok in out_low
                        for tok in (
                            "accounts.google.com",
                            "eoferror",
                            "not logged in",
                            "not authenticated",
                            "login",
                        )
                    )
                    if is_net_or_ws or not is_unauth_prompt:
                        if stale and _attempt == 0:
                            continue
                        tail_w = " | ".join(
                            ln.strip()
                            for ln in (out or "").splitlines()
                            if ln.strip() and not ln.lstrip().startswith(RICH_BOX_PREFIXES)
                        )[-300:]
                        err_msg = f"查询 Colab 账号状态失败 (exit={rc})" + (f": {tail_w}" if tail_w else "")
                        if (
                            not stale
                            and self._status_cache is not None
                            and (time.time() - self._status_cache[0]) < 60.0
                            and self._status_cache[1].get("session_name") in (
                                cfg.session_name,
                                self.active_session_name,
                            )
                            and self._status_cache[1].get("logged_in")
                        ):
                            fallback = dict(self._status_cache[1])
                            fallback["checking"] = False
                            fallback["drive_mounted"] = self.drive_mounted and bool(fallback.get("session_active"))
                            fallback["pending_auth"] = self.pending_auth
                            fallback["gpu_active"] = self.gpu_active
                            fallback["orphan_detected"] = self.orphan_detected
                            fallback["orphan_endpoints"] = list(self.orphan_endpoints)
                            fallback["warning"] = err_msg
                            return fallback
                        err_res = {
                            "installed": True,
                            "logged_in": False,
                            "checking": False,
                            "email": None,
                            "expires_in": None,
                            "usage": "",
                            "session_name": cfg.session_name,
                            "session_active": False,
                            "session_info": "",
                            "session_hardware": "",
                            "drive_mounted": False,
                            "pending_auth": self.pending_auth,
                            "raw_whoami": out,
                            "error": err_msg,
                            "gpu_active": self.gpu_active,
                            "orphan_detected": self.orphan_detected,
                            "orphan_endpoints": list(self.orphan_endpoints),
                        }
                        if not stale:
                            self._last_failed_status = (time.time(), err_res)
                        return err_res

                if logged_in and (self._mount_in_progress or self._active_exec_session):
                    if stale and _attempt == 0:
                        continue
                    active_name = (
                        (self._active_exec_session or "").strip()
                        or (self.active_session_name or "").strip()
                        or cfg.session_name
                    )
                    prev_hw = ""
                    prev_info = ""
                    if self._status_cache is not None:
                        prev_hw = str(self._status_cache[1].get("session_hardware") or "")
                        if self._status_cache[1].get("session_name") == active_name:
                            prev_info = str(self._status_cache[1].get("session_info") or "")
                    res = {
                        "installed": True,
                        "logged_in": True,
                        "checking": False,
                        "email": email,
                        "expires_in": expires_in,
                        "usage": "",
                        "session_name": active_name,
                        "session_active": True,
                        "session_info": prev_info,
                        "session_hardware": prev_hw,
                        "drive_mounted": self.drive_mounted,
                        "pending_auth": self.pending_auth,
                        "raw_whoami": "",
                        "gpu_active": self.gpu_active,
                        "orphan_detected": self.orphan_detected,
                        "orphan_endpoints": list(self.orphan_endpoints),
                    }
                    if not stale:
                        self._status_cache = (time.time(), res)
                        self._status_cache_is_synthetic = True
                        self._last_failed_status = None
                        self._last_sessions_warn = None
                        self._sync_quota_account_identity(logged_in=True, email=email)
                    return res

                if not logged_in:
                    sessions_res: Any = (0, "")
                else:
                    try:
                        sessions_res = await self._run_simple(cfg, ["sessions"], timeout=30.0)
                    except Exception as exc:
                        sessions_res = exc

                stale = epoch != self._status_epoch
                if isinstance(sessions_res, Exception):
                    if stale and _attempt == 0:
                        continue
                    fallback_name = (
                        self.active_session_name
                        if (self.gpu_active and self.active_session_name)
                        else cfg.session_name
                    )
                    fallback_active = self.gpu_active
                    fallback_info = ""
                    fallback_hw = ""
                    if (
                        not stale
                        and self._status_cache is not None
                        and self._status_cache[1].get("session_name") in (
                            cfg.session_name,
                            self.active_session_name,
                        )
                    ):
                        prev = self._status_cache[1]
                        fallback_name = str(prev.get("session_name") or fallback_name)
                        fallback_active = bool(prev.get("session_active"))
                        fallback_info = str(prev.get("session_info") or "")
                        fallback_hw = str(prev.get("session_hardware") or "")
                    warn_res = {
                        "installed": True,
                        "logged_in": True,
                        "checking": False,
                        "email": email,
                        "expires_in": expires_in,
                        "usage": "",
                        "session_name": fallback_name,
                        "session_active": fallback_active,
                        "session_info": fallback_info,
                        "session_hardware": fallback_hw,
                        "drive_mounted": self.drive_mounted and fallback_active,
                        "pending_auth": self.pending_auth,
                        "raw_whoami": "",
                        "warning": str(sessions_res),
                        "gpu_active": self.gpu_active,
                        "orphan_detected": self.orphan_detected,
                        "orphan_endpoints": list(self.orphan_endpoints),
                    }
                    if not stale:
                        self._last_failed_status = None
                        self._last_sessions_warn = (time.time(), warn_res)
                        self._sync_quota_account_identity(logged_in=True, email=email)
                    return warn_res

                rc_s, sessions_text = sessions_res
                session_active = False
                session_line = ""
                session_hardware = ""
                warning: Optional[str] = None
                sessions_failed = logged_in and rc_s != 0

                matched_session_name = cfg.session_name
                found_orphans: list[dict[str, str]] = []
                if logged_in and rc_s == 0:
                    found_orphans = _parse_orphan_endpoints(sessions_text)
                    candidates = [cfg.session_name]
                    if self.active_session_name and self.active_session_name != cfg.session_name:
                        candidates.append(self.active_session_name)
                    for cand_name in candidates:
                        name_pat = re.compile(rf"(?:^|[\s\[|]){re.escape(cand_name)}(?:$|[\s\]|])")
                        for line in sessions_text.splitlines():
                            if name_pat.search(line):
                                session_active = True
                                matched_session_name = cand_name
                                session_line = line.strip()
                                hw_m = re.search(r"Hardware:\s*([^|]+)", session_line)
                                if hw_m:
                                    session_hardware = hw_m.group(1).strip()
                                break
                        if session_active:
                            break

                effective_session_name = matched_session_name if session_active else cfg.session_name
                if stale:
                    if _attempt == 0:
                        continue
                    if sessions_failed:
                        tail_s = (sessions_text or "").strip()[-200:]
                        warning = f"查询 Colab 会话状态失败 (exit={rc_s})" + (f": {tail_s}" if tail_s else "")
                    res: dict[str, Any] = {
                        "installed": True,
                        "logged_in": logged_in,
                        "checking": False,
                        "email": email,
                        "expires_in": expires_in,
                        "usage": "",
                        "session_name": effective_session_name,
                        "session_active": session_active,
                        "session_info": session_line,
                        "session_hardware": session_hardware,
                        "drive_mounted": self.drive_mounted and session_active,
                        "pending_auth": self.pending_auth,
                        "raw_whoami": out if not logged_in else "",
                        "gpu_active": self.gpu_active,
                        "orphan_detected": self.orphan_detected,
                        "orphan_endpoints": list(self.orphan_endpoints),
                    }
                    if warning:
                        res["warning"] = warning
                    return res

                if logged_in and rc_s == 0:
                    self.orphan_endpoints = found_orphans
                    if session_active:
                        self._mark_gpu_state(
                            True,
                            session_name=matched_session_name,
                            orphan=(not self.started_in_this_run) or bool(found_orphans),
                        )
                    else:
                        self.drive_mounted = False
                        self._mark_gpu_state(False, session_name=cfg.session_name, orphan=bool(found_orphans))
                elif not logged_in and rc == 0:
                    self.orphan_endpoints = []
                    self._mark_gpu_state(False, session_name=cfg.session_name, orphan=False)
                elif sessions_failed:
                    if self._status_cache is not None and self._status_cache[1].get("session_name") in (
                        cfg.session_name,
                        self.active_session_name,
                    ):
                        prev = self._status_cache[1]
                        session_active = bool(prev.get("session_active"))
                        session_line = prev.get("session_info", "")
                        session_hardware = prev.get("session_hardware", "")
                    tail_s = (sessions_text or "").strip()[-200:]
                    warning = f"查询 Colab 会话状态失败 (exit={rc_s})" + (f": {tail_s}" if tail_s else "")

                res = {
                    "installed": True,
                    "logged_in": logged_in,
                    "checking": False,
                    "email": email,
                    "expires_in": expires_in,
                    "usage": "",
                    "session_name": effective_session_name,
                    "session_active": session_active,
                    "session_info": session_line,
                    "session_hardware": session_hardware,
                    "drive_mounted": self.drive_mounted and session_active,
                    "pending_auth": self.pending_auth,
                    "raw_whoami": out if not logged_in else "",
                    "gpu_active": self.gpu_active,
                    "orphan_detected": self.orphan_detected,
                    "orphan_endpoints": list(self.orphan_endpoints),
                }
                if warning:
                    res["warning"] = warning
                    self._last_failed_status = None
                    self._last_sessions_warn = (time.time(), res)
                    self._sync_quota_account_identity(logged_in=logged_in, email=email)
                else:
                    self._status_cache = (time.time(), res)
                    self._status_cache_is_synthetic = False
                    self._last_failed_status = None
                    self._last_sessions_warn = None
                    self._sync_quota_account_identity(logged_in=logged_in, email=email)
                return res

    @staticmethod
    def _copy_quota_payload(payload: dict[str, Any]) -> dict[str, Any]:
        copied = dict(payload)
        copied["eligible_gpus"] = list(payload.get("eligible_gpus") or [])
        copied["ineligible_gpus"] = list(payload.get("ineligible_gpus") or [])
        return copied

    @staticmethod
    def _unavailable_quota_payload(
        *,
        target_gpu: str = "T4",
        reason: str = "unavailable",
        error: Optional[str] = None,
    ) -> dict[str, Any]:
        res: dict[str, Any] = {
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
            "reason": reason,
        }
        if error:
            res["error"] = _redact_sensitive_text(error)
        return res

    def _is_known_logged_out(self) -> bool:
        if (self.pending_auth or {}).get("kind") == "oauth":
            return True
        now = time.time()
        candidates: list[tuple[float, bool]] = []
        if self._status_cache and (now - self._status_cache[0]) < 60.0:
            candidates.append((self._status_cache[0], bool(self._status_cache[1].get("logged_in"))))
        if self._last_sessions_warn and (now - self._last_sessions_warn[0]) < 15.0:
            candidates.append((self._last_sessions_warn[0], bool(self._last_sessions_warn[1].get("logged_in"))))
        if not candidates:
            return False
        candidates.sort(key=lambda x: x[0], reverse=True)
        return not candidates[0][1]

    def _get_cached_quota_non_force(self, target_gpu: str) -> Optional[dict[str, Any]]:
        now = time.time()
        if self._quota_cache and (now - self._quota_cache[0]) < _QUOTA_CACHE_TTL:
            if self._quota_cache[1].get("target_gpu") == target_gpu:
                return self._copy_quota_payload(self._quota_cache[1])
        if self._last_failed_quota and (now - self._last_failed_quota[0]) < _QUOTA_FAIL_CACHE_TTL:
            if self._last_failed_quota[1].get("target_gpu") == target_gpu:
                return self._copy_quota_payload(self._last_failed_quota[1])
        return None

    def _get_observed_gpu_rate(self, gpu_name: str) -> Optional[float]:
        key = (gpu_name or "").strip().upper()
        if not key or key == "CPU":
            return None
        rate = self._observed_gpu_rates.get(key)
        if rate is not None and math.isfinite(rate) and rate > 0:
            return rate
        try:
            state = read_gpu_state()
            stored = state.get("observed_gpu_rates")
            if isinstance(stored, dict):
                raw_val = stored.get(key)
                if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
                    val = float(raw_val)
                    if math.isfinite(val) and val > 0:
                        self._observed_gpu_rates[key] = val
                        return val
        except Exception:
            pass
        return None

    def _record_observed_gpu_rate(self, gpu_name: str, rate: float) -> None:
        key = (gpu_name or "").strip().upper()
        if not key or key == "CPU" or not math.isfinite(rate) or rate <= 0:
            return
        self._observed_gpu_rates[key] = float(rate)
        try:
            write_gpu_state(observed_gpu_rates={key: float(rate)})
        except Exception:
            pass

    def _resolve_active_gpu_hardware(self) -> str:
        if (
            self._status_cache
            and (time.time() - self._status_cache[0]) < 60.0
            and not self._status_cache_is_synthetic
            and self.gpu_active
            and not self.orphan_endpoints
        ):
            cached = self._status_cache[1]
            if cached.get("session_active"):
                hw = str(cached.get("session_hardware") or "").strip().upper()
                if hw and hw != "CPU":
                    return hw
        return ""

    async def _resolve_colab_python(self, cfg: Optional[AppConfig] = None) -> Optional[str]:
        if self._colab_python_cache and Path(self._colab_python_cache).is_file():
            return self._colab_python_cache

        py_rel = Path("Scripts") / "python.exe" if os.name == "nt" else Path("bin") / "python"
        tool_dirs: list[Path] = []

        try:
            uv_bin = self._resolve_uv_bin()
        except FileNotFoundError:
            uv_bin = ""

        if uv_bin:
            proc: Optional[asyncio.subprocess.Process] = None
            try:
                proc = await asyncio.create_subprocess_exec(
                    uv_bin,
                    "tool",
                    "dir",
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    env=self._build_env(cfg or AppConfig()),
                    limit=SUBPROC_LIMIT,
                )
                self._live_procs.add(proc)
                out_b, _err_b = await asyncio.wait_for(proc.communicate(), timeout=5.0)
                if proc.returncode == 0:
                    raw_dir = out_b.decode("utf-8", errors="replace").strip()
                    if raw_dir:
                        tool_dirs.append(Path(raw_dir))
            except asyncio.CancelledError:
                if proc is not None:
                    await self._kill_proc_tree_async(proc)
                    await self._wait_proc_safe(proc)
                raise
            except Exception:
                if proc is not None and proc.returncode is None:
                    await self._kill_proc_tree_async(proc)
                    await self._wait_proc_safe(proc)
            finally:
                if proc is not None:
                    self._live_procs.discard(proc)

        env_tool_dir = (os.environ.get("UV_TOOL_DIR") or "").strip()
        if env_tool_dir:
            tool_dirs.append(Path(env_tool_dir))
        if os.name == "nt":
            appdata = (os.environ.get("APPDATA") or "").strip()
            if appdata:
                tool_dirs.append(Path(appdata) / "uv" / "tools")
            tool_dirs.append(Path.home() / "AppData" / "Roaming" / "uv" / "tools")
        else:
            xdg_data = (os.environ.get("XDG_DATA_HOME") or "").strip()
            if xdg_data:
                tool_dirs.append(Path(xdg_data) / "uv" / "tools")
            tool_dirs.append(Path.home() / ".local" / "share" / "uv" / "tools")

        for tdir in tool_dirs:
            cand = tdir / "google-colab-cli" / py_rel
            if cand.is_file():
                self._colab_python_cache = str(cand)
                return self._colab_python_cache

        try:
            colab_bin = self._resolve_colab_bin()
        except FileNotFoundError:
            return None

        py_name = "python.exe" if os.name == "nt" else "python"
        colab_path = Path(colab_bin)
        for parent in (colab_path.parent, colab_path.resolve().parent):
            cand = parent / py_name
            if cand.is_file():
                self._colab_python_cache = str(cand)
                return self._colab_python_cache

        return None

    async def _fetch_usage_cli_fallback(self, cfg: AppConfig) -> dict[str, Any]:
        rc, out = await self._run_simple(cfg, ["usage"], timeout=20.0, stream_logs=False)
        out_low = (out or "").lower()
        if any(tok in out_low for tok in ("not logged in", "not authenticated", "accounts.google.com", "eoferror")):
            raise _ColabNotLoggedInError("尚未登录 Colab 账号")
        if rc != 0:
            raise RuntimeError(f"colab usage 查询失败 (exit={rc}): {_extract_clean_error_tail(out)}")
        m_bal = re.search(r"Current\s+balance:\s*([0-9]+(?:\.[0-9]+)?)", out, re.IGNORECASE)
        m_rate = re.search(r"Usage\s+rate:\s*([0-9]+(?:\.[0-9]+)?)", out, re.IGNORECASE)
        m_cnt = re.search(r"Active\s+assignments:\s*(\d+)", out, re.IGNORECASE)
        if not m_bal and not m_rate:
            raise RuntimeError("无法解析 colab usage 输出")
        return {
            "currentBalance": float(m_bal.group(1)) if m_bal else 0.0,
            "consumptionRateHourly": float(m_rate.group(1)) if m_rate else 0.0,
            "assignmentsCount": int(m_cnt.group(1)) if m_cnt else 0,
            "_source": "colab_usage_cli",
        }

    async def _fetch_raw_ccu_info(self, cfg: AppConfig) -> dict[str, Any]:
        py_override = (
            "_resolve_colab_python" in self.__dict__
            or getattr(type(self), "_resolve_colab_python") is not ColabManager._resolve_colab_python
        )
        if not py_override and has_bundled_colab_cli():
            probe_cmd = [sys.executable, "--ccu-probe"]
        else:
            py_exe = await self._resolve_colab_python(cfg)
            if not py_exe:
                return await self._fetch_usage_cli_fallback(cfg)
            probe_cmd = [py_exe, "-c", _CCU_PROBE_SCRIPT]

        try:
            proc = await asyncio.create_subprocess_exec(
                *probe_cmd,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                env=self._build_env(cfg),
                limit=SUBPROC_LIMIT,
            )
        except (FileNotFoundError, OSError):
            self._colab_python_cache = None
            return await self._fetch_usage_cli_fallback(cfg)

        self._live_procs.add(proc)
        lines: list[str] = []

        async def _collect() -> int:
            assert proc.stdout is not None
            async for text in _iter_stream_lines(proc.stdout, timeout=20.0):
                if text.strip():
                    lines.append(text.strip())
            return await self._wait_proc_safe(proc)

        try:
            rc = await asyncio.wait_for(_collect(), timeout=20.0)
        except asyncio.CancelledError:
            await self._kill_proc_tree_async(proc)
            await self._wait_proc_safe(proc)
            raise
        except asyncio.TimeoutError:
            await self._kill_proc_tree_async(proc)
            await self._wait_proc_safe(proc)
            raise TimeoutError("查询 Colab 配额超时 (20s)")
        finally:
            self._live_procs.discard(proc)

        parsed_obj: Optional[dict[str, Any]] = None
        for line in reversed(lines):
            if not line.startswith("{"):
                continue
            try:
                cand = json.loads(line)
                if isinstance(cand, dict) and "ok" in cand:
                    parsed_obj = cand
                    break
            except json.JSONDecodeError:
                continue

        if parsed_obj is None:
            joined = _redact_sensitive_text(" | ".join(lines[-4:]))
            raise RuntimeError(f"解析 Colab 配额输出失败 (exit={rc})" + (f": {joined}" if joined else ""))

        if parsed_obj.get("ok") is True and isinstance(parsed_obj.get("data"), dict):
            return parsed_obj["data"]

        reason = str(parsed_obj.get("reason") or "")
        err_msg = _redact_sensitive_text(str(parsed_obj.get("error") or "获取 Colab 配额失败"))
        if reason == "probe_setup_error":
            self._colab_python_cache = None
            return await self._fetch_usage_cli_fallback(cfg)
        if reason == "not_logged_in":
            raise _ColabNotLoggedInError(err_msg)
        raise RuntimeError(err_msg)

    def _build_quota_payload(self, raw: dict[str, Any], cfg: AppConfig) -> dict[str, Any]:
        target_gpu = (cfg.gpu_type or "T4").strip().upper() or "T4"
        balance_cu = _parse_nonneg_float(raw.get("currentBalance"), default=0.0)
        consumption_rate = _parse_nonneg_float(raw.get("consumptionRateHourly"), default=0.0)
        assignments_count = _parse_nonneg_int(raw.get("assignmentsCount"), default=0)

        eligible_gpus = _normalize_gpu_list(raw.get("eligibleGpus"))
        ineligible_gpus = _normalize_gpu_list(raw.get("ineligibleGpus"))
        has_gpu_lists = ("eligibleGpus" in raw) or ("ineligibleGpus" in raw)

        target_gpu_eligible: Optional[bool]
        if target_gpu == "CPU":
            target_gpu_eligible = None
        elif has_gpu_lists:
            if target_gpu in eligible_gpus:
                target_gpu_eligible = True
            elif target_gpu in ineligible_gpus:
                target_gpu_eligible = False
            else:
                target_gpu_eligible = False
        else:
            target_gpu_eligible = None

        free_info = raw.get("freeCcuQuotaInfo")
        free_tokens: Optional[int] = None
        free_cu: Optional[float] = None
        next_refill_ts: Optional[int] = None
        if isinstance(free_info, dict):
            parsed_tokens = _parse_opt_int(free_info.get("remainingTokens"))
            if parsed_tokens is not None:
                free_tokens = max(0, parsed_tokens)
                free_cu = round(free_tokens / 1000.0, 4)
            parsed_refill = _parse_opt_int(free_info.get("nextRefillTimestampSec"))
            if parsed_refill is not None and parsed_refill > 0:
                next_refill_ts = parsed_refill

        effective_cu: Optional[float]
        if balance_cu > 0:
            effective_cu = round(balance_cu + (free_cu or 0.0), 4)
        elif free_cu is not None:
            effective_cu = free_cu
        else:
            effective_cu = None

        now = time.time()
        cached_session_active = False
        cached_session_hw = ""
        if self._status_cache and (now - self._status_cache[0]) < 60.0:
            cached_payload = self._status_cache[1]
            cached_session_active = bool(cached_payload.get("session_active"))
            cached_session_hw = str(cached_payload.get("session_hardware") or "").strip().upper()

        active_hw = self._resolve_active_gpu_hardware()
        is_known_cpu_session = cached_session_active and cached_session_hw == "CPU"
        active_hw_usable = bool(active_hw and (active_hw not in ineligible_gpus))
        has_unverified_running_gpu = (
            (not active_hw_usable)
            and (not is_known_cpu_session)
            and (assignments_count > 0 or self.gpu_active or cached_session_active)
        )
        has_running_session = (consumption_rate > 0) or active_hw_usable or has_unverified_running_gpu

        estimated_hours: Optional[float] = None
        estimate_mode = "none"
        estimate_rate_used: Optional[float] = None

        if effective_cu is not None and effective_cu <= 0:
            estimated_hours = 0.0
            estimate_mode = "none"
            estimate_rate_used = None
        elif target_gpu_eligible is False and not has_running_session:
            estimated_hours = 0.0 if balance_cu <= 0 else None
            estimate_mode = "none"
            estimate_rate_used = None
        elif effective_cu is not None and effective_cu > 0:
            if consumption_rate > 0:
                estimate_mode = "live"
                estimate_rate_used = consumption_rate
                estimated_hours = round(effective_cu / consumption_rate, 4)
            else:
                if active_hw_usable:
                    rate_gpu = active_hw
                elif (not has_unverified_running_gpu) and target_gpu != "CPU":
                    rate_gpu = target_gpu
                else:
                    rate_gpu = ""
                if rate_gpu:
                    obs_rate = self._get_observed_gpu_rate(rate_gpu)
                    if obs_rate is not None and obs_rate > 0:
                        estimate_mode = "observed_rate"
                        estimate_rate_used = obs_rate
                        estimated_hours = round(effective_cu / obs_rate, 4)
                    elif rate_gpu in DEFAULT_GPU_HOURLY_RATES:
                        def_rate = DEFAULT_GPU_HOURLY_RATES[rate_gpu]
                        estimate_mode = "default_rate"
                        estimate_rate_used = def_rate
                        estimated_hours = round(effective_cu / def_rate, 4)

        if balance_cu > 0:
            tier = "paid"
        elif effective_cu is not None and effective_cu <= 0:
            tier = "exhausted"
        elif target_gpu_eligible is False and not has_running_session:
            tier = "exhausted"
        elif effective_cu is not None:
            tier = "free"
        elif raw.get("_source") == "colab_usage_cli":
            tier = "unknown"
        elif has_running_session or target_gpu_eligible is True or assignments_count > 0:
            tier = "free"
        else:
            tier = "unknown"

        payload = {
            "available": True,
            "tier": tier,
            "balance_cu": round(balance_cu, 4),
            "free_tokens": free_tokens,
            "free_cu": free_cu,
            "effective_cu": effective_cu,
            "consumption_rate_hourly": round(consumption_rate, 4),
            "assignments_count": assignments_count,
            "eligible_gpus": eligible_gpus,
            "ineligible_gpus": ineligible_gpus,
            "target_gpu": target_gpu,
            "target_gpu_eligible": target_gpu_eligible,
            "next_refill_ts": next_refill_ts,
            "estimated_hours": estimated_hours,
            "estimate_mode": estimate_mode,
            "estimate_rate_used": estimate_rate_used,
            "updated_at": time.time(),
        }
        if assignments_count == 1 and consumption_rate >= 0.3 and active_hw:
            self._record_observed_gpu_rate(active_hw, consumption_rate)
        return payload

    async def get_quota_info(self, cfg: AppConfig, *, force: bool = False) -> dict[str, Any]:
        target_gpu = (cfg.gpu_type or "T4").strip().upper() or "T4"
        if not self.is_installed():
            return self._unavailable_quota_payload(
                target_gpu=target_gpu,
                reason="not_installed",
                error="尚未安装 google-colab-cli",
            )

        if self._is_known_logged_out():
            return self._unavailable_quota_payload(
                target_gpu=target_gpu,
                reason="not_logged_in",
                error="尚未登录 Colab 账号",
            )

        if not force:
            cached = self._get_cached_quota_non_force(target_gpu)
            if cached is not None:
                return cached

        epoch = self._quota_epoch
        async with self._quota_probe_lock:
            if epoch != self._quota_epoch:
                return self._unavailable_quota_payload(
                    target_gpu=target_gpu,
                    reason="stale",
                    error="配额状态已变更，请重试",
                )

            if not force:
                cached = self._get_cached_quota_non_force(target_gpu)
                if cached is not None:
                    return cached

            if self._is_known_logged_out():
                return self._unavailable_quota_payload(
                    target_gpu=target_gpu,
                    reason="not_logged_in",
                    error="尚未登录 Colab 账号",
                )

            try:
                if self._status_probe_lock.locked():
                    try:
                        await asyncio.wait_for(self._status_probe_lock.acquire(), timeout=8.0)
                    except asyncio.TimeoutError:
                        if not force:
                            cached = self._get_cached_quota_non_force(target_gpu)
                            if cached is not None:
                                return cached
                            return self._unavailable_quota_payload(
                                target_gpu=target_gpu,
                                reason="busy",
                                error="正在检测 Colab 状态，请稍后重试",
                            )
                    else:
                        self._status_probe_lock.release()
                if epoch != self._quota_epoch:
                    return self._unavailable_quota_payload(
                        target_gpu=target_gpu,
                        reason="stale",
                        error="配额状态已变更，请重试",
                    )
                raw = await self._fetch_raw_ccu_info(cfg)
            except asyncio.CancelledError:
                raise
            except _ColabNotLoggedInError as exc:
                if epoch != self._quota_epoch:
                    return self._unavailable_quota_payload(
                        target_gpu=target_gpu,
                        reason="stale",
                        error="配额状态已变更，请重试",
                    )
                err_res = self._unavailable_quota_payload(
                    target_gpu=target_gpu,
                    reason="not_logged_in",
                    error=str(exc),
                )
                self._quota_cache = None
                self._last_failed_quota = (time.time(), err_res)
                return self._copy_quota_payload(err_res)
            except Exception as exc:
                if epoch != self._quota_epoch:
                    return self._unavailable_quota_payload(
                        target_gpu=target_gpu,
                        reason="stale",
                        error="配额状态已变更，请重试",
                    )
                err_res = self._unavailable_quota_payload(
                    target_gpu=target_gpu,
                    reason="probe_failed",
                    error=str(exc) or type(exc).__name__,
                )
                self._last_failed_quota = (time.time(), err_res)
                return self._copy_quota_payload(err_res)

            if epoch != self._quota_epoch:
                return self._unavailable_quota_payload(
                    target_gpu=target_gpu,
                    reason="stale",
                    error="配额状态已变更，请重试",
                )

            if not isinstance(raw, dict):
                err_res = self._unavailable_quota_payload(
                    target_gpu=target_gpu,
                    reason="probe_failed",
                    error="Colab 配额响应格式异常",
                )
                self._last_failed_quota = (time.time(), err_res)
                return self._copy_quota_payload(err_res)

            try:
                payload = self._build_quota_payload(raw, cfg)
            except Exception as exc:
                if epoch != self._quota_epoch:
                    return self._unavailable_quota_payload(
                        target_gpu=target_gpu,
                        reason="stale",
                        error="配额状态已变更，请重试",
                    )
                err_res = self._unavailable_quota_payload(
                    target_gpu=target_gpu,
                    reason="probe_failed",
                    error=str(exc) or type(exc).__name__,
                )
                self._last_failed_quota = (time.time(), err_res)
                return self._copy_quota_payload(err_res)
            self._quota_cache = (time.time(), payload)
            self._last_failed_quota = None
            return self._copy_quota_payload(payload)

    async def start_oauth_login(self, cfg: AppConfig, *, timeout: float = 300.0) -> dict[str, Any]:
        """Launches interactive `colab whoami` and captures the OAuth URL for the UI."""
        url_found = asyncio.Event()
        captured_url: dict[str, Any] = {"url": None, "done": None, "reused_existing": False}

        async with self._auth_lock:
            old_proc = self._auth_proc
            old_task = self._auth_reader_task
            if old_proc and old_proc.returncode is None:
                await self._kill_proc_tree_async(old_proc)
            if old_task is not None and not old_task.done():
                try:
                    await asyncio.wait_for(asyncio.shield(old_task), timeout=1.0)
                except Exception:
                    pass

            colab_cmd = self._resolve_colab_cmd()
            self.hub.log("正在启动 Google OAuth2 登录流程...", level="info")
            proc = await asyncio.create_subprocess_exec(
                *colab_cmd,
                "whoami",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                env=self._build_env(cfg),
                limit=SUBPROC_LIMIT,
            )
            self._auth_proc = proc
            self._live_procs.add(proc)

            async def _reader() -> None:
                collected: list[str] = []
                try:
                    assert proc.stdout is not None
                    async for text in _iter_stream_lines(proc.stdout, timeout=timeout):
                        collected.append(text)
                        if text.strip():
                            self.hub.log(text)
                        m = URL_RE.search(text)
                        if m and not captured_url["url"]:
                            captured_url["url"] = m.group(0)
                            self._set_pending_auth(
                                {
                                    "kind": "oauth",
                                    "url": captured_url["url"],
                                    "message": "请在浏览器中打开下方授权链接，选择对应的 Google 账号同意授权，然后把页面显示的授权码粘贴到下方提交。",
                                }
                            )
                            url_found.set()
                    rc = await self._wait_proc_safe(proc)
                    is_current = self._auth_proc is proc
                    captured_url["done"] = f"exit={rc}"
                    if rc == 0:
                        self.invalidate_status_cache()
                        self.invalidate_quota_cache()
                        if captured_url["url"] is None:
                            captured_url["reused_existing"] = True
                            self.hub.log(
                                "Colab 未请求新授权页（已复用本地旧凭据）；如需换号请先退出或点击强制切号。",
                                level="warn",
                            )
                        else:
                            self.hub.log("Google 账号授权登录成功！", level="success")
                        self.hub.emit_event("status_refresh", {})
                    elif is_current:
                        self.hub.log(f"登录流程结束（退出码 {rc}）", level="warn")
                except asyncio.TimeoutError:
                    self.hub.log(f"Colab OAuth 登录等待超时（{timeout:.0f}s），已终止登录进程。", level="warn")
                    await self._kill_proc_tree_async(proc)
                except asyncio.CancelledError:
                    await self._kill_proc_tree_async(proc)
                    raise
                except Exception as exc:
                    self.hub.log(f"Colab OAuth 登录监听异常：{exc}", level="error")
                    await self._kill_proc_tree_async(proc)
                finally:
                    self._live_procs.discard(proc)
                    if self._auth_proc is proc:
                        self._auth_proc = None
                        self._set_pending_auth(None)
                        self.hub.emit_event("status_refresh", {})
                    url_found.set()

            self._auth_reader_task = asyncio.create_task(_reader())

        try:
            await asyncio.wait_for(url_found.wait(), timeout=20.0)
        except asyncio.TimeoutError:
            pass

        return {
            "url": captured_url["url"],
            "pending_auth": self.pending_auth,
            "done": captured_url["done"],
            "reused_existing": bool(captured_url.get("reused_existing")),
        }

    async def submit_auth_input(
        self,
        value: str = "",
        *,
        auto: bool = False,
        prompt_id: str = "",
    ) -> dict[str, Any]:
        proc = self._auth_proc
        if not proc or proc.returncode is not None or proc.stdin is None:
            self._set_pending_auth(None)
            return {"ok": False, "message": "当前没有等待中的交互式授权进程。"}
        if auto and (
            not self._mount_in_progress
            or not self.pending_auth
            or self.pending_auth.get("kind") != "drive"
        ):
            return {"ok": False, "message": "当前未处于等待 Google Drive 挂载授权状态。"}
        clean_pid = (prompt_id or "").strip()
        cur_pid = str((self.pending_auth or {}).get("prompt_id") or "").strip()
        if auto:
            if not clean_pid or clean_pid != cur_pid:
                msg = "该授权提示已过期，已忽略旧的自动确认请求。" if cur_pid else "当前没有匹配的等待中授权提示。"
                return {"ok": False, "message": msg}
        elif cur_pid:
            if not clean_pid or clean_pid != cur_pid:
                return {"ok": False, "message": "该授权提示已过期，已忽略旧的确认请求。"}
        elif self._mount_in_progress or not self.pending_auth or clean_pid:
            return {"ok": False, "message": "当前没有匹配的等待中授权提示。"}
        payload = (value.strip() + "\n").encode("utf-8")
        self._last_drive_auth_submit_auto = bool(auto and self._mount_in_progress)
        try:
            proc.stdin.write(payload)
            await proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError, OSError):
            self._last_drive_auth_submit_auto = False
            self._set_pending_auth(None)
            return {"ok": False, "message": "授权进程已关闭，请重新点击授权。"}
        if auto:
            self.hub.log("检测到你已返回控制台，正在自动校验 Google Drive 授权并继续挂载...", level="info")
        else:
            self.hub.log("已提交授权确认，等待 Colab CLI 完成校验...", level="info")
        return {"ok": True}

    async def logout(self, cfg: AppConfig) -> str:
        async with self._auth_lock:
            old_proc = self._auth_proc
            old_task = self._auth_reader_task
            if (
                old_proc is not None
                and old_proc.returncode is None
                and old_proc is not self._active_proc
                and not self._mount_in_progress
            ):
                await self._kill_proc_tree_async(old_proc)
            if old_task is not None and not old_task.done() and not self._mount_in_progress:
                try:
                    await asyncio.wait_for(asyncio.shield(old_task), timeout=1.0)
                except Exception:
                    pass
            if self._auth_proc is old_proc and not self._mount_in_progress:
                self._auth_proc = None

            self.invalidate_status_cache()
            self.invalidate_quota_cache()
            self._quota_account_email = ""
            if not self._mount_in_progress and (self.pending_auth or {}).get("kind") != "drive":
                self._set_pending_auth(None)
            rc, out = await self._run_simple(cfg, ["logout"], timeout=20.0, stream_logs=True)
            self.invalidate_status_cache()
            self.invalidate_quota_cache()
            self._quota_account_email = ""
            if rc != 0:
                self.hub.emit_event("status_refresh", {})
                tail = (out or "").strip()[-200:]
                raise RuntimeError(f"退出 Colab 账号失败 (exit={rc})" + (f": {tail}" if tail else ""))
            self.drive_mounted = False
            if self.gpu_active:
                self.hub.log(
                    "退出 Colab 账号前检测到仍有未释放的 GPU 会话；已清零本地 GPU 状态记录（如需停机计费请登录原账号或手动在 Colab 控制台关闭）。",
                    level="warn",
                )
            self.orphan_endpoints = []
            self._mark_gpu_state(False, session_name=cfg.session_name, started_here=False, orphan=False)
            self.hub.emit_event("status_refresh", {})
            return out or "已退出当前账号。"

    async def start_session(
        self,
        cfg: AppConfig,
        *,
        gpu_type: Optional[str] = None,
        high_mem: Optional[bool] = None,
        job_id: Optional[str] = None,
    ) -> dict[str, Any]:
        gpu = (gpu_type or cfg.gpu_type).upper()
        use_high_mem = cfg.high_mem if high_mem is None else high_mem
        args = ["new", "-s", cfg.session_name]
        if gpu != "CPU":
            args.extend(["--gpu", gpu])
        if use_high_mem:
            args.append("--high-mem")
        was_active = self.gpu_active
        self._mark_gpu_state(
            True,
            session_name=cfg.session_name,
            started_here=True,
            orphan=False,
        )
        self.hub.log(f"正在申请 Colab 会话 `{cfg.session_name}`（硬件: {gpu}）...", job_id=job_id)
        try:
            rc, out = await self._run_simple(
                cfg, args, timeout=180.0, stream_logs=True, job_id=job_id, track_as_job=True
            )
        except Exception:
            if not was_active:
                self._mark_gpu_state(False, session_name=cfg.session_name, orphan=False)
            raise
        if rc != 0:
            if not was_active:
                self._mark_gpu_state(False, session_name=cfg.session_name, orphan=False)
            raise RuntimeError(f"创建 Colab 会话失败:\n{out}")
        self.drive_mounted = False
        self.invalidate_status_cache()
        self.invalidate_quota_cache()
        self.hub.emit_event("status_refresh", {})
        return {"ok": True, "output": out}

    async def stop_session(
        self,
        cfg: AppConfig,
        *,
        stop_all: bool = False,
        session_name: Optional[str] = None,
    ) -> str:
        self._status_epoch += 1
        target_session = (
            (session_name or "").strip()
            or (self.active_session_name or "").strip()
            or (cfg.session_name or "").strip()
            or "ai-cover"
        )

        def _is_stopped_ok(rc_val: int, text: str) -> bool:
            low = (text or "").lower()
            return rc_val == 0 or any(
                tok in low for tok in ("not found", "no active session", "does not exist")
            )

        if not stop_all:
            rc, out = await self._run_simple(cfg, ["stop", "-s", target_session], timeout=30.0, stream_logs=True)
            if not _is_stopped_ok(rc, out):
                self.invalidate_status_cache()
                self.invalidate_quota_cache()
                self.hub.emit_event("status_refresh", {})
                raise RuntimeError(f"停止 Colab 会话失败 (exit={rc}): {(out or '').strip()[-200:]}")
            self.drive_mounted = False
            self._mark_gpu_state(False, session_name=target_session, orphan=bool(self.orphan_endpoints))
            self.invalidate_status_cache()
            self.invalidate_quota_cache()
            self.hub.emit_event("status_refresh", {})
            return out or "会话已停止。"

        rc, out = await self._run_simple(cfg, ["stop", "--all"], timeout=30.0, stream_logs=True)
        if not _is_stopped_ok(rc, out):
            self.invalidate_status_cache()
            self.invalidate_quota_cache()
            self.hub.emit_event("status_refresh", {})
            raise RuntimeError(f"停止 Colab 会话失败 (exit={rc}): {(out or '').strip()[-200:]}")

        orphan_candidates: list[dict[str, str]] = list(self.orphan_endpoints)
        sessions_check_err = ""
        try:
            rc_s, sessions_text = await self._run_simple(cfg, ["sessions"], timeout=20.0, stream_logs=False)
            if rc_s == 0:
                orphan_candidates = _parse_orphan_endpoints(sessions_text)
            else:
                tail_s = (sessions_text or "").strip()[-200:]
                sessions_check_err = f"查询 Colab `[?]` 孤儿会话失败 (exit={rc_s})" + (f": {tail_s}" if tail_s else "")
        except Exception as exc:
            sessions_check_err = f"查询 Colab `[?]` 孤儿会话失败: {exc}"

        remaining_orphans: list[dict[str, str]] = []
        orphan_errs: list[str] = []
        saw_orphan_timeout = False
        outputs: list[str] = [out.strip()] if (out or "").strip() else []
        for item in orphan_candidates:
            ep = (item.get("endpoint") or "").strip()
            if not ep:
                continue
            try:
                ep_rc, ep_out = await self._run_simple(cfg, ["stop", "-s", ep], timeout=30.0, stream_logs=True)
            except TimeoutError as exc:
                saw_orphan_timeout = True
                remaining_orphans.append(item)
                orphan_errs.append(f"{ep} (timeout): {exc}")
                continue
            except Exception as exc:
                remaining_orphans.append(item)
                orphan_errs.append(f"{ep}: {exc}")
                continue
            if _is_stopped_ok(ep_rc, ep_out):
                if (ep_out or "").strip():
                    outputs.append(ep_out.strip())
            else:
                remaining_orphans.append(item)
                tail_e = (ep_out or "").strip()[-200:]
                orphan_errs.append(f"{ep} (exit={ep_rc})" + (f": {tail_e}" if tail_e else ""))

        if orphan_errs or sessions_check_err:
            self.drive_mounted = False
            self.orphan_endpoints = remaining_orphans if not sessions_check_err else (
                remaining_orphans or list(self.orphan_endpoints)
            )
            self._mark_gpu_state(False, session_name=target_session, orphan=True)
            self.invalidate_status_cache()
            self.invalidate_quota_cache()
            self.hub.emit_event("status_refresh", {})
            details = "; ".join(orphan_errs) if orphan_errs else sessions_check_err
            err_msg = f"释放全部 Colab 会话未完全成功: {details}"
            if saw_orphan_timeout:
                raise TimeoutError(err_msg)
            raise RuntimeError(err_msg)

        self.drive_mounted = False
        self.orphan_endpoints = []
        self._mark_gpu_state(False, session_name=target_session, orphan=False)
        self.invalidate_status_cache()
        self.invalidate_quota_cache()
        self.hub.emit_event("status_refresh", {})
        return "\n".join(outputs) or "会话已停止。"

    async def mount_drive(
        self,
        cfg: AppConfig,
        *,
        job_id: Optional[str] = None,
        retry_on_timeout: bool = True,
        auto_probe_retries: int = 3,
        timeout: float = 300.0,
        _prompt_notice: Optional[str] = None,
    ) -> dict[str, Any]:
        """Mounts Google Drive on the active Colab session, supporting interactive first-time OAuth."""
        if self._mount_in_progress:
            raise RuntimeError("当前已有 Google Drive 挂载流程正在等待浏览器授权，请先在授权弹窗完成授权确认。")
        target_session = self._resolve_running_session_name(cfg)
        was_active = self.gpu_active
        prev_session = self.active_session_name
        colab_cmd = self._resolve_colab_cmd()

        try:
            self._mount_in_progress = True
            self._last_drive_auth_submit_auto = False
            if not was_active:
                self._mark_gpu_state(
                    True,
                    session_name=target_session,
                    started_here=True,
                    orphan=bool(self.orphan_endpoints),
                )
            self.hub.log(f"正在挂载 Google Drive 到 /content/drive（会话: {target_session}）...", job_id=job_id)
            proc = await asyncio.create_subprocess_exec(
                *colab_cmd,
                "drivemount",
                "-s",
                target_session,
                "/content/drive",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                env=self._build_env(cfg),
                limit=SUBPROC_LIMIT,
            )
            self._auth_proc = proc
            self._active_proc = proc
            self._live_procs.add(proc)
            lines: list[str] = []
            saw_auth_prompt = False
            propagated_after_prompt = False
            saw_mount_failed = False
            saw_transient_net_err = False

            try:
                assert proc.stdout is not None
                async for text in _iter_stream_lines(proc.stdout, timeout=timeout):
                    lines.append(text)
                    is_rich_box = text.lstrip().startswith(RICH_BOX_PREFIXES)
                    if text.strip() and not is_rich_box:
                        self.hub.log(text, job_id=job_id)
                    m = URL_RE.search(text)
                    if m:
                        saw_auth_prompt = True
                        prompt_msg = (
                            _prompt_notice
                            or "需要授权 Google Drive：请在浏览器中用与当前登录一致的 Google 账号点“允许”，切回本页后程序会自动检测并继续挂载。"
                        )
                        self._auth_prompt_seq += 1
                        self._set_pending_auth(
                            {
                                "kind": "drive",
                                "url": m.group(0),
                                "prompt_id": f"drive-{self._auth_prompt_seq}",
                                "auto_probe_remaining": max(0, int(auto_probe_retries)),
                                "message": prompt_msg,
                            }
                        )
                    if "Credentials propagated" in text:
                        self._set_pending_auth(None)
                        propagated_after_prompt = True
                    low = text.lower()
                    if "mounted at /content/drive" in low:
                        self.drive_mounted = True
                    if not is_rich_box:
                        if "mount failed" in low or (
                            propagated_after_prompt and low.strip().startswith("valueerror:")
                        ):
                            saw_mount_failed = True
                        if any(tok.lower() in low for tok in TRANSIENT_NET_ERRORS):
                            saw_transient_net_err = True
                        if any(tok in text for tok in FATAL_HUNG_LINE_TOKENS):
                            saw_transient_net_err = True
                            await asyncio.sleep(1.0)
                            await self._kill_proc_tree_async(proc)
                            break
                rc = await self._wait_proc_safe(proc)
            except asyncio.CancelledError:
                await self._kill_proc_tree_async(proc)
                raise
            except asyncio.TimeoutError:
                await self._kill_proc_tree_async(proc)
                self.hub.log(
                    f"Google Drive 挂载等待超时（超过 {timeout:.0f}s 无输出），已终止挂载进程。",
                    level="error",
                    job_id=job_id,
                )
                raise TimeoutError("Google Drive 挂载等待超时，请重试并及时在浏览器完成授权。")
            finally:
                self._live_procs.discard(proc)
                self._mount_in_progress = False
                self._set_pending_auth(None)
                if self._auth_proc is proc:
                    self._auth_proc = None
                if self._active_proc is proc:
                    self._active_proc = None

            if self.hub.is_cancelled(job_id):
                raise asyncio.CancelledError()

            full_out = "\n".join(lines)
            if "mounted at /content/drive" in full_out.lower():
                self.drive_mounted = True
                self.invalidate_status_cache()
                self.hub.log("Google Drive 挂载成功！", level="success", job_id=job_id)
                self.hub.emit_event("status_refresh", {})
                return {"ok": True, "mounted": True}

            if (
                saw_auth_prompt
                and self._last_drive_auth_submit_auto
                and not propagated_after_prompt
                and auto_probe_retries > 0
                and not saw_transient_net_err
            ):
                remaining = auto_probe_retries - 1
                self._last_drive_auth_submit_auto = False
                self.hub.log(
                    f"自动检测尚未发现 Google Drive 授权生效（请确认已在浏览器点“允许”），"
                    f"正在重新等待授权（剩余自动检测 {remaining} 次）...",
                    level="warn",
                    job_id=job_id,
                )
                await asyncio.sleep(1.0)
                effective_cfg = (
                    cfg
                    if target_session == cfg.session_name
                    else cfg.model_copy(update={"session_name": target_session})
                )
                return await self.mount_drive(
                    effective_cfg,
                    job_id=job_id,
                    retry_on_timeout=retry_on_timeout,
                    auto_probe_retries=remaining,
                    timeout=timeout,
                    _prompt_notice=(
                        "尚未检测到 Google Drive 授权生效：请确认已在浏览器中完成登录并点击“允许”，"
                        "切回本页后会自动继续，或直接点下方按钮手动继续挂载。"
                    ),
                )

            if retry_on_timeout and (propagated_after_prompt or saw_mount_failed or saw_transient_net_err):
                self._last_drive_auth_submit_auto = False
                if saw_transient_net_err:
                    self.hub.log(
                        "连接 Colab GPU 节点遇到网络或握手波动，正在自动重试挂载...",
                        level="warn",
                        job_id=job_id,
                    )
                elif propagated_after_prompt:
                    self.hub.log(
                        "首次授权凭据已生效（刚超过 Colab 2 分钟挂载超时），正在自动免弹窗重试挂载...",
                        level="warn",
                        job_id=job_id,
                    )
                else:
                    self.hub.log(
                        "Google Drive 挂载返回异常，正在自动重试挂载...",
                        level="warn",
                        job_id=job_id,
                    )
                await asyncio.sleep(1.5)
                effective_cfg = (
                    cfg
                    if target_session == cfg.session_name
                    else cfg.model_copy(update={"session_name": target_session})
                )
                return await self.mount_drive(
                    effective_cfg,
                    job_id=job_id,
                    retry_on_timeout=False,
                    auto_probe_retries=auto_probe_retries,
                    timeout=timeout,
                )

            raise RuntimeError(_summarize_mount_error(full_out, rc))
        except BaseException:
            if not was_active:
                self._mark_gpu_state(
                    False,
                    session_name=prev_session or target_session,
                    orphan=bool(self.orphan_endpoints),
                )
            raise
        finally:
            self._mount_in_progress = False
            self._last_drive_auth_submit_auto = False
            if self._status_cache_is_synthetic:
                self.invalidate_status_cache()

    async def ensure_ready(
        self,
        cfg: AppConfig,
        *,
        need_gpu: bool = True,
        auto_start: bool = True,
        job_id: Optional[str] = None,
    ) -> None:
        status = await self.get_account_status(cfg, force=True)
        if not status["logged_in"] and status.get("error"):
            self.hub.log(
                f"检查 Colab 登录状态遇到临时网络波动 ({status['error']})，正在重试...",
                level="warn",
                job_id=job_id,
            )
            status = await self.get_account_status(cfg, force=True)
        if not status["logged_in"]:
            if status.get("error"):
                raise RuntimeError(f"查询 Colab 账号状态失败（网络/代理异常）：{status['error']}")
            raise RuntimeError("尚未登录 Google 账号，请先在顶部点击【登录/切号】。")
        just_created = False
        if not status["session_active"]:
            if not auto_start:
                raise RuntimeError("Colab 运行时尚未启动，请先点击右上角【预热 T4 GPU】。")
            await self.start_session(
                cfg,
                gpu_type=cfg.gpu_type,
                job_id=job_id,
            )
            just_created = True
            status = await self.get_account_status(cfg, force=True)
        matched = (
            str(
                (status.get("session_name") if status.get("session_active") else "")
                or self.active_session_name
                or cfg.session_name
            ).strip()
            or cfg.session_name
        )
        effective_cfg = (
            cfg
            if matched == cfg.session_name
            else cfg.model_copy(update={"session_name": matched})
        )
        if need_gpu and cfg.gpu_type != "CPU" and status.get("session_hardware", "").upper() == "CPU":
            raise RuntimeError(
                "当前运行的是 CPU 会话，不适合跑音频分离/翻唱模型。请先点击右上角【释放 GPU】，再点【预热 T4 GPU】切换为 T4 GPU。"
            )
        if not self.drive_mounted:
            mounted = False
            if not just_created:
                try:
                    self.hub.log("正在检查已有 Colab 会话的云盘挂载状态...", job_id=job_id)
                    check = await self.exec_json_script(
                        effective_cfg,
                        COLAB_SCRIPTS_DIR / "drive_ops.py",
                        {"action": "check_mount", "folders": cfg.folders.model_dump()},
                        job_id=job_id,
                        stream_logs=False,
                        max_attempts=1,
                        cli_timeout=25,
                        proc_timeout=45.0,
                    )
                    mounted = bool(check.get("mounted"))
                except Exception as exc:
                    self.hub.log(
                        f"检查云盘挂载状态超时或断开 ({exc})，将直接重新挂载云盘...",
                        level="warn",
                        job_id=job_id,
                    )
                    mounted = False
            if mounted:
                self.drive_mounted = True
                self.hub.emit_event("status_refresh", {})
            else:
                if not auto_start:
                    raise RuntimeError("Google Drive 尚未挂载，请先点击右上角【预热 T4 GPU】并在浏览器点允许。")
                await self.mount_drive(effective_cfg, job_id=job_id)

    async def exec_json_script(
        self,
        cfg: AppConfig,
        script_path: Path,
        payload: dict[str, Any],
        *,
        job_id: Optional[str] = None,
        stream_logs: bool = True,
        max_attempts: int = 3,
        cli_timeout: int = 0,
        proc_timeout: Optional[float] = None,
        idle_timeout: float = 900.0,
    ) -> dict[str, Any]:
        b64 = base64.b64encode(
            json.dumps(payload, ensure_ascii=False).encode("utf-8")
        ).decode("ascii")
        target_session = self._resolve_running_session_name(cfg)
        args = [
            "exec",
            "-s",
            target_session,
            "-f",
            str(script_path),
            "--timeout",
            str(cli_timeout),
            "--env",
            f"JOB_CONFIG_B64={b64}",
        ]

        last_err = ""
        was_active = self.gpu_active
        prev_session = self.active_session_name
        self._active_exec_session = target_session
        if not was_active:
            self._mark_gpu_state(
                True,
                session_name=target_session,
                started_here=True,
                orphan=bool(self.orphan_endpoints),
            )
        succeeded = False
        try:
            for attempt in range(1, max_attempts + 1):
                if self.hub.is_cancelled(job_id):
                    raise asyncio.CancelledError()
                effective_timeout = proc_timeout if proc_timeout is not None else idle_timeout
                try:
                    rc, out = await self._run_simple(
                        cfg,
                        args,
                        timeout=effective_timeout,
                        first_line_timeout=45.0 if proc_timeout is None else None,
                        stream_logs=stream_logs,
                        job_id=job_id,
                        track_as_job=True,
                    )
                except TimeoutError as exc:
                    if proc_timeout is not None:
                        raise
                    rc, out = 1, f"Connection was lost: {exc}"
                if self.hub.is_cancelled(job_id):
                    raise asyncio.CancelledError()
                m = JSON_BLOCK_RE.search(out)
                parsed: Optional[dict[str, Any]] = None
                if m:
                    try:
                        parsed = json.loads(m.group(1))
                    except json.JSONDecodeError:
                        parsed = None

                if rc == 0 and parsed is not None:
                    if parsed.get("ok") is False:
                        raise RuntimeError(parsed.get("error") or "远端任务返回失败。")
                    succeeded = True
                    return parsed

                if isinstance(parsed, dict) and parsed.get("error"):
                    raise RuntimeError(parsed["error"])

                is_ws_closed = any(tok in out for tok in WS_CLOSED_ERRORS)
                is_transient_net = any(tok in out for tok in TRANSIENT_NET_ERRORS)
                if rc == 0 and parsed is None:
                    last_err = f"远端脚本未返回有效 JSON 结果: {_summarize_error(out, rc)}"
                else:
                    last_err = _summarize_error(out, rc)

                if attempt < max_attempts and (is_ws_closed or is_transient_net):
                    reason = (
                        "Colab 内核 WebSocket 连接断开"
                        if is_ws_closed
                        else "本地代理到 Google Colab 出现短暂断连（10054/TLS 重置）"
                    )
                    self.hub.log(
                        f"{reason}，正在重置远端内核并准备第 {attempt + 1}/{max_attempts} 次重试...",
                        level="warn",
                        job_id=job_id,
                    )
                    ok = await self._restart_kernel_best_effort(cfg, target_session, job_id=job_id)
                    if not ok:
                        self.hub.log("Colab 重启内核返回异常，尝试继续重连...", level="warn", job_id=job_id)
                    await asyncio.sleep(2.0 * attempt)
                    continue

                raise RuntimeError(last_err)

            raise RuntimeError(last_err or "远端脚本执行失败")
        finally:
            if not succeeded and not was_active:
                self._mark_gpu_state(
                    False,
                    session_name=prev_session or target_session,
                    orphan=bool(self.orphan_endpoints),
                )
            if self._active_exec_session == target_session:
                self._active_exec_session = None
                if self._status_cache_is_synthetic:
                    self.invalidate_status_cache()
