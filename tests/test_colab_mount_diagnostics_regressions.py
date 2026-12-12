from __future__ import annotations

import asyncio
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import colab_manager as cm_mod
from backend import config as cfg_mod
from backend import server as srv_mod
from backend.colab_manager import ColabManager
from backend.jobs import LogHub


class _FakeStdout:
    def __init__(self, payload: bytes) -> None:
        self._buf = payload
        self._pos = 0

    async def read(self, n: int = 8192) -> bytes:
        if self._pos >= len(self._buf):
            return b""
        chunk = self._buf[self._pos : self._pos + n]
        self._pos += len(chunk)
        return chunk


class _FakeProc:
    def __init__(self, output: str, rc: int = 1) -> None:
        self.pid = 43210
        self.returncode: int | None = rc
        self.stdout = _FakeStdout(output.encode("utf-8"))
        self.stdin = None

    async def wait(self) -> int:
        return self.returncode if self.returncode is not None else 0


@pytest.fixture
def isolated_colab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(cfg_mod, "CONFIG_PATH", tmp_path / "config.json")
    monkeypatch.setattr(cfg_mod, "GPU_STATE_PATH", tmp_path / ".gpu_state.json")
    monkeypatch.setattr(cfg_mod, "GPU_REAPER_LOG_PATH", tmp_path / ".gpu_reaper.log")
    hub = LogHub()
    colab = ColabManager(hub)
    monkeypatch.setattr(colab, "_resolve_colab_bin", lambda: "colab")
    cfg = cfg_mod.AppConfig(download_dir=str(tmp_path / "downloads"))
    return {"hub": hub, "colab": colab, "cfg": cfg}


def test_colab_build_env_sets_request_timeout_floor(
    isolated_colab: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    colab: ColabManager = isolated_colab["colab"]
    cfg: cfg_mod.AppConfig = isolated_colab["cfg"]

    monkeypatch.delenv("REQUEST_TIMEOUT", raising=False)
    assert colab._build_env(cfg)["REQUEST_TIMEOUT"] == "30"

    monkeypatch.setenv("REQUEST_TIMEOUT", "10")
    assert colab._build_env(cfg)["REQUEST_TIMEOUT"] == "30"

    monkeypatch.setenv("REQUEST_TIMEOUT", "invalid")
    assert colab._build_env(cfg)["REQUEST_TIMEOUT"] == "30"

    monkeypatch.setenv("REQUEST_TIMEOUT", "60")
    assert colab._build_env(cfg)["REQUEST_TIMEOUT"] == "60"


def test_mount_drive_tls_handshake_timeout_no_false_cred_msg_and_clean_summary(
    isolated_colab: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    hub: LogHub = isolated_colab["hub"]
    colab: ColabManager = isolated_colab["colab"]
    cfg: cfg_mod.AppConfig = isolated_colab["cfg"]
    colab.gpu_active = True
    colab.active_session_name = cfg.session_name

    rich_timeout_out = "\n".join(
        [
            "[colab] Mounting Google Drive to '/content/drive' on ai-cover...",
            "┌───────────────────── Traceback (most recent call last) ─────────────────────┐",
            "│ C:\\Python\\Lib\\ssl.py:1075 in _create                                        │",
            "│   1075 │ raise ValueError('do_handshake_on_connect should not be specified') │",
            "│ > 1076 │ self.do_handshake()                                                │",
            "└─────────────────────────────────────────────────────────────────────────────┘",
            "TimeoutError: _ssl.c:1011: The handshake operation timed out",
            "The above exception was the direct cause of the following exception:",
            "┌───────────────────── Traceback (most recent call last) ─────────────────────┐",
            "│   742 │ raise ReadTimeout(e, request=request)                               │",
            "└─────────────────────────────────────────────────────────────────────────────┘",
            "ReadTimeout:",
            "HTTPSConnectionPool(host='8080-gpu-t4-s-abc.us-central1.p",
            "rod.r.colab.dev', port=443): Read timed out. (read timeout=10)",
        ]
    )

    calls = 0

    async def fake_spawn(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        return _FakeProc(rich_timeout_out, rc=1)

    async def fast_sleep(_sec: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    monkeypatch.setattr(asyncio, "sleep", fast_sleep)

    with pytest.raises(RuntimeError) as exc_info:
        asyncio.run(colab.mount_drive(cfg))

    assert calls == 2
    err_msg = str(exc_info.value)
    assert "Google Drive 挂载失败 (exit=1):" in err_msg
    assert "ReadTimeout" in err_msg
    assert "│" not in err_msg
    assert "colab.dev" in err_msg
    assert "代理分流规则" in err_msg

    logs = [e["message"] for e in hub.recent_logs(100)]
    assert not any("首次授权凭据已生效" in m for m in logs)
    assert any("网络或握手波动" in m for m in logs)
    assert not any(m.lstrip().startswith(cm_mod.RICH_BOX_PREFIXES) for m in logs)


def test_mount_drive_real_auth_timeout_still_retries_with_cred_message(
    isolated_colab: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    hub: LogHub = isolated_colab["hub"]
    colab: ColabManager = isolated_colab["colab"]
    cfg: cfg_mod.AppConfig = isolated_colab["cfg"]
    colab.gpu_active = True
    colab.active_session_name = cfg.session_name

    attempts = [
        _FakeProc(
            "[colab] Mounting Google Drive to '/content/drive' on ai-cover...\n"
            "Credentials propagated\n"
            "ValueError: mount failed\n",
            rc=0,
        ),
        _FakeProc(
            "[colab] Mounting Google Drive to '/content/drive' on ai-cover...\n"
            "Mounted at /content/drive\n",
            rc=0,
        ),
    ]

    async def fake_spawn(*_args, **_kwargs):
        return attempts.pop(0)

    async def fast_sleep(_sec: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    monkeypatch.setattr(asyncio, "sleep", fast_sleep)

    res = asyncio.run(colab.mount_drive(cfg))
    assert res == {"ok": True, "mounted": True}
    assert colab.drive_mounted is True
    logs = [e["message"] for e in hub.recent_logs(100)]
    assert any("首次授权凭据已生效" in m for m in logs)


def test_mount_drive_auto_probe_reprompts_without_failing_then_succeeds(
    isolated_colab: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    hub: LogHub = isolated_colab["hub"]
    colab: ColabManager = isolated_colab["colab"]
    cfg: cfg_mod.AppConfig = isolated_colab["cfg"]
    colab.gpu_active = True
    colab.active_session_name = cfg.session_name

    captured_prompts: list[dict[str, Any]] = []
    orig_set_pending = colab._set_pending_auth

    def spy_set_pending(payload: dict[str, Any] | None) -> None:
        if payload is not None:
            captured_prompts.append(dict(payload))
        orig_set_pending(payload)

    monkeypatch.setattr(colab, "_set_pending_auth", spy_set_pending)

    class _InteractiveStdin:
        def __init__(self, event: asyncio.Event) -> None:
            self.event = event
            self.written: list[bytes] = []

        def write(self, data: bytes) -> None:
            self.written.append(data)
            self.event.set()

        async def drain(self) -> None:
            return None

    class _InteractiveStdout:
        def __init__(self, before: bytes, after: bytes, stdin_event: asyncio.Event) -> None:
            self._parts = [before, after]
            self._idx = 0
            self._stdin_event = stdin_event

        async def read(self, _n: int = 8192) -> bytes:
            if self._idx == 0:
                self._idx = 1
                return self._parts[0]
            if self._idx == 1:
                await self._stdin_event.wait()
                self._idx = 2
                return self._parts[1]
            return b""

    class _InteractiveProc:
        def __init__(self, before: str, after: str, rc: int) -> None:
            self.pid = 54321
            self.returncode: int | None = None
            self._final_rc = rc
            ev = asyncio.Event()
            self.stdin = _InteractiveStdin(ev)
            self.stdout = _InteractiveStdout(before.encode("utf-8"), after.encode("utf-8"), ev)

        async def wait(self) -> int:
            self.returncode = self._final_rc
            return self._final_rc

    prompts_ready: list[asyncio.Event] = [asyncio.Event(), asyncio.Event()]
    attempt_idx = 0

    orig_spy = colab._set_pending_auth

    def notify_set_pending(payload: dict[str, Any] | None) -> None:
        orig_spy(payload)
        if payload is not None and attempt_idx <= len(prompts_ready):
            prompts_ready[attempt_idx - 1].set()

    monkeypatch.setattr(colab, "_set_pending_auth", notify_set_pending)

    procs = [
        _InteractiveProc(
            "[colab] Mounting Google Drive to '/content/drive' on ai-cover...\n"
            "Visit https://accounts.google.com/o/oauth2/auth?attempt=1\n",
            "[colab] Authorizing VM...\n[colab] Failed to propagate credentials (401)\n",
            rc=1,
        ),
        _InteractiveProc(
            "[colab] Mounting Google Drive to '/content/drive' on ai-cover...\n"
            "Visit https://accounts.google.com/o/oauth2/auth?attempt=2\n",
            "[colab] Authorizing VM...\n[colab] Credentials propagated. Resuming mount...\nMounted at /content/drive\n",
            rc=0,
        ),
    ]

    async def fake_spawn(*_args, **_kwargs):
        nonlocal attempt_idx
        proc = procs[attempt_idx]
        attempt_idx += 1
        return proc

    async def fast_sleep(_sec: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    monkeypatch.setattr(asyncio, "sleep", fast_sleep)

    async def _run() -> dict[str, Any]:
        mount_task = asyncio.create_task(colab.mount_drive(cfg, auto_probe_retries=3))
        await asyncio.wait_for(prompts_ready[0].wait(), timeout=3.0)
        res1 = await colab.submit_auth_input("", auto=True)
        assert res1["ok"] is True

        await asyncio.wait_for(prompts_ready[1].wait(), timeout=3.0)
        res2 = await colab.submit_auth_input("", auto=True)
        assert res2["ok"] is True

        return await asyncio.wait_for(mount_task, timeout=3.0)

    res = asyncio.run(_run())
    assert res == {"ok": True, "mounted": True}
    assert colab.drive_mounted is True
    assert len(captured_prompts) == 2
    assert captured_prompts[0]["auto_probe_remaining"] == 3
    assert captured_prompts[1]["auto_probe_remaining"] == 2
    assert captured_prompts[0]["prompt_id"] != captured_prompts[1]["prompt_id"]
    assert "尚未检测到 Google Drive 授权生效" in captured_prompts[1]["message"]

    logs = [e["message"] for e in hub.recent_logs(100)]
    assert any("自动检测尚未发现 Google Drive 授权生效" in m for m in logs)
    assert any("Google Drive 挂载成功" in m for m in logs)


def test_auth_submit_api_forwards_auto_and_rejects_idle_auto_probe(
    isolated_colab: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    colab: ColabManager = isolated_colab["colab"]
    hub: LogHub = isolated_colab["hub"]
    monkeypatch.setattr(srv_mod, "colab", colab)
    monkeypatch.setattr(srv_mod, "hub", hub)

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        r = client.post(
            "/api/auth/submit",
            headers={"X-Requested-With": "ai-cover-console"},
            json={"value": "", "auto": True},
        )
    assert r.status_code == 200
    assert r.json()["ok"] is False


def test_frontend_auth_modal_and_auto_return_guards() -> None:
    html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    js_path = ROOT / "frontend" / "app.js"
    js = js_path.read_text(encoding="utf-8")

    for token in ("id=\"authModal\"", "id=\"btnMinimizeAuth\"", "id=\"authAutoBox\"", "id=\"btnJobAuthResume\"", "auth-banner-sticky"):
        assert token in html
    for token in ("authWatch", "scheduleAutoDriveSubmit", "handleAuthReturnToPage", "visibilitychange", "submitAuthConfirmation"):
        assert token in js

    node_bin = shutil.which("node")
    if node_bin:
        proc = subprocess.run([node_bin, "--check", str(js_path)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"node --check failed: {proc.stderr}"
