from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import colab_manager as cm_mod
from backend import config as cfg_mod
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
