from __future__ import annotations

import asyncio
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend import config as cfg_mod
from backend import gpu_reaper as reaper_mod
from backend import proc_utils as pu_mod
from backend import server as srv_mod
from backend.colab_manager import ColabManager
from backend.config import AppConfig
from backend.drive_manager import DriveManager
from backend.jobs import LogHub

HDRS = {"X-Requested-With": "ai-cover-console"}


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolates server globals, config, downloads, GPU ledger paths, and temp upload directory."""
    cfg_file = tmp_path / "config.json"
    dl_dir = tmp_path / "downloads"
    tmp_up = tmp_path / ".tmp_uploads"
    dl_dir.mkdir(parents=True, exist_ok=True)
    tmp_up.mkdir(parents=True, exist_ok=True)

    orig_cfg = AppConfig(download_dir=str(dl_dir))
    cfg_file.write_text(
        json.dumps(orig_cfg.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    monkeypatch.setattr(cfg_mod, "CONFIG_PATH", cfg_file)
    monkeypatch.setattr(cfg_mod, "GPU_STATE_PATH", tmp_path / ".gpu_state.json")
    monkeypatch.setattr(cfg_mod, "GPU_REAPER_LOG_PATH", tmp_path / ".gpu_reaper.log")
    monkeypatch.setattr(cfg_mod, "DOWNLOADS_DIR", dl_dir)
    monkeypatch.setattr(srv_mod, "DOWNLOADS_DIR", dl_dir)
    monkeypatch.setattr(cfg_mod, "UPLOAD_TMP_DIR", tmp_up)
    monkeypatch.setattr(srv_mod, "UPLOAD_TMP_DIR", tmp_up)

    fresh_hub = LogHub()
    fresh_colab = ColabManager(fresh_hub)
    fresh_gdrive = DriveManager(fresh_hub)
    monkeypatch.setattr(srv_mod, "hub", fresh_hub)
    monkeypatch.setattr(srv_mod, "colab", fresh_colab)
    monkeypatch.setattr(srv_mod, "gdrive", fresh_gdrive)
    monkeypatch.setattr(srv_mod, "_cancel_in_progress", False)
    monkeypatch.setattr(srv_mod, "_cancel_done_event", None)
    monkeypatch.setattr(srv_mod, "_session_stop_in_progress", False)
    monkeypatch.setattr(srv_mod, "_shutdown_triggered", False)
    monkeypatch.setattr(srv_mod, "spawn_detached_gpu_reaper", lambda *_a, **_kw: None)
    monkeypatch.setattr(srv_mod, "_last_activity_ts", time.monotonic())
    monkeypatch.setattr(srv_mod, "_no_client_idle_since", None)
    monkeypatch.setattr(srv_mod, "_idle_warning_stage", 0)

    yield {
        "tmp_path": tmp_path,
        "cfg_file": cfg_file,
        "gpu_state_path": tmp_path / ".gpu_state.json",
        "reaper_log_path": tmp_path / ".gpu_reaper.log",
        "dl_dir": dl_dir,
        "tmp_up": tmp_up,
        "hub": fresh_hub,
        "colab": fresh_colab,
        "gdrive": fresh_gdrive,
    }


def test_app_config_idle_timeouts_and_ledger_isolation(isolated_env):
    assert cfg_mod.GPU_STATE_PATH.name == ".gpu_state.json"
    assert cfg_mod.GPU_REAPER_LOG_PATH.name == ".gpu_reaper.log"

    cfg = AppConfig()
    assert cfg.idle_timeout_minutes == 15
    assert cfg.no_client_timeout_minutes == 5

    disabled = AppConfig(idle_timeout_minutes=0, no_client_timeout_minutes=0)
    assert disabled.idle_timeout_minutes == 0
    assert disabled.no_client_timeout_minutes == 0

    with pytest.raises(ValidationError):
        AppConfig(idle_timeout_minutes=-1)
    with pytest.raises(ValidationError):
        AppConfig(no_client_timeout_minutes=-2)


def test_sync_kill_pid_tree_and_manager_live_procs(isolated_env, monkeypatch: pytest.MonkeyPatch):
    colab: ColabManager = isolated_env["colab"]
    gdrive: DriveManager = isolated_env["gdrive"]

    killed_cmds: list[list[str]] = []
    monkeypatch.setattr(pu_mod.os, "name", "nt")

    def fake_run(cmd, **_kwargs):
        killed_cmds.append(list(cmd))
        return subprocess.CompletedProcess(args=cmd, returncode=0)

    monkeypatch.setattr(pu_mod.subprocess, "run", fake_run)

    class StubProc:
        def __init__(self, pid: int, returncode=None) -> None:
            self.pid = pid
            self.returncode = returncode

    p_colab_active = StubProc(1111)
    p_colab_live = StubProc(2222)
    p_drive_active = StubProc(3333)
    p_drive_preview = StubProc(4444)
    p_finished = StubProc(5555, returncode=0)

    colab._active_proc = p_colab_active  # type: ignore[assignment]
    colab._live_procs.add(p_colab_live)  # type: ignore[arg-type]
    colab._live_procs.add(p_finished)  # type: ignore[arg-type]

    gdrive._active_proc = p_drive_active  # type: ignore[assignment]
    gdrive._live_procs.add(p_drive_preview)  # type: ignore[arg-type]

    assert colab.kill_active_procs_sync() is True
    assert gdrive.kill_active_procs_sync() is True
    assert colab._active_proc is None and len(colab._live_procs) == 0
    assert gdrive._active_proc is None and len(gdrive._live_procs) == 0

    killed_pids = {cmd[-1] for cmd in killed_cmds}
    assert killed_pids == {"1111", "2222", "3333", "4444"}
    assert "5555" not in killed_pids
    assert pu_mod.kill_pid_tree_sync(None) is False
    assert pu_mod.kill_pid_tree_sync(0) is False


def test_gpu_reaper_spawn_detached_and_run_updates_ledger(isolated_env, monkeypatch: pytest.MonkeyPatch):
    state_path: Path = isolated_env["gpu_state_path"]
    log_path: Path = isolated_env["reaper_log_path"]

    # Seed config with HTTP proxy so reaper passes it to colab stop
    cfg = cfg_mod.load_config()
    cfg.proxy_url = "http://127.0.0.1:7897"
    cfg.session_name = "my-gpu-box"
    cfg_mod.save_config(cfg)

    popen_calls: list[dict[str, Any]] = []

    class FakePopen:
        def __init__(self, cmd, **kwargs) -> None:
            popen_calls.append({"cmd": cmd, **kwargs})
            self.pid = 9999

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(reaper_mod.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(reaper_mod.os, "name", "nt")
    monkeypatch.setattr(reaper_mod.subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    monkeypatch.setattr(reaper_mod.subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200, raising=False)

    proc = reaper_mod.spawn_detached_gpu_reaper("my-gpu-box")
    assert proc is not None and len(popen_calls) == 1
    call = popen_calls[0]
    assert call["cmd"][-3:] == ["backend.gpu_reaper", "--session", "my-gpu-box"]
    assert call["stdin"] == subprocess.DEVNULL
    assert call["stdout"] is not None
    assert call["stderr"] == subprocess.STDOUT
    assert call["stdout"].closed is True  # parent handle closed cleanly!
    assert call["creationflags"] == (0x08000000 | 0x00000200)

    state_before = reaper_mod.read_gpu_state()
    assert state_before["gpu_active"] is True
    assert state_before["session_name"] == "my-gpu-box"
    assert state_before["reaper_started_ts"] > 0

    # Now run_reaper executes `colab stop -s my-gpu-box` with proxy env and clears ledger
    run_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(ColabManager, "_resolve_colab_bin", lambda _self: "C:/fake/colab.exe")

    def fake_subproc_run(cmd, **kwargs):
        run_calls.append({"cmd": cmd, "env": kwargs.get("env") or {}, "timeout": kwargs.get("timeout")})
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=b"Session stopped\n")

    monkeypatch.setattr(reaper_mod.subprocess, "run", fake_subproc_run)
    exit_codes: list[int] = []
    monkeypatch.setattr(reaper_mod.os, "_exit", lambda code: exit_codes.append(code))

    reaper_mod.main(["--session", "my-gpu-box"])
    assert exit_codes == [0]
    assert len(run_calls) == 1
    assert run_calls[0]["cmd"] == ["C:/fake/colab.exe", "stop", "-s", "my-gpu-box"]
    assert run_calls[0]["timeout"] == 30.0
    assert run_calls[0]["env"].get("HTTPS_PROXY") == "http://127.0.0.1:7897"

    state_after = reaper_mod.read_gpu_state()
    assert state_after["gpu_active"] is False
    assert state_after["reaper_started_ts"] == 0.0
    assert log_path.exists()
    assert "colab stop finished (exit=0)" in log_path.read_text(encoding="utf-8")


def test_colab_manager_tracks_orphan_and_active_gpu_ledger(isolated_env, monkeypatch: pytest.MonkeyPatch):
    colab: ColabManager = isolated_env["colab"]
    cfg = cfg_mod.load_config()
    monkeypatch.setattr(colab, "is_installed", lambda: True)

    async def run_scenario() -> None:
        # 1. Pre-existing remote session detected before any start_session -> orphan_detected=True
        async def fake_run_orphan(_cfg, args, **_kw):
            if args == ["whoami"]:
                return 0, "Email: user@example.com\n"
            if args == ["sessions"]:
                return 0, "Session: ai-cover | Hardware: T4\n"
            return 0, ""

        monkeypatch.setattr(colab, "_run_simple", fake_run_orphan)
        st = await colab.get_account_status(cfg, force=True)
        assert st["session_active"] is True
        assert st["gpu_active"] is True
        assert st["orphan_detected"] is True
        assert reaper_mod.read_gpu_state()["gpu_active"] is True

        # 2. Running stop_session clears both gpu_active and orphan_detected
        async def fake_run_stop(_cfg, args, **_kw):
            assert args == ["stop", "-s", cfg.session_name]
            return 0, "stopped"

        monkeypatch.setattr(colab, "_run_simple", fake_run_stop)
        await colab.stop_session(cfg)
        assert colab.gpu_active is False
        assert colab.orphan_detected is False
        assert reaper_mod.read_gpu_state()["gpu_active"] is False

        # 3. Starting session sets started_in_this_run=True -> live status sees orphan_detected=False
        async def fake_run_start(_cfg, args, **_kw):
            if args[0] == "new":
                return 0, "started"
            if args == ["whoami"]:
                return 0, "Email: user@example.com\n"
            if args == ["sessions"]:
                return 0, "Session: ai-cover | Hardware: T4\n"
            return 0, ""

        monkeypatch.setattr(colab, "_run_simple", fake_run_start)
        await colab.start_session(cfg)
        st2 = await colab.get_account_status(cfg, force=True)
        assert st2["gpu_active"] is True
        assert st2["orphan_detected"] is False
        assert reaper_mod.read_gpu_state()["gpu_active"] is True

        # 4. Live probe seeing session_active=False clears ledger
        async def fake_run_gone(_cfg, args, **_kw):
            if args == ["whoami"]:
                return 0, "Email: user@example.com\n"
            return 0, "No active sessions.\n"

        monkeypatch.setattr(colab, "_run_simple", fake_run_gone)
        st3 = await colab.get_account_status(cfg, force=True)
        assert st3["session_active"] is False
        assert st3["gpu_active"] is False
        assert reaper_mod.read_gpu_state()["gpu_active"] is False

    asyncio.run(run_scenario())


def test_emergency_shutdown_sync_idempotent_and_reaper_dedup(isolated_env, monkeypatch: pytest.MonkeyPatch):
    colab: ColabManager = isolated_env["colab"]
    gdrive: DriveManager = isolated_env["gdrive"]

    kill_calls: list[str] = []
    monkeypatch.setattr(colab, "kill_active_procs_sync", lambda: kill_calls.append("colab") or True)
    monkeypatch.setattr(gdrive, "kill_active_procs_sync", lambda: kill_calls.append("gdrive") or True)

    spawned: list[str] = []

    class FakeProc:
        def __init__(self) -> None:
            self.wait_timeouts: list[Any] = []

        def wait(self, timeout=None):
            self.wait_timeouts.append(timeout)
            return 0

    fake_proc = FakeProc()

    def fake_spawn(session_name: str | None = None):
        spawned.append(session_name or "")
        return fake_proc

    monkeypatch.setattr(srv_mod, "spawn_detached_gpu_reaper", fake_spawn)

    # Active GPU triggers sync kill + detached reaper wait(3.0), second call is idempotent no-op
    colab.gpu_active = True
    srv_mod._emergency_shutdown_sync("ctrl_close")
    srv_mod._emergency_shutdown_sync("lifespan_exit")
    assert kill_calls == ["colab", "gdrive"]
    assert spawned == ["ai-cover"]
    assert fake_proc.wait_timeouts == [3.0]

    # Recent reaper_started_ts (< 35s) skips duplicate spawn even after resetting _shutdown_triggered
    monkeypatch.setattr(srv_mod, "_shutdown_triggered", False)
    reaper_mod.write_gpu_state(gpu_active=True, session_name="ai-cover", reaper_started_ts=time.time())
    srv_mod._emergency_shutdown_sync("repeat")
    assert spawned == ["ai-cover"]

    # No GPU active -> skips spawning reaper completely
    monkeypatch.setattr(srv_mod, "_shutdown_triggered", False)
    colab.gpu_active = False
    reaper_mod.write_gpu_state(gpu_active=False, session_name="ai-cover", clear_reaper=True)
    srv_mod._emergency_shutdown_sync("no_gpu")
    assert spawned == ["ai-cover"]


def test_idle_reaper_and_keepalive_endpoint(isolated_env, monkeypatch: pytest.MonkeyPatch):
    colab: ColabManager = isolated_env["colab"]
    hub: LogHub = isolated_env["hub"]
    stop_calls: list[str] = []

    async def fake_stop_session(cfg: AppConfig, **_kw):
        stop_calls.append(cfg.session_name)
        colab.gpu_active = False
        colab.orphan_detected = False
        return "stopped"

    monkeypatch.setattr(colab, "stop_session", fake_stop_session)

    # 1. Test CSRF guard + POST /api/session/keepalive clears warning & orphan flag
    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        colab.gpu_active = True
        colab.orphan_detected = True
        srv_mod._idle_warning_stage = 1

        r_bad = client.post("/api/session/keepalive")
        assert r_bad.status_code == 403

        r_ok = client.post("/api/session/keepalive", headers=HDRS)
        assert r_ok.status_code == 200
        assert r_ok.json() == {"ok": True}
        assert colab.orphan_detected is False
        assert srv_mod._idle_warning_stage == 0

    # 2. Direct tick tests for active-job locking, 180s warning, idle timeout, and no-client timeout
    async def scenario() -> None:
        colab.gpu_active = True
        # Active job keeps countdown reset at full
        job = hub.create_job("uvr", "running uvr")
        srv_mod._last_activity_ts = 0.0
        srv_mod._no_client_idle_since = 0.0
        await srv_mod._idle_reaper_tick(now=5000.0)
        assert stop_calls == []
        assert srv_mod._last_activity_ts == 5000.0
        assert srv_mod._no_client_idle_since is None
        hub.finish_job(job.id, status="succeeded")

        # Simulate connected SSE client: enter 180s warning window
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        hub._subscribers.add(q)
        try:
            srv_mod._last_activity_ts = 1000.0
            await srv_mod._idle_reaper_tick(now=1000.0 + 13 * 60 + 20)  # remaining = 100s <= 180s
            events = []
            while not q.empty():
                events.append(q.get_nowait())
            assert any(e.get("type") == "gpu_idle_warning" and e["payload"]["remaining_sec"] == 100 for e in events)
            assert stop_calls == []

            # Simulate 15+ minutes idle -> auto stop_session
            await srv_mod._idle_reaper_tick(now=1000.0 + 15 * 60 + 5)
            assert stop_calls == ["ai-cover"]
            assert colab.gpu_active is False
            events2 = []
            while not q.empty():
                events2.append(q.get_nowait())
            assert any(e.get("type") == "gpu_idle_stopped" for e in events2)
        finally:
            hub._subscribers.discard(q)

        # Simulate 0 SSE clients for 5+ minutes -> no_client_timeout auto stops GPU
        stop_calls.clear()
        colab.gpu_active = True
        srv_mod._last_activity_ts = 2000.0
        srv_mod._no_client_idle_since = 2000.0
        await srv_mod._idle_reaper_tick(now=2000.0 + 5 * 60 + 2)
        assert stop_calls == ["ai-cover"]
        assert colab.gpu_active is False

    asyncio.run(scenario())


def test_preview_audio_endpoint_validation_caching_and_range_requests(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    gdrive: DriveManager = isolated_env["gdrive"]
    tmp_up: Path = isolated_env["tmp_up"]

    rclone_calls: list[list[str]] = []
    payload_bytes = b"RIFF" + b"0123456789ABCDEF" * 64

    async def fake_run_rclone(_cfg, extra_args, **kwargs):
        assert kwargs.get("track_as_job") is False
        rclone_calls.append(list(extra_args))
        assert extra_args[0] == "copyto"
        assert "--" in extra_args
        dst_path = Path(extra_args[-1])
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        dst_path.write_bytes(payload_bytes)
        return 0, "", ""

    monkeypatch.setattr(gdrive, "_run_rclone", fake_run_rclone)

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        # 1. Path traversal, unauthorized subdir, and non-audio extension rejected with 400
        for bad_params in [
            {"kind": "dry", "batch_name": "../etc", "rel_path": "song.wav"},
            {"kind": "dry", "batch_name": "ok_batch", "rel_path": "../secret.wav"},
            {"kind": "dry", "batch_name": "ok_batch", "rel_path": "other/song.wav"},
            {"kind": "output", "batch_name": "ok_batch", "rel_path": "女声/song.wav"},
            {"kind": "output", "batch_name": "ok_batch", "rel_path": "model.pth"},
        ]:
            r_bad = client.get("/api/drive/preview-audio", params=bad_params)
            assert r_bad.status_code == 400

        # 2. First dry vocal preview downloads once into .tmp_uploads/preview_cache & supports Range 206
        srv_mod._last_activity_ts = 0.0
        r_full = client.get(
            "/api/drive/preview-audio",
            params={"kind": "dry", "batch_name": " ok_batch", "rel_path": "我的测试_vocal.wav"},
        )
        assert r_full.status_code == 200
        assert r_full.content == payload_bytes
        assert len(rclone_calls) == 1
        assert srv_mod._last_activity_ts > 0.0
        cached_files = list((tmp_up / "preview_cache").glob("*我的测试_vocal.wav"))
        assert len(cached_files) == 1

        # 3. After moving into 女声/, cache key stays identical (zero duplicate download) + HTTP 206 Range works
        r_range = client.get(
            "/api/drive/preview-audio",
            params={"kind": "dry", "batch_name": " ok_batch", "rel_path": "女声/我的测试_vocal.wav"},
            headers={"Range": "bytes=4-19"},
        )
        assert r_range.status_code == 206
        assert r_range.content == payload_bytes[4:20]
        assert len(rclone_calls) == 1  # still cached!

        # 4. Invalidate preview cache removes stale file cleanly (for overwrite=True scenarios)
        gdrive.invalidate_preview_cache(
            kind="dry",
            batch_name=" ok_batch",
            filenames=["女声/我的测试_vocal.wav"],
        )
        assert not cached_files[0].exists()

        # 5. Output preview fetches from output_dir cleanly
        r_out = client.get(
            "/api/drive/preview-audio",
            params={"kind": "output", "batch_name": " ok_batch", "rel_path": "cover.mp3"},
        )
        assert r_out.status_code == 200
        assert len(rclone_calls) == 2
        assert rclone_calls[1][-2] == "gdrive:推理后音频/ ok_batch/cover.mp3"
