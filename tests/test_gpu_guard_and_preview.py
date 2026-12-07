from __future__ import annotations

import asyncio
import json
import os
import subprocess
import time
import urllib.error
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend import config as cfg_mod
from backend import drive_manager as dm_mod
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
    monkeypatch.setattr(srv_mod, "_last_mismatch_log_pair", None)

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
    grouped_moved = False
    payload_bytes = b"RIFF" + b"0123456789ABCDEF" * 64

    async def fake_run_rclone(_cfg, extra_args, **kwargs):
        nonlocal grouped_moved
        if extra_args and extra_args[0] == "moveto":
            grouped_moved = True
            return 0, "", ""
        assert kwargs.get("track_as_job") is False
        rclone_calls.append(list(extra_args))
        assert extra_args[0] == "copyto"
        assert "--" in extra_args
        dst_path = Path(extra_args[-1])
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        dst_path.write_bytes(payload_bytes)
        return 0, "", ""

    async def fake_list_dry(_cfg, batch_name: str, **_kwargs):
        rel = "女声/我的测试_vocal.wav" if grouped_moved else "我的测试_vocal.wav"
        grp = "female" if grouped_moved else "unassigned"
        return {
            "ok": True,
            "batch_name": batch_name,
            "exists": True,
            "files": [
                {
                    "filename": "我的测试_vocal.wav",
                    "size_mb": 1.0,
                    "group": grp,
                    "rel_path": rel,
                }
            ],
        }

    monkeypatch.setattr(gdrive, "_run_rclone", fake_run_rclone)
    monkeypatch.setattr(gdrive, "list_dry_vocals", fake_list_dry)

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

        # 3. Grouping move via apply_gender_grouping renames cached file cleanly (zero duplicate download) + HTTP 206 Range works
        r_grp = client.post(
            "/api/drive/group-gender",
            json={"batch_name": " ok_batch", "assignments": {"我的测试_vocal.wav": "female"}},
            headers=HDRS,
        )
        assert r_grp.status_code == 200
        moved_cached_files = list((tmp_up / "preview_cache").glob("*我的测试_vocal.wav"))
        assert len(moved_cached_files) == 1
        assert moved_cached_files[0] != cached_files[0]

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
        assert not moved_cached_files[0].exists()

        # 5. Output preview fetches from output_dir cleanly
        r_out = client.get(
            "/api/drive/preview-audio",
            params={"kind": "output", "batch_name": " ok_batch", "rel_path": "cover.mp3"},
        )
        assert r_out.status_code == 200
        assert len(rclone_calls) == 2
        assert rclone_calls[1][-2] == "gdrive:推理后音频/ ok_batch/cover.mp3"


def test_rclone_stream_tracker_surfaces_client_id_rate_limit_and_retry_inflation(isolated_env):
    hub: LogHub = isolated_env["hub"]
    gdrive: DriveManager = isolated_env["gdrive"]
    job = hub.create_job("upload", "直传测试")
    progress_events: list[dict[str, Any]] = []
    orig_emit = hub.emit_progress

    def spy_emit(job_id: str | None, *, percent: int | None = None, detail: str = "") -> None:
        progress_events.append({"job_id": job_id, "percent": percent, "detail": detail})
        orig_emit(job_id, percent=percent, detail=detail)

    hub.emit_progress = spy_emit  # type: ignore[method-assign]

    file_size = 43_915_544  # 41.881 MiB
    tracker1 = dm_mod._RcloneStreamTracker(
        hub,
        job_id=job.id,
        progress_range=(0, 50),
        progress_prefix="[1/2] song1.flac ·",
        expected_bytes=file_size,
        client_id_warned_jobs=gdrive._client_id_warned_jobs,
    )
    tracker2 = dm_mod._RcloneStreamTracker(
        hub,
        job_id=job.id,
        progress_range=(50, 100),
        progress_prefix="[2/2] song2.flac ·",
        expected_bytes=file_size,
        client_id_warned_jobs=gdrive._client_id_warned_jobs,
    )

    sample_lines = [
        '2026/12/07 15:43:13 DEBUG : rclone: Version "v1.76.0" starting with parameters ["rclone"]',
        "2026/12/07 15:43:13 DEBUG : fs cache: switching user cache",
        "2026/12/07 15:43:13 NOTICE: gdrive: This remote uses rclone's shared Google Drive client_id, which is being retired.",
        "2026/12/07 15:43:16 DEBUG : pacer: low level retry 1/10 (error googleapi: Error 403: Quota exceeded for quota metric 'Queries'",
        "Details:",
        "[",
        '  {"@type": "type.googleapis.com/google.rpc.ErrorInfo"}',
        "]",
        ", rateLimitExceeded)",
        "2026/12/07 15:43:16 DEBUG : pacer: Rate limited, increasing sleep to 1.072s",
        "2026/12/07 15:43:18 INFO  :    41.881 MiB / 41.881 MiB, 100%, 2.500 MiB/s, ETA 0s",
        "2026/12/07 15:43:19 INFO  :    83.762 MiB / 83.762 MiB, 100%, 1.500 KiB/s, ETA 0s",
        "2026/12/07 15:43:20 INFO  :    99.762 MiB / 125.643 MiB, 79%, 421.506 KiB/s, ETA 1m2s",
        "2026/12/07 15:43:21 INFO  : song1.flac: Copied (new)",
        "2026/12/07 15:43:22 ERROR : song1.flac: simulated fatal tail",
    ]
    for ln in sample_lines:
        tracker1.handle_line(ln)
    # Second file in same job emits shared client_id again -> deduplicated!
    tracker2.handle_line(
        "2026/12/07 15:44:00 NOTICE: gdrive: This remote uses rclone's shared Google Drive client_id, which is being retired."
    )

    msgs = [(x["level"], x["message"]) for x in hub.recent_logs(50)]
    raw_texts = [m for _, m in msgs]
    assert not any("DEBUG :" in m or '"@type"' in m or m.strip() == "Details:" for m in raw_texts)
    assert not any("Copied (new)" in m for m in raw_texts)

    client_id_warns = [m for lvl, m in msgs if lvl == "warn" and "公共共享 Google Drive client_id" in m]
    assert len(client_id_warns) == 1

    rate_warns = [m for lvl, m in msgs if lvl == "warn" and "触发接口限流" in m and "1/10" in m]
    assert len(rate_warns) == 1

    retry_round2_warns = [m for lvl, m in msgs if lvl == "warn" and "第 2 轮重传" in m]
    retry_round3_warns = [m for lvl, m in msgs if lvl == "warn" and "第 3 轮重传" in m]
    assert len(retry_round2_warns) == 1
    assert len(retry_round3_warns) == 1
    assert "本文件实际 41.9 MB" in retry_round3_warns[0]

    assert any(lvl == "error" and "simulated fatal tail" in m for lvl, m in msgs)

    assert len(progress_events) == 3
    assert progress_events[0]["percent"] == 50
    assert "41.881 MiB / 41.881 MiB (100%)" in progress_events[0]["detail"]
    assert "第 2 轮重传 (100%)" in progress_events[1]["detail"]
    assert "第 3 轮重传 (38%)" in progress_events[2]["detail"]
    assert "16.0 / 41.9 MB" in progress_events[2]["detail"]
    assert progress_events[2]["percent"] == 19  # round_pct=38% mapped over (0, 50)


def test_upload_and_download_pass_64m_vv_and_expected_bytes(isolated_env, monkeypatch: pytest.MonkeyPatch):
    gdrive: DriveManager = isolated_env["gdrive"]
    tmp_path: Path = isolated_env["tmp_path"]
    cfg = cfg_mod.load_config()

    sample_file = tmp_path / "track.flac"
    sample_file.write_bytes(b"fLaC" + b"\x00" * 4096)
    calls: list[dict[str, Any]] = []

    async def fake_run_rclone(_cfg, extra_args, **kwargs):
        calls.append({"args": list(extra_args), "kwargs": dict(kwargs)})
        return 0, "", ""

    monkeypatch.setattr(gdrive, "_run_rclone", fake_run_rclone)

    res_up = asyncio.run(
        gdrive.upload_files(
            cfg,
            "batchA",
            [{"local_path": str(sample_file), "original_name": "track.flac"}],
            job_id="job-up-1",
        )
    )
    assert res_up["ok"] is True
    assert len(calls) == 1
    up_args = calls[0]["args"]
    assert "--drive-chunk-size" in up_args
    assert up_args[up_args.index("--drive-chunk-size") + 1] == "64M"
    assert "-vv" in up_args
    assert calls[0]["kwargs"]["expected_bytes"] == sample_file.stat().st_size

    async def fake_list_outputs(_cfg, _batch):
        return {
            "ok": True,
            "batch_name": "batchA",
            "output_dir": "MyDrive/推理后音频/batchA",
            "files": [
                {"filename": "a.wav", "size_bytes": 1024000, "size_mb": 0.98, "full_path": "/a.wav"},
                {"filename": "b.wav", "size_bytes": 2048000, "size_mb": 1.95, "full_path": "/b.wav"},
            ],
        }

    monkeypatch.setattr(gdrive, "list_outputs", fake_list_outputs)
    dest_dir = tmp_path / "dl_out"
    asyncio.run(gdrive.download_outputs(cfg, "batchA", dest_dir, job_id="job-dl-1"))
    assert len(calls) == 2
    dl_args = calls[1]["args"]
    assert "-vv" in dl_args
    assert calls[1]["kwargs"]["expected_bytes"] == 3072000


def test_manual_batch_refresh_and_detail_write_dedup_logs(isolated_env, monkeypatch: pytest.MonkeyPatch):
    gdrive: DriveManager = isolated_env["gdrive"]
    hub: LogHub = isolated_env["hub"]

    seen_args: list[list[str]] = []

    async def fake_run_rclone(_cfg, extra_args, **kwargs):
        seen_args.append(list(extra_args))
        tracker = kwargs.get("stream_tracker")
        if tracker is not None:
            tracker.handle_line(
                "2026/12/07 15:58:00 NOTICE: gdrive: This remote uses rclone's shared Google Drive client_id."
            )
            tracker.handle_line(
                "2026/12/07 15:58:01 DEBUG : pacer: low level retry 1/10 (error googleapi: Error 403: Quota exceeded)"
            )
        if "dirs-only" in extra_args or "--dirs-only" in extra_args:
            return 0, json.dumps([{"Name": "batchOne", "IsDir": True}]), ""
        return 0, json.dumps([{"Name": "song.wav", "Size": 102400, "IsDir": False}]), ""

    monkeypatch.setattr(gdrive, "_run_rclone", fake_run_rclone)

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        # Silent auto-refresh stays quiet without -vv
        r_auto = client.get("/api/drive/batches")
        assert r_auto.status_code == 200
        assert hub.recent_logs(20) == []
        assert all("-vv" not in args for args in seen_args)

        seen_args.clear()
        r_man = client.get("/api/drive/batches", params={"manual": "1"})
        assert r_man.status_code == 200
        assert all("-vv" in args for args in seen_args)

        r_det = client.get("/api/drive/batch-detail", params={"batch_name": "batchOne", "manual": "1"})
        assert r_det.status_code == 200

    msgs = [m["message"] for m in hub.recent_logs(50)]
    assert any("正在刷新 Google Drive 云盘批次列表" in m for m in msgs)
    assert any("云盘批次列表刷新完成：共 1 个批次" in m for m in msgs)
    assert any("正在读取云盘批次「batchOne」详情" in m for m in msgs)
    assert any("批次「batchOne」详情加载完成：原曲 1 首" in m for m in msgs)
    # 3 concurrent lsjson calls in list_batches + batch detail within 60s emit client_id warning only once
    assert sum(1 for m in msgs if "公共共享 Google Drive client_id" in m) == 1
    assert any("触发接口限流" in m for m in msgs)


def test_status_exposes_drive_email_and_detects_account_mismatch(isolated_env, monkeypatch: pytest.MonkeyPatch):
    gdrive: DriveManager = isolated_env["gdrive"]
    colab = isolated_env["colab"]
    hub: LogHub = isolated_env["hub"]

    state_holder = {"drive_email": "drive_user@gmail.com", "colab_email": "colab_user@gmail.com"}

    async def fake_colab_status(_cfg, **_kw):
        return {
            "installed": True,
            "logged_in": True,
            "checking": False,
            "email": state_holder["colab_email"],
            "session_active": False,
            "drive_mounted": False,
        }

    async def fake_drive_status(_cfg, **_kw):
        return {
            "installed": True,
            "connected": True,
            "remote": "gdrive",
            "email": state_holder["drive_email"],
            "free_gb": 12.5,
        }

    monkeypatch.setattr(colab, "get_account_status", fake_colab_status)
    monkeypatch.setattr(gdrive, "get_status", fake_drive_status)

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        r1 = client.get("/api/status")
        assert r1.status_code == 200
        st1 = r1.json()["status"]
        assert st1["gdrive"]["email"] == "drive_user@gmail.com"
        assert st1["email"] == "colab_user@gmail.com"
        assert st1["account_mismatch"] is True

        # Second poll keeps mismatch True without duplicating the log warning
        r2 = client.get("/api/status")
        assert r2.status_code == 200
        mismatch_logs = [x["message"] for x in hub.recent_logs(20) if "账号不一致警告" in x["message"]]
        assert len(mismatch_logs) == 1

        # Matching case-insensitively clears mismatch flag
        state_holder["drive_email"] = "Colab_User@gmail.com"
        r3 = client.get("/api/status")
        assert r3.status_code == 200
        assert r3.json()["status"]["account_mismatch"] is False


def test_drive_manager_get_status_reads_email_from_userinfo(isolated_env, monkeypatch: pytest.MonkeyPatch):
    gdrive: DriveManager = isolated_env["gdrive"]
    tmp_path: Path = isolated_env["tmp_path"]
    rclone_conf = tmp_path / "rclone.conf"
    monkeypatch.setattr(dm_mod, "RCLONE_CONF", rclone_conf)
    cfg = cfg_mod.load_config()
    gdrive._write_remote_token(cfg, json.dumps({"access_token": "tok-abc", "token_type": "Bearer"}))

    async def fake_run_rclone(_cfg, extra_args, **_kw):
        assert extra_args[:2] == ["about", "gdrive:"]
        return 0, json.dumps({"total": 15 * 1024**3, "used": 2 * 1024**3, "free": 13 * 1024**3}), ""

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self) -> bytes:
            return json.dumps({"user": {"emailAddress": "my.drive@gmail.com"}}).encode("utf-8")

    class _FakeOpener:
        def open(self, req, timeout=8.0):
            assert req.headers.get("Authorization") == "Bearer tok-abc"
            return _FakeResp()

    monkeypatch.setattr(gdrive, "is_installed", lambda: True)
    monkeypatch.setattr(gdrive, "_run_rclone", fake_run_rclone)
    monkeypatch.setattr(dm_mod.urllib.request, "build_opener", lambda *_a: _FakeOpener())

    st = asyncio.run(gdrive.get_status(cfg, force=True, fast=False))
    assert st["connected"] is True
    assert st["email"] == "my.drive@gmail.com"
    assert st["free_gb"] == 13.0


def test_concurrent_lsjson_interleaved_debug_and_error_isolation(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    gdrive: DriveManager = isolated_env["gdrive"]
    hub: LogHub = isolated_env["hub"]
    cfg = cfg_mod.load_config()

    tracker_ids: list[int] = []

    async def fake_run_rclone(_cfg, extra_args, **kwargs):
        tracker = kwargs.get("stream_tracker")
        assert tracker is not None
        assert "-vv" in extra_args
        assert tracker.ignore_dir_not_found is True
        tracker_ids.append(id(tracker))
        target = extra_args[1]
        if target.endswith(cfg.folders.music_dir):
            tracker.handle_line(
                "2026/12/07 16:00:00 DEBUG : pacer: low level retry 1/10 (error googleapi: Error 403: Quota exceeded"
            )
            tracker.handle_line("Details:")
            await asyncio.sleep(0)
            tracker.handle_line("[")
            tracker.handle_line('  {"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "rateLimitExceeded"}')
            await asyncio.sleep(0)
            tracker.handle_line("]")
            tracker.handle_line(", rateLimitExceeded)")
            return 0, json.dumps([{"Name": "batchA", "IsDir": True}]), ""
        if target.endswith(cfg.folders.dereverb_dir):
            await asyncio.sleep(0)
            tracker.handle_line(
                "2026/12/07 16:00:00 DEBUG : pacer: low level retry 2/10 (error googleapi: Error 403: rateLimitExceeded)"
            )
            tracker.handle_line("Details:")
            tracker.handle_line('{"leak": "must_never_appear"}')
            await asyncio.sleep(0)
            tracker.handle_line("2026/12/07 16:00:01 ERROR : dereverb: critical access denied")
            return 0, "[]", ""
        await asyncio.sleep(0)
        tracker.handle_line(
            "2026/12/07 16:00:00 DEBUG : pacer: low level retry 3/10 (error googleapi: Error 429: Too Many Requests)"
        )
        tracker.handle_line("2026/12/07 16:00:02 ERROR : output: permission failed")
        return 0, "[]", ""

    monkeypatch.setattr(gdrive, "_run_rclone", fake_run_rclone)
    res = asyncio.run(gdrive.list_batches(cfg, manual=True))
    assert res["ok"] is True
    assert len(set(tracker_ids)) == 3

    logs = hub.recent_logs(100)
    msgs = [e["message"] for e in logs]
    assert not any(
        tok in m
        for m in msgs
        for tok in ("DEBUG :", "Details:", "type.googleapis.com", "must_never_appear", ", rateLimitExceeded)")
    )
    assert any(e["level"] == "error" and "critical access denied" in e["message"] for e in logs)
    assert any(e["level"] == "error" and "permission failed" in e["message"] for e in logs)
    assert sum(1 for m in msgs if "触发接口限流" in m) == 1


def test_lsjson_directory_not_found_suppression_and_config_not_found_error(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    gdrive: DriveManager = isolated_env["gdrive"]
    hub: LogHub = isolated_env["hub"]
    cfg = cfg_mod.load_config()

    async def fake_run_rclone(_cfg, extra_args, **kwargs):
        tracker = kwargs.get("stream_tracker")
        target = extra_args[1]
        if target.startswith(f"gdrive:{cfg.folders.music_dir}/"):
            return 0, json.dumps([{"Name": "song1.flac", "Size": 102400, "IsDir": False}]), ""
        err_lines = [
            "2026/12/07 16:01:00 ERROR : : error listing: directory not found",
            "2026/12/07 16:01:00 NOTICE: Failed to lsjson: directory not found",
        ]
        if tracker is not None:
            for ln in err_lines:
                tracker.handle_line(ln)
        return 1, "", "\n".join(err_lines)

    monkeypatch.setattr(gdrive, "_run_rclone", fake_run_rclone)
    detail = asyncio.run(gdrive.get_batch_detail(cfg, "fresh_batch", manual=True))
    assert detail["ok"] is True
    assert detail["batch"]["music_count"] == 1
    assert detail["batch"]["vocal_count"] == 0
    assert detail["dry_vocals"] == []

    logs = hub.recent_logs(100)
    assert not any(e["level"] == "error" for e in logs)
    assert not any("directory not found" in e["message"].lower() for e in logs)

    # Non-directory "not found" errors (such as missing rclone.conf) must raise RuntimeError
    async def missing_conf_rclone(_cfg, _extra_args, **_kwargs):
        return (
            1,
            "",
            '2026/12/07 16:01:10 NOTICE: Config file "/missing/rclone.conf" not found - using defaults\n'
            '2026/12/07 16:01:10 Failed to lsjson: config file "rclone.conf" not found',
        )

    monkeypatch.setattr(gdrive, "_run_rclone", missing_conf_rclone)
    with pytest.raises(RuntimeError, match="读取云盘目录失败"):
        asyncio.run(gdrive._lsjson(cfg, "music/fresh_batch"))


def test_write_remote_token_clears_all_caches_and_drive_auth_blocks_busy_409(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    gdrive: DriveManager = isolated_env["gdrive"]
    colab: ColabManager = isolated_env["colab"]
    hub: LogHub = isolated_env["hub"]
    tmp_path: Path = isolated_env["tmp_path"]
    tmp_up: Path = isolated_env["tmp_up"]

    monkeypatch.setattr(dm_mod, "RCLONE_CONF", tmp_path / "rclone.conf")
    cfg = cfg_mod.load_config()

    gdrive._models_cache = (time.time(), {"ok": True, "models": [{"name": "old-model"}]})
    gdrive._status_cache = (time.time(), {"connected": True, "email": "old@gmail.com", "remote": "gdrive"})
    cache_file = tmp_up / "preview_cache" / "old_preview.wav"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_bytes(b"RIFF1234")
    gdrive._preview_cache_index[("dry", "b1")] = {cache_file}

    gdrive._write_remote_token(
        cfg,
        json.dumps({"access_token": "new-tok", "refresh_token": "new-rt", "token_type": "Bearer"}),
    )
    assert gdrive._models_cache is None
    assert gdrive._status_cache is None
    assert not cache_file.exists()
    assert gdrive._preview_cache_index == {}

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        job = hub.create_job("upload", "uploading")
        assert client.post("/api/drive/auth", headers=HDRS).status_code == 409
        hub.finish_job(job.id, status="succeeded")

        colab._mount_in_progress = True
        assert client.post("/api/drive/auth", headers=HDRS).status_code == 409
        colab._mount_in_progress = False

        srv_mod._cancel_in_progress = True
        assert client.post("/api/drive/auth", headers=HDRS).status_code == 409
        srv_mod._cancel_in_progress = False

        srv_mod._session_stop_in_progress = True
        assert client.post("/api/drive/auth", headers=HDRS).status_code == 409
        srv_mod._session_stop_in_progress = False


def test_fetch_email_retry_preserved_fallback_short_ttl_and_checking_mismatch_dedup(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    gdrive: DriveManager = isolated_env["gdrive"]
    colab: ColabManager = isolated_env["colab"]
    hub: LogHub = isolated_env["hub"]
    tmp_path: Path = isolated_env["tmp_path"]

    monkeypatch.setattr(dm_mod, "RCLONE_CONF", tmp_path / "rclone.conf")
    cfg = cfg_mod.load_config()
    gdrive._write_remote_token(
        cfg,
        json.dumps({"access_token": "tok-1", "refresh_token": "rt-same", "token_type": "Bearer"}),
    )

    monkeypatch.setattr(gdrive, "is_installed", lambda: True)

    async def fake_about(_cfg, extra_args, **_kw):
        assert extra_args[:2] == ["about", "gdrive:"]
        return 0, json.dumps({"total": 10 * 1024**3, "used": 1024**3, "free": 9 * 1024**3}), ""

    monkeypatch.setattr(gdrive, "_run_rclone", fake_about)

    class _JsonResp:
        def __init__(self, email: str) -> None:
            self._email = email

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def read(self) -> bytes:
            return json.dumps({"user": {"emailAddress": self._email}}).encode("utf-8")

    # 1. First attempt 403 -> retry succeeds
    attempts = 0

    class _RetryThenOkOpener:
        def open(self, _req, timeout=8.0):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise urllib.error.HTTPError("https://www.googleapis.com/drive/v3/about", 403, "Forbidden", None, None)
            return _JsonResp("retry.ok@gmail.com")

    monkeypatch.setattr(dm_mod.urllib.request, "build_opener", lambda *_a: _RetryThenOkOpener())
    st1 = asyncio.run(gdrive.get_status(cfg, force=True, fast=False))
    assert attempts == 2
    assert st1["email"] == "retry.ok@gmail.com"

    # 2. All 3 attempts fail -> same remote & token fingerprint retains cached email
    class _Always403Opener:
        def open(self, _req, timeout=8.0):
            raise urllib.error.HTTPError("https://www.googleapis.com/drive/v3/about", 403, "Forbidden", None, None)

    monkeypatch.setattr(dm_mod.urllib.request, "build_opener", lambda *_a: _Always403Opener())
    st2 = asyncio.run(gdrive.get_status(cfg, force=True, fast=False))
    assert st2["email"] == "retry.ok@gmail.com"

    # 3. Without prior cached email (new token) -> shortens _status_cache TTL (expires within ~30s instead of 300s)
    gdrive._write_remote_token(
        cfg,
        json.dumps({"access_token": "tok-2", "refresh_token": "rt-other", "token_type": "Bearer"}),
    )
    st3 = asyncio.run(gdrive.get_status(cfg, force=True, fast=False))
    assert st3["email"] is None
    assert gdrive._status_cache is not None
    assert 260.0 <= (time.time() - gdrive._status_cache[0]) <= 280.0

    # Advancing 31s expires the short cache and fetches newly available email
    class _OkOpener:
        def open(self, _req, timeout=8.0):
            return _JsonResp("recovered@gmail.com")

    monkeypatch.setattr(dm_mod.urllib.request, "build_opener", lambda *_a: _OkOpener())
    gdrive._status_cache = (gdrive._status_cache[0] - 31.0, gdrive._status_cache[1])
    st4 = asyncio.run(gdrive.get_status(cfg, force=False, fast=False))
    assert st4["email"] == "recovered@gmail.com"

    # 4. Transient checking=True on /api/status must NOT clear _last_mismatch_log_pair
    colab_holder = {"checking": False, "logged_in": True, "email": "colab_other@gmail.com"}

    async def fake_colab_status(_cfg, **_kw):
        return {"installed": True, "session_active": False, "drive_mounted": False, **colab_holder}

    async def fake_drive_status(_cfg, **_kw):
        return {"installed": True, "connected": True, "remote": "gdrive", "email": "drive_one@gmail.com"}

    monkeypatch.setattr(colab, "get_account_status", fake_colab_status)
    monkeypatch.setattr(gdrive, "get_status", fake_drive_status)
    srv_mod._last_mismatch_log_pair = None

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        assert client.get("/api/status").json()["status"]["account_mismatch"] is True
        saved_pair = srv_mod._last_mismatch_log_pair
        assert saved_pair is not None

        colab_holder.update({"checking": True, "logged_in": False, "email": None})
        r_chk = client.get("/api/status").json()["status"]
        assert r_chk["checking"] is True
        assert r_chk["account_mismatch"] is False
        assert srv_mod._last_mismatch_log_pair == saved_pair

        colab_holder.update({"checking": False, "logged_in": True, "email": "colab_other@gmail.com"})
        assert client.get("/api/status").json()["status"]["account_mismatch"] is True
        mismatch_logs = [x["message"] for x in hub.recent_logs(20) if "账号不一致警告" in x["message"]]
        assert len(mismatch_logs) == 1


def test_single_file_mid_round_retry_and_multifile_download_stats(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    hub: LogHub = isolated_env["hub"]
    gdrive: DriveManager = isolated_env["gdrive"]
    tmp_path: Path = isolated_env["tmp_path"]
    progress_events: list[dict[str, Any]] = []
    orig_emit = hub.emit_progress

    def spy_emit(job_id: str | None, *, percent: int | None = None, detail: str = "") -> None:
        progress_events.append({"job_id": job_id, "percent": percent, "detail": detail})
        orig_emit(job_id, percent=percent, detail=detail)

    hub.emit_progress = spy_emit  # type: ignore[method-assign]

    # 1. >64MB single file mid-round failure: 64/200 -> 64/400 -> 164/400 -> 264/400 => 0% -> 50% -> 100%
    job_up = hub.create_job("upload", "big upload")
    expected_200m = 200 * 1024 * 1024
    tracker_up = dm_mod._RcloneStreamTracker(
        hub,
        job_id=job_up.id,
        progress_range=(0, 100),
        progress_prefix="[1/1] big.wav ·",
        expected_bytes=expected_200m,
        client_id_warned_jobs=gdrive._client_id_warned_jobs,
    )
    for ln in [
        "2026/12/07 16:10:00 INFO  :   64.000 MiB / 200.000 MiB, 32%, 10.000 MiB/s, ETA 13s",
        "2026/12/07 16:10:02 INFO  :   64.000 MiB / 400.000 MiB, 16%, 0.000 MiB/s, ETA -",
        "2026/12/07 16:10:04 INFO  :  164.000 MiB / 400.000 MiB, 41%, 10.000 MiB/s, ETA 10s",
        "2026/12/07 16:10:06 INFO  :  264.000 MiB / 400.000 MiB, 66%, 10.000 MiB/s, ETA 0s",
    ]:
        tracker_up.handle_line(ln)
    assert [e["percent"] for e in progress_events] == [32, 0, 50, 100]
    assert "第 2 轮重传 (0%)" in progress_events[1]["detail"]
    assert "第 2 轮重传 (50%)" in progress_events[2]["detail"]
    assert "第 2 轮重传 (100%)" in progress_events[3]["detail"]

    # 2. Multi-file download_outputs passes single_file=False and keeps native progress + download wording
    progress_events.clear()
    job_dl = hub.create_job("download", "multi dl")
    tracker_dl = dm_mod._RcloneStreamTracker(
        hub,
        job_id=job_dl.id,
        progress_range=(0, 100),
        progress_prefix="下载成品 ·",
        expected_bytes=expected_200m,
        client_id_warned_jobs=gdrive._client_id_warned_jobs,
        single_file=False,
    )
    for ln in [
        "2026/12/07 16:11:00 INFO  :   64.000 MiB / 200.000 MiB, 32%, 8.000 MiB/s, ETA 17s",
        "2026/12/07 16:11:02 INFO  :  100.000 MiB / 300.000 MiB, 33%, 8.000 MiB/s, ETA 25s",
        "2026/12/07 16:11:04 INFO  :  200.000 MiB / 300.000 MiB, 67%, 8.000 MiB/s, ETA 12s",
        "2026/12/07 16:11:06 INFO  :  300.000 MiB / 300.000 MiB, 100%, 8.000 MiB/s, ETA 0s",
    ]:
        tracker_dl.handle_line(ln)
    assert [e["percent"] for e in progress_events] == [32, 33, 67, 100]
    dl_warns = [x["message"] for x in hub.recent_logs(50) if x["level"] == "warn" and x.get("job_id") == job_dl.id]
    assert len(dl_warns) == 1
    assert "下载" in dl_warns[0]
    assert "额外上传" not in dl_warns[0] and "本文件" not in dl_warns[0]

    dl_calls: list[dict[str, Any]] = []

    async def fake_list_outputs(_cfg, _batch):
        return {
            "ok": True,
            "batch_name": "b1",
            "output_dir": "MyDrive/推理后音频/b1",
            "files": [{"filename": "out.wav", "size_bytes": 102400, "size_mb": 0.1, "full_path": "/out.wav"}],
        }

    async def fake_run_rclone(_cfg, extra_args, **kwargs):
        dl_calls.append({"args": list(extra_args), "kwargs": dict(kwargs)})
        return 0, "", ""

    monkeypatch.setattr(gdrive, "list_outputs", fake_list_outputs)
    monkeypatch.setattr(gdrive, "_run_rclone", fake_run_rclone)
    asyncio.run(gdrive.download_outputs(cfg_mod.load_config(), "b1", tmp_path / "dl", job_id=job_dl.id))
    assert len(dl_calls) == 1 and dl_calls[0]["kwargs"].get("single_file") is False


def test_stop_session_failure_raises_502_and_idle_reaper_keeps_30s_backoff(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]
    hub: LogHub = isolated_env["hub"]
    cfg = cfg_mod.load_config()
    stop_attempt_results = {"rc": 1, "out": "API Error 500: internal stop failure", "calls": 0}

    async def fake_run_simple(_cfg, args, **_kw):
        assert args[:2] == ["stop", "-s"]
        stop_attempt_results["calls"] += 1
        return stop_attempt_results["rc"], stop_attempt_results["out"]

    monkeypatch.setattr(colab, "_run_simple", fake_run_simple)

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        colab.gpu_active = True
        r_err = client.post("/api/session/stop", headers=HDRS)
        assert r_err.status_code == 502
        assert "停止 Colab 会话失败" in r_err.json()["detail"]
        assert colab.gpu_active is True
        assert srv_mod._session_stop_in_progress is False

    async def scenario() -> None:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        hub._subscribers.add(q)
        try:
            stop_attempt_results["calls"] = 0
            colab.gpu_active = True
            t0 = 1000.0
            srv_mod._last_activity_ts = t0
            srv_mod._no_client_idle_since = None

            # Failure at 15m05s -> must NOT emit gpu_idle_stopped, keeps gpu_active=True
            await srv_mod._idle_reaper_tick(now=t0 + 15 * 60 + 5)
            assert stop_attempt_results["calls"] == 1
            assert colab.gpu_active is True
            events1: list[dict[str, Any]] = []
            while not q.empty():
                events1.append(q.get_nowait())
            assert not any(e.get("type") == "gpu_idle_stopped" for e in events1)

            # +10s later (inside 30s backoff) -> must NOT retry yet
            await srv_mod._idle_reaper_tick(now=t0 + 15 * 60 + 15)
            assert stop_attempt_results["calls"] == 1

            # +31s later (30s backoff elapsed) -> retries and succeeds cleanly
            stop_attempt_results["rc"] = 0
            stop_attempt_results["out"] = "Session stopped"
            await srv_mod._idle_reaper_tick(now=t0 + 15 * 60 + 36)
            assert stop_attempt_results["calls"] == 2
            assert colab.gpu_active is False
            events2: list[dict[str, Any]] = []
            while not q.empty():
                events2.append(q.get_nowait())
            assert any(e.get("type") == "gpu_idle_stopped" for e in events2)
        finally:
            hub._subscribers.discard(q)

    asyncio.run(scenario())


def test_keepalive_acknowledges_orphan_across_status_cache_expiry(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]
    cfg = cfg_mod.load_config()
    monkeypatch.setattr(colab, "is_installed", lambda: True)

    async def fake_run_simple(_cfg, args, **_kw):
        if args == ["whoami"]:
            return 0, "Email: user@example.com\n"
        if args == ["sessions"]:
            return 0, "Session: ai-cover | Hardware: T4\n"
        return 0, ""

    monkeypatch.setattr(colab, "_run_simple", fake_run_simple)
    st1 = asyncio.run(colab.get_account_status(cfg, force=True))
    assert st1["session_active"] is True
    assert st1["orphan_detected"] is True

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        r = client.post("/api/session/keepalive", headers=HDRS)
        assert r.status_code == 200
        assert colab.orphan_detected is False
        assert colab.started_in_this_run is True

    # Simulate 60s status cache expiry and forced re-poll while remote session is still running
    colab._status_cache = None
    st2 = asyncio.run(colab.get_account_status(cfg, force=True))
    assert st2["session_active"] is True
    assert st2["gpu_active"] is True
    assert st2["orphan_detected"] is False


def test_preview_audio_no_store_header_and_disconnect_cancels_fetch(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    gdrive: DriveManager = isolated_env["gdrive"]
    tmp_up: Path = isolated_env["tmp_up"]

    async def fast_rclone(_cfg, extra_args, **_kwargs):
        dst_path = Path(extra_args[-1])
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        dst_path.write_bytes(b"RIFF" + b"A" * 128)
        return 0, "", ""

    monkeypatch.setattr(gdrive, "_run_rclone", fast_rclone)
    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        r_ok = client.get(
            "/api/drive/preview-audio",
            params={"kind": "output", "batch_name": "b1", "rel_path": "song.wav"},
        )
        assert r_ok.status_code == 200
        assert r_ok.headers.get("cache-control") == "no-store"

    # Invalidate cache and verify client disconnect / cancel aborts underlying rclone download & cleans .part_*
    gdrive.invalidate_preview_cache()

    async def scenario() -> None:
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def slow_rclone(_cfg, _extra_args, **_kwargs):
            started.set()
            try:
                await asyncio.sleep(30.0)
                return 0, "", ""
            except asyncio.CancelledError:
                cancelled.set()
                raise

        monkeypatch.setattr(gdrive, "_run_rclone", slow_rclone)

        # Case A: HTTP client closes request (request task CancelledError via ASGI transport)
        transport = httpx.ASGITransport(app=srv_mod.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as aclient:
            req_task = asyncio.create_task(
                aclient.get(
                    "/api/drive/preview-audio",
                    params={"kind": "output", "batch_name": "b1", "rel_path": "slow1.wav"},
                )
            )
            await asyncio.wait_for(started.wait(), timeout=2.0)
            req_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await req_task
            assert cancelled.is_set()

        # Case B: request.is_disconnected() returns True inside watcher -> cancels fetch_task -> 499
        started.clear()
        cancelled.clear()
        disc_flag = {"value": False}

        class _StubRequest:
            async def is_disconnected(self) -> bool:
                return disc_flag["value"]

        call_task = asyncio.create_task(
            srv_mod.preview_audio(
                _StubRequest(),  # type: ignore[arg-type]
                kind="output",
                batch_name="b1",
                rel_path="slow2.wav",
            )
        )
        await asyncio.wait_for(started.wait(), timeout=2.0)
        disc_flag["value"] = True
        with pytest.raises(HTTPException) as exc_info:
            await call_task
        assert exc_info.value.status_code == 499
        assert cancelled.is_set()
        assert not list((tmp_up / "preview_cache").glob(".part_*"))

    asyncio.run(scenario())


def test_auto_stop_failure_does_not_fail_completed_jobs(isolated_env, monkeypatch: pytest.MonkeyPatch):
    colab: ColabManager = isolated_env["colab"]
    gdrive: DriveManager = isolated_env["gdrive"]
    hub: LogHub = isolated_env["hub"]

    async def fake_ensure_ready(*_a, **_kw):
        return None

    async def fake_exec_json_script(_cfg, script_path: Path, *_a, **_kw):
        name = script_path.name
        if "hf_download" in name:
            return {
                "ok": True,
                "saved_files": ["voice.pth"],
                "written_files": [{"rel_path": "voice.pth", "size": 512, "md5": "abc"}],
            }
        return {
            "ok": True,
            "written_files": [{"rel_path": "b1/song.wav", "size": 512, "md5": "def"}],
        }

    async def fake_wait_remote(*_a, **_kw):
        return True

    async def failing_stop(*_a, **_kw):
        raise RuntimeError("stop API 503")

    invalidate_calls: list[str] = []
    orig_invalidate = gdrive.invalidate_cache

    def spy_invalidate() -> None:
        invalidate_calls.append("invalidate")
        orig_invalidate()

    monkeypatch.setattr(colab, "ensure_ready", fake_ensure_ready)
    monkeypatch.setattr(colab, "exec_json_script", fake_exec_json_script)
    monkeypatch.setattr(colab, "stop_session", failing_stop)
    monkeypatch.setattr(gdrive, "is_installed", lambda: True)
    monkeypatch.setattr(gdrive, "_has_remote", lambda _r: True)
    monkeypatch.setattr(gdrive, "wait_for_remote_files", fake_wait_remote)
    monkeypatch.setattr(gdrive, "invalidate_cache", spy_invalidate)

    def wait_done(job_id: str) -> str:
        for _ in range(100):
            st = hub.jobs[job_id].status
            if st != "running":
                return st
            time.sleep(0.02)
        raise AssertionError("job did not finish")

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        r_uvr = client.post("/api/uvr/run", json={"batch_name": "b1", "auto_stop": True}, headers=HDRS)
        assert r_uvr.status_code == 200
        j_uvr = r_uvr.json()["job"]["id"]
        assert wait_done(j_uvr) == "succeeded"

        r_ap = client.post(
            "/api/applio/run",
            json={
                "batch_name": "b1",
                "groups": [{"group": "female", "enabled": True, "pth_path": "m/v.pth"}],
                "auto_stop": True,
            },
            headers=HDRS,
        )
        assert r_ap.status_code == 200
        j_ap = r_ap.json()["job"]["id"]
        assert wait_done(j_ap) == "succeeded"

        invalidate_calls.clear()
        r_hf = client.post(
            "/api/applio/import-hf",
            json={
                "repo_url": "https://huggingface.co/owner/repo",
                "folder_name": "m1",
                "files": ["voice.pth"],
                "auto_stop": True,
            },
            headers=HDRS,
        )
        assert r_hf.status_code == 200
        j_hf = r_hf.json()["job"]["id"]
        assert wait_done(j_hf) == "succeeded"
        assert len(invalidate_calls) == 2

    logs = hub.recent_logs(200)
    for jid in (j_uvr, j_ap, j_hf):
        assert any(
            e.get("job_id") == jid
            and e.get("level") == "warn"
            and "自动释放 Colab GPU 失败" in e.get("message", "")
            for e in logs
        )


def test_stop_session_timeout_504_idle_reaper_backoff_no_spam_and_orphan_guards(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]
    hub: LogHub = isolated_env["hub"]

    async def timeout_run_simple(*_a, **_kw):
        raise TimeoutError("命令超时: colab stop -s ai-cover")

    monkeypatch.setattr(colab, "_run_simple", timeout_run_simple)
    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        r_timeout = client.post("/api/session/stop", headers=HDRS)
        assert r_timeout.status_code == 504
        assert "命令超时" in r_timeout.json()["detail"]

    # gpu_reaper must NOT confuse generic "stopped" with already_gone when exit != 0
    monkeypatch.setattr(ColabManager, "_resolve_colab_bin", lambda _self: "colab")
    monkeypatch.setattr(
        reaper_mod.subprocess,
        "run",
        lambda *_a, **_kw: subprocess.CompletedProcess(
            args=["colab", "stop"], returncode=1, stdout=b"Error: operation stopped by proxy\n"
        ),
    )
    reaper_mod.write_gpu_state(gpu_active=True, session_name="ai-cover")
    rc = reaper_mod.run_reaper("ai-cover")
    assert rc == 1
    assert reaper_mod.read_gpu_state()["gpu_active"] is True

    # acknowledge_orphan & logout state consistency
    colab.gpu_active = False
    colab.orphan_detected = False
    colab.started_in_this_run = False
    colab.acknowledge_orphan()
    assert colab.started_in_this_run is False

    colab.gpu_active = True
    colab.orphan_detected = True
    colab.acknowledge_orphan()
    assert colab.started_in_this_run is True
    assert colab.orphan_detected is False

    async def ok_run_simple(*_a, **_kw):
        return 0, "logged out"

    monkeypatch.setattr(colab, "_run_simple", ok_run_simple)
    asyncio.run(colab.logout(cfg_mod.load_config()))
    assert colab.started_in_this_run is False
    assert colab.orphan_detected is False

    # _idle_reaper_tick backoff calculated after stop completes + no stage 1/2 warning spam during backoff
    class _FakeClock:
        def __init__(self, initial: float) -> None:
            self.now_m = initial

        def monotonic(self) -> float:
            return self.now_m

        def time(self) -> float:
            return time.time()

    fake_clock = _FakeClock(1000.0)
    monkeypatch.setattr(srv_mod, "time", fake_clock)

    stop_calls = 0

    async def slow_failing_stop(*_a, **_kw):
        nonlocal stop_calls
        stop_calls += 1
        fake_clock.now_m += 25.0  # stop itself takes 25s before failing!
        raise RuntimeError("slow stop failure")

    monkeypatch.setattr(colab, "stop_session", slow_failing_stop)

    async def scenario() -> None:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        hub._subscribers.add(q)
        try:
            colab.gpu_active = True
            srv_mod._last_activity_ts = 1000.0
            srv_mod._no_client_idle_since = None
            srv_mod._idle_warning_stage = 0

            # Enter timeout window (905s idle) -> calls slow_failing_stop (+25s => fake_clock=1930.0)
            fake_clock.now_m = 1000.0 + 15 * 60 + 5
            await srv_mod._idle_reaper_tick()
            assert stop_calls == 1
            assert srv_mod._idle_warning_stage == 2

            logs_before_backoff = len(hub.recent_logs(200))
            # +15s and +29s AFTER failure completed -> still within 30s backoff, NO retry, NO warning spam
            fake_clock.now_m = 1930.0 + 15.0
            await srv_mod._idle_reaper_tick()
            assert stop_calls == 1
            fake_clock.now_m = 1930.0 + 29.0
            await srv_mod._idle_reaper_tick()
            assert stop_calls == 1
            assert len(hub.recent_logs(200)) == logs_before_backoff

            # +30.5s AFTER failure completed -> retries
            fake_clock.now_m = 1930.0 + 30.5
            await srv_mod._idle_reaper_tick()
            assert stop_calls == 2
        finally:
            hub._subscribers.discard(q)

    asyncio.run(scenario())


def test_get_status_inflight_probe_vs_write_remote_token_race(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    gdrive: DriveManager = isolated_env["gdrive"]
    tmp_path: Path = isolated_env["tmp_path"]
    monkeypatch.setattr(dm_mod, "RCLONE_CONF", tmp_path / "rclone.conf")
    monkeypatch.setattr(gdrive, "is_installed", lambda: True)
    cfg = cfg_mod.load_config()

    gdrive._write_remote_token(
        cfg, json.dumps({"access_token": "tok-a", "refresh_token": "rt-a", "token_type": "Bearer"})
    )
    fp_a = gdrive._read_remote_token_fingerprint("gdrive")

    async def fake_about(_cfg, extra_args, **_kw):
        assert extra_args[:2] == ["about", "gdrive:"]
        return 0, json.dumps({"total": 10 * 1024**3, "used": 1024**3, "free": 9 * 1024**3}), ""

    monkeypatch.setattr(gdrive, "_run_rclone", fake_about)

    async def scenario() -> None:
        entered_a = asyncio.Event()
        release_a = asyncio.Event()
        calls = 0

        async def fake_email(_cfg) -> str | None:
            nonlocal calls
            calls += 1
            if calls == 1:
                entered_a.set()
                await release_a.wait()
                return "accountA@gmail.com"
            return "accountB@gmail.com"

        monkeypatch.setattr(gdrive, "_fetch_drive_user_email", fake_email)

        task_a = asyncio.create_task(gdrive.get_status(cfg, force=True, fast=False))
        await asyncio.wait_for(entered_a.wait(), timeout=2.0)

        # Switch to account B while A's probe is still in-flight
        gdrive._write_remote_token(
            cfg, json.dumps({"access_token": "tok-b", "refresh_token": "rt-b", "token_type": "Bearer"})
        )
        fp_b = gdrive._read_remote_token_fingerprint("gdrive")
        assert fp_b and fp_b != fp_a

        release_a.set()
        st_a = await task_a
        assert not (st_a.get("email") == "accountA@gmail.com" and st_a.get("token_fp") == fp_b[:16])
        assert st_a["email"] == "accountB@gmail.com"
        assert st_a["token_fp"] == fp_b[:16]

        # Cache must NOT be polluted by account A
        if gdrive._status_cache is not None:
            assert gdrive._status_cache[1].get("email") != "accountA@gmail.com"
        assert gdrive._status_token_fp != fp_a

        st_b = await gdrive.get_status(cfg, force=False, fast=False)
        assert st_b["email"] == "accountB@gmail.com"
        assert st_b["token_fp"] == fp_b[:16]

        # Secondary conflict on _attempt == 1: must NOT write stale cache and must keep B's snapshot fp/epoch
        entered_second = asyncio.Event()
        release_second = asyncio.Event()
        seq2 = 0

        async def racing_email2(_cfg) -> str | None:
            nonlocal seq2
            seq2 += 1
            if seq2 == 1:
                gdrive._write_remote_token(
                    cfg, json.dumps({"access_token": "tok-c1", "refresh_token": "rt-c1", "token_type": "Bearer"})
                )
                return "accountA_stale@gmail.com"
            entered_second.set()
            await release_second.wait()
            return "accountC1@gmail.com"

        monkeypatch.setattr(gdrive, "_fetch_drive_user_email", racing_email2)
        gdrive.invalidate_cache()
        gdrive._write_remote_token(
            cfg, json.dumps({"access_token": "tok-c0", "refresh_token": "rt-c0", "token_type": "Bearer"})
        )
        task_double = asyncio.create_task(gdrive.get_status(cfg, force=True, fast=False))
        await asyncio.wait_for(entered_second.wait(), timeout=2.0)
        fp_c1 = gdrive._read_remote_token_fingerprint("gdrive")
        ep_c1 = gdrive._auth_epoch

        # Switch to tok-c2 during second attempt while C1 email probe is still in-flight
        gdrive._write_remote_token(
            cfg, json.dumps({"access_token": "tok-c2", "refresh_token": "rt-c2", "token_type": "Bearer"})
        )
        fp_c2 = gdrive._read_remote_token_fingerprint("gdrive")
        ep_c2 = gdrive._auth_epoch
        assert fp_c2 != fp_c1 and ep_c2 > ep_c1

        release_second.set()
        st_double = await task_double
        assert st_double["email"] == "accountC1@gmail.com"
        assert st_double["token_fp"] == fp_c1[:16]
        assert st_double["auth_epoch"] == ep_c1
        assert st_double["token_fp"] != fp_c2[:16]
        assert st_double["auth_epoch"] != ep_c2
        assert gdrive._status_cache is None

    asyncio.run(scenario())


def test_get_status_token_fp_auth_epoch_and_mismatch_dedup_on_none_email(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    gdrive: DriveManager = isolated_env["gdrive"]
    colab: ColabManager = isolated_env["colab"]
    hub: LogHub = isolated_env["hub"]
    tmp_path: Path = isolated_env["tmp_path"]

    rclone_conf = tmp_path / "rclone.conf"
    monkeypatch.setattr(dm_mod, "RCLONE_CONF", rclone_conf)
    monkeypatch.setattr(gdrive, "is_installed", lambda: True)
    cfg = cfg_mod.load_config()

    # Corrupt rclone.conf -> _read_remote_token_fingerprint returns "" (never sha256(remote))
    rclone_conf.write_text("[broken", encoding="utf-8")
    assert gdrive._read_remote_token_fingerprint("gdrive") == ""
    rclone_conf.unlink()

    async def fake_about(_cfg, _args, **_kw):
        return 0, json.dumps({"total": 10 * 1024**3, "used": 1024**3, "free": 9 * 1024**3}), ""

    async def no_email(_cfg):
        return None

    monkeypatch.setattr(gdrive, "_run_rclone", fake_about)
    monkeypatch.setattr(gdrive, "_fetch_drive_user_email", no_email)

    gdrive._write_remote_token(cfg, json.dumps({"access_token": "ta", "refresh_token": "rta"}))
    st1 = asyncio.run(gdrive.get_status(cfg, force=True, fast=False))
    assert st1["email"] is None
    assert len(st1["token_fp"]) == 16
    ep1 = st1["auth_epoch"]

    gdrive._write_remote_token(cfg, json.dumps({"access_token": "tb", "refresh_token": "rtb"}))
    st2 = asyncio.run(gdrive.get_status(cfg, force=True, fast=False))
    assert st2["token_fp"] != st1["token_fp"]
    assert st2["auth_epoch"] > ep1

    # Config folders change bumps auth_epoch even without touching token
    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        new_cfg = cfg_mod.load_config().model_dump()
        new_cfg["folders"]["music_dir"] = "music_v2"
        r_cfg = client.put("/api/config", json=new_cfg, headers=HDRS)
        assert r_cfg.status_code == 200
        assert gdrive._auth_epoch > st2["auth_epoch"]

    # Transient drive_email=None in server /api/status must NOT clear _last_mismatch_log_pair
    drive_holder = {"email": "d_one@gmail.com"}

    async def fake_colab_st(_cfg, **_kw):
        return {
            "installed": True,
            "logged_in": True,
            "checking": False,
            "email": "c_other@gmail.com",
            "session_active": False,
            "drive_mounted": False,
        }

    async def fake_drive_st(_cfg, **_kw):
        return {"installed": True, "connected": True, "remote": "gdrive", **drive_holder}

    monkeypatch.setattr(colab, "get_account_status", fake_colab_st)
    monkeypatch.setattr(gdrive, "get_status", fake_drive_st)
    srv_mod._last_mismatch_log_pair = None

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        assert client.get("/api/status").json()["status"]["account_mismatch"] is True
        saved_pair = srv_mod._last_mismatch_log_pair
        assert saved_pair is not None

        drive_holder["email"] = None
        r_none = client.get("/api/status").json()["status"]
        assert r_none["account_mismatch"] is False
        assert srv_mod._last_mismatch_log_pair == saved_pair

        drive_holder["email"] = "d_one@gmail.com"
        assert client.get("/api/status").json()["status"]["account_mismatch"] is True
        mismatch_logs = [x["message"] for x in hub.recent_logs(50) if "账号不一致警告" in x["message"]]
        assert len(mismatch_logs) == 1


def test_pending_auth_blocks_new_jobs_with_409(isolated_env, monkeypatch: pytest.MonkeyPatch):
    gdrive: DriveManager = isolated_env["gdrive"]
    colab: ColabManager = isolated_env["colab"]

    class _PendingAuthProc:
        def __init__(self) -> None:
            self.pid = 42424
            self.returncode: int | None = None
            self._killed = asyncio.Event()
            self.stdout = self

        async def readline(self) -> bytes:
            if not getattr(self, "_sent_url", False):
                self._sent_url = True
                return b"If your browser doesn't open automatically go to http://127.0.0.1:53682/auth?state=s1\n"
            await self._killed.wait()
            return b""

        def terminate(self) -> None:
            self.returncode = -15
            self._killed.set()

        def kill(self) -> None:
            self.returncode = -9
            self._killed.set()

        async def wait(self) -> int:
            await self._killed.wait()
            return self.returncode or 0

    proc = _PendingAuthProc()
    monkeypatch.setattr(gdrive, "_resolve_rclone", lambda: "rclone")

    async def fake_spawn(*_a, **_kw):
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)

    async def fake_stop_session(_cfg, stop_all: bool = False) -> str:
        colab.gpu_active = False
        return "会话已停止。"

    monkeypatch.setattr(colab, "stop_session", fake_stop_session)

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        r_auth = client.post("/api/drive/auth", headers=HDRS)
        assert r_auth.status_code == 200
        assert gdrive.pending_auth is not None
        assert proc in gdrive._live_procs

        # Manual GPU stop MUST succeed even while pending_auth is active, unless mount is in progress
        colab.gpu_active = True
        r_stop = client.post("/api/session/stop", headers=HDRS)
        assert r_stop.status_code == 200
        assert colab.gpu_active is False

        colab._mount_in_progress = True
        r_stop_mount = client.post("/api/session/stop", headers=HDRS)
        assert r_stop_mount.status_code == 409
        colab._mount_in_progress = False

        r_up = client.post(
            "/api/drive/upload",
            data={"batch_name": "b1"},
            files=[("files", ("song.wav", b"RIFF0000", "audio/wav"))],
            headers=HDRS,
        )
        assert r_up.status_code == 409
        assert "授权" in r_up.json()["detail"]

        r_uvr = client.post("/api/uvr/run", json={"batch_name": "b1"}, headers=HDRS)
        assert r_uvr.status_code == 409

        r_ap = client.post(
            "/api/applio/run",
            json={"batch_name": "b1", "groups": [{"group": "female", "enabled": True, "pth_path": "m/a.pth"}]},
            headers=HDRS,
        )
        assert r_ap.status_code == 409

        r_cancel = client.post("/api/auth/cancel", headers=HDRS)
        assert r_cancel.status_code == 200
        assert gdrive.pending_auth is None


def test_preview_cache_windows_lock_epoch_isolation_inflight_invalidation_and_overwrite_finally(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    gdrive: DriveManager = isolated_env["gdrive"]
    colab: ColabManager = isolated_env["colab"]
    hub: LogHub = isolated_env["hub"]
    tmp_up: Path = isolated_env["tmp_up"]
    cfg = cfg_mod.load_config()

    # 1. Windows PermissionError on unlink must still isolate zombie file via incremented epoch
    payload = {"bytes": b"RIFF" + b"V1" * 16}
    rclone_calls: list[list[str]] = []

    async def fake_rclone(_cfg, extra_args, **_kw):
        rclone_calls.append(list(extra_args))
        dst = Path(extra_args[-1])
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(payload["bytes"])
        return 0, "", ""

    monkeypatch.setattr(gdrive, "_run_rclone", fake_rclone)
    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        r1 = client.get(
            "/api/drive/preview-audio",
            params={"kind": "dry", "batch_name": "b1", "rel_path": "song.wav"},
        )
        assert r1.status_code == 200
        assert r1.content == payload["bytes"]

        orig_unlink = Path.unlink

        def locked_unlink(self_path: Path, missing_ok: bool = False):
            if self_path.name.endswith("song.wav") and not self_path.name.startswith(".part_"):
                raise PermissionError("WinError 32: file in use")
            return orig_unlink(self_path, missing_ok=missing_ok)

        monkeypatch.setattr(Path, "unlink", locked_unlink)
        gdrive.invalidate_preview_cache(kind="dry", batch_name="b1")
        monkeypatch.setattr(Path, "unlink", orig_unlink)

        payload["bytes"] = b"RIFF" + b"V2" * 16
        r2 = client.get(
            "/api/drive/preview-audio",
            params={"kind": "dry", "batch_name": "b1", "rel_path": "song.wav"},
        )
        assert r2.status_code == 200
        assert r2.content == b"RIFF" + b"V2" * 16
        assert len(rclone_calls) == 2

    # 2. In-flight download invalidated mid-flight must NOT overwrite new-epoch cache
    async def race_scenario() -> None:
        entered_dl1 = asyncio.Event()
        release_dl1 = asyncio.Event()
        dl_seq = 0

        async def racing_rclone(_cfg, extra_args, **_kw):
            nonlocal dl_seq
            dl_seq += 1
            my_seq = dl_seq
            dst = Path(extra_args[-1])
            dst.parent.mkdir(parents=True, exist_ok=True)
            if my_seq == 1:
                dst.write_bytes(b"RIFF_STALE_V1")
                entered_dl1.set()
                await release_dl1.wait()
            else:
                dst.write_bytes(b"RIFF_FRESH_V2")
            return 0, "", ""

        monkeypatch.setattr(gdrive, "_run_rclone", racing_rclone)
        gdrive.invalidate_preview_cache()

        task1 = asyncio.create_task(gdrive.fetch_preview_audio(cfg, "output", "b_race", "out.wav"))
        await asyncio.wait_for(entered_dl1.wait(), timeout=2.0)

        gdrive.invalidate_preview_cache(kind="output", batch_name="b_race")
        path2 = await gdrive.fetch_preview_audio(cfg, "output", "b_race", "out.wav")
        assert path2.read_bytes() == b"RIFF_FRESH_V2"

        release_dl1.set()
        path1 = await task1
        assert path2.read_bytes() == b"RIFF_FRESH_V2"
        assert path1.read_bytes() == b"RIFF_FRESH_V2"

    asyncio.run(race_scenario())

    # 3. overwrite=True UVR & Applio failure still invalidates preview cache via finally
    async def fail_script(*_a, **_kw):
        raise RuntimeError("mid-run crash")

    async def noop_ready(*_a, **_kw):
        return None

    monkeypatch.setattr(colab, "ensure_ready", noop_ready)
    monkeypatch.setattr(colab, "exec_json_script", fail_script)

    def wait_job(jid: str) -> str:
        for _ in range(100):
            st = hub.jobs[jid].status
            if st != "running":
                return st
            time.sleep(0.02)
        raise AssertionError("job did not finish")

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        for kind_key, ep, payload_json in [
            ("dry", "/api/uvr/run", {"batch_name": "b_ov", "overwrite": True}),
            (
                "output",
                "/api/applio/run",
                {
                    "batch_name": "b_ov",
                    "overwrite": True,
                    "groups": [{"group": "female", "enabled": True, "pth_path": "m/x.pth"}],
                },
            ),
        ]:
            cached_f = gdrive._preview_cache_path(kind_key, "b_ov", "track.wav")
            cached_f.parent.mkdir(parents=True, exist_ok=True)
            cached_f.write_bytes(b"RIFF_OLD")
            gdrive._preview_cache_index[(kind_key, "b_ov")] = {cached_f}

            r_job = client.post(ep, json=payload_json, headers=HDRS)
            assert r_job.status_code == 200
            assert wait_job(r_job.json()["job"]["id"]) == "failed"
            assert not cached_f.exists()

    # 4. apply_gender_grouping invalidates dry cache if duplicate filenames exist across groups
    cached_dup = gdrive._preview_cache_path("dry", "b_dup", "same.wav")
    cached_dup.parent.mkdir(parents=True, exist_ok=True)
    cached_dup.write_bytes(b"RIFF_DUP")
    gdrive._preview_cache_index[("dry", "b_dup")] = {cached_dup}

    async def fake_list_dry(_cfg, batch_name, **_kw):
        return {
            "ok": True,
            "batch_name": batch_name,
            "exists": True,
            "files": [
                {"filename": "same.wav", "size_mb": 1.0, "group": "female", "rel_path": "女声/same.wav"},
                {"filename": "same.wav", "size_mb": 1.0, "group": "male", "rel_path": "男声/same.wav"},
            ],
        }

    monkeypatch.setattr(gdrive, "list_dry_vocals", fake_list_dry)
    asyncio.run(gdrive.apply_gender_grouping(cfg, "b_dup", {}))
    assert not cached_dup.exists()


def test_vv_critical_failed_to_kept_and_error_summary_drops_debug_tail(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    hub: LogHub = isolated_env["hub"]
    gdrive: DriveManager = isolated_env["gdrive"]
    job = hub.create_job("upload", "critical-test")
    tracker = dm_mod._RcloneStreamTracker(
        hub,
        job_id=job.id,
        progress_range=(0, 100),
        progress_prefix="[1/1] a.wav ·",
        expected_bytes=1024,
        client_id_warned_jobs=gdrive._client_id_warned_jobs,
    )
    long_params = "finishing with parameters " + ("[\"rclone\",\"copyto\"] " * 30)
    assert len(long_params) > 400
    lines = [
        "2026/12/07 16:20:00 DEBUG : pacer: low level retry 1/10 (error googleapi: Error 403: rateLimitExceeded)",
        "Details:",
        "[",
        '  {"@type": "type.googleapis.com/google.rpc.ErrorInfo"}',
        "]",
        "2026/12/07 16:20:01 CRITICAL: Failed to copyto: Error 401: Invalid Credentials",
        "2026/12/07 16:20:02 DEBUG : trailing block starts",
        "continuation line",
        "2026/12/07 16:20:03 Failed to copyto: Error 403: Quota",
        f"2026/12/07 16:20:04 DEBUG : rclone: Version \"v1.76.0\" {long_params}",
    ]
    for ln in lines:
        tracker.handle_line(ln)

    logs = [e for e in hub.recent_logs(100) if e.get("job_id") == job.id]
    assert any(e["level"] == "error" and "Error 401: Invalid Credentials" in e["message"] for e in logs)
    assert any(e["level"] == "error" and "Failed to copyto: Error 403" in e["message"] for e in logs)
    assert not any("Details:" in e["message"] or "finishing with parameters" in e["message"] for e in logs)

    summary = dm_mod._summarize_rclone_error("\n".join(lines), limit=400)
    assert "Error 401: Invalid Credentials" in summary
    assert "finishing with parameters" not in summary

    # Bounded stderr buffer in _exec_rclone keeps early CRITICAL line across 600 trailing DEBUG lines
    class _StreamReader:
        def __init__(self, items: list[bytes]) -> None:
            self._items = list(items)
            self._idx = 0

        async def read(self, _n: int = -1) -> bytes:
            return b""

        async def readline(self) -> bytes:
            if self._idx >= len(self._items):
                return b""
            val = self._items[self._idx]
            self._idx += 1
            return val

    class _VerboseProc:
        def __init__(self, stderr_lines: list[bytes]) -> None:
            self.pid = 51515
            self.returncode = 1
            self.stdout = _StreamReader([])
            self.stderr = _StreamReader(stderr_lines)

        async def wait(self) -> int:
            return 1

    verbose_stderr = (
        [b"2026/12/07 16:20:01 CRITICAL: Failed to copyto: Error 401: Invalid Credentials\n"]
        + [f"2026/12/07 16:20:02 DEBUG : noisy line {i}\n".encode("utf-8") for i in range(600)]
    )
    monkeypatch.setattr(gdrive, "_resolve_rclone", lambda: "rclone")

    async def spawn_verbose(*_a, **_kw):
        return _VerboseProc(verbose_stderr)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn_verbose)
    rc, _out, err_captured = asyncio.run(
        gdrive._exec_rclone(cfg_mod.load_config(), ["copyto", "a", "b"], stream_stderr=True)
    )
    assert rc == 1
    assert "Error 401: Invalid Credentials" in err_captured
    assert len(err_captured.splitlines()) <= 405
    with pytest.raises(RuntimeError, match="Error 401"):
        asyncio.run(gdrive._lsjson(cfg_mod.load_config(), "music/b1"))

    # Truncating maxlen=400 inside a multiline DEBUG JSON block must drop headless @type fragments
    truncated_debug_stderr = [
        b"2026/12/07 16:25:00 CRITICAL: Failed to copyto: Error 401: Auth expired\n",
        b"2026/12/07 16:25:01 DEBUG : pacer: low level retry 1/10\n",
        b"Details:\n",
        b"[\n",
    ]
    truncated_debug_stderr.extend(
        f'  {{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "seq": {i}}},\n'.encode("utf-8")
        for i in range(444)
    )
    truncated_debug_stderr.extend(
        [
            b"]\n",
            b"2026/12/07 16:25:09 DEBUG : pacer: Rate limited, increasing sleep\n",
        ]
    )

    async def spawn_trunc(*_a, **_kw):
        return _VerboseProc(truncated_debug_stderr)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn_trunc)
    rc_t, _out_t, err_t = asyncio.run(
        gdrive._exec_rclone(cfg_mod.load_config(), ["copyto", "a", "b"], stream_stderr=True)
    )
    assert rc_t == 1
    summary_t = dm_mod._summarize_rclone_error(err_t, limit=400)
    assert "Error 401" in summary_t
    assert "@type" not in summary_t


def test_multifile_download_rate_limit_throttle_and_object_not_found_silence(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    hub: LogHub = isolated_env["hub"]
    gdrive: DriveManager = isolated_env["gdrive"]
    cfg = cfg_mod.load_config()

    # 1. single_file=False throttles interleaved low-level retries within 10s window & uses download wording
    job_dl = hub.create_job("download", "multi-dl")
    tracker_dl = dm_mod._RcloneStreamTracker(
        hub,
        job_id=job_dl.id,
        progress_range=(0, 100),
        progress_prefix="下载成品 ·",
        expected_bytes=10 * 1024 * 1024,
        client_id_warned_jobs=gdrive._client_id_warned_jobs,
        single_file=False,
    )
    for tag in ("1/10", "2/10", "1/10", "3/10"):
        tracker_dl.handle_line(
            f"2026/12/07 16:30:00 DEBUG : pacer: low level retry {tag} (error googleapi: Error 403: rateLimitExceeded)"
        )
    dl_warns = [
        e["message"]
        for e in hub.recent_logs(50)
        if e.get("job_id") == job_dl.id and e.get("level") == "warn" and "触发接口限流" in e["message"]
    ]
    assert len(dl_warns) == 1
    assert "下载" in dl_warns[0]

    # 2. ignore_dir_not_found=True suppresses "error listing: object not found" & returns []
    async def fake_obj_not_found(_cfg, _args, **kwargs):
        tr = kwargs.get("stream_tracker")
        lines = [
            "2026/12/07 16:31:00 ERROR : : error listing: object not found",
            "2026/12/07 16:31:00 Failed to lsjson: object not found",
        ]
        if tr is not None:
            for ln in lines:
                tr.handle_line(ln)
        return 1, "", "\n".join(lines)

    monkeypatch.setattr(gdrive, "_run_rclone", fake_obj_not_found)
    tracker_ls = gdrive._make_anon_tracker(ignore_dir_not_found=True)
    res_ls = asyncio.run(gdrive._lsjson(cfg, "De-reverb/missing", stream_tracker=tracker_ls))
    assert res_ls == []
    assert not any(e["level"] == "error" for e in hub.recent_logs(100))

    # Remote config missing must NOT be swallowed by Failed to lsjson branch
    async def fake_remote_not_found(_cfg, _args, **_kwargs):
        return (
            1,
            "",
            '2026/12/07 16:31:10 Failed to lsjson: remote "gdrive" not found',
        )

    monkeypatch.setattr(gdrive, "_run_rclone", fake_remote_not_found)
    with pytest.raises(RuntimeError, match="reading|读取云盘目录失败"):
        asyncio.run(gdrive._lsjson(cfg, "music/b1"))

    # 3. list_batches cancels sibling in-flight _lsjson tasks when one fails
    async def cancel_scenario() -> None:
        sibling_cancelled = False

        async def racing_lsjson(_cfg, subpath, **_kw):
            nonlocal sibling_cancelled
            if subpath == cfg.folders.music_dir:
                await asyncio.sleep(0.01)
                raise RuntimeError("fatal lsjson fail")
            try:
                await asyncio.sleep(30.0)
                return []
            except asyncio.CancelledError:
                sibling_cancelled = True
                raise

        monkeypatch.setattr(gdrive, "_lsjson", racing_lsjson)
        with pytest.raises(RuntimeError, match="fatal lsjson fail"):
            await gdrive.list_batches(cfg, manual=True)
        assert sibling_cancelled is True

    asyncio.run(cancel_scenario())


def test_colab_auth_login_startup_blocks_jobs_409_and_serializes_concurrent_procs(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]

    class _FakeStdin:
        def write(self, _data: bytes) -> None:
            return None

        async def drain(self) -> None:
            return None

    class _WhoamiStream:
        def __init__(
            self,
            *,
            emit_url: str | None,
            started_ev: asyncio.Event,
            killed_ev: asyncio.Event,
        ) -> None:
            self._emit_url = emit_url
            self._started_ev = started_ev
            self._killed_ev = killed_ev
            self._step = 0

        async def read(self, _n: int = 8192) -> bytes:
            self._started_ev.set()
            if self._step == 0:
                self._step = 1
                if self._emit_url:
                    return f"Go to: {self._emit_url}\n".encode("utf-8")
                return b"Launching interactive browser auth...\n"
            await self._killed_ev.wait()
            return b""

    class _FakeWhoamiProc:
        def __init__(self, pid: int, emit_url: str | None) -> None:
            self.pid = pid
            self.returncode: int | None = None
            self.started_ev = asyncio.Event()
            self._killed_ev = asyncio.Event()
            self.stdin = _FakeStdin()
            self.stdout = _WhoamiStream(
                emit_url=emit_url,
                started_ev=self.started_ev,
                killed_ev=self._killed_ev,
            )

        def terminate(self) -> None:
            self.returncode = -15
            self._killed_ev.set()

        def kill(self) -> None:
            self.returncode = -9
            self._killed_ev.set()

        async def wait(self) -> int:
            await self._killed_ev.wait()
            return self.returncode if self.returncode is not None else -9

    monkeypatch.setattr(colab, "_resolve_colab_bin", lambda: "colab")
    monkeypatch.setattr(
        pu_mod.subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(args=cmd, returncode=1),
    )

    procs: list[_FakeWhoamiProc] = []
    spawn_gate = asyncio.Event()
    spawn_entered = asyncio.Event()
    proc1_created = asyncio.Event()

    async def fake_spawn(*_a, **_kw):
        idx = len(procs) + 1
        if idx == 1:
            spawn_entered.set()
            await spawn_gate.wait()
            proc = _FakeWhoamiProc(61001, emit_url=None)
            procs.append(proc)
            proc1_created.set()
        else:
            proc = _FakeWhoamiProc(61002, emit_url="https://accounts.google.com/o/oauth2/auth?resp=2")
            procs.append(proc)
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)

    async def scenario() -> None:
        transport = httpx.ASGITransport(app=srv_mod.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            login_task1 = asyncio.create_task(client.post("/api/auth/login", headers=HDRS))
            await asyncio.wait_for(spawn_entered.wait(), timeout=2.0)

            # Even before subprocess finishes spawning (_auth_starting > 0), jobs MUST be rejected with 409
            r_pre = await client.post("/api/uvr/run", json={"batch_name": "b1"}, headers=HDRS)
            assert r_pre.status_code == 409
            assert "授权" in r_pre.json()["detail"]

            spawn_gate.set()
            await asyncio.wait_for(proc1_created.wait(), timeout=2.0)
            await asyncio.wait_for(procs[0].started_ev.wait(), timeout=2.0)
            await asyncio.sleep(0)
            assert colab.pending_auth is None

            # While whoami has not yet emitted OAuth URL, POST /api/uvr/run MUST STILL return 409
            r_mid = await client.post("/api/uvr/run", json={"batch_name": "b1"}, headers=HDRS)
            assert r_mid.status_code == 409
            assert "授权" in r_mid.json()["detail"]

            # Concurrent second POST /api/auth/login kills the first and leaves only one active _auth_proc
            login_task2 = asyncio.create_task(client.post("/api/auth/login", headers=HDRS))
            r1, r2 = await asyncio.wait_for(asyncio.gather(login_task1, login_task2), timeout=5.0)
            assert r1.status_code == 200
            assert r2.status_code == 200
            assert len(procs) == 2
            assert procs[0].returncode is not None
            assert procs[1].returncode is None
            assert colab._auth_proc is procs[1]
            live_after = [p for p in colab._live_procs if getattr(p, "returncode", None) is None]
            assert live_after == [procs[1]]
            assert colab.pending_auth is not None
            assert colab.pending_auth["url"] == "https://accounts.google.com/o/oauth2/auth?resp=2"

            r_cancel = await client.post("/api/auth/cancel", headers=HDRS)
            assert r_cancel.status_code == 200
            assert colab._auth_proc is None
            assert colab.pending_auth is None

    asyncio.run(scenario())
