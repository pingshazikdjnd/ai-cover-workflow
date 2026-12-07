from __future__ import annotations

import asyncio
import io
import json
import os
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from typing import Any, Optional

import httpx
import pytest
from fastapi.testclient import TestClient

from backend import colab_manager as cm_mod
from backend import config as cfg_mod
from backend import drive_manager as dm_mod
from backend import proc_utils as pu_mod
from backend import server as srv_mod
from backend.colab_manager import ColabManager
from backend.config import AppConfig
from backend.drive_manager import DriveManager
from backend.jobs import LogHub
from colab_scripts import run_applio_batch as applio_mod
from colab_scripts import run_uvr_pipeline as uvr_mod

HDRS = {"X-Requested-With": "ai-cover-console"}


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolates server globals, config, downloads, and temp upload directory."""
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
    monkeypatch.setattr(srv_mod, "_shutdown_triggered", False)
    monkeypatch.setattr(srv_mod, "spawn_detached_gpu_reaper", lambda *_a, **_kw: None)

    fresh_hub = LogHub()
    fresh_colab = ColabManager(fresh_hub)
    fresh_gdrive = DriveManager(fresh_hub)
    monkeypatch.setattr(srv_mod, "hub", fresh_hub)
    monkeypatch.setattr(srv_mod, "colab", fresh_colab)
    monkeypatch.setattr(srv_mod, "gdrive", fresh_gdrive)
    monkeypatch.setattr(srv_mod, "_cancel_in_progress", False)
    monkeypatch.setattr(srv_mod, "_cancel_done_event", None)
    monkeypatch.setattr(srv_mod, "_session_stop_in_progress", False)

    yield {
        "tmp_path": tmp_path,
        "cfg_file": cfg_file,
        "dl_dir": dl_dir,
        "tmp_up": tmp_up,
        "hub": fresh_hub,
        "colab": fresh_colab,
        "gdrive": fresh_gdrive,
    }


class FakeStreamReader:
    """Minimal async stream that yields queued byte chunks and optionally blocks before EOF."""

    def __init__(self, chunks: Optional[list[bytes]] = None, *, hang_after_chunks: bool = False) -> None:
        self._chunks = list(chunks or [])
        self._hang_after_chunks = hang_after_chunks
        self._release = asyncio.Event()

    async def read(self, _n: int = 8192) -> bytes:
        if self._chunks:
            return self._chunks.pop(0)
        if self._hang_after_chunks:
            await self._release.wait()
        return b""

    async def readline(self) -> bytes:
        if self._chunks:
            return self._chunks.pop(0)
        if self._hang_after_chunks:
            await self._release.wait()
        return b""


class FakeProcess:
    """Lightweight asyncio subprocess stub for deterministic lifecycle and timeout tests."""

    _next_pid = 90000

    def __init__(
        self,
        chunks: Optional[list[bytes]] = None,
        *,
        hang_stdout: bool = False,
        hang_wait: bool = False,
        rc: int = 0,
    ) -> None:
        FakeProcess._next_pid += 1
        self.pid = FakeProcess._next_pid
        self.returncode: Optional[int] = None
        self.stdout = FakeStreamReader(chunks, hang_after_chunks=hang_stdout)
        self.stdin = None
        self._final_rc = rc
        self._hang_wait = hang_wait
        self._done_ev = asyncio.Event()
        self.terminated = False
        self.killed = False

    def terminate(self) -> None:
        self.terminated = True
        if not self._hang_wait:
            self.returncode = -15
            self._done_ev.set()

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9
        self._done_ev.set()

    async def wait(self) -> int:
        if self.returncode is not None:
            return self.returncode
        if self._hang_wait:
            await self._done_ev.wait()
            return self.returncode if self.returncode is not None else -9
        self.returncode = self._final_rc
        self._done_ev.set()
        return self.returncode


# ==============================================================================
# P1-1: Cancel race protection, upload staging lock, and auth cancel isolation
# ==============================================================================


def test_cancel_blocks_new_job_with_409_until_cleanup_finishes(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    hub: LogHub = isolated_env["hub"]
    colab: ColabManager = isolated_env["colab"]

    async def scenario() -> None:
        job_entered = asyncio.Event()
        cancel_started = asyncio.Event()
        allow_cancel_finish = asyncio.Event()
        kernel_restarts: list[str] = []

        async def fake_ensure_ready(_cfg, **_kw):
            job_entered.set()
            await asyncio.sleep(30.0)

        async def fake_cancel_active(_cfg=None):
            cancel_started.set()
            await allow_cancel_finish.wait()
            kernel_restarts.append("restarted")
            return True

        monkeypatch.setattr(colab, "ensure_ready", fake_ensure_ready)
        monkeypatch.setattr(colab, "cancel_active", fake_cancel_active)

        transport = httpx.ASGITransport(app=srv_mod.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            r_start = await client.post(
                "/api/uvr/run",
                json={"batch_name": "b1", "stages": [1, 2, 3]},
                headers=HDRS,
            )
            assert r_start.status_code == 200
            first_job_id = r_start.json()["job"]["id"]
            await asyncio.wait_for(job_entered.wait(), timeout=2.0)

            cancel_task = asyncio.create_task(client.post("/api/jobs/cancel", headers=HDRS))
            await asyncio.wait_for(cancel_started.wait(), timeout=2.0)
            # Let the cancelled runner task unwind while cancel_active is still blocked
            await asyncio.sleep(0.05)

            # Active job must STILL not be released until cancel_active + task exit complete
            assert hub.active_job_id == first_job_id
            assert hub.is_cancelling(first_job_id) is True

            # Launching a new job or stopping session must immediately return 409
            r_race_uvr = await client.post(
                "/api/uvr/run",
                json={"batch_name": "b2", "stages": [1, 2, 3]},
                headers=HDRS,
            )
            assert r_race_uvr.status_code == 409

            r_race_session = await client.post(
                "/api/session/start",
                json={"mount_drive": False},
                headers=HDRS,
            )
            assert r_race_session.status_code == 409

            r_race_stop = await client.post("/api/session/stop", headers=HDRS)
            assert r_race_stop.status_code == 409

            # Allow cleanup / restart-kernel to finish
            allow_cancel_finish.set()
            r_cancel = await asyncio.wait_for(cancel_task, timeout=2.0)
            assert r_cancel.status_code == 200
            assert r_cancel.json()["killed"] is True
            assert kernel_restarts == ["restarted"]
            assert hub.active_job_id is None
            assert hub.jobs[first_job_id].status == "cancelled"

            # Now a new job can start cleanly without being hit by the old cancel
            r_after = await client.post(
                "/api/uvr/run",
                json={"batch_name": "b2", "stages": [1, 2, 3]},
                headers=HDRS,
            )
            assert r_after.status_code == 200
            second_job_id = r_after.json()["job"]["id"]
            assert second_job_id != first_job_id
            assert hub.active_job_id == second_job_id

            # Cleanly cancel second job before client teardown
            allow_cancel_finish.set()
            await client.post("/api/jobs/cancel", headers=HDRS)

    asyncio.run(scenario())


def test_upload_staging_mutex_rejects_concurrent_jobs_and_cleans_on_cancel(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    hub: LogHub = isolated_env["hub"]
    gdrive: DriveManager = isolated_env["gdrive"]
    tmp_up: Path = isolated_env["tmp_up"]

    async def scenario() -> None:
        copy_entered = threading.Event()
        allow_copy_finish = threading.Event()

        def slow_copy(src_fp, dst_path: Path) -> None:
            copy_entered.set()
            allow_copy_finish.wait(timeout=5.0)
            with dst_path.open("wb") as out_fp:
                out_fp.write(src_fp.read())

        upload_calls: list[tuple[str, int]] = []

        async def fake_upload_files(_cfg, batch_name: str, items: list[dict[str, str]], **_kw):
            upload_calls.append((batch_name, len(items)))
            return {"ok": True, "batch_name": batch_name, "uploaded": [i["original_name"] for i in items]}

        monkeypatch.setattr(srv_mod, "_copy_upload_sync", slow_copy)
        monkeypatch.setattr(gdrive, "upload_files", fake_upload_files)

        transport = httpx.ASGITransport(app=srv_mod.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            up_task = asyncio.create_task(
                client.post(
                    "/api/drive/upload",
                    data={"batch_name": "batch_a"},
                    files=[("files", ("song1.wav", b"RIFF1234", "audio/wav"))],
                    headers=HDRS,
                )
            )
            # Wait until first upload is inside _copy_upload_sync (while _job_lock is unlocked)
            for _ in range(100):
                if copy_entered.is_set():
                    break
                await asyncio.sleep(0.01)
            assert copy_entered.is_set()
            assert hub.active_job_id is not None
            staging_job_id = hub.active_job_id

            # Concurrent UVR, second upload, model upload, and auth/login must all get 409!
            r_uvr = await client.post(
                "/api/uvr/run",
                json={"batch_name": "batch_b", "stages": [1]},
                headers=HDRS,
            )
            assert r_uvr.status_code == 409

            r_up2 = await client.post(
                "/api/drive/upload",
                data={"batch_name": "batch_b"},
                files=[("files", ("song2.wav", b"RIFF5678", "audio/wav"))],
                headers=HDRS,
            )
            assert r_up2.status_code == 409

            r_mod = await client.post(
                "/api/drive/upload-model",
                data={"folder_name": "m1"},
                files=[("files", ("voice.pth", b"PTHDATA", "application/octet-stream"))],
                headers=HDRS,
            )
            assert r_mod.status_code == 409

            r_login = await client.post("/api/auth/login", headers=HDRS)
            assert r_login.status_code == 409

            # Release copy -> staging succeeds and same job transitions to upload runner
            allow_copy_finish.set()
            r_up1 = await asyncio.wait_for(up_task, timeout=3.0)
            assert r_up1.status_code == 200
            assert r_up1.json()["job"]["id"] == staging_job_id

            for _ in range(100):
                if hub.jobs[staging_job_id].status != "running":
                    break
                await asyncio.sleep(0.01)
            assert hub.jobs[staging_job_id].status == "succeeded"
            assert upload_calls == [("batch_a", 1)]
            assert list(tmp_up.iterdir()) == []

            # Subcase B: upload-model ZIP staging interrupted by cancel cleans temp files
            copy_entered.clear()
            allow_copy_finish.clear()
            zip_buf = io.BytesIO()
            with zipfile.ZipFile(zip_buf, "w") as zf:
                zf.writestr("m.pth", b"PTH")
            mod_task = asyncio.create_task(
                client.post(
                    "/api/drive/upload-model",
                    data={"folder_name": "m2"},
                    files=[("files", ("m.zip", zip_buf.getvalue(), "application/zip"))],
                    headers=HDRS,
                )
            )
            for _ in range(100):
                if copy_entered.is_set():
                    break
                await asyncio.sleep(0.01)
            assert copy_entered.is_set()

            cancel_task = asyncio.create_task(client.post("/api/jobs/cancel", headers=HDRS))
            allow_copy_finish.set()
            r_cancel = await asyncio.wait_for(cancel_task, timeout=3.0)
            assert r_cancel.status_code == 200
            r_mod_res = await asyncio.wait_for(mod_task, timeout=3.0)
            assert r_mod_res.status_code == 409
            assert list(tmp_up.iterdir()) == []

    asyncio.run(scenario())


def test_auth_cancel_isolation_and_login_logout_mount_guards(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    hub: LogHub = isolated_env["hub"]
    colab: ColabManager = isolated_env["colab"]
    gdrive: DriveManager = isolated_env["gdrive"]

    async def scenario() -> None:
        # 1. Active normal job + interactive rclone & oauth auth procs -> /api/auth/cancel kills ONLY auth procs
        job_proc = FakeProcess(hang_stdout=True, hang_wait=True)
        oauth_proc = FakeProcess(hang_stdout=True)
        rclone_auth_proc = FakeProcess(hang_stdout=True)

        job = hub.create_job("uvr", "UVR running")
        colab._active_proc = job_proc  # type: ignore[assignment]
        colab._auth_proc = oauth_proc  # type: ignore[assignment]
        colab.pending_auth = {"kind": "oauth", "url": "https://accounts.google.com/o/oauth2/auth"}
        gdrive._active_proc = None
        gdrive._auth_proc = rclone_auth_proc  # type: ignore[assignment]
        gdrive.pending_auth = {"kind": "rclone", "url": "http://127.0.0.1:53682/auth"}

        transport = httpx.ASGITransport(app=srv_mod.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            r_ac = await client.post("/api/auth/cancel", headers=HDRS)
            assert r_ac.status_code == 200
            assert r_ac.json()["killed"] is True

            # Running job & its active process are untouched
            assert hub.active_job_id == job.id
            assert job.status == "running"
            assert job_proc.terminated is False and job_proc.killed is False
            # Interactive auth procs were stopped & pending_auth cleared
            assert oauth_proc.terminated or oauth_proc.killed
            assert rclone_auth_proc.terminated or rclone_auth_proc.killed
            assert colab.pending_auth is None
            assert gdrive.pending_auth is None

            # 2. While active job exists or _mount_in_progress is True, login/logout return 409
            assert (await client.post("/api/auth/login", headers=HDRS)).status_code == 409
            assert (await client.post("/api/auth/logout", headers=HDRS)).status_code == 409

            hub.finish_job(job.id, status="succeeded")
            colab._mount_in_progress = True
            assert (await client.post("/api/auth/login", headers=HDRS)).status_code == 409
            assert (await client.post("/api/auth/logout", headers=HDRS)).status_code == 409
            colab._mount_in_progress = False

            # 3. When pending_auth.kind == "drive", /api/auth/cancel delegates to cancel_job
            cancel_calls: list[str] = []

            async def fake_cancel_active(_cfg=None):
                cancel_calls.append("colab")
                return True

            monkeypatch.setattr(colab, "cancel_active", fake_cancel_active)
            mount_job = hub.create_job("mount", "挂载 Google Drive")
            colab._mount_in_progress = True
            colab.pending_auth = {"kind": "drive", "url": "https://accounts.google.com/drive"}
            r_drive_cancel = await client.post("/api/auth/cancel", headers=HDRS)
            assert r_drive_cancel.status_code == 200
            assert cancel_calls == ["colab"]
            assert hub.jobs[mount_job.id].status == "cancelled"
            colab._mount_in_progress = False

    asyncio.run(scenario())


# ==============================================================================
# P1-2: _warm_colab exception handling, status_refresh, and sessions fallback
# ==============================================================================


def test_warm_colab_whoami_timeout_emits_status_refresh_and_sets_checking_false(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    hub: LogHub = isolated_env["hub"]
    colab: ColabManager = isolated_env["colab"]
    cfg = cfg_mod.load_config()

    async def scenario() -> None:
        monkeypatch.setattr(colab, "is_installed", lambda: True)

        async def fake_run_simple(_cfg, args, **_kw):
            if args[0] == "whoami":
                raise TimeoutError("命令超时: colab whoami")
            return 1, ""

        monkeypatch.setattr(colab, "_run_simple", fake_run_simple)

        events: list[dict[str, Any]] = []
        orig_emit = hub.emit_event

        def spy_emit(ev_type: str, payload: Any) -> None:
            events.append({"type": ev_type, "payload": payload})
            orig_emit(ev_type, payload)

        monkeypatch.setattr(hub, "emit_event", spy_emit)

        st1 = await colab.get_account_status(cfg, force=False, fast=True)
        assert st1["checking"] is True
        assert colab._bg_status_task is not None
        await asyncio.wait_for(colab._bg_status_task, timeout=2.0)

        assert any(ev["type"] == "status_refresh" for ev in events)
        assert colab._last_failed_status is not None

        # Next fast poll returns cached failure with checking=False instead of looping
        st2 = await colab.get_account_status(cfg, force=False, fast=True)
        assert st2["checking"] is False
        assert st2["logged_in"] is False
        assert "命令超时" in st2["error"]

        # Also verify _warm_colab emits status_refresh even if get_account_status raises unexpectedly
        events.clear()
        colab._last_failed_status = None
        orig_get = colab.get_account_status

        async def boom_get(c, *, force=False, fast=False):
            if force:
                raise RuntimeError("unexpected boom")
            return await orig_get(c, force=force, fast=fast)

        monkeypatch.setattr(colab, "get_account_status", boom_get)
        await colab.get_account_status(cfg, force=False, fast=True)
        assert colab._bg_status_task is not None
        await asyncio.wait_for(colab._bg_status_task, timeout=2.0)
        assert any(ev["type"] == "status_refresh" for ev in events)
        assert colab._last_failed_status is not None
        assert colab._last_failed_status[1]["checking"] is False

    asyncio.run(scenario())


def test_colab_sessions_failure_preserves_cached_session_active_without_caching_60s(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]
    cfg = cfg_mod.load_config()

    async def scenario() -> None:
        monkeypatch.setattr(colab, "is_installed", lambda: True)
        call_state = {"sessions_fail": False}

        async def fake_run_simple(_cfg, args, **_kw):
            if args[0] == "whoami":
                return 0, "Email: user@example.com\nExpires in: 1h"
            if args[0] == "sessions":
                if call_state["sessions_fail"]:
                    return 1, "502 Bad Gateway"
                return 0, f"{cfg.session_name} | Hardware: T4"
            return 0, ""

        monkeypatch.setattr(colab, "_run_simple", fake_run_simple)

        st_ok = await colab.get_account_status(cfg, force=True, fast=False)
        assert st_ok["logged_in"] is True
        assert st_ok["session_active"] is True
        assert st_ok["session_hardware"] == "T4"
        assert colab._status_cache is not None

        # Age the 60s cache so next non-force call triggers live check
        old_ts = time.time() - 120.0
        colab._status_cache = (old_ts, colab._status_cache[1])
        call_state["sessions_fail"] = True

        st_warn = await colab.get_account_status(cfg, force=False, fast=False)
        assert st_warn["logged_in"] is True
        assert st_warn["session_active"] is True
        assert st_warn["session_hardware"] == "T4"
        assert "warning" in st_warn
        # Must NOT refresh the 60s cache timestamp on sessions failure
        assert colab._status_cache[0] == old_ts

    asyncio.run(scenario())


# ==============================================================================
# P1-6: Subprocess timeouts, async process kill, and remote worker orphan guard
# ==============================================================================


def test_colab_timeouts_and_async_kill_fallbacks(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    hub: LogHub = isolated_env["hub"]
    colab: ColabManager = isolated_env["colab"]
    gdrive: DriveManager = isolated_env["gdrive"]
    cfg = cfg_mod.load_config()

    async def scenario() -> None:
        # 1. exec_json_script idle_timeout triggers retry + restart-kernel and then fails
        attempts: list[int] = []
        restarts: list[str] = []

        async def fake_run_simple(_cfg, _args, *, timeout=None, **_kw):
            attempts.append(1)
            assert timeout == 0.05
            raise TimeoutError("stream idle")

        async def fake_restart(_cfg, session_name: str, **_kw):
            restarts.append(session_name)
            return True

        monkeypatch.setattr(colab, "_run_simple", fake_run_simple)
        monkeypatch.setattr(colab, "_restart_kernel_best_effort", fake_restart)

        with pytest.raises(RuntimeError, match="Connection was lost"):
            await colab.exec_json_script(
                cfg,
                Path("dummy.py"),
                {"k": 1},
                max_attempts=2,
                proc_timeout=None,
                idle_timeout=0.05,
            )
        assert len(attempts) == 2
        assert restarts == [cfg.session_name]

        # 2. mount_drive read timeout kills process, clears _mount_in_progress & pending_auth, logs error
        hung_mount_proc = FakeProcess(
            chunks=[b"Go to this URL: https://accounts.google.com/mount_auth\n"],
            hang_stdout=True,
        )
        monkeypatch.setattr(colab, "_resolve_colab_bin", lambda: "colab")

        async def spawn_mount(*_a, **_kw):
            return hung_mount_proc

        monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn_mount)
        with pytest.raises(TimeoutError):
            await colab.mount_drive(cfg, timeout=0.05)
        assert colab._mount_in_progress is False
        assert colab.pending_auth is None
        assert hung_mount_proc.killed or hung_mount_proc.terminated
        assert any("挂载等待超时" in e["message"] for e in hub.recent_logs(20))

        # 3. start_oauth_login read timeout kills process and clears pending_auth
        hung_oauth_proc = FakeProcess(
            chunks=[b"Open https://accounts.google.com/oauth_test\n"],
            hang_stdout=True,
        )

        async def spawn_oauth(*_a, **_kw):
            return hung_oauth_proc

        monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn_oauth)
        await colab.start_oauth_login(cfg, timeout=0.05)
        assert colab._auth_reader_task is not None
        await asyncio.wait_for(colab._auth_reader_task, timeout=2.0)
        assert colab._auth_proc is None
        assert colab.pending_auth is None
        assert hung_oauth_proc.killed or hung_oauth_proc.terminated

        # 4. drive_manager.start_auth read timeout kills process and clears pending_auth
        hung_rclone_proc = FakeProcess(
            chunks=[b"http://127.0.0.1:53682/auth?state=abc\n"],
            hang_stdout=True,
        )
        monkeypatch.setattr(gdrive, "_resolve_rclone", lambda: "rclone")

        async def spawn_rclone(*_a, **_kw):
            return hung_rclone_proc

        monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn_rclone)
        await gdrive.start_auth(cfg, timeout=0.05)
        assert gdrive._auth_reader_task is not None
        await asyncio.wait_for(gdrive._auth_reader_task, timeout=2.0)
        assert gdrive._auth_proc is None
        assert gdrive.pending_auth is None
        assert hung_rclone_proc.killed or hung_rclone_proc.terminated

        # 5. kill_proc_tree_async falls back to proc.kill() if taskkill returns non-zero on Windows,
        #    and wait_proc_safe force-kills hung processes on timeout
        hung_wait_proc = FakeProcess(hang_wait=True)
        monkeypatch.setattr(pu_mod.os, "name", "nt")
        monkeypatch.setattr(
            pu_mod.subprocess,
            "run",
            lambda *_a, **_kw: subprocess.CompletedProcess(args=["taskkill"], returncode=128),
        )
        assert await pu_mod.kill_proc_tree_async(hung_wait_proc, hub=hub, timeout=0.05) is True
        assert hung_wait_proc.killed is True

        stubborn_proc = FakeProcess(hang_wait=True)
        rc = await pu_mod.wait_proc_safe(stubborn_proc, hub=hub, timeout=0.05)
        assert stubborn_proc.killed is True
        assert rc == -9

    asyncio.run(scenario())


@pytest.mark.parametrize("mod,default_name", [(uvr_mod, "_uvr_worker.pid"), (applio_mod, "_applio_worker.pid")])
def test_remote_worker_run_cmd_cleans_stale_pid_and_sets_pdeathsig_on_linux(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mod: Any, default_name: str
):
    assert mod.WORKER_PID_FILE.name == default_name
    pid_file = tmp_path / default_name
    pid_file.write_text("424242\n", encoding="utf-8")

    killed_pids: list[tuple[str, int]] = []
    captured_kwargs: dict[str, Any] = {}
    seen_pid_while_running: list[str] = []

    if os.name == "nt":
        def fake_subproc_run(cmd, **_kw):
            killed_pids.append(("taskkill", int(cmd[-1])))
            return subprocess.CompletedProcess(args=cmd, returncode=0)

        monkeypatch.setattr(mod.subprocess, "run", fake_subproc_run)
    else:
        monkeypatch.setattr(mod.os, "kill", lambda pid, sig: killed_pids.append((str(sig), pid)))
        monkeypatch.setattr(mod.os, "waitpid", lambda _pid, _opts: (0, 0))

    class StubPopen:
        def __init__(self, _cmd, **kwargs) -> None:
            captured_kwargs.update(kwargs)
            self.pid = 77889
            self.stdout = io.StringIO("ok\n")

        def poll(self):
            seen_pid_while_running.append(pid_file.read_text(encoding="utf-8"))
            return 0

        def wait(self, timeout=None):
            seen_pid_while_running.append(pid_file.read_text(encoding="utf-8"))
            return 0

    monkeypatch.setattr(mod.sys, "platform", "linux")
    monkeypatch.setattr(mod.subprocess, "Popen", StubPopen)

    rc = mod.run_cmd(["python", "-u", "worker.py"], pid_file=pid_file)
    assert rc == 0
    assert any(p == 424242 for _, p in killed_pids)
    assert captured_kwargs.get("preexec_fn") is mod._set_pdeathsig
    assert seen_pid_while_running == ["77889"]
    assert not pid_file.exists()


# ==============================================================================
# P2-5: LogHub memory bounds (log_count + 50 finished job limit) & lifespan
# ==============================================================================


def test_loghub_evicts_finished_jobs_over_50_and_tracks_log_count():
    hub = LogHub(max_lines=100, max_finished_jobs=50)
    created_ids: list[str] = []

    for i in range(65):
        job = hub.create_job("uvr", f"job-{i}")
        assert not hasattr(job, "logs")
        created_ids.append(job.id)
        hub.log(f"step {i}", job_id=job.id)
        if i % 3 == 0:
            hub.begin_cancel_active_job()
            hub.finish_job(job.id, status="cancelled", error="cancelled")
        elif i % 3 == 1:
            hub.finish_job(job.id, status="failed", error="boom")
        else:
            hub.finish_job(job.id, status="succeeded", result={"ok": True})
        assert job.log_count == 3  # start + step + finish
        assert job.to_summary()["log_count"] == 3

    # Oldest 15 finished jobs evicted; newest 50 retained
    assert len(hub.jobs) == 50
    for evicted_id in created_ids[:15]:
        assert evicted_id not in hub.jobs
        assert evicted_id not in hub._cancelled_jobs
        assert evicted_id not in hub._cancelling_jobs
    for kept_id in created_ids[15:]:
        assert kept_id in hub.jobs

    # Active running job is never evicted alongside the 50 finished jobs
    active_job = hub.create_job("applio", "active-job")
    assert len(hub.jobs) == 51
    assert active_job.id in hub.jobs

    hub.finish_job(active_job.id, status="succeeded")
    assert len(hub.jobs) == 50
    assert created_ids[15] not in hub.jobs
    assert active_job.id in hub.jobs


def test_lifespan_shutdown_cancels_managers_and_cleans_upload_tmp_dir(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]
    gdrive: DriveManager = isolated_env["gdrive"]
    tmp_up: Path = isolated_env["tmp_up"]

    calls: list[str] = []

    async def fake_colab_cancel(_cfg=None):
        calls.append("colab_cancel")
        return False

    async def fake_gdrive_cancel():
        calls.append("gdrive_cancel")
        return False

    monkeypatch.setattr(colab, "cancel_active", fake_colab_cancel)
    monkeypatch.setattr(gdrive, "cancel_active", fake_gdrive_cancel)

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765"):
        leftover = tmp_up / "leftover.tmp"
        leftover.write_bytes(b"temp")
        assert leftover.exists()

    assert "colab_cancel" in calls
    assert "gdrive_cancel" in calls
    assert not leftover.exists()
