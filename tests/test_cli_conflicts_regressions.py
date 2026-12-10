from __future__ import annotations

import asyncio
import configparser
import datetime
import json
import os
from pathlib import Path
from typing import Any, Optional

import httpx
import pytest
from fastapi.testclient import TestClient

from backend import config as cfg_mod
from backend import drive_manager as dm_mod
from backend import gpu_reaper as reaper_mod
from backend import server as srv_mod
from backend.colab_manager import COLAB_CLI_PKG_SPEC, ColabManager
from backend.config import AppConfig, PROJECT_ROOT
from backend.drive_manager import DriveManager
from backend.jobs import LogHub

HDRS = {"X-Requested-With": "ai-cover-console"}


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolates server globals, config, rclone.conf, downloads, GPU state, and temp uploads."""
    cfg_file = tmp_path / "config.json"
    dl_dir = tmp_path / "downloads"
    tmp_up = tmp_path / ".tmp_uploads"
    rclone_conf = tmp_path / "rclone.conf"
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
    monkeypatch.setattr(dm_mod, "RCLONE_CONF", rclone_conf)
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
    monkeypatch.setattr(srv_mod, "_grouping_in_progress", False)
    monkeypatch.setattr(srv_mod, "_pick_folder_proc", None)

    yield {
        "tmp_path": tmp_path,
        "cfg_file": cfg_file,
        "dl_dir": dl_dir,
        "tmp_up": tmp_up,
        "rclone_conf": rclone_conf,
        "hub": fresh_hub,
        "colab": fresh_colab,
        "gdrive": fresh_gdrive,
    }


class _DummyProc:
    def __init__(self, pid: int = 95001) -> None:
        self.pid = pid
        self.returncode: Optional[int] = None
        self.terminated = False
        self.killed = False
        self.stdin: Any = None
        self.stdout: Any = None

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = -15

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    async def wait(self) -> int:
        return self.returncode if self.returncode is not None else -9


class _StreamLinesProc(_DummyProc):
    def __init__(self, pid: int, lines: list[bytes], returncode: int = 0) -> None:
        super().__init__(pid=pid)
        self._lines = list(lines)
        self._done_rc = returncode
        self.stdout = self

    async def readline(self) -> bytes:
        if self._lines:
            return self._lines.pop(0)
        return b""

    async def read(self, _n: int = 8192) -> bytes:
        return await self.readline()

    async def wait(self) -> int:
        self.returncode = self._done_rc
        return self._done_rc


# ==============================================================================
# 1. [P1-1] rclone 9s refresh threshold (<10s) & non-advancing token backoff
# ==============================================================================


def test_cli1_rclone_9s_refresh_window_and_no_advance_backoff(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    gdrive: DriveManager = isolated_env["gdrive"]
    cfg = cfg_mod.load_config()

    # Token with 60s left (> 10s Go oauth2 window) must NOT trigger `rclone about`
    exp_60s = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=60)).isoformat()
    gdrive._write_remote_token(cfg, json.dumps({"access_token": "tok-60s", "expiry": exp_60s}))

    exec_calls: list[list[str]] = []

    async def fake_exec_rclone(_cfg, extra_args, **_kw):
        exec_calls.append(list(extra_args))
        if extra_args and extra_args[0] == "about":
            return 0, "{}", ""
        return 0, "[]", ""

    monkeypatch.setattr(gdrive, "_exec_rclone", fake_exec_rclone)

    async def scenario() -> None:
        await gdrive.list_batches(cfg)
        await gdrive.get_batch_detail(cfg, "b1")
        assert [c for c in exec_calls if c and c[0] == "about"] == []

        # Token with 5s left triggers `about`; if rclone does NOT advance token/expiry -> enter cooldown
        exp_5s = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=5)).isoformat()
        gdrive._write_remote_token(cfg, json.dumps({"access_token": "tok-5s", "expiry": exp_5s}))
        await gdrive.list_batches(cfg)
        about_calls = [c for c in exec_calls if c and c[0] == "about"]
        assert len(about_calls) == 1
        assert gdrive._last_token_refresh_fail_ts > 0.0

        # Subsequent call within cooldown must NOT repeatedly fire no-op `about`
        await gdrive.list_batches(cfg)
        assert len([c for c in exec_calls if c and c[0] == "about"]) == 1

        # When `about` advances token in rclone.conf -> cooldown stays cleared (0.0)
        gdrive.invalidate_cache()
        far_exp = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=3600)).isoformat()

        async def advancing_exec(_cfg, extra_args, **_kw):
            exec_calls.append(list(extra_args))
            if extra_args and extra_args[0] == "about":
                gdrive._write_remote_token(cfg, json.dumps({"access_token": "tok-new", "expiry": far_exp}))
                return 0, "{}", ""
            return 0, "[]", ""

        monkeypatch.setattr(gdrive, "_exec_rclone", advancing_exec)
        await gdrive.list_batches(cfg)
        assert gdrive._last_token_refresh_fail_ts == 0.0
        assert gdrive._read_remote_access_token("gdrive") == "tok-new"

    asyncio.run(scenario())


# ==============================================================================
# 2. [P1-2] start_auth kills stale procs, shares refresh lock, retries os.replace
# ==============================================================================


def test_cli2_start_auth_lock_kills_stale_procs_and_retries_os_replace(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    gdrive: DriveManager = isolated_env["gdrive"]
    rclone_conf: Path = isolated_env["rclone_conf"]
    cfg = cfg_mod.load_config()
    monkeypatch.setattr(gdrive, "_resolve_rclone", lambda: "rclone")
    monkeypatch.setattr(gdrive, "is_installed", lambda: True)

    expired_ts = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=5)).isoformat()
    gdrive._write_remote_token(cfg, json.dumps({"access_token": "old-tok", "expiry": expired_ts}))

    stale_proc = _DummyProc(pid=95100)
    gdrive._live_procs.add(stale_proc)

    async def fake_kill(proc, **_kw) -> bool:
        proc.kill()
        return True

    monkeypatch.setattr(dm_mod, "kill_proc_tree_async", fake_kill)

    new_tok_json = json.dumps({"access_token": "fresh-oauth-tok", "refresh_token": "rt-new"})
    auth_lines = [
        b"Go to http://127.0.0.1:53682/auth?state=ok\n",
        b"--->\n",
        new_tok_json.encode("utf-8") + b"\n",
        b"<---End paste\n",
    ]
    gate = asyncio.Event()

    class _GatedAuthProc(_StreamLinesProc):
        def __init__(self, pid: int, lines: list[bytes], returncode: int = 0) -> None:
            super().__init__(pid, lines, returncode=returncode)
            self._first_sent = False

        async def readline(self) -> bytes:
            if not self._first_sent:
                self._first_sent = True
                return await super().readline()
            await gate.wait()
            return await super().readline()

    gated_auth = _GatedAuthProc(95101, auth_lines, returncode=0)

    async def fake_spawn(*_args, **_kw):
        return gated_auth

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)

    # Hold _token_refresh_lock briefly via concurrent get_status with expired token
    status_entered = asyncio.Event()
    status_release = asyncio.Event()
    about_runs = 0

    async def fake_run_rclone(_cfg, extra_args, **_kw):
        nonlocal about_runs
        if extra_args and extra_args[0] == "about":
            about_runs += 1
            if about_runs == 1:
                status_entered.set()
                await status_release.wait()
            return 0, json.dumps({"total": 10**9, "used": 10**8, "free": 9 * 10**8}), ""
        return 0, "[]", ""

    monkeypatch.setattr(gdrive, "_run_rclone", fake_run_rclone)

    async def no_email(_cfg):
        return "newuser@gmail.com"

    monkeypatch.setattr(gdrive, "_fetch_drive_user_email", no_email)

    orig_replace = os.replace
    replace_failures = {"count": 0}

    def flaky_replace(src: Any, dst: Any) -> None:
        if Path(dst) == rclone_conf and replace_failures["count"] < 2:
            replace_failures["count"] += 1
            raise PermissionError("simulated AV/reader file lock")
        orig_replace(src, dst)

    monkeypatch.setattr(dm_mod.os, "replace", flaky_replace)

    async def scenario() -> None:
        auth_res = await gdrive.start_auth(cfg, timeout=5.0)
        assert auth_res["url"] == "http://127.0.0.1:53682/auth?state=ok"

        status_task = asyncio.create_task(gdrive.get_status(cfg, force=True, fast=False))
        await asyncio.wait_for(status_entered.wait(), timeout=2.0)

        # Unblock auth reader -> waits for _token_refresh_lock while get_status holds it, then commits
        gate.set()
        await asyncio.sleep(0.02)
        assert gdrive._read_remote_access_token("gdrive") == "old-tok"

        status_release.set()
        st = await status_task
        assert gdrive._auth_reader_task is not None
        await asyncio.wait_for(gdrive._auth_reader_task, timeout=2.0)

        assert stale_proc.killed is True
        assert replace_failures["count"] == 2
        assert gdrive._read_remote_access_token("gdrive") == "fresh-oauth-tok"
        assert st["connected"] is True
        leftovers = [p.name for p in rclone_conf.parent.iterdir() if p.name.startswith(".rclone.conf.")]
        assert leftovers == []

    asyncio.run(scenario())


# ==============================================================================
# 3. [P1-3] session_name rename preserves HTTP 200 & executes/mounts on active session
# ==============================================================================


def test_cli3_session_rename_keeps_active_session_for_ensure_ready_mount_and_exec(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]
    monkeypatch.setattr(colab, "is_installed", lambda: True)
    monkeypatch.setattr(colab, "_resolve_colab_bin", lambda: "colab")

    colab._mark_gpu_state(True, session_name="orig-sess", started_here=True, orphan=False)
    colab.drive_mounted = True

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        cfg_data = cfg_mod.load_config().model_dump()
        cfg_data["session_name"] = "renamed-sess"
        r = client.put("/api/config", json=cfg_data, headers=HDRS)
        assert r.status_code == 200
        assert colab.drive_mounted is False
        assert colab.active_session_name == "orig-sess"
        assert reaper_mod.read_gpu_state()["session_name"] == "orig-sess"

    renamed_cfg = cfg_mod.load_config()
    assert renamed_cfg.session_name == "renamed-sess"

    seen_exec_args: list[list[str]] = []
    seen_mount_cmds: list[list[str]] = []

    async def fake_run_simple(_cfg, args, **_kw):
        seen_exec_args.append(list(args))
        if args == ["whoami"]:
            return 0, "Email: user@example.com\nExpires in: 1h\n"
        if args == ["sessions"]:
            return 0, "orig-sess | Hardware: T4\n"
        if args[0] == "exec":
            return 0, '___JSON_START___\n{"ok": true, "mounted": false}\n___JSON_END___\n'
        return 0, ""

    async def fake_mount_spawn(*args, **_kw):
        seen_mount_cmds.append([str(a) for a in args])
        return _StreamLinesProc(95201, [b"Mounted at /content/drive\n"], returncode=0)

    monkeypatch.setattr(colab, "_run_simple", fake_run_simple)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_mount_spawn)

    async def scenario() -> None:
        await colab.ensure_ready(renamed_cfg, need_gpu=True)
        exec_calls = [a for a in seen_exec_args if a and a[0] == "exec"]
        assert exec_calls and exec_calls[0][1:3] == ["-s", "orig-sess"]
        assert seen_mount_cmds and seen_mount_cmds[0][1:4] == ["drivemount", "-s", "orig-sess"]
        assert colab.active_session_name == "orig-sess"
        assert reaper_mod.read_gpu_state()["session_name"] == "orig-sess"

        res = await colab.exec_json_script(
            renamed_cfg, Path("colab_scripts/run_uvr_pipeline.py"), {"batch": "b1"}
        )
        assert res["ok"] is True
        assert seen_exec_args[-1][1:3] == ["-s", "orig-sess"]
        assert colab.active_session_name == "orig-sess"
        assert reaper_mod.read_gpu_state()["session_name"] == "orig-sess"

        # When not previously active, failed exec / mount rolls back dirty gpu_active state
        colab._mark_gpu_state(False, session_name="orig-sess", orphan=False)
        colab.drive_mounted = False

        async def fail_exec(_cfg, args, **_kw):
            return 1, "session renamed-sess not found"

        async def fail_mount(*_args, **_kw):
            return _StreamLinesProc(95202, [b"Error: session renamed-sess not found\n"], returncode=1)

        monkeypatch.setattr(colab, "_run_simple", fail_exec)
        monkeypatch.setattr(asyncio, "create_subprocess_exec", fail_mount)

        with pytest.raises(RuntimeError):
            await colab.exec_json_script(
                renamed_cfg, Path("dummy.py"), {"x": 1}, max_attempts=1
            )
        assert colab.gpu_active is False
        assert reaper_mod.read_gpu_state()["gpu_active"] is False

        with pytest.raises(RuntimeError):
            await colab.mount_drive(renamed_cfg, retry_on_timeout=False)
        assert colab.gpu_active is False
        assert reaper_mod.read_gpu_state()["gpu_active"] is False

    asyncio.run(scenario())


# ==============================================================================
# 4. [P1-4] Two-stage status probe: sessions error without cache, unauth & active skips
# ==============================================================================


def test_cli4_status_probe_two_stage_and_cacheless_sessions_timeout(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]
    cfg = cfg_mod.load_config()
    monkeypatch.setattr(colab, "is_installed", lambda: True)

    called_cmds: list[list[str]] = []

    async def scenario() -> None:
        # Case A: empty _status_cache, whoami rc=0 + Email, sessions raises TimeoutError -> logged_in=True + warning
        colab._status_cache = None
        colab._last_failed_status = None
        called_cmds.clear()

        async def sessions_timeout(_cfg, args, **_kw):
            called_cmds.append(list(args))
            if args == ["whoami"]:
                return 0, "  Email: user@example.com\n  Expires in: 45m\n"
            if args == ["sessions"]:
                raise TimeoutError("sessions CLI timed out")
            return 0, ""

        monkeypatch.setattr(colab, "_run_simple", sessions_timeout)
        st_warn = await colab.get_account_status(cfg, force=True, fast=False)
        assert st_warn["logged_in"] is True
        assert st_warn["email"] == "user@example.com"
        assert st_warn["expires_in"] == "45m"
        assert "sessions CLI timed out" in st_warn["warning"]
        assert "error" not in st_warn
        assert colab._last_failed_status is None

        # Case B: not logged in skips `sessions` completely
        called_cmds.clear()

        async def whoami_unauth(_cfg, args, **_kw):
            called_cmds.append(list(args))
            return 0, "Not logged in.\n"

        monkeypatch.setattr(colab, "_run_simple", whoami_unauth)
        st_unauth = await colab.get_account_status(cfg, force=True, fast=False)
        assert st_unauth["logged_in"] is False
        assert called_cmds == [["whoami"]]

        # Case C: active exec or mount skips `sessions` to prevent sessions.json contention
        called_cmds.clear()
        colab._status_cache = (
            1e12,
            {
                "session_name": "ai-cover",
                "session_hardware": "T4",
                "session_info": "ai-cover | Hardware: T4",
            },
        )
        colab._active_exec_session = "ai-cover"
        colab.gpu_active = True

        async def whoami_only(_cfg, args, **_kw):
            called_cmds.append(list(args))
            return 0, "Email: user@example.com\nExpires in: 1h\n"

        monkeypatch.setattr(colab, "_run_simple", whoami_only)
        st_active = await colab.get_account_status(cfg, force=True, fast=False)
        assert st_active["logged_in"] is True
        assert st_active["session_active"] is True
        assert st_active["session_name"] == "ai-cover"
        assert st_active["session_hardware"] == "T4"
        assert called_cmds == [["whoami"]]
        colab._active_exec_session = None

    asyncio.run(scenario())


# ==============================================================================
# 5. [P1-5] force_relogin triggers logout before whoami & reused_existing=True
# ==============================================================================


def test_cli5_force_relogin_logout_order_reused_existing_and_version_pin(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]
    cfg = cfg_mod.load_config()
    monkeypatch.setattr(colab, "_resolve_colab_bin", lambda: "colab")

    events_order: list[str] = []

    async def fake_logout(_cfg) -> str:
        events_order.append("logout")
        return "[colab] Already logged out."

    monkeypatch.setattr(colab, "logout", fake_logout)

    async def fake_spawn(*args, **_kw):
        events_order.append(f"spawn:{' '.join(str(a) for a in args)}")
        # Simulates `colab whoami` returning rc=0 with no OAuth URL (reusing existing local creds)
        return _StreamLinesProc(95301, [b"Email: cached@gmail.com\n"], returncode=0)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)

    async def scenario() -> None:
        transport = httpx.ASGITransport(app=srv_mod.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            r = await client.post("/api/auth/login?force_relogin=true", headers=HDRS)
            assert r.status_code == 200
            data = r.json()
            assert data["reused_existing"] is True
            assert data["pending_auth"] is None
            assert events_order == ["logout", "spawn:colab whoami"]

            # Also verify if logout raises RuntimeError("Already logged out"), force_relogin continues
            events_order.clear()

            async def unauth_logout(_cfg) -> str:
                events_order.append("logout_unauth")
                raise RuntimeError("退出 Colab 账号失败 (exit=1): Already logged out")

            monkeypatch.setattr(colab, "logout", unauth_logout)
            r2 = await client.post("/api/auth/login?force_relogin=true", headers=HDRS)
            assert r2.status_code == 200
            assert r2.json()["reused_existing"] is True
            assert events_order[0] == "logout_unauth"
            assert events_order[1] == "spawn:colab whoami"

    asyncio.run(scenario())

    assert COLAB_CLI_PKG_SPEC == "google-colab-cli>=0.8.1,<0.9.0"
    start_ps1 = (PROJECT_ROOT / "start.ps1").read_text(encoding="utf-8")
    assert "google-colab-cli>=0.8.1,<0.9.0" in start_ps1
    assert "--with pysocks" not in start_ps1


# ==============================================================================
# 6. [P1-6] Unmanaged `[?]` orphan endpoint discovery & stop_all cleanup
# ==============================================================================


def test_cli6_unmanaged_orphan_endpoints_detection_and_stop_all_cleanup(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]
    cfg = cfg_mod.load_config()
    monkeypatch.setattr(colab, "is_installed", lambda: True)

    sessions_lines = "[?] m-s-abc123 | Hardware: T4\n"
    stop_cmds: list[list[str]] = []

    async def fake_run_simple(_cfg, args, **_kw):
        stop_cmds.append(list(args))
        if args == ["whoami"]:
            return 0, "Email: user@example.com\nExpires in: 1h\n"
        if args == ["sessions"]:
            return 0, sessions_lines
        if args in (["stop", "--all"], ["stop", "-s", "m-s-abc123"]):
            return 0, "Stopped"
        return 1, f"unexpected {args}"

    monkeypatch.setattr(colab, "_run_simple", fake_run_simple)

    async def scenario() -> None:
        st = await colab.get_account_status(cfg, force=True, fast=False)
        assert st["session_active"] is False
        assert st["orphan_detected"] is True
        assert st["orphan_endpoints"] == [
            {
                "endpoint": "m-s-abc123",
                "hardware": "T4",
                "raw": "[?] m-s-abc123 | Hardware: T4",
            }
        ]

        # acknowledge_orphan() must NOT clear unmanaged `[?]` orphan warning
        colab.acknowledge_orphan()
        assert colab.orphan_detected is True
        assert len(colab.orphan_endpoints) == 1

        # GET /api/status surfaces orphan_endpoints & stop_all stops both `--all` and `-s m-s-abc123`
        stop_cmds.clear()
        transport = httpx.ASGITransport(app=srv_mod.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            r_st = await client.get("/api/status?fast=false&force=true")
            assert r_st.status_code == 200
            assert r_st.json()["status"]["orphan_endpoints"][0]["endpoint"] == "m-s-abc123"

            r_stop = await client.post("/api/session/stop?stop_all=true", headers=HDRS)
            assert r_stop.status_code == 200

        assert ["stop", "--all"] in stop_cmds
        assert ["sessions"] in stop_cmds
        assert ["stop", "-s", "m-s-abc123"] in stop_cmds
        assert colab.orphan_endpoints == []
        assert colab.orphan_detected is False
        assert colab.gpu_active is False

    asyncio.run(scenario())


# ==============================================================================
# 7. [P2-1 / P2-3] Paired client_id/secret validation, reauth_required, scope/team_drive, RCLONE_CONFIG & 53682
# ==============================================================================


def test_cli7_rclone_creds_validation_preserve_ini_fields_and_53682_diag(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    gdrive: DriveManager = isolated_env["gdrive"]
    hub: LogHub = isolated_env["hub"]
    rclone_conf: Path = isolated_env["rclone_conf"]
    cfg = cfg_mod.load_config()

    # Seed rclone.conf with custom scope + team_drive
    cp = configparser.ConfigParser(interpolation=None)
    cp.add_section("gdrive")
    cp.set("gdrive", "type", "drive")
    cp.set("gdrive", "scope", "drive.file")
    cp.set("gdrive", "team_drive", "0ABSharedTeamDrive")
    cp.set("gdrive", "token", '{"access_token":"t0"}')
    with rclone_conf.open("w", encoding="utf-8") as fp:
        cp.write(fp)

    # _write_remote_token preserves custom scope & team_drive
    cfg_paired = cfg.model_copy(update={"rclone_client_id": "cid-1", "rclone_client_secret": "sec-1"})
    gdrive._write_remote_token(cfg_paired, '{"access_token":"t1"}')
    cp_after = configparser.ConfigParser(interpolation=None)
    cp_after.read(rclone_conf, encoding="utf-8")
    assert cp_after.get("gdrive", "scope") == "drive.file"
    assert cp_after.get("gdrive", "team_drive") == "0ABSharedTeamDrive"

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        # Partial client_id without previously saved secret -> HTTP 400
        bad_cfg = cfg_mod.load_config().model_dump()
        bad_cfg["rclone_client_id"] = "cid-only"
        bad_cfg["rclone_client_secret"] = ""
        r_bad = client.put("/api/config", json=bad_cfg, headers=HDRS)
        assert r_bad.status_code == 400

        # Paired credentials change when remote exists -> HTTP 200 + reauth_required=True
        ok_cfg = cfg_mod.load_config().model_dump()
        ok_cfg["rclone_client_id"] = "cid-new"
        ok_cfg["rclone_client_secret"] = "sec-new"
        r_ok = client.put("/api/config", json=ok_cfg, headers=HDRS)
        assert r_ok.status_code == 200
        assert r_ok.json()["reauth_required"] is True

    # start_auth keeps cmd[:4], injects RCLONE_CONFIG, and emits Chinese 53682 error
    captured: dict[str, Any] = {}
    monkeypatch.setattr(gdrive, "_resolve_rclone", lambda: "rclone")

    async def fail_53682_spawn(*args, **kwargs):
        captured["args"] = [str(a) for a in args]
        captured["env"] = dict(kwargs.get("env") or {})
        return _StreamLinesProc(
            95401,
            [b"Failed to configure token: listen tcp 127.0.0.1:53682: bind: address already in use\n"],
            returncode=1,
        )

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fail_53682_spawn)

    async def run_auth_err() -> None:
        await gdrive.start_auth(cfg_mod.load_config(), timeout=5.0)
        assert gdrive._auth_reader_task is not None
        await asyncio.wait_for(gdrive._auth_reader_task, timeout=2.0)

    asyncio.run(run_auth_err())
    assert captured["args"][:4] == ["rclone", "authorize", "--", "drive"]
    assert captured["args"][4:6] == ["cid-new", "sec-new"]
    assert captured["env"].get("RCLONE_CONFIG") == str(rclone_conf)
    assert any(
        "53682" in e["message"] and "占用" in e["message"] and e["level"] == "error"
        for e in hub.recent_logs(20)
    )


# ==============================================================================
# 8. [P2-2 / P2-4] Duplicate filenames list match, local-encoding download count, HTTP proxy contract
# ==============================================================================


def test_cli8_duplicate_remote_files_fullwidth_download_count_and_http_proxy_contract(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    gdrive: DriveManager = isolated_env["gdrive"]
    colab: ColabManager = isolated_env["colab"]
    hub: LogHub = isolated_env["hub"]
    tmp_path: Path = isolated_env["tmp_path"]
    cfg = cfg_mod.load_config()

    # 1. wait_for_remote_files matches when matching entry comes BEFORE stale duplicate entry
    async def dup_lsjson(_cfg, remote_subpath: str, **_kw):
        return [
            {"Path": "song.wav", "Name": "song.wav", "Size": 200, "Hashes": {"MD5": "goodmd5"}},
            {"Path": "song.wav", "Name": "song.wav", "Size": 100, "Hashes": {"MD5": "oldmd5"}},
        ]

    monkeypatch.setattr(gdrive, "_lsjson", dup_lsjson)
    ok_empty = asyncio.run(
        gdrive.wait_for_remote_files(
            cfg,
            "",
            [{"rel_path": "De-reverb/b1/song.wav", "size": 200, "md5": "goodmd5"}],
            timeout=1.0,
            interval=0.01,
        )
    )
    assert ok_empty is True
    ok_scoped = asyncio.run(
        gdrive.wait_for_remote_files(
            cfg,
            "推理后音频/b1",
            [{"rel_path": "song.wav", "size": 200, "md5": "goodmd5"}],
            timeout=1.0,
            interval=0.01,
        )
    )
    assert ok_scoped is True
    assert any("同名重复文件" in e["message"] and e["level"] == "warn" for e in hub.recent_logs(20))

    # 1b. apply_gender_grouping emits duplicate rel_path warning when Drive returns duplicate entries
    async def dup_list_dry(_cfg, _batch):
        return {
            "ok": True,
            "batch_name": "b_dup",
            "exists": True,
            "files": [
                {"filename": "same.wav", "rel_path": "same.wav", "group": "unassigned"},
                {"filename": "same.wav", "rel_path": "same.wav", "group": "unassigned"},
            ],
        }

    async def noop_move(_cfg, _args, **_kw):
        return 0, "", ""

    monkeypatch.setattr(gdrive, "list_dry_vocals", dup_list_dry)
    monkeypatch.setattr(gdrive, "_run_rclone", noop_move)
    asyncio.run(gdrive.apply_gender_grouping(cfg, "b_dup", {"same.wav": "male"}))
    assert any("同路径同名重复文件" in e["message"] and e["level"] == "warn" for e in hub.recent_logs(20))

    # 2. download_outputs counts Windows fullwidth-escaped files both on first write and repeat run
    dl_dest = tmp_path / "dl_escaped"

    async def fake_list_outputs(_cfg, _batch):
        return {
            "ok": True,
            "files": [{"filename": "song:v1?.wav", "size_bytes": 128}],
        }

    async def fake_copy_rclone(_cfg, extra_args, **_kw):
        assert extra_args[0] == "copy"
        escaped_local = dl_dest / "song：v1？.wav"
        escaped_local.write_bytes(b"a" * 128)
        return 0, "", ""

    monkeypatch.setattr(gdrive, "list_outputs", fake_list_outputs)
    monkeypatch.setattr(gdrive, "_run_rclone", fake_copy_rclone)

    dl_res1 = asyncio.run(gdrive.download_outputs(cfg, "b1", dl_dest))
    assert dl_res1["file_count"] == 1
    # Repeat run when escaped file is unchanged -> still file_count == 1
    dl_res2 = asyncio.run(gdrive.download_outputs(cfg, "b1", dl_dest))
    assert dl_res2["file_count"] == 1

    # 3. Proxy contract: _build_env injects HTTP_PROXY/HTTPS_PROXY + lowercase and clears ALL_PROXY
    monkeypatch.setenv("ALL_PROXY", "socks5://127.0.0.1:9999")
    monkeypatch.setenv("all_proxy", "socks5://127.0.0.1:9999")
    http_cfg = cfg.model_copy(update={"proxy_url": "http://127.0.0.1:7897"})
    for env in (colab._build_env(http_cfg), gdrive._build_env(http_cfg)):
        assert "ALL_PROXY" not in env
        assert "all_proxy" not in env
        assert env["HTTP_PROXY"] == "http://127.0.0.1:7897"
        assert env["HTTPS_PROXY"] == "http://127.0.0.1:7897"
        assert env["http_proxy"] == "http://127.0.0.1:7897"
        assert env["https_proxy"] == "http://127.0.0.1:7897"

    socks_cfg = cfg.model_copy(update={"proxy_url": "socks5://127.0.0.1:10808"})
    for env in (colab._build_env(socks_cfg), gdrive._build_env(socks_cfg)):
        assert "ALL_PROXY" not in env
        assert "all_proxy" not in env
        assert "HTTP_PROXY" not in env
        assert "HTTPS_PROXY" not in env
