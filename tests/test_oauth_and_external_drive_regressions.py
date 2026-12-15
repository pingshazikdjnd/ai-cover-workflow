from __future__ import annotations

import asyncio
import configparser
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend import config as cfg_mod
from backend import drive_manager as dm_mod
from backend import server as srv_mod
from backend.config import AppConfig
from backend.drive_manager import DriveManager, parse_drive_folder_id, parse_drive_folder_ref
from backend.jobs import LogHub

ROOT = Path(__file__).resolve().parent.parent
HDRS = {"X-Requested-With": "ai-cover-console"}


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolates config, rclone.conf, GPU state, and server globals from the repo root."""
    cfg_file = tmp_path / "config.json"
    dl_dir = tmp_path / "downloads"
    dl_dir.mkdir(parents=True, exist_ok=True)
    rclone_conf = tmp_path / "rclone.conf"

    orig_cfg = AppConfig(download_dir=str(dl_dir))
    cfg_file.write_text(json.dumps(orig_cfg.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")

    monkeypatch.setattr(cfg_mod, "CONFIG_PATH", cfg_file)
    monkeypatch.setattr(cfg_mod, "GPU_STATE_PATH", tmp_path / ".gpu_state.json")
    monkeypatch.setattr(cfg_mod, "GPU_REAPER_LOG_PATH", tmp_path / ".gpu_reaper.log")
    monkeypatch.setattr(cfg_mod, "DOWNLOADS_DIR", dl_dir)
    monkeypatch.setattr(cfg_mod, "UPLOAD_TMP_DIR", tmp_path / ".tmp_uploads")
    monkeypatch.setattr(cfg_mod, "RCLONE_CONF", rclone_conf)
    monkeypatch.setattr(dm_mod, "RCLONE_CONF", rclone_conf)
    monkeypatch.setattr(srv_mod, "DOWNLOADS_DIR", dl_dir)
    monkeypatch.setattr(srv_mod, "UPLOAD_TMP_DIR", tmp_path / ".tmp_uploads")
    monkeypatch.setattr(srv_mod, "_shutdown_triggered", False)
    monkeypatch.setattr(srv_mod, "spawn_detached_gpu_reaper", lambda *_a, **_kw: None)

    fresh_hub = LogHub()
    fresh_colab = srv_mod.ColabManager(fresh_hub)
    fresh_gdrive = DriveManager(fresh_hub)
    monkeypatch.setattr(srv_mod, "hub", fresh_hub)
    monkeypatch.setattr(srv_mod, "colab", fresh_colab)
    monkeypatch.setattr(srv_mod, "gdrive", fresh_gdrive)

    yield {
        "tmp_path": tmp_path,
        "cfg_file": cfg_file,
        "dl_dir": dl_dir,
        "rclone_conf": rclone_conf,
        "hub": fresh_hub,
        "colab": fresh_colab,
        "gdrive": fresh_gdrive,
    }


def _seed_rclone_conf(
    rclone_conf: Path,
    *,
    remote: str = "gdrive",
    token: str = '{"access_token":"secret-access-tok","refresh_token":"secret-refresh-tok"}',
    client_id: str = "",
    client_secret: str = "",
) -> None:
    cp = configparser.ConfigParser(interpolation=None)
    cp.add_section(remote)
    cp.set(remote, "type", "drive")
    cp.set(remote, "scope", "drive")
    cp.set(remote, "token", token)
    if client_id:
        cp.set(remote, "client_id", client_id)
    if client_secret:
        cp.set(remote, "client_secret", client_secret)
    with rclone_conf.open("w", encoding="utf-8") as fp:
        cp.write(fp)


class _FakeAuthProc:
    def __init__(self, pid: int, lines: list[bytes], returncode: int = 0) -> None:
        self.pid = pid
        self._lines = list(lines)
        self.returncode: int | None = None
        self._final_rc = returncode

        class _Stdout:
            def __init__(self, outer: "_FakeAuthProc") -> None:
                self._outer = outer

            async def readline(self) -> bytes:
                if self._outer._lines:
                    return self._outer._lines.pop(0)
                return b""

        self.stdout = _Stdout(self)

    async def wait(self) -> int:
        self.returncode = self._final_rc
        return self._final_rc

    def terminate(self) -> None:
        self.returncode = -1

    def kill(self) -> None:
        self.returncode = -9


def test_oauth_modes_cache_override_and_no_secret_leak(isolated_env, monkeypatch: pytest.MonkeyPatch) -> None:
    gdrive: DriveManager = isolated_env["gdrive"]
    colab = isolated_env["colab"]
    rclone_conf: Path = isolated_env["rclone_conf"]

    monkeypatch.setattr(gdrive, "is_installed", lambda: True)

    async def fake_colab_status(_cfg, **_kw):
        return {
            "installed": True,
            "logged_in": False,
            "checking": False,
            "email": None,
            "session_active": False,
            "drive_mounted": False,
        }

    monkeypatch.setattr(colab, "get_account_status", fake_colab_status)

    async def fake_run_rclone(_cfg, extra_args, **_kw):
        if extra_args and extra_args[0] == "about":
            return 0, json.dumps({"total": 10 * 1024**3, "used": 2 * 1024**3, "free": 8 * 1024**3}), ""
        return 0, "", ""

    async def fake_email(_cfg):
        return "user@example.com"

    monkeypatch.setattr(gdrive, "_run_rclone", fake_run_rclone)
    monkeypatch.setattr(gdrive, "_fetch_drive_user_email", fake_email)

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        # 1. unlinked when rclone.conf missing
        st_unlinked = client.get("/api/status", params={"fast": "0"}).json()["status"]["gdrive"]
        assert st_unlinked["oauth_mode"] == "unlinked"
        assert st_unlinked["using_custom_client_id"] is False
        assert st_unlinked["oauth_reauth_pending"] is False

        # 2. shared_active when rclone.conf has token without custom creds and config.json is blank
        _seed_rclone_conf(rclone_conf)
        st_shared = client.get("/api/status", params={"fast": "0", "force": "1"}).json()["status"]["gdrive"]
        assert st_shared["connected"] is True
        assert st_shared["oauth_mode"] == "shared_active"
        assert st_shared["using_custom_client_id"] is False
        assert st_shared["oauth_reauth_pending"] is False

        # 3. Even if _status_cache is warm, changing config.json creds flips cached status immediately to pending_reauth
        cfg = cfg_mod.load_config()
        cfg.rclone_client_id = "my-custom-cid.apps.googleusercontent.com"
        cfg.rclone_client_secret = "GOCSPX-super-secret-value"
        cfg_mod.save_config(cfg)

        r_cached_pending = client.get("/api/status", params={"fast": "1"})
        assert r_cached_pending.status_code == 200
        body_text = r_cached_pending.text
        assert "GOCSPX-super-secret-value" not in body_text
        assert "secret-access-tok" not in body_text
        assert "secret-refresh-tok" not in body_text
        st_pending = r_cached_pending.json()["status"]["gdrive"]
        assert st_pending["oauth_mode"] == "pending_reauth"
        assert st_pending["using_custom_client_id"] is False
        assert st_pending["oauth_reauth_pending"] is True

        # 4. custom_active once rclone.conf stores the same custom client_id & client_secret
        _seed_rclone_conf(
            rclone_conf,
            client_id="my-custom-cid.apps.googleusercontent.com",
            client_secret="GOCSPX-super-secret-value",
        )
        st_custom = client.get("/api/status", params={"fast": "0", "force": "1"}).json()["status"]["gdrive"]
        assert st_custom["oauth_mode"] == "custom_active"
        assert st_custom["using_custom_client_id"] is True
        assert st_custom["oauth_reauth_pending"] is False
        assert "GOCSPX-super-secret-value" not in json.dumps(st_custom, ensure_ascii=False)

        r_cfg = client.get("/api/config")
        assert r_cfg.status_code == 200
        assert r_cfg.json()["has_rclone_client_secret"] is True
        assert "GOCSPX-super-secret-value" not in r_cfg.text


def test_custom_oauth_auth_prompt_and_drive_error_diagnostics(isolated_env, monkeypatch: pytest.MonkeyPatch) -> None:
    gdrive: DriveManager = isolated_env["gdrive"]
    hub: LogHub = isolated_env["hub"]
    rclone_conf: Path = isolated_env["rclone_conf"]

    monkeypatch.setattr(gdrive, "_resolve_rclone", lambda: "rclone")
    monkeypatch.setattr(gdrive, "is_installed", lambda: True)

    cfg = cfg_mod.load_config()
    cfg.rclone_client_id = "cid-custom"
    cfg.rclone_client_secret = "sec-custom"
    cfg_mod.save_config(cfg)

    captured: dict[str, Any] = {}

    async def fake_spawn(*args, **kwargs):
        captured["args"] = [str(a) for a in args]
        captured["env"] = dict(kwargs.get("env") or {})
        return _FakeAuthProc(
            91234,
            [
                b"NOTICE: Please go to the following link: http://127.0.0.1:53682/auth?state=abc\n",
                b"Failed to configure token: error=redirect_uri_mismatch\n",
            ],
            returncode=1,
        )

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)

    async def _run_start_auth() -> dict[str, Any]:
        res = await gdrive.start_auth(cfg, timeout=5.0)
        assert gdrive._auth_reader_task is not None
        await asyncio.wait_for(gdrive._auth_reader_task, timeout=2.0)
        return res

    auth_res = asyncio.run(_run_start_auth())
    assert captured["args"] == ["rclone", "authorize", "--", "drive", "cid-custom", "sec-custom"]
    assert captured["env"]["RCLONE_CONFIG"] == str(rclone_conf)
    pending_msg = auth_res["pending_auth"]["message"]
    assert "Google 尚未验证此应用" in pending_msg
    assert "高级" in pending_msg
    assert auth_res["pending_auth"]["custom_oauth"] is True
    assert any("桌面应用" in e["message"] and e["level"] == "error" for e in hub.recent_logs(20))

    # Test get_status diagnostics across error categories
    _seed_rclone_conf(rclone_conf, client_id="cid-custom", client_secret="sec-custom")
    scenarios = [
        ("googleapi: Error 403: Google Drive API has not been used in project 123 (accessNotConfigured)", "启用 Google Drive API"),
        ("oauth2: cannot fetch token: 401 Unauthorized invalid_client", "不匹配或有误"),
        ("error 400: redirect_uri_mismatch", "桌面应用"),
        ("oauth2: cannot fetch token: 400 Bad Request invalid_grant: Token has been expired or revoked.", "Testing"),
    ]
    for err_text, expected_phrase in scenarios:
        async def fail_about(_cfg, _args, _err=err_text, **_kw):
            return 1, "", _err

        monkeypatch.setattr(gdrive, "_run_rclone", fail_about)
        st = asyncio.run(gdrive.get_status(cfg, force=True, fast=False))
        assert st["connected"] is False
        assert expected_phrase in st["error"]


def test_open_folder_stat_fallback_missing_and_leading_space_batch(isolated_env, monkeypatch: pytest.MonkeyPatch) -> None:
    gdrive: DriveManager = isolated_env["gdrive"]
    rclone_conf: Path = isolated_env["rclone_conf"]
    cfg = cfg_mod.load_config()

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        # Unlinked remote -> 400
        r_unlinked = client.post(
            "/api/drive/open-folder",
            json={"kind": "music", "create_if_missing": True},
            headers=HDRS,
        )
        assert r_unlinked.status_code == 400
        assert "请先完成 Google 云盘授权" in r_unlinked.json()["detail"]

        _seed_rclone_conf(rclone_conf)

        calls: list[list[str]] = []

        async def fake_run_rclone(_cfg, extra_args, **_kw):
            calls.append(list(extra_args))
            cmd = extra_args[0]
            if cmd == "mkdir":
                return 0, "", ""
            if cmd == "lsjson" and "--stat" in extra_args:
                target = extra_args[-1]
                if target.endswith(":music/ lead_batch"):
                    return 0, json.dumps({"Name": " lead_batch", "IsDir": True, "ID": "FOLDER_LEAD_123"}), ""
                if target.endswith(":De-reverb/fallback_batch"):
                    # Simulate --stat without ID so parent lsjson fallback is exercised
                    return 0, json.dumps({"Name": "fallback_batch", "IsDir": True}), ""
                if target.endswith(":推理后音频/missing_batch"):
                    return 3, "", "2026/12/14 ERROR : : error listing: directory not found"
                return 0, json.dumps({"Name": "music", "IsDir": True, "ID": "FOLDER_MUSIC_ROOT"}), ""
            if cmd == "lsjson":
                target = extra_args[1]
                if target == "gdrive:De-reverb":
                    return 0, json.dumps([{"Name": "fallback_batch", "IsDir": True, "ID": "FOLDER_FALLBACK_456"}]), ""
                return 0, "[]", ""
            return 0, "", ""

        monkeypatch.setattr(gdrive, "_run_rclone", fake_run_rclone)

        # 1. music root with create_if_missing=True -> mkdir + --stat ID
        r_music = client.post(
            "/api/drive/open-folder",
            json={"kind": "music", "create_if_missing": True},
            headers=HDRS,
        )
        assert r_music.status_code == 200
        assert r_music.json()["exists"] is True
        assert r_music.json()["folder_id"] == "FOLDER_MUSIC_ROOT"
        assert r_music.json()["url"] == "https://drive.google.com/drive/folders/FOLDER_MUSIC_ROOT"
        assert any(c[:2] == ["mkdir", "gdrive:music"] for c in calls)

        # 2. music_batch preserves leading space and records last_batch
        r_lead = client.post(
            "/api/drive/open-folder",
            json={"kind": "music_batch", "batch_name": " lead_batch", "create_if_missing": True},
            headers=HDRS,
        )
        assert r_lead.status_code == 200
        assert r_lead.json()["url"] == "https://drive.google.com/drive/folders/FOLDER_LEAD_123"
        assert cfg_mod.load_config().last_batch == " lead_batch"

        # 3. dereverb_batch falls back to parent lsjson when --stat lacks ID
        r_fb = client.post(
            "/api/drive/open-folder",
            json={"kind": "dereverb_batch", "batch_name": "fallback_batch", "create_if_missing": False},
            headers=HDRS,
        )
        assert r_fb.status_code == 200
        assert r_fb.json()["folder_id"] == "FOLDER_FALLBACK_456"
        assert r_fb.json()["url"] == "https://drive.google.com/drive/folders/FOLDER_FALLBACK_456"

        # 4. output_batch missing dir smoothly falls back to my-drive
        r_miss = client.post(
            "/api/drive/open-folder",
            json={"kind": "output_batch", "batch_name": "missing_batch", "create_if_missing": False},
            headers=HDRS,
        )
        assert r_miss.status_code == 200
        assert r_miss.json()["exists"] is False
        assert r_miss.json()["folder_id"] == ""
        assert r_miss.json()["url"] == "https://drive.google.com/drive/my-drive"


def test_loose_music_detection_safe_archive_and_nested_batch_detail(isolated_env, monkeypatch: pytest.MonkeyPatch) -> None:
    gdrive: DriveManager = isolated_env["gdrive"]
    rclone_conf: Path = isolated_env["rclone_conf"]
    _seed_rclone_conf(rclone_conf)

    # 1. list_batches separates directories and loose audio files (single music lsjson without --dirs-only)
    music_root_items: list[dict[str, Any]] = [
        {"Name": "nested_batch", "IsDir": True},
        {"Name": ".hidden", "IsDir": True},
        {"Name": "loose_b.wav", "IsDir": False, "Size": 2 * 1024 * 1024},
        {"Name": "loose_a.mp3", "IsDir": False, "Size": 1024 * 1024},
        {"Name": "readme.txt", "IsDir": False, "Size": 100},
    ]
    target_existing_items: list[dict[str, Any]] = []
    moveto_calls: list[list[str]] = []

    async def fake_run_rclone(_cfg, extra_args, **_kw):
        cmd = extra_args[0]
        if cmd == "mkdir":
            return 0, "", ""
        if cmd == "moveto":
            moveto_calls.append(list(extra_args))
            return 0, "", ""
        if cmd == "lsjson":
            target = extra_args[1]
            if target == "gdrive:music":
                assert "--dirs-only" not in extra_args
                return 0, json.dumps(music_root_items), ""
            if target == "gdrive:music/2026-01-01":
                return 0, json.dumps(target_existing_items), ""
            if target == "gdrive:music/nested_batch":
                assert "--files-only" not in extra_args
                return 0, json.dumps([
                    {"Name": "album_subdir", "IsDir": True},
                    {"Name": "songs_pack.zip", "IsDir": False, "Size": 5000},
                    {"Name": "notes.txt", "IsDir": False, "Size": 10},
                ]), ""
            return 0, "[]", ""
        return 0, "", ""

    monkeypatch.setattr(gdrive, "_run_rclone", fake_run_rclone)

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        r_list = client.get("/api/drive/batches")
        assert r_list.status_code == 200
        d_list = r_list.json()
        assert [b["name"] for b in d_list["batches"]] == ["nested_batch"]
        assert d_list["loose_music_count"] == 2
        assert [f["name"] for f in d_list["loose_music_files"]] == ["loose_a.mp3", "loose_b.wav"]

        # 2. Nested subdir & archive detected without incrementing music_count
        r_det = client.get("/api/drive/batch-detail", params={"batch_name": "nested_batch"})
        assert r_det.status_code == 200
        batch_obj = r_det.json()["batch"]
        assert batch_obj["music_count"] == 0
        assert batch_obj["music_subdirs"] == ["album_subdir"]
        assert batch_obj["music_archives"] == ["songs_pack.zip"]

        # 3. Conflict in target batch aborts archive before any moveto
        target_existing_items.append({"Name": "loose_a.mp3", "IsDir": False, "Size": 512})
        r_conflict = client.post(
            "/api/drive/archive-loose-music",
            json={"batch_name": "2026-01-01"},
            headers=HDRS,
        )
        assert r_conflict.status_code == 400
        assert "已存在同名文件" in r_conflict.json()["detail"]
        assert moveto_calls == []

        # 4. Duplicate filenames in music root abort archive before any moveto
        target_existing_items.clear()
        music_root_items.append({"Name": "loose_a.mp3", "IsDir": False, "Size": 2048})
        r_dup = client.post(
            "/api/drive/archive-loose-music",
            json={"batch_name": "2026-01-01"},
            headers=HDRS,
        )
        assert r_dup.status_code == 400
        assert "存在同名重复文件" in r_dup.json()["detail"]
        assert moveto_calls == []

        # 5. Clean loose files archive succeeds server-side and updates last_batch
        music_root_items.pop()
        r_ok = client.post(
            "/api/drive/archive-loose-music",
            json={"batch_name": "2026-01-01"},
            headers=HDRS,
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["moved_count"] == 2
        assert [c[:4] for c in moveto_calls] == [
            ["moveto", "gdrive:music/loose_a.mp3", "gdrive:music/2026-01-01/loose_a.mp3", "--immutable"],
            ["moveto", "gdrive:music/loose_b.wav", "gdrive:music/2026-01-01/loose_b.wav", "--immutable"],
        ]
        assert cfg_mod.load_config().last_batch == "2026-01-01"


def test_import_drive_folder_validation_and_server_side_copy(isolated_env, monkeypatch: pytest.MonkeyPatch) -> None:
    gdrive: DriveManager = isolated_env["gdrive"]
    hub: LogHub = isolated_env["hub"]
    rclone_conf: Path = isolated_env["rclone_conf"]
    _seed_rclone_conf(rclone_conf)

    assert parse_drive_folder_id("https://drive.google.com/drive/folders/1AbCdEfGhIjKlMnOpQrStUvWxYz?usp=sharing") == "1AbCdEfGhIjKlMnOpQrStUvWxYz"
    assert parse_drive_folder_id("https://drive.google.com/open?id=1AbCdEfGhIjKlMnOpQrStUvWxYz") == "1AbCdEfGhIjKlMnOpQrStUvWxYz"
    assert parse_drive_folder_ref("https://drive.google.com/drive/folders/1AbCdEfGhIjKlMnOpQrStUvWxYz?resourcekey=0-AbCd_123&usp=sharing") == (
        "1AbCdEfGhIjKlMnOpQrStUvWxYz",
        "0-AbCd_123",
    )
    assert parse_drive_folder_ref("https://drive.google.com/open?id=1AbCdEfGhIjKlMnOpQrStUvWxYz&ResourceKey=0-XyZ_999") == (
        "1AbCdEfGhIjKlMnOpQrStUvWxYz",
        "0-XyZ_999",
    )
    assert parse_drive_folder_ref("1AbCdEfGhIjKlMnOpQrStUvWxYz") == ("1AbCdEfGhIjKlMnOpQrStUvWxYz", "")
    with pytest.raises(ValueError):
        parse_drive_folder_id("https://evil.example.com/folders/1AbCdEfGhIjKlMnOpQrStUvWxYz")
    for bad_rk in ("0-abc,def", "0-abc:def", "0-abc=def"):
        with pytest.raises(ValueError):
            parse_drive_folder_ref(f"https://drive.google.com/drive/folders/1AbCdEfGhIjKlMnOpQrStUvWxYz?resourcekey={bad_rk}")

    captured: list[list[str]] = []
    lsjson_items: list[dict[str, Any]] = [
        {"Name": "track1.wav", "IsDir": False, "Size": 1024 * 1024},
    ]
    copied_by_rclone: list[str] = ["track1.wav"]

    async def fake_run_rclone(_cfg, extra_args, **kw):
        captured.append(list(extra_args))
        if extra_args and extra_args[0] == "lsjson":
            return 0, json.dumps(lsjson_items), ""
        tracker = kw.get("stream_tracker")
        if tracker is not None:
            for name in copied_by_rclone:
                tracker.handle_line(f"2026/12/15 10:00:00 INFO  : {name}: Copied (server-side copy)")
        return 0, "", ""

    monkeypatch.setattr(gdrive, "_run_rclone", fake_run_rclone)

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        r_bad = client.post(
            "/api/drive/import-folder",
            json={"folder_url": "not-a-drive-url", "batch_name": "shared_mix"},
            headers=HDRS,
        )
        assert r_bad.status_code == 400

        r_bad_rk = client.post(
            "/api/drive/import-folder",
            json={
                "folder_url": "https://drive.google.com/drive/folders/1AbCdEfGhIjKlMnOpQrStUvWxYz?resourcekey=bad,key=1",
                "batch_name": "shared_mix",
            },
            headers=HDRS,
        )
        assert r_bad_rk.status_code == 400

        r_ok = client.post(
            "/api/drive/import-folder",
            json={
                "folder_url": "https://drive.google.com/drive/u/0/folders/1AbCdEfGhIjKlMnOpQrStUvWxYz?resourcekey=0-KeyAbc_1",
                "batch_name": " shared_mix",
            },
            headers=HDRS,
        )
        assert r_ok.status_code == 200
        job_id = r_ok.json()["job"]["id"]
        deadline = time.monotonic() + 5.0
        while hub.jobs[job_id].status == "running" and time.monotonic() < deadline:
            time.sleep(0.01)
        assert hub.jobs[job_id].status == "succeeded"
        assert hub.jobs[job_id].result["copied_count"] == 1
        assert hub.jobs[job_id].result["source_audio_count"] == 1

        assert len(captured) == 2
        assert captured[0][:4] == ["lsjson", "--max-depth", "1", "--no-mimetype"]
        assert captured[0][-1] == "gdrive,root_folder_id=1AbCdEfGhIjKlMnOpQrStUvWxYz,resource_key=0-KeyAbc_1:"
        cmd = captured[1]
        assert cmd[0] == "copy"
        assert "--max-depth" in cmd and "1" in cmd
        assert "--ignore-case" in cmd
        assert "--server-side-across-configs" in cmd
        assert "--include" not in cmd
        filter_pairs = [(cmd[i], cmd[i + 1]) for i in range(len(cmd) - 1) if cmd[i] == "--filter"]
        assert filter_pairs[0] == ("--filter", "- .*")
        assert ("--filter", "+ *.wav") in filter_pairs[1:-1]
        assert filter_pairs[-1] == ("--filter", "- *")
        assert "--" in cmd
        assert cmd[-2:] == ["gdrive,root_folder_id=1AbCdEfGhIjKlMnOpQrStUvWxYz,resource_key=0-KeyAbc_1:", "gdrive:music/ shared_mix"]
        assert cfg_mod.load_config().last_batch == " shared_mix"

        # Scenario 2: Nested folder / archive only (0 top-level audio) -> fast fail without calling rclone copy and keeps last_batch intact
        captured.clear()
        lsjson_items[:] = [
            {"Name": "nested_album", "IsDir": True},
            {"Name": "pack.zip", "IsDir": False, "Size": 2048},
        ]
        r_empty = client.post(
            "/api/drive/import-folder",
            json={
                "folder_url": "https://drive.google.com/drive/folders/1AbCdEfGhIjKlMnOpQrStUvWxYz",
                "batch_name": "only_nested_batch",
            },
            headers=HDRS,
        )
        assert r_empty.status_code == 200
        empty_job_id = r_empty.json()["job"]["id"]
        deadline = time.monotonic() + 5.0
        while hub.jobs[empty_job_id].status == "running" and time.monotonic() < deadline:
            time.sleep(0.01)
        assert hub.jobs[empty_job_id].status == "failed"
        assert "顶层没有可复制的音频文件" in (hub.jobs[empty_job_id].error or "")
        assert "子目录或压缩包" in (hub.jobs[empty_job_id].error or "")
        assert len(captured) == 1
        assert captured[0][0] == "lsjson"
        assert cfg_mod.load_config().last_batch == " shared_mix"

        # Scenario 3: copied_count reflects real transfer count (0 skipped vs partial vs full)
        lsjson_items[:] = [
            {"Name": "song1.wav", "IsDir": False, "Size": 1024},
            {"Name": "song2.mp3", "IsDir": False, "Size": 2048},
        ]
        copied_by_rclone[:] = []
        res_zero = asyncio.run(gdrive.import_drive_folder(cfg_mod.load_config(), "1AbCdEfGhIjKlMnOpQrStUvWxYz", "count_zero"))
        assert res_zero["copied_count"] == 0
        assert res_zero["source_audio_count"] == 2
        assert any("本次实际复制 0 首" in e["message"] for e in hub.recent_logs(10))

        copied_by_rclone[:] = ["song1.wav"]
        res_partial = asyncio.run(gdrive.import_drive_folder(cfg_mod.load_config(), "1AbCdEfGhIjKlMnOpQrStUvWxYz", "count_partial"))
        assert res_partial["copied_count"] == 1
        assert res_partial["source_audio_count"] == 2
        assert any("实际复制 1 首，源目录共 2 首" in e["message"] for e in hub.recent_logs(10))


def test_rclone_stream_tracker_records_copied_variants() -> None:
    hub = LogHub()
    tracker = dm_mod._RcloneStreamTracker(
        hub,
        job_id=None,
        progress_range=None,
        progress_prefix="",
        expected_bytes=None,
        client_id_warned_jobs=[],
        single_file=False,
    )
    tracker.handle_line("2026/12/15 10:00:00 INFO  : a.wav: Copied (server-side copy)")
    tracker.handle_line("2026/12/15 10:00:01 INFO  : b.mp3: Copied (new)")
    tracker.handle_line("2026/12/15 10:00:02 INFO  : c.flac: Copied (replaced existing)")
    tracker.handle_line("2026/12/15 10:00:03 INFO  : a.wav: Copied (server-side copy)")
    assert tracker.copied_files == {"a.wav", "b.mp3", "c.flac"}
    assert hub.recent_logs(20) == []


def test_rclone_stream_tracker_preserves_copied_filename_whitespace() -> None:
    hub = LogHub()
    tracker = dm_mod._RcloneStreamTracker(
        hub,
        job_id=None,
        progress_range=None,
        progress_prefix="",
        expected_bytes=None,
        client_id_warned_jobs=[],
        single_file=False,
    )
    tracker.handle_line("2026/12/15 10:00:00 INFO  : a.wav: Copied (server-side copy)")
    tracker.handle_line("2026/12/15 10:00:01 INFO  :  a.wav: Copied (new)")
    tracker.handle_line("2026/12/15 10:00:02 INFO  : a.wav : Copied (replaced existing)")
    tracker.handle_line("2026/12/15 10:00:03 INFO  : a.wav: Copied (server-side copy)")
    tracker.handle_line("2026/12/15 10:00:04 INFO  :  a.wav: Copied (new)")
    assert tracker.copied_files == {"a.wav", " a.wav", "a.wav "}
    assert len(tracker.copied_files) == 3
    assert hub.recent_logs(20) == []


def test_readme_custom_drive_oauth_anchor_and_link() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    assert '<a id="custom-drive-oauth"></a>' in readme
    assert "https://github.com/pingshazikdjnd/ai-cover-workflow#custom-drive-oauth" in html
    assert "#custom-drive-oauth" in readme


def test_frontend_oauth_json_and_external_drive_flows(tmp_path: Path) -> None:
    js_path = ROOT / "frontend" / "app.js"
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("Node.js not found on PATH; skipping frontend VM verification")
    chk = subprocess.run([node_bin, "--check", str(js_path)], capture_output=True, text=True, check=False, timeout=30)
    assert chk.returncode == 0, chk.stderr

    harness = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const src = fs.readFileSync(process.argv[2], "utf8");
const fetches = [];
const openedTabs = [];
const winListeners = {};
const docListeners = {};

function makeEl(id = "") {
  const classes = new Set();
  const listeners = {};
  let _innerHTML = "";
  const el = {
    id,
    get innerHTML() { return _innerHTML; },
    set innerHTML(v) {
      _innerHTML = String(v ?? "");
      if (_innerHTML === "") el.children.length = 0;
    },
    textContent: "",
    value: "",
    href: "",
    title: "",
    disabled: false,
    checked: false,
    open: false,
    children: [],
    className: "",
    placeholder: "",
    onclick: null,
    dataset: {},
    style: { setProperty() {} },
    classList: {
      add(...cs) { cs.forEach((c) => classes.add(c)); },
      remove(...cs) { cs.forEach((c) => classes.delete(c)); },
      toggle(c, force) {
        if (force === undefined) {
          if (classes.has(c)) classes.delete(c); else classes.add(c);
        } else if (force) classes.add(c); else classes.delete(c);
      },
      contains(c) { return classes.has(c); },
    },
    appendChild(child) { el.children.push(child); },
    remove() {},
    focus() {},
    addEventListener(ev, fn) { (listeners[ev] = listeners[ev] || []).push(fn); },
    async dispatch(ev, evtObj = {}) {
      for (const fn of listeners[ev] || []) {
        await fn({ target: el, preventDefault() {}, ...evtObj });
      }
    },
    getBoundingClientRect() { return { height: 58 }; },
  };
  return el;
}
const els = new Map();
const getEl = (id) => {
  if (!els.has(id)) els.set(id, makeEl(id));
  return els.get(id);
};

let refreshBatchList = [{ name: "existing_batch", summary_only: true, has_music: true }];
const ctx = {
  console,
  setTimeout: () => 1,
  clearTimeout() {},
  setInterval: () => 1,
  clearInterval() {},
  Date,
  Math,
  JSON,
  Promise,
  Headers,
  AbortController,
  structuredClone: typeof structuredClone === "function" ? structuredClone : (v) => JSON.parse(JSON.stringify(v)),
  encodeURIComponent,
  decodeURIComponent,
  crypto: { randomUUID: () => "oauth-ext-tab" },
  window: {
    addEventListener(ev, fn) { (winListeners[ev] = winListeners[ev] || []).push(fn); },
    open(url, target) {
      const win = { location: { href: url }, target, opener: ctx.window, closed: false, close() { this.closed = true; } };
      openedTabs.push(win);
      return win;
    },
    location: { reload() {} },
  },
  document: {
    hidden: false,
    activeElement: null,
    body: makeEl("body"),
    hasFocus: () => !ctx.document.hidden,
    getElementById: getEl,
    querySelector: () => null,
    querySelectorAll: () => [],
    createElement: () => makeEl(),
    addEventListener(ev, fn) { (docListeners[ev] = docListeners[ev] || []).push(fn); },
    documentElement: { setAttribute() {}, getAttribute() { return "light"; }, style: { setProperty() {} } },
  },
  localStorage: { getItem: () => null, setItem() {} },
  EventSource: function () { return { onmessage: null, onerror: null }; },
  fetch: async (url, opts = {}) => {
    const body = opts.body ? JSON.parse(opts.body) : null;
    fetches.push({ url, method: opts.method || "GET", body });
    if (url.startsWith("/api/status")) {
      return {
        ok: true,
        status: 200,
        json: async () => ({
          status: ctx.__state.status,
          active_job: ctx.__state.activeJob,
          recent_jobs: ctx.__state.recentJobs || [],
        }),
      };
    }
    if (url === "/api/drive/open-folder") {
      return {
        ok: true,
        status: 200,
        json: async () => ({
          ok: true,
          exists: true,
          folder_id: "DRIVE_DIR_999",
          url: "https://drive.google.com/drive/folders/DRIVE_DIR_999",
        }),
      };
    }
    if (url.startsWith("/api/drive/batches")) {
      return {
        ok: true,
        status: 200,
        json: async () => ({
          ok: true,
          batches: refreshBatchList,
          loose_music_files: [{ name: "stray_song.wav", size_mb: 12.3 }],
          loose_music_count: 1,
        }),
      };
    }
    if (url.startsWith("/api/drive/batch-detail")) {
      return {
        ok: true,
        status: 200,
        json: async () => ({
          ok: true,
          batch: {
            name: "brand_new_batch",
            music_count: 0,
            music_subdirs: ["cd1"],
            music_archives: ["songs.zip"],
            vocal_count: 0,
            deharmony_count: 0,
            dereverb_total: 0,
            dereverb_male: 0,
            dereverb_female: 0,
            output_count: 0,
            summary_only: false,
          },
          dry_vocals: [],
          outputs: [],
          output_dir: "MyDrive/推理后音频/brand_new_batch",
        }),
      };
    }
    return { ok: true, status: 200, json: async () => ({ ok: true }) };
  },
};

vm.createContext(ctx);
vm.runInContext(src.replace(/init\(\);\s*$/, "\nthis.__state = state;"), ctx);

(async () => {
  ctx.bindEvents();
  ctx.__state.config = {
    rclone_client_id: "saved-cid",
    hf_model_repo: "",
    hf_model_repos: [],
    uvr: { stage1_vocal_model: "", stage2_karaoke_model: "", stage3_dereverb_model: "", output_format: "WAV" },
    folders: { music_dir: "music", vocal_sep_dir: "v", deharmony_dir: "h", dereverb_dir: "De-reverb", output_dir: "推理后音频", applio_backup_dir: "ApplioBackup" },
  };
  ctx.__state.autoLoadedOnce = true;
  ctx.__state.status = {
    logged_in: true,
    pending_auth: null,
    gdrive: { installed: true, connected: true, oauth_mode: "pending_reauth", oauth_reauth_pending: true },
  };

  // 1. OAuth badge & pending_reauth opens #cfgOAuthDetails and shows #btnReauthFromSettings
  ctx.openSettingsModal();
  assert.strictEqual(getEl("rcloneOAuthStatusBadge").textContent.includes("重新授权"), true);
  assert.strictEqual(getEl("btnReauthFromSettings").classList.contains("hidden"), false);
  assert.strictEqual(getEl("cfgOAuthDetails").open, true);
  assert.strictEqual(getEl("cfgClientId").value, "saved-cid");

  // 2. Web OAuth JSON is rejected and does NOT overwrite saved inputs
  const webRes = ctx.parseGoogleOAuthClientJson(JSON.stringify({ web: { client_id: "w-cid", client_secret: "w-sec" } }));
  assert.strictEqual(webRes.ok, false);
  assert.strictEqual(webRes.message.includes("Web 应用"), true);
  await getEl("cfgOAuthJsonFile").dispatch("change", {
    target: {
      value: "web.json",
      files: [{ text: async () => JSON.stringify({ web: { client_id: "w-cid", client_secret: "w-sec" } }) }],
    },
  });
  assert.strictEqual(getEl("cfgClientId").value, "saved-cid");
  assert.strictEqual(getEl("cfgOAuthJsonMsg").classList.contains("is-err"), true);

  // 3. Installed Desktop OAuth JSON fills both fields cleanly
  await getEl("cfgOAuthJsonFile").dispatch("change", {
    target: {
      value: "desktop.json",
      files: [{ text: async () => JSON.stringify({ installed: { client_id: "123-abc.apps.googleusercontent.com", client_secret: "GOCSPX-xyz" } }) }],
    },
  });
  assert.strictEqual(getEl("cfgClientId").value, "123-abc.apps.googleusercontent.com");
  assert.strictEqual(getEl("cfgClientSecret").value, "GOCSPX-xyz");
  assert.strictEqual(getEl("cfgOAuthJsonMsg").classList.contains("is-ok"), true);

  // 4. Cancelling settings modal restores saved creds & clears json message
  ctx.closeSettingsModal();
  assert.strictEqual(getEl("cfgClientId").value, "saved-cid");
  assert.strictEqual(getEl("cfgOAuthJsonMsg").classList.contains("hidden"), true);

  // 5. Normal focus/visibilitychange does NOT trigger /api/drive/batches
  ctx.document.hidden = true;
  for (const fn of winListeners.blur || []) fn();
  ctx.document.hidden = false;
  for (const fn of winListeners.focus || []) fn();
  assert.strictEqual(fetches.filter((f) => f.url.startsWith("/api/drive/batches")).length, 0);

  // 6. Clicking create-batch-and-upload opens folder tab synchronously and arms return refresh
  getEl("newDriveBatchName").value = "brand_new_batch";
  await getEl("btnCreateDriveBatchUpload").onclick();
  assert.strictEqual(openedTabs.length, 1);
  assert.strictEqual(openedTabs[0].opener, null);
  assert.strictEqual(openedTabs[0].location.href, "https://drive.google.com/drive/folders/DRIVE_DIR_999");
  assert.strictEqual(ctx.__state.pendingExternalDriveRefresh.armed, true);
  assert.strictEqual(ctx.__state.pendingExternalDriveRefresh.targetBatch, "brand_new_batch");

  // Leaving & returning triggers ONE refresh and auto-selects targetBatch + surfaces nested & loose notices
  refreshBatchList = [{ name: "brand_new_batch", summary_only: true, has_music: true }];
  ctx.document.hidden = true;
  for (const fn of docListeners.visibilitychange || []) fn();
  ctx.document.hidden = false;
  for (const fn of docListeners.visibilitychange || []) fn();
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  const batchFetches = fetches.filter((f) => f.url.startsWith("/api/drive/batches"));
  assert.strictEqual(batchFetches.length, 1);
  assert.strictEqual(ctx.__state.pendingExternalDriveRefresh.armed, false);
  assert.strictEqual(ctx.__state.activeBatch, "brand_new_batch");
  assert.strictEqual(getEl("looseMusicBanner").classList.contains("hidden"), false);
  assert.match(getEl("looseArchiveBatchName").value, /^\d{4}-\d{2}-\d{2}$/);
  assert.strictEqual(getEl("nestedMusicNotice").classList.contains("hidden"), false);
  assert.strictEqual(getEl("nestedMusicDetail").textContent.includes("cd1"), true);
  assert.strictEqual(getEl("nestedMusicDetail").textContent.includes("songs.zip"), true);

  // 7. Scenario [P1-2]: syncAfterJobSucceeded must NOT select ghost batch or unlock #btnRunUvr if missing in batches
  ctx.__state.batches = [{ name: "existing_batch", summary_only: true, has_music: true }];
  ctx.__state.activeBatch = "";
  ctx.renderStatus(ctx.__state.status, null);
  assert.strictEqual(getEl("btnRunUvr").disabled, true);
  refreshBatchList = [{ name: "existing_batch", summary_only: true, has_music: true }];
  await ctx.syncAfterJobSucceeded({
    id: "job-ghost-1",
    kind: "upload",
    status: "succeeded",
    title: "ghost",
    result: { batch_name: "missing_ghost_batch" },
  }, ctx.__state.status);
  assert.strictEqual(ctx.__state.activeBatch, "");
  assert.strictEqual(getEl("btnRunUvr").disabled, true);

  // 8. Scenario [P2-1]: Closing opened blank window before /api/drive/open-folder returns does NOT arm auto refresh
  ctx.__state.pendingExternalDriveRefresh = { armed: false, leftPage: false, targetBatch: "" };
  const origOpen = ctx.window.open;
  ctx.window.open = (u, t) => {
    const w = origOpen(u, t);
    w.closed = true;
    return w;
  };
  await ctx.openDriveFolderInNewTab({ kind: "music_batch", batch_name: "closed_tab_batch", create_if_missing: true }, "closed_tab_batch");
  assert.strictEqual(ctx.__state.pendingExternalDriveRefresh.armed, false);
  ctx.window.open = origOpen;

  // 9. Scenario [P2-1]: Switching from activeBatch "A" to newly created batch "B" skips batch-detail for "A"
  fetches.length = 0;
  ctx.__state.batches = [{ name: "A", summary_only: true, has_music: true }];
  ctx.__state.activeBatch = "A";
  getEl("newDriveBatchName").value = "B";
  await getEl("btnCreateDriveBatchUpload").onclick();
  refreshBatchList = [
    { name: "A", summary_only: true, has_music: true },
    { name: "B", summary_only: true, has_music: true },
  ];
  ctx.document.hidden = true;
  for (const fn of docListeners.visibilitychange || []) fn();
  ctx.document.hidden = false;
  for (const fn of docListeners.visibilitychange || []) fn();
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  const detailFetches = fetches.filter((f) => f.url.startsWith("/api/drive/batch-detail")).map((f) => f.url);
  assert.strictEqual(detailFetches.some((u) => u.includes("batch_name=A")), false);
  assert.strictEqual(detailFetches.some((u) => u.includes("batch_name=B")), true);

  // 10. Scenario [P2-2]: Unsaved OAuth inputs block #btnReauthFromSettings without clearing inputs or calling /api/drive/auth
  fetches.length = 0;
  ctx.__state.status.gdrive.oauth_mode = "pending_reauth";
  ctx.__state.status.gdrive.oauth_reauth_pending = true;
  ctx.openSettingsModal();
  await getEl("cfgOAuthJsonFile").dispatch("change", {
    target: {
      value: "unsaved.json",
      files: [{ text: async () => JSON.stringify({ installed: { client_id: "unsaved-cid.apps.googleusercontent.com", client_secret: "GOCSPX-unsaved" } }) }],
    },
  });
  getEl("btnReauthFromSettings").onclick();
  assert.strictEqual(getEl("settingsModal").classList.contains("hidden"), false);
  assert.strictEqual(getEl("cfgClientId").value, "unsaved-cid.apps.googleusercontent.com");
  assert.strictEqual(getEl("cfgClientSecret").value, "GOCSPX-unsaved");
  assert.strictEqual(getEl("cfgOAuthJsonMsg").classList.contains("is-warn"), true);
  assert.strictEqual(fetches.some((f) => f.url === "/api/drive/auth"), false);

  // 11. Scenario [P1-1 fix]: archiveLooseMusic locks buttons in-flight and restores via renderStatus on success & error
  ctx.__state.status = {
    logged_in: true,
    pending_auth: null,
    gdrive: { installed: true, connected: true, oauth_mode: "shared_active", oauth_reauth_pending: false },
  };
  ctx.__state.activeJob = null;
  ctx.__state.looseMusicFiles = [{ name: "stray_song.wav", size_mb: 12.3 }];
  const origFetch = ctx.fetch;
  let resolveArchive;
  let archiveShouldFail = false;
  ctx.fetch = async (url, opts = {}) => {
    if (url === "/api/drive/archive-loose-music") {
      const body = opts.body ? JSON.parse(opts.body) : null;
      fetches.push({ url, method: opts.method || "GET", body });
      if (archiveShouldFail) {
        return {
          ok: false,
          status: 400,
          json: async () => ({ detail: "目标批次已存在同名文件" }),
        };
      }
      return await new Promise((resolve) => { resolveArchive = resolve; });
    }
    if (url.startsWith("/api/drive/batch-detail") && url.includes("archived_ok")) {
      const body = opts.body ? JSON.parse(opts.body) : null;
      fetches.push({ url, method: opts.method || "GET", body });
      return {
        ok: true,
        status: 200,
        json: async () => ({
          ok: true,
          batch: {
            name: "archived_ok",
            music_count: 1,
            music_subdirs: [],
            music_archives: [],
            vocal_count: 0,
            deharmony_count: 0,
            dereverb_total: 0,
            dereverb_male: 0,
            dereverb_female: 0,
            output_count: 0,
            summary_only: false,
          },
          dry_vocals: [],
          outputs: [],
          output_dir: "MyDrive/推理后音频/archived_ok",
        }),
      };
    }
    return await origFetch(url, opts);
  };

  refreshBatchList = [{ name: "archived_ok", summary_only: true, has_music: true }];
  getEl("looseArchiveBatchName").value = "archived_ok";
  const archiveOkPromise = ctx.archiveLooseMusic();
  assert.strictEqual(ctx.__state.savingGrouping, true);
  assert.strictEqual(getEl("btnArchiveLooseMusic").disabled, true);
  assert.strictEqual(getEl("btnRunUvr").disabled, true);
  resolveArchive({
    ok: true,
    status: 200,
    json: async () => ({ ok: true, batch_name: "archived_ok", moved_count: 1 }),
  });
  await archiveOkPromise;
  assert.strictEqual(ctx.__state.savingGrouping, false);
  assert.strictEqual(getEl("btnRunUvr").disabled, false);
  assert.strictEqual(getEl("btnRunApplio").disabled, false);
  assert.strictEqual(getEl("btnArchiveLooseMusic").disabled, false);
  const startUvrGuideBtn = getEl("guideActions").children.find((c) => c.textContent === "开始三段分离");
  assert.ok(startUvrGuideBtn, "Expected guide action button '开始三段分离'");
  assert.strictEqual(startUvrGuideBtn.disabled, false);

  fetches.length = 0;
  archiveShouldFail = true;
  getEl("looseArchiveBatchName").value = "archived_fail";
  await ctx.archiveLooseMusic();
  assert.strictEqual(fetches.some((f) => f.url === "/api/drive/batches"), true);
  assert.strictEqual(ctx.__state.savingGrouping, false);
  assert.strictEqual(getEl("btnRunUvr").disabled, false);
  assert.strictEqual(getEl("btnRunApplio").disabled, false);
  assert.strictEqual(getEl("btnArchiveLooseMusic").disabled, false);
  ctx.fetch = origFetch;

  // 12. Popup blocked preserves #newDriveBatchName while navigated tab clears it
  ctx.__state.pendingExternalDriveRefresh = { armed: false, leftPage: false, targetBatch: "" };
  const origWinOpen2 = ctx.window.open;
  ctx.window.open = () => null;
  getEl("newDriveBatchName").value = "blocked_batch_name";
  await getEl("btnCreateDriveBatchUpload").onclick();
  assert.strictEqual(getEl("newDriveBatchName").value, "blocked_batch_name");
  ctx.window.open = origWinOpen2;
  await getEl("btnCreateDriveBatchUpload").onclick();
  assert.strictEqual(getEl("newDriveBatchName").value, "");

  // 13. importDriveFolder failure does NOT pre-mutate state.config.last_batch; succeeded upload job updates it
  ctx.__state.config.last_batch = "keep_me";
  ctx.__state.inFlightAction = false;
  getEl("importDriveFolderUrl").value = "https://drive.google.com/drive/folders/1AbCdEfGhIjKlMnOpQrStUvWxYz";
  getEl("importDriveBatchName").value = "fail_import_batch";
  await ctx.importDriveFolder();
  assert.strictEqual(ctx.__state.config.last_batch, "keep_me");
  refreshBatchList = [{ name: "ok_import_batch", summary_only: true, has_music: true }];
  await ctx.syncAfterJobSucceeded({
    id: "job-import-ok-1",
    kind: "upload",
    status: "succeeded",
    title: "云端复制导入：ok_import_batch",
    result: { batch_name: "ok_import_batch", copied_count: 2 },
  }, ctx.__state.status);
  assert.strictEqual(ctx.__state.config.last_batch, "ok_import_batch");

  // 14. Unsaved grouping defers automatic external drive return refresh & keeps hint visible
  fetches.length = 0;
  ctx.__state.hasUnsavedGrouping = true;
  ctx.__state.pendingExternalDriveRefresh = { armed: true, leftPage: true, targetBatch: "target_unsaved" };
  getEl("externalUploadReturnHint").classList.remove("hidden");
  await ctx.handleExternalDriveReturn();
  assert.strictEqual(ctx.__state.pendingExternalDriveRefresh.armed, true);
  assert.strictEqual(getEl("externalUploadReturnHint").classList.contains("hidden"), false);
  assert.strictEqual(fetches.filter((f) => f.url.startsWith("/api/drive/batches")).length, 0);
  ctx.__state.hasUnsavedGrouping = false;

  // 15. External return refresh aborts post-await batch override when user switches batch or workspace during await
  fetches.length = 0;
  let resolveBatchScan;
  const prevFetchForReturn = ctx.fetch;
  ctx.fetch = async (url, opts = {}) => {
    if (url.startsWith("/api/drive/batches")) {
      return await new Promise((resolve) => { resolveBatchScan = resolve; });
    }
    return await prevFetchForReturn(url, opts);
  };
  ctx.__state.batches = [
    { name: "batch_A", summary_only: true, has_music: true },
    { name: "batch_C", summary_only: true, has_music: true },
  ];
  ctx.__state.activeBatch = "batch_A";
  const extUserSelect = { armed: true, leftPage: true, targetBatch: "batch_B" };
  const retPromise1 = ctx._runExternalDriveRefresh(extUserSelect);
  // User clicks batch_C while refreshBatches is awaiting
  ctx.__state.selectSeq += 1;
  ctx.__state.activeBatch = "batch_C";
  resolveBatchScan({
    ok: true,
    status: 200,
    json: async () => ({
      ok: true,
      batches: [
        { name: "batch_A", summary_only: true, has_music: true },
        { name: "batch_B", summary_only: true, has_music: true },
        { name: "batch_C", summary_only: true, has_music: true },
      ],
      loose_music_files: [],
      loose_music_count: 0,
    }),
  });
  await retPromise1;
  assert.strictEqual(ctx.__state.activeBatch, "batch_C");

  // Workspace switch during await also cancels switching to old targetBatch
  ctx.__state.batches = [{ name: "batch_A", summary_only: true, has_music: true }];
  ctx.__state.activeBatch = "batch_A";
  const extWorkspace = { armed: true, leftPage: true, targetBatch: "batch_B" };
  const retPromise2 = ctx._runExternalDriveRefresh(extWorkspace);
  ctx.__state.lastDriveEmail = "other-user@example.com";
  resolveBatchScan({
    ok: true,
    status: 200,
    json: async () => ({
      ok: true,
      batches: [{ name: "batch_B", summary_only: true, has_music: true }],
      loose_music_files: [],
      loose_music_count: 0,
    }),
  });
  await retPromise2;
  assert.strictEqual(ctx.__state.activeBatch, "");
  ctx.fetch = prevFetchForReturn;
  ctx.__state.lastDriveEmail = "";

  // 16. Cancelled/closed modal during slow OAuth JSON read drops stale output without touching inputs or clearing newer value
  ctx.openSettingsModal();
  getEl("cfgClientId").value = "kept-cid";
  let resolveSlowJson;
  const slowTarget = {
    value: "slow.json",
    files: [{ text: () => new Promise((resolve) => { resolveSlowJson = resolve; }) }],
  };
  const jsonReadPromise = getEl("cfgOAuthJsonFile").dispatch("change", { target: slowTarget });
  ctx.closeSettingsModal();
  resolveSlowJson(JSON.stringify({ installed: { client_id: "stale-cid.apps.googleusercontent.com", client_secret: "GOCSPX-stale" } }));
  await jsonReadPromise;
  assert.strictEqual(getEl("cfgClientId").value, "saved-cid");
  assert.strictEqual(getEl("cfgOAuthJsonMsg").classList.contains("hidden"), true);
  assert.strictEqual(slowTarget.value, "slow.json");

  // 17. _runExternalDriveRefresh & manual refreshBatches preserve unsaved grouping edits made during await
  let resolveSlowBatches;
  const detailFetches17 = [];
  const prevFetch17 = ctx.fetch;
  ctx.fetch = async (url, opts = {}) => {
    if (url.startsWith("/api/drive/batches")) {
      return await new Promise((resolve) => { resolveSlowBatches = resolve; });
    }
    if (url.startsWith("/api/drive/batch-detail")) {
      detailFetches17.push(url);
      const q = new URL(`http://127.0.0.1${url}`).searchParams;
      const bName = q.get("batch_name") || "batch_A";
      return {
        ok: true,
        status: 200,
        json: async () => ({
          ok: true,
          batch: { name: bName, summary_only: false, has_music: true, music_count: 1, dry_count: 2 },
          dry_vocals: [],
          outputs: [],
        }),
      };
    }
    return await prevFetch17(url, opts);
  };

  // 17a. Cross-batch external return refresh while grouping becomes dirty mid-flight
  ctx.__state.batches = [
    { name: "batch_A", summary_only: false, has_music: true, music_count: 1, dry_count: 2 },
    { name: "batch_B", summary_only: true, has_music: true },
  ];
  ctx.__state.activeBatch = "batch_A";
  ctx.__state.hasUnsavedGrouping = false;
  detailFetches17.length = 0;
  const extCrossUnsaved = { armed: true, leftPage: true, targetBatch: "batch_B" };
  ctx.__state.pendingExternalDriveRefresh = extCrossUnsaved;
  const pCrossUnsaved = ctx._runExternalDriveRefresh(extCrossUnsaved);
  ctx.__state.hasUnsavedGrouping = true;
  resolveSlowBatches({
    ok: true,
    status: 200,
    json: async () => ({
      ok: true,
      batches: [
        { name: "batch_A", summary_only: true, has_music: true },
        { name: "batch_B", summary_only: true, has_music: true },
      ],
      loose_music_files: [],
      loose_music_count: 0,
    }),
  });
  await pCrossUnsaved;
  assert.strictEqual(ctx.__state.activeBatch, "batch_A");
  assert.strictEqual(ctx.__state.batches.find((b) => b.name === "batch_A").summary_only, false);
  assert.strictEqual(ctx.__state.hasUnsavedGrouping, true);
  assert.strictEqual(detailFetches17.length, 0);
  assert.strictEqual(extCrossUnsaved.armed, true);
  assert.strictEqual(extCrossUnsaved.leftPage, false);
  assert.strictEqual(extCrossUnsaved.targetBatch, "batch_B");
  assert.strictEqual(getEl("externalUploadReturnHint").classList.contains("hidden"), false);

  // 17b. Same-batch external return refresh while grouping becomes dirty mid-flight
  ctx.__state.batches = [{ name: "batch_A", summary_only: false, has_music: true, music_count: 1, dry_count: 2 }];
  ctx.__state.activeBatch = "batch_A";
  ctx.__state.hasUnsavedGrouping = false;
  detailFetches17.length = 0;
  const extSameUnsaved = { armed: true, leftPage: true, targetBatch: "batch_A" };
  ctx.__state.pendingExternalDriveRefresh = extSameUnsaved;
  const pSameUnsaved = ctx._runExternalDriveRefresh(extSameUnsaved);
  ctx.__state.hasUnsavedGrouping = true;
  resolveSlowBatches({
    ok: true,
    status: 200,
    json: async () => ({
      ok: true,
      batches: [{ name: "batch_A", summary_only: true, has_music: true }],
      loose_music_files: [],
      loose_music_count: 0,
    }),
  });
  await pSameUnsaved;
  assert.strictEqual(ctx.__state.activeBatch, "batch_A");
  assert.strictEqual(ctx.__state.batches.find((b) => b.name === "batch_A").summary_only, false);
  assert.strictEqual(ctx.__state.hasUnsavedGrouping, true);
  assert.strictEqual(detailFetches17.length, 0);
  assert.strictEqual(extSameUnsaved.armed, true);
  assert.strictEqual(extSameUnsaved.leftPage, false);
  assert.strictEqual(extSameUnsaved.targetBatch, "batch_A");
  assert.strictEqual(getEl("externalUploadReturnHint").classList.contains("hidden"), false);

  // 17c. Manual refreshBatches(false) while grouping becomes dirty mid-flight keeps draft & non-summary detail
  ctx.__state.batches = [{ name: "batch_A", summary_only: false, has_music: true, music_count: 1, dry_count: 2 }];
  ctx.__state.activeBatch = "batch_A";
  ctx.__state.hasUnsavedGrouping = false;
  detailFetches17.length = 0;
  getEl("toastContainer").children.length = 0;
  const pManualUnsaved = ctx.refreshBatches(false);
  ctx.__state.hasUnsavedGrouping = true;
  resolveSlowBatches({
    ok: true,
    status: 200,
    json: async () => ({
      ok: true,
      batches: [{ name: "batch_A", summary_only: true, has_music: true }],
      loose_music_files: [],
      loose_music_count: 0,
    }),
  });
  await pManualUnsaved;
  assert.strictEqual(ctx.__state.batches.find((b) => b.name === "batch_A").summary_only, false);
  assert.strictEqual(ctx.__state.hasUnsavedGrouping, true);
  assert.strictEqual(detailFetches17.length, 0);
  assert.strictEqual(
    getEl("toastContainer").children.some((t) => t.textContent.includes("未保存的男/女声分组修改")),
    true,
  );

  // 17d. Clean state (no unsaved grouping) still reloads same batch and switches to targetBatch
  ctx.__state.hasUnsavedGrouping = false;
  detailFetches17.length = 0;
  const extCleanSame = { armed: true, leftPage: true, targetBatch: "batch_A" };
  ctx.__state.pendingExternalDriveRefresh = extCleanSame;
  const pCleanSame = ctx._runExternalDriveRefresh(extCleanSame);
  resolveSlowBatches({
    ok: true,
    status: 200,
    json: async () => ({
      ok: true,
      batches: [
        { name: "batch_A", summary_only: true, has_music: true },
        { name: "batch_B", summary_only: true, has_music: true },
      ],
      loose_music_files: [],
      loose_music_count: 0,
    }),
  });
  await pCleanSame;
  assert.strictEqual(ctx.__state.activeBatch, "batch_A");
  assert.strictEqual(detailFetches17.some((u) => u.includes("batch_name=batch_A")), true);

  detailFetches17.length = 0;
  const extCleanCross = { armed: true, leftPage: true, targetBatch: "batch_B" };
  ctx.__state.pendingExternalDriveRefresh = extCleanCross;
  const pCleanCross = ctx._runExternalDriveRefresh(extCleanCross);
  resolveSlowBatches({
    ok: true,
    status: 200,
    json: async () => ({
      ok: true,
      batches: [
        { name: "batch_A", summary_only: true, has_music: true },
        { name: "batch_B", summary_only: true, has_music: true },
      ],
      loose_music_files: [],
      loose_music_count: 0,
    }),
  });
  await pCleanCross;
  assert.strictEqual(ctx.__state.activeBatch, "batch_B");
  assert.strictEqual(detailFetches17.some((u) => u.includes("batch_name=batch_B")), true);
  ctx.fetch = prevFetch17;

  // 18. Stale-workspace last_batch_updated === false guards in syncAfterJobSucceeded & archiveLooseMusic
  const batchesCalls18 = [];
  const detailCalls18 = [];
  let mockArchiveResp18 = { ok: true, batch_name: "old_B", moved_count: 1, last_batch_updated: false };
  const prevFetch18 = ctx.fetch;
  ctx.fetch = async (url, opts = {}) => {
    if (url.startsWith("/api/drive/batches")) {
      batchesCalls18.push(url);
      return {
        ok: true,
        status: 200,
        json: async () => ({
          ok: true,
          batches: [
            { name: "old_B", summary_only: true, has_music: true },
            { name: "new_active", summary_only: true, has_music: true },
          ],
          loose_music_files: [],
          loose_music_count: 0,
        }),
      };
    }
    if (url.startsWith("/api/drive/batch-detail")) {
      detailCalls18.push(url);
      const q = new URL(`http://127.0.0.1${url}`).searchParams;
      const bName = q.get("batch_name") || "old_B";
      return {
        ok: true,
        status: 200,
        json: async () => ({
          ok: true,
          batch: { name: bName, summary_only: false, has_music: true, music_count: 1, dry_count: 0 },
          dry_vocals: [],
          outputs: [],
        }),
      };
    }
    if (url === "/api/drive/archive-loose-music") {
      return { ok: true, status: 200, json: async () => mockArchiveResp18 };
    }
    return await prevFetch18(url, opts);
  };

  // 18a. syncAfterJobSucceeded ignores upload job with last_batch_updated === false even if same-named batch exists
  ctx.__state.config.last_batch = "new_ws_default";
  ctx.__state.batches = [
    { name: "old_B", summary_only: true, has_music: true },
    { name: "new_active", summary_only: true, has_music: true },
  ];
  ctx.__state.activeBatch = "new_active";
  batchesCalls18.length = 0;
  detailCalls18.length = 0;
  await ctx.syncAfterJobSucceeded({
    id: "job-stale-upload-1",
    kind: "upload",
    status: "succeeded",
    title: "云端复制导入：old_B",
    result: { batch_name: "old_B", copied_count: 1, last_batch_updated: false },
  }, ctx.__state.status);
  assert.strictEqual(ctx.__state.config.last_batch, "new_ws_default");
  assert.strictEqual(ctx.__state.activeBatch, "new_active");
  assert.strictEqual(batchesCalls18.length, 0);
  assert.strictEqual(detailCalls18.length, 0);

  // 18b. archiveLooseMusic ignores state.config.last_batch and batch switching when last_batch_updated === false
  ctx.__state.inFlightAction = false;
  ctx.__state.savingGrouping = false;
  getEl("toastContainer").children.length = 0;
  mockArchiveResp18 = { ok: true, batch_name: "old_B", moved_count: 1, last_batch_updated: false };
  getEl("looseArchiveBatchName").value = "old_B";
  await ctx.archiveLooseMusic();
  assert.strictEqual(ctx.__state.config.last_batch, "new_ws_default");
  assert.strictEqual(ctx.__state.activeBatch, "new_active");
  assert.strictEqual(batchesCalls18.length, 0);
  assert.strictEqual(detailCalls18.length, 0);
  assert.strictEqual(
    getEl("toastContainer").children.some((t) => t.textContent.includes("已将 1 首散落歌曲云端归档到「old_B」")),
    true,
  );

  // 18c. Backwards compatibility: last_batch_updated true or undefined updates config.last_batch and selects target batch
  for (const updFlag of [true, undefined]) {
    ctx.__state.config.last_batch = "new_ws_default";
    ctx.__state.activeBatch = "new_active";
    batchesCalls18.length = 0;
    detailCalls18.length = 0;
    const uploadRes = { batch_name: "old_B", copied_count: 1 };
    if (updFlag !== undefined) uploadRes.last_batch_updated = updFlag;
    await ctx.syncAfterJobSucceeded({
      id: `job-ok-upload-${String(updFlag)}`,
      kind: "upload",
      status: "succeeded",
      title: "云端复制导入：old_B",
      result: uploadRes,
    }, ctx.__state.status);
    assert.strictEqual(ctx.__state.config.last_batch, "old_B");
    assert.strictEqual(ctx.__state.activeBatch, "old_B");
    assert.strictEqual(batchesCalls18.length, 1);
    assert.strictEqual(detailCalls18.some((u) => u.includes("batch_name=old_B")), true);

    ctx.__state.config.last_batch = "new_ws_default";
    ctx.__state.activeBatch = "new_active";
    batchesCalls18.length = 0;
    detailCalls18.length = 0;
    mockArchiveResp18 = { ok: true, batch_name: "old_B", moved_count: 2 };
    if (updFlag !== undefined) mockArchiveResp18.last_batch_updated = updFlag;
    getEl("looseArchiveBatchName").value = "old_B";
    await ctx.archiveLooseMusic();
    assert.strictEqual(ctx.__state.config.last_batch, "old_B");
    assert.strictEqual(ctx.__state.activeBatch, "old_B");
    assert.strictEqual(batchesCalls18.length, 1);
    assert.strictEqual(detailCalls18.some((u) => u.includes("batch_name=old_B")), true);
  }
  ctx.fetch = prevFetch18;

  console.log("__OAUTH_EXT_DRIVE_VM_OK__");
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    harness_path = tmp_path / "oauth_external_drive_harness.js"
    harness_path.write_text(harness, encoding="utf-8")
    proc = subprocess.run([node_bin, str(harness_path), str(js_path)], capture_output=True, text=True, check=False, timeout=30)
    assert proc.returncode == 0, f"Node VM harness failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "__OAUTH_EXT_DRIVE_VM_OK__" in proc.stdout


def test_put_config_reauth_required_matches_remote_oauth_state_on_revert(isolated_env, monkeypatch: pytest.MonkeyPatch) -> None:
    gdrive: DriveManager = isolated_env["gdrive"]
    colab = isolated_env["colab"]
    rclone_conf: Path = isolated_env["rclone_conf"]
    _seed_rclone_conf(rclone_conf)

    monkeypatch.setattr(gdrive, "is_installed", lambda: True)

    async def fake_colab_status(_cfg, **_kw):
        return {
            "installed": True,
            "logged_in": False,
            "checking": False,
            "email": None,
            "session_active": False,
            "drive_mounted": False,
        }

    async def fake_run_rclone(_cfg, extra_args, **_kw):
        if extra_args and extra_args[0] == "about":
            return 0, json.dumps({"total": 10 * 1024**3, "used": 1024**3, "free": 9 * 1024**3}), ""
        return 0, "", ""

    async def fake_email(_cfg):
        return "user@example.com"

    monkeypatch.setattr(colab, "get_account_status", fake_colab_status)
    monkeypatch.setattr(gdrive, "_run_rclone", fake_run_rclone)
    monkeypatch.setattr(gdrive, "_fetch_drive_user_email", fake_email)

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        # Step 1: Save custom creds while rclone.conf uses shared creds -> reauth_required=True
        cfg_custom = cfg_mod.load_config().model_dump()
        cfg_custom["rclone_client_id"] = "cid-temp.apps.googleusercontent.com"
        cfg_custom["rclone_client_secret"] = "GOCSPX-temp"
        r1 = client.put("/api/config", json=cfg_custom, headers=HDRS)
        assert r1.status_code == 200
        assert r1.json()["reauth_required"] is True

        # Step 2: Revert back to empty shared default without reauthorizing -> reauth_required=False & shared_active
        cfg_revert = cfg_mod.load_config().model_dump()
        cfg_revert["rclone_client_id"] = ""
        cfg_revert["rclone_client_secret"] = ""
        r2 = client.put("/api/config", json=cfg_revert, headers=HDRS)
        assert r2.status_code == 200
        assert r2.json()["reauth_required"] is False

        st = client.get("/api/status", params={"fast": "0", "force": "1"}).json()["status"]["gdrive"]
        assert st["oauth_mode"] == "shared_active"
        assert st["oauth_reauth_pending"] is False


def test_archive_loose_music_partial_failure_count_and_null_size_list_batches(
    isolated_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    gdrive: DriveManager = isolated_env["gdrive"]
    rclone_conf: Path = isolated_env["rclone_conf"]
    _seed_rclone_conf(rclone_conf)
    cfg = cfg_mod.load_config()

    async def fake_run_rclone(_cfg, extra_args, **_kw):
        cmd = extra_args[0]
        if cmd == "lsjson":
            target = extra_args[1]
            if target == "gdrive:music":
                return 0, json.dumps([
                    {"Name": "a_song.wav", "IsDir": False, "Size": None},
                    {"Name": "b_song.mp3", "IsDir": False, "Size": -1},
                ]), ""
            return 0, "[]", ""
        if cmd == "mkdir":
            return 0, "", ""
        if cmd == "moveto":
            src = extra_args[1]
            if src.endswith("/a_song.wav"):
                return 0, "", ""
            return 1, "", "rateLimitExceeded"
        return 0, "", ""

    monkeypatch.setattr(gdrive, "_run_rclone", fake_run_rclone)

    listed = asyncio.run(gdrive.list_batches(cfg))
    assert [f["size_mb"] for f in listed["loose_music_files"]] == [0.0, 0.0]

    with pytest.raises(RuntimeError) as exc_info:
        asyncio.run(gdrive.archive_loose_music(cfg, "partial_batch"))
    msg = str(exc_info.value)
    assert "此前已有 1 首移入 partial_batch/" in msg

    # Timeout/exception mid-loop also reports prior moved count; CancelledError propagates cleanly
    async def timeout_on_second(_cfg, extra_args, **_kw):
        cmd = extra_args[0]
        if cmd == "lsjson":
            target = extra_args[1]
            if target == "gdrive:music":
                return 0, json.dumps([
                    {"Name": "a_song.wav", "IsDir": False, "Size": 100},
                    {"Name": "b_song.mp3", "IsDir": False, "Size": 200},
                ]), ""
            return 0, "[]", ""
        if cmd == "mkdir":
            return 0, "", ""
        if cmd == "moveto":
            if extra_args[1].endswith("/a_song.wav"):
                return 0, "", ""
            raise asyncio.TimeoutError("rclone timed out")
        return 0, "", ""

    monkeypatch.setattr(gdrive, "_run_rclone", timeout_on_second)
    with pytest.raises(RuntimeError) as exc_to:
        asyncio.run(gdrive.archive_loose_music(cfg, "timeout_batch"))
    msg_to = str(exc_to.value)
    assert "此前已有 1 首移入 timeout_batch/" in msg_to
    assert "当前文件状态请刷新云盘确认" in msg_to

    async def cancel_on_moveto(_cfg, extra_args, **_kw):
        if extra_args[0] == "moveto":
            raise asyncio.CancelledError()
        return await timeout_on_second(_cfg, extra_args)

    monkeypatch.setattr(gdrive, "_run_rclone", cancel_on_moveto)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(gdrive.archive_loose_music(cfg, "cancel_batch"))


def test_open_folder_create_requires_folder_id(isolated_env, monkeypatch: pytest.MonkeyPatch) -> None:
    gdrive: DriveManager = isolated_env["gdrive"]
    rclone_conf: Path = isolated_env["rclone_conf"]
    _seed_rclone_conf(rclone_conf)

    cfg = cfg_mod.load_config()
    cfg.last_batch = "original_batch"
    cfg_mod.save_config(cfg)

    async def fake_run_rclone(_cfg, extra_args, **_kw):
        if extra_args[0] == "mkdir":
            return 0, "", ""
        if extra_args[0] == "lsjson":
            if "--stat" in extra_args:
                return 0, json.dumps({"Name": "new_batch", "IsDir": True}), ""
            return 0, "[]", ""
        return 0, "", ""

    monkeypatch.setattr(gdrive, "_run_rclone", fake_run_rclone)

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        r_fail = client.post(
            "/api/drive/open-folder",
            json={"kind": "music_batch", "batch_name": "new_batch", "create_if_missing": True},
            headers=HDRS,
        )
        assert r_fail.status_code == 400
        assert "尚未解析到 Google Drive 目录 ID" in r_fail.json()["detail"]
        assert cfg_mod.load_config().last_batch == "original_batch"


def test_resolve_folder_url_fails_fast_on_auth_or_api_errors(
    isolated_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    gdrive: DriveManager = isolated_env["gdrive"]
    rclone_conf: Path = isolated_env["rclone_conf"]
    _seed_rclone_conf(rclone_conf, client_id="cid-custom", client_secret="sec-custom")
    cfg = cfg_mod.load_config()
    cfg.rclone_client_id = "cid-custom"
    cfg.rclone_client_secret = "sec-custom"
    cfg_mod.save_config(cfg)

    for err_text, expected_diag in (
        ("oauth2: cannot fetch token: 400 Bad Request invalid_grant: Token has been expired or revoked.", "授权令牌已失效"),
        ("googleapi: Error 403: Google Drive API has not been used in project 123 (accessNotConfigured)", "启用 Google Drive API"),
    ):
        calls: list[list[str]] = []

        async def fail_stat(_cfg, extra_args, _err=err_text, **_kw):
            calls.append(list(extra_args))
            return 1, "", _err

        monkeypatch.setattr(gdrive, "_run_rclone", fail_stat)

        with pytest.raises(RuntimeError) as exc_info:
            asyncio.run(gdrive.resolve_folder_url(cfg, "music/test_batch", create_if_missing=False))
        assert len(calls) == 1
        assert expected_diag in str(exc_info.value)


def test_drive_batch_mutations_skip_last_batch_when_workspace_changes(
    isolated_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    hub = isolated_env["hub"]
    gdrive: DriveManager = isolated_env["gdrive"]
    rclone_conf: Path = isolated_env["rclone_conf"]
    _seed_rclone_conf(rclone_conf)

    cfg0 = cfg_mod.load_config()
    cfg0.last_batch = "init_batch"
    cfg_mod.save_config(cfg0)

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        # 1. open_drive_folder skips overwriting last_batch if music_dir changes mid-flight
        async def fake_resolve_ws_change(cfg, remote_subpath, *, create_if_missing=False):
            updated = cfg_mod.load_config().model_dump()
            updated["folders"]["music_dir"] = "music_ws2"
            updated["last_batch"] = "ws2_batch"
            cfg_obj = AppConfig.model_validate(updated)
            cfg_mod.save_config(cfg_obj)
            return {"ok": True, "url": "https://drive.google.com/drive/folders/fid_ws", "folder_id": "fid_ws", "exists": True}

        monkeypatch.setattr(gdrive, "resolve_folder_url", fake_resolve_ws_change)
        r_open = client.post(
            "/api/drive/open-folder",
            json={"kind": "music_batch", "batch_name": "old_ws_opened", "create_if_missing": True},
            headers=HDRS,
        )
        assert r_open.status_code == 200
        assert r_open.json()["last_batch_updated"] is False
        assert cfg_mod.load_config().last_batch == "ws2_batch"

        # 2. archive_loose_music skips overwriting last_batch if workspace auth_epoch bumps mid-flight
        async def fake_archive_epoch_change(cfg, batch_name, filenames=None):
            gdrive._auth_epoch += 1
            cfg_cur = cfg_mod.load_config()
            cfg_cur.last_batch = "new_epoch_batch"
            cfg_mod.save_config(cfg_cur)
            return {"ok": True, "batch_name": batch_name, "moved_count": 1, "moved": ["s1.wav"], "skipped": []}

        monkeypatch.setattr(gdrive, "archive_loose_music", fake_archive_epoch_change)
        r_arch = client.post(
            "/api/drive/archive-loose-music",
            json={"batch_name": "old_ws_archived"},
            headers=HDRS,
        )
        assert r_arch.status_code == 200
        assert r_arch.json()["last_batch_updated"] is False
        assert cfg_mod.load_config().last_batch == "new_epoch_batch"

        # 3. import_drive_folder skips overwriting last_batch when PUT /api/config changes music_dir while job runs
        started_evt = threading.Event()
        release_holder: dict[str, Any] = {}

        async def fake_import_ws_change(cfg, folder_url, batch_name, job_id=None):
            loop = asyncio.get_running_loop()
            done_evt = asyncio.Event()
            release_holder["release"] = lambda: loop.call_soon_threadsafe(done_evt.set)
            started_evt.set()
            await asyncio.wait_for(done_evt.wait(), timeout=5.0)
            return {"ok": True, "batch_name": batch_name, "copied_count": 1, "source_audio_count": 1}

        monkeypatch.setattr(gdrive, "import_drive_folder", fake_import_ws_change)
        r_imp = client.post(
            "/api/drive/import-folder",
            json={"folder_url": "1AbCdEfGhIjKlMnOpQrStUvWxYz", "batch_name": "old_ws_imported"},
            headers=HDRS,
        )
        assert r_imp.status_code == 200
        job_id = r_imp.json()["job"]["id"]
        assert started_evt.wait(timeout=3.0)

        new_cfg = cfg_mod.load_config().model_dump()
        new_cfg["folders"]["music_dir"] = "music_ws3"
        new_cfg["last_batch"] = "ws3_batch"
        r_put = client.put("/api/config", json=new_cfg, headers=HDRS)
        assert r_put.status_code == 200

        release_holder["release"]()
        deadline = time.monotonic() + 5.0
        while hub.jobs[job_id].status == "running" and time.monotonic() < deadline:
            time.sleep(0.01)
        assert hub.jobs[job_id].status == "succeeded"
        assert hub.jobs[job_id].result["last_batch_updated"] is False
        assert cfg_mod.load_config().last_batch == "ws3_batch"

        # 4. Same-workspace operations return last_batch_updated=True and update last_batch
        async def fake_resolve_same_ws(cfg, remote_subpath, *, create_if_missing=False):
            return {"ok": True, "url": "https://drive.google.com/drive/folders/fid_same", "folder_id": "fid_same", "exists": True}

        async def fake_archive_same_ws(cfg, batch_name, filenames=None):
            return {"ok": True, "batch_name": batch_name, "moved_count": 1, "moved": ["s1.wav"], "skipped": []}

        async def fake_import_same_ws(cfg, folder_url, batch_name, job_id=None):
            return {"ok": True, "batch_name": batch_name, "copied_count": 1, "source_audio_count": 1}

        monkeypatch.setattr(gdrive, "resolve_folder_url", fake_resolve_same_ws)
        r_open_ok = client.post(
            "/api/drive/open-folder",
            json={"kind": "music_batch", "batch_name": "same_ws_opened", "create_if_missing": True},
            headers=HDRS,
        )
        assert r_open_ok.status_code == 200
        assert r_open_ok.json()["last_batch_updated"] is True
        assert cfg_mod.load_config().last_batch == "same_ws_opened"

        monkeypatch.setattr(gdrive, "archive_loose_music", fake_archive_same_ws)
        r_arch_ok = client.post(
            "/api/drive/archive-loose-music",
            json={"batch_name": "same_ws_archived"},
            headers=HDRS,
        )
        assert r_arch_ok.status_code == 200
        assert r_arch_ok.json()["last_batch_updated"] is True
        assert cfg_mod.load_config().last_batch == "same_ws_archived"

        monkeypatch.setattr(gdrive, "import_drive_folder", fake_import_same_ws)
        r_imp_ok = client.post(
            "/api/drive/import-folder",
            json={"folder_url": "1AbCdEfGhIjKlMnOpQrStUvWxYz", "batch_name": "same_ws_imported"},
            headers=HDRS,
        )
        assert r_imp_ok.status_code == 200
        job_ok_id = r_imp_ok.json()["job"]["id"]
        deadline = time.monotonic() + 5.0
        while hub.jobs[job_ok_id].status == "running" and time.monotonic() < deadline:
            time.sleep(0.01)
        assert hub.jobs[job_ok_id].status == "succeeded"
        assert hub.jobs[job_ok_id].result["last_batch_updated"] is True
        assert cfg_mod.load_config().last_batch == "same_ws_imported"
