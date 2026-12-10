from __future__ import annotations

import asyncio
import base64
import configparser
import datetime
import hashlib
import io
import json
import os
import platform
import shutil
import sys
import threading
import time
import types
import zipfile
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend import colab_manager as cm_mod
from backend import config as cfg_mod
from backend import drive_manager as dm_mod
from backend import server as srv_mod
from backend.config import AppConfig, DriveFolderConfig
from backend.drive_manager import DriveManager, validate_local_target_dir
from backend.jobs import LogHub
from colab_scripts import hf_download as hf_dl_mod
from colab_scripts import run_applio_batch as applio_mod
from colab_scripts import run_uvr_pipeline as uvr_mod


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolates CONFIG_PATH, downloads dir, and server globals from the host workspace."""
    cfg_file = tmp_path / "config.json"
    dl_dir = tmp_path / "downloads"
    dl_dir.mkdir(parents=True, exist_ok=True)
    orig_cfg = AppConfig(download_dir=str(dl_dir))
    cfg_file.write_text(json.dumps(orig_cfg.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")

    monkeypatch.setattr(cfg_mod, "CONFIG_PATH", cfg_file)
    monkeypatch.setattr(cfg_mod, "GPU_STATE_PATH", tmp_path / ".gpu_state.json")
    monkeypatch.setattr(cfg_mod, "GPU_REAPER_LOG_PATH", tmp_path / ".gpu_reaper.log")
    monkeypatch.setattr(srv_mod, "DOWNLOADS_DIR", dl_dir)
    monkeypatch.setattr(cfg_mod, "DOWNLOADS_DIR", dl_dir)
    monkeypatch.setattr(cfg_mod, "UPLOAD_TMP_DIR", tmp_path / ".tmp_uploads")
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
        "hub": fresh_hub,
        "colab": fresh_colab,
        "gdrive": fresh_gdrive,
    }


def _wait_for_job(hub: LogHub, job_id: str) -> Any:
    """Waits for the portal-thread background job to finish cleanly."""
    job = hub.jobs[job_id]
    deadline = time.monotonic() + 5.0
    while job.status == "running" and time.monotonic() < deadline:
        time.sleep(0.01)
    assert job.status == "succeeded", f"Job {job_id} unexpected status={job.status}, error={job.error}"
    return job


# ==============================================================================
# P0-1: guard_local_origin, rclone_client_secret masking, target_dir & "--"
# ==============================================================================


def test_guard_local_origin_blocks_dns_rebinding_hosts(isolated_env):
    with TestClient(srv_mod.app, base_url="http://evil.example.com:8765") as bad_client:
        r = bad_client.get("/api/config")
        assert r.status_code == 403

    with TestClient(srv_mod.app, base_url="http://127.0.0.1.evil.com:8765") as lookalike:
        r = lookalike.get("/api/config")
        assert r.status_code == 403

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as ok_v4:
        assert ok_v4.get("/api/config").status_code == 200

    with TestClient(srv_mod.app, base_url="http://localhost:8765") as ok_lh:
        assert ok_lh.get("/api/config").status_code == 200


def test_guard_local_origin_csrf_header_and_origin_checks(isolated_env):
    payload = AppConfig(download_dir=str(isolated_env["dl_dir"])).model_dump()

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        # Missing X-Requested-With on mutating request -> 403
        r_no_hdr = client.put("/api/config", json=payload)
        assert r_no_hdr.status_code == 403

        # Wrong X-Requested-With -> 403
        r_wrong_hdr = client.put(
            "/api/config",
            json=payload,
            headers={"X-Requested-With": "someone-else"},
        )
        assert r_wrong_hdr.status_code == 403

        # Malicious Origin even with custom header -> 403
        r_bad_origin = client.put(
            "/api/config",
            json=payload,
            headers={
                "Origin": "https://attacker.example",
                "X-Requested-With": "ai-cover-console",
            },
        )
        assert r_bad_origin.status_code == 403

        # Sandboxed "null" origin -> 403
        r_null_origin = client.put(
            "/api/config",
            json=payload,
            headers={
                "Origin": "null",
                "X-Requested-With": "ai-cover-console",
            },
        )
        assert r_null_origin.status_code == 403

        # OPTIONS preflight passes guard_local_origin with valid Host
        r_opt = client.options(
            "/api/config",
            headers={
                "Origin": "http://127.0.0.1:8765",
                "Access-Control-Request-Method": "PUT",
            },
        )
        assert r_opt.status_code == 200

        # Valid local Origin + X-Requested-With -> 200
        r_ok = client.put(
            "/api/config",
            json=payload,
            headers={
                "Origin": "http://127.0.0.1:8765",
                "X-Requested-With": "ai-cover-console",
            },
        )
        assert r_ok.status_code == 200


def test_rclone_client_secret_masked_and_preserved(isolated_env):
    seeded = AppConfig(
        download_dir=str(isolated_env["dl_dir"]),
        rclone_client_id="client-id-123",
        rclone_client_secret="top-secret-abc",
    )
    cfg_mod.save_config(seeded)

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        # GET /api/config masks secret and exposes boolean flag
        g = client.get("/api/config")
        assert g.status_code == 200
        body = g.json()
        assert body["config"]["rclone_client_secret"] == ""
        assert body["has_rclone_client_secret"] is True

        # PUT with non-empty client_id and blank secret preserves stored secret
        update_same = dict(body["config"])
        update_same["proxy_url"] = "http://127.0.0.1:7897"
        update_same["rclone_client_secret"] = ""
        p1 = client.put(
            "/api/config",
            json=update_same,
            headers={"X-Requested-With": "ai-cover-console"},
        )
        assert p1.status_code == 200
        assert p1.json()["config"]["rclone_client_secret"] == ""
        assert p1.json()["has_rclone_client_secret"] is True
        assert cfg_mod.load_config().rclone_client_secret == "top-secret-abc"

        # PUT with new secret updates it while response remains masked
        update_new = dict(update_same)
        update_new["rclone_client_secret"] = "rotated-secret-999"
        p2 = client.put(
            "/api/config",
            json=update_new,
            headers={"X-Requested-With": "ai-cover-console"},
        )
        assert p2.status_code == 200
        assert p2.json()["config"]["rclone_client_secret"] == ""
        assert p2.json()["has_rclone_client_secret"] is True
        assert cfg_mod.load_config().rclone_client_secret == "rotated-secret-999"

        # PUT clearing client_id clears secret as well
        clear_id = dict(update_new)
        clear_id["rclone_client_id"] = ""
        clear_id["rclone_client_secret"] = ""
        p3 = client.put(
            "/api/config",
            json=clear_id,
            headers={"X-Requested-With": "ai-cover-console"},
        )
        assert p3.status_code == 200
        assert p3.json()["has_rclone_client_secret"] is False
        assert cfg_mod.load_config().rclone_client_secret == ""


@pytest.mark.parametrize(
    "bad_dir",
    [
        r"\\192.168.1.50\share\out",
        "//fileserver/share/out",
        r"\\?\C:\Windows\System32",
        r"D:\music\..\..\Windows",
        "../../etc",
        "smb://evil/share",
        "C:relative_no_slash",
        r"D:\valid\CON",
        "   ",
    ],
)
def test_target_dir_rejects_unc_and_traversal(isolated_env, bad_dir: str):
    with pytest.raises(ValueError):
        validate_local_target_dir("")
    with pytest.raises(ValueError):
        validate_local_target_dir(bad_dir)

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        r = client.post(
            "/api/drive/download",
            json={"batch_name": "batch1", "target_dir": bad_dir},
            headers={"X-Requested-With": "ai-cover-console"},
        )
        assert r.status_code == 400
    assert cfg_mod.load_config().download_dir == str(isolated_env["dl_dir"])


def test_drive_download_outputs_uses_double_dash_before_paths(isolated_env, monkeypatch: pytest.MonkeyPatch):
    gdrive: DriveManager = isolated_env["gdrive"]
    cfg = cfg_mod.load_config()
    dest = isolated_env["tmp_path"] / "-leading-dash-dir"
    captured_args: list[list[str]] = []

    async def fake_list_outputs(_cfg, _batch):
        return {
            "ok": True,
            "batch_name": "batch1",
            "output_dir": "MyDrive/推理后音频/batch1",
            "files": [{"filename": "song.wav", "size_mb": 1.2, "full_path": "/content/drive/MyDrive/推理后音频/batch1/song.wav"}],
        }

    async def fake_run_rclone(_cfg, extra_args, **_kwargs):
        captured_args.append(list(extra_args))
        (dest / "song.wav").write_bytes(b"RIFF" + b"\x00" * 2048)
        return 0, "", ""

    monkeypatch.setattr(gdrive, "list_outputs", fake_list_outputs)
    monkeypatch.setattr(gdrive, "_run_rclone", fake_run_rclone)

    res = asyncio.run(gdrive.download_outputs(cfg, "batch1", dest))
    assert res["ok"] is True
    assert res["file_count"] == 1
    assert len(captured_args) == 1
    args = captured_args[0]
    assert args[0] == "copy"
    dash_idx = args.index("--")
    # Flags must precede "--", and source + dest must come immediately after "--"
    assert "--max-depth" in args[:dash_idx]
    assert args[dash_idx + 1 :] == ["gdrive:推理后音频/batch1", str(dest.resolve())]

    # Also verify direct call to DriveManager.download_outputs rejects UNC paths
    with pytest.raises(ValueError):
        asyncio.run(gdrive.download_outputs(cfg, "batch1", Path(r"\\10.0.0.1\drop")))


# ==============================================================================
# P2-2: AppConfig identifier & newline validation + drive_mounted reset
# ==============================================================================


@pytest.mark.parametrize(
    "field,val",
    [
        ("session_name", "-leading-dash"),
        ("session_name", "bad/slash"),
        ("session_name", "bad:colon"),
        ("session_name", "has space"),
        ("session_name", ""),
        ("session_name", "a" * 65),
        ("session_name", "valid\n"),
        ("rclone_remote", "-badremote"),
        ("rclone_remote", "gd:remote"),
        ("rclone_remote", "my remote"),
        ("rclone_client_id", "cid\n[evil]\ntype = local"),
        ("rclone_client_id", "cid\rline"),
        ("rclone_client_secret", "sec\n[evil]"),
        ("rclone_client_secret", "sec\rline"),
    ],
)
def test_app_config_rejects_invalid_identifiers_and_ini_newlines(field: str, val: str):
    with pytest.raises(ValidationError):
        AppConfig(**{field: val})


def test_app_config_accepts_valid_identifiers_and_resets_drive_mounted(isolated_env):
    colab = isolated_env["colab"]
    base_dl = str(isolated_env["dl_dir"])

    valid = AppConfig(
        session_name="ai-cover_01.main",
        rclone_remote="gdrive_2.work",
        rclone_client_id="client.id",
        rclone_client_secret="secret-value",
        download_dir=base_dl,
    )
    assert valid.session_name == "ai-cover_01.main"

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        hdrs = {"X-Requested-With": "ai-cover-console"}
        colab.drive_mounted = True

        # Unrelated change keeps drive_mounted True
        cfg_data = AppConfig(download_dir=base_dl, proxy_url="http://127.0.0.1:7897").model_dump()
        assert client.put("/api/config", json=cfg_data, headers=hdrs).status_code == 200
        assert colab.drive_mounted is True

        # Changing session_name resets colab.drive_mounted = False
        cfg_data["session_name"] = "session_v2"
        assert client.put("/api/config", json=cfg_data, headers=hdrs).status_code == 200
        assert colab.drive_mounted is False

        # Changing folders.drive_root also resets colab.drive_mounted = False
        colab.drive_mounted = True
        cfg_data["folders"] = DriveFolderConfig(drive_root="/content/drive/TeamDrive").model_dump()
        assert client.put("/api/config", json=cfg_data, headers=hdrs).status_code == 200
        assert colab.drive_mounted is False

        # HTTP API rejects invalid session_name with 422
        cfg_data["session_name"] = "-evil"
        assert client.put("/api/config", json=cfg_data, headers=hdrs).status_code == 422


# ==============================================================================
# P0-2: Cloud persistence verification before auto_stop stop_session
# ==============================================================================


def test_wait_for_remote_files_polling_success_and_timeout(isolated_env, monkeypatch: pytest.MonkeyPatch):
    gdrive: DriveManager = isolated_env["gdrive"]
    cfg = cfg_mod.load_config()

    # Case 1: missing -> wrong size -> exact size => True
    polls = iter(
        [
            [],
            [{"Path": "song_output.wav", "Name": "song_output.wav", "Size": 100}],
            [{"Path": "song_output.wav", "Name": "song_output.wav", "Size": 4096}],
        ]
    )

    async def fake_lsjson(_cfg, _subpath, **_kwargs):
        return next(polls)

    monkeypatch.setattr(gdrive, "_lsjson", fake_lsjson)
    ok = asyncio.run(
        gdrive.wait_for_remote_files(
            cfg,
            "推理后音频/batchA",
            [{"rel_path": "song_output.wav", "size": 4096}],
            timeout=1.0,
            interval=0.005,
        )
    )
    assert ok is True

    # Case 2: stays mismatched until timeout => False
    async def stale_lsjson(_cfg, _subpath, **_kwargs):
        return [{"Path": "song_output.wav", "Name": "song_output.wav", "Size": 512}]

    monkeypatch.setattr(gdrive, "_lsjson", stale_lsjson)
    timed_out = asyncio.run(
        gdrive.wait_for_remote_files(
            cfg,
            "推理后音频/batchA",
            [{"rel_path": "song_output.wav", "size": 4096}],
            timeout=0.03,
            interval=0.005,
        )
    )
    assert timed_out is False

    # Case 3: root-level remote_dir="" scans only stage subdirectories
    queried_dirs: list[str] = []

    async def multi_dir_lsjson(_cfg, subpath, **_kwargs):
        queried_dirs.append(subpath)
        if subpath == "Vocal and Instrumental Separation/b1":
            return [{"Path": "s_(Vocals).wav", "Name": "s_(Vocals).wav", "Size": 2222}]
        if subpath == "De-reverb/b1/女声":
            return [{"Path": "s_(No Reverb)_s3.wav", "Name": "s_(No Reverb)_s3.wav", "Size": 3333}]
        return []

    monkeypatch.setattr(gdrive, "_lsjson", multi_dir_lsjson)
    multi_ok = asyncio.run(
        gdrive.wait_for_remote_files(
            cfg,
            "",
            [
                {"rel_path": "Vocal and Instrumental Separation/b1/s_(Vocals).wav", "size": 2222},
                {"rel_path": "De-reverb/b1/女声/s_(No Reverb)_s3.wav", "size": 3333},
            ],
            timeout=0.2,
            interval=0.005,
        )
    )
    assert multi_ok is True
    assert "" not in queried_dirs
    assert set(queried_dirs) == {"Vocal and Instrumental Separation/b1", "De-reverb/b1/女声"}


def test_colab_scripts_emit_written_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    # 1. hf_download.py emits written_files with size
    drive_root = tmp_path / "MyDrive"
    drive_root.mkdir(parents=True, exist_ok=True)
    payload = {
        "repo_id": "user/repo",
        "revision": "main",
        "folder_name": "voice1",
        "files": ["model.pth"],
        "folders": {"drive_root": str(drive_root), "applio_backup_dir": "ApplioBackup"},
        "extract_zips": True,
        "overwrite": False,
    }
    monkeypatch.setenv("JOB_CONFIG_B64", base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii"))
    monkeypatch.setattr(hf_dl_mod, "TMP_DL_DIR", tmp_path / "_hf_dl")

    def fake_dl(_repo, _rev, _rel, local_part: Path, **_kw):
        local_part.parent.mkdir(parents=True, exist_ok=True)
        local_part.write_bytes(b"PTH" * 1024)

    monkeypatch.setattr(hf_dl_mod, "download_hf_file", fake_dl)
    hf_dl_mod.main()
    out = capsys.readouterr().out
    parsed_hf = json.loads(out.split("___JSON_START___")[1].split("___JSON_END___")[0])
    assert parsed_hf["ok"] is True
    assert parsed_hf["written_files"] == [
        {
            "rel_path": "model.pth",
            "size": 3072,
            "md5": hashlib.md5(b"PTH" * 1024).hexdigest(),
        }
    ]

    # 2. run_applio_batch.py WORKER_SOURCE emits written_files
    derev_female = drive_root / "De-reverb" / "b1" / "女声"
    derev_female.mkdir(parents=True, exist_ok=True)
    in_wav = derev_female / "song1.wav"
    in_wav.write_bytes(b"IN" * 1024)
    backup_dir = drive_root / "ApplioBackup" / "m1"
    backup_dir.mkdir(parents=True, exist_ok=True)
    pth = backup_dir / "voice.pth"
    pth.write_bytes(b"MODEL" * 512)

    applio_dir = tmp_path / "Applio"
    applio_dir.mkdir(parents=True, exist_ok=True)
    applio_cfg = {
        "folders": {
            "drive_root": str(drive_root),
            "dereverb_dir": "De-reverb",
            "output_dir": "推理后音频",
        },
        "batch_name": "b1",
        "overwrite": False,
        "append_model_name": False,
        "groups": [{"group": "female", "enabled": True, "pth_path": str(pth)}],
    }
    job_cfg_file = tmp_path / "applio_job.json"
    job_cfg_file.write_text(json.dumps(applio_cfg), encoding="utf-8")

    def fake_infer(*, output_path: str, **_kw):
        Path(output_path).write_bytes(b"OUT" * 1500)

    ns: dict[str, Any] = {}
    core_stub = types.ModuleType("core")
    core_stub.run_infer_script = fake_infer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "core", core_stub)
    orig_cwd = os.getcwd()
    try:
        patched_src = (
            applio_mod.WORKER_SOURCE
            .replace('os.chdir("/content/Applio")', f'os.chdir({str(applio_dir)!r})')
            .replace('sys.path.insert(0, "/content/Applio")', "")
            .replace('Path("/tmp/_applio_stage_out")', f'Path({str(tmp_path / "applio_out")!r})')
            .replace('Path("/tmp/_applio_job_config.json")', f'Path({str(job_cfg_file)!r})')
            .replace("time.sleep(1.5)", "pass")
        )
        exec(compile(patched_src, "worker_applio_test.py", "exec"), ns)
        ns["main"]()
    finally:
        os.chdir(orig_cwd)

    out_a = capsys.readouterr().out
    parsed_ap = json.loads(out_a.split("___JSON_START___")[1].split("___JSON_END___")[0])
    assert parsed_ap["written_files"] == [
        {
            "rel_path": "song1_output.wav",
            "size": 4500,
            "md5": hashlib.md5(b"OUT" * 1500).hexdigest(),
        }
    ]


@pytest.mark.parametrize("endpoint", ["applio", "uvr", "hf_verified", "hf_no_autostop"])
def test_auto_stop_guards_on_remote_verification(isolated_env, monkeypatch: pytest.MonkeyPatch, endpoint: str):
    colab = isolated_env["colab"]
    gdrive = isolated_env["gdrive"]
    hub = isolated_env["hub"]
    monkeypatch.setattr(srv_mod, "save_config", cfg_mod.save_config)

    stop_calls: list[str] = []
    verify_calls: list[tuple[str, list[dict[str, Any]]]] = []
    scan_calls: list[bool] = []

    async def fake_ensure_ready(*_args, **_kwargs):
        return None

    async def fake_stop_session(cfg, **_kwargs):
        stop_calls.append(cfg.session_name)
        return "stopped"

    async def fake_list_models(*_args, **_kwargs):
        scan_calls.append(True)
        return {"models": []}

    monkeypatch.setattr(colab, "ensure_ready", fake_ensure_ready)
    monkeypatch.setattr(colab, "stop_session", fake_stop_session)
    monkeypatch.setattr(gdrive, "list_applio_models", fake_list_models)

    async def exec_applio(*_a, **_kw):
        return {"ok": True, "written_files": [{"rel_path": "s_output.wav", "size": 2048}]}

    async def exec_uvr(*_a, **_kw):
        return {
            "ok": True,
            "written_files": [{"rel_path": "De-reverb/b1/s_(No Reverb)_s3.wav", "size": 2048}],
        }

    async def exec_hf(*_a, **_kw):
        return {
            "ok": True,
            "saved_files": ["m.pth"],
            "written_files": [{"rel_path": "m.pth", "size": 4096}],
        }

    headers = {"X-Requested-With": "ai-cover-console"}

    # Subcase A: rclone authorized + wait_for_remote_files -> False => DO NOT stop_session, log warn
    monkeypatch.setattr(gdrive, "is_installed", lambda: True)
    monkeypatch.setattr(gdrive, "_has_remote", lambda _r: True)

    async def verify_false(_cfg, rdir, files, **_kw):
        verify_calls.append((rdir, files))
        return False

    monkeypatch.setattr(gdrive, "wait_for_remote_files", verify_false)

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        if endpoint == "applio":
            monkeypatch.setattr(colab, "exec_json_script", exec_applio)
            r1 = client.post(
                "/api/applio/run",
                json={
                    "batch_name": "b1",
                    "auto_stop": True,
                    "groups": [{"group": "female", "enabled": True, "pth_path": "/content/drive/MyDrive/ApplioBackup/m/a.pth"}],
                },
                headers=headers,
            )
            _wait_for_job(hub, r1.json()["job"]["id"])
            assert stop_calls == []
            assert any(e["level"] == "warn" for e in hub.recent_logs(20))

            # Now verification returns True -> stop_session MUST run
            async def verify_true(_cfg, rdir, files, **_kw):
                verify_calls.append((rdir, files))
                return True

            monkeypatch.setattr(gdrive, "wait_for_remote_files", verify_true)
            r2 = client.post(
                "/api/applio/run",
                json={
                    "batch_name": "b1",
                    "auto_stop": True,
                    "groups": [{"group": "female", "enabled": True, "pth_path": "/content/drive/MyDrive/ApplioBackup/m/a.pth"}],
                },
                headers=headers,
            )
            _wait_for_job(hub, r2.json()["job"]["id"])
            assert len(stop_calls) == 1
            assert verify_calls[-1][0] == "推理后音频/b1"

        elif endpoint == "uvr":
            monkeypatch.setattr(colab, "exec_json_script", exec_uvr)
            r1 = client.post(
                "/api/uvr/run",
                json={"batch_name": "b1", "auto_stop": True, "stages": [1, 2, 3]},
                headers=headers,
            )
            _wait_for_job(hub, r1.json()["job"]["id"])
            assert stop_calls == []
            assert any(e["level"] == "warn" for e in hub.recent_logs(20))

            # rclone missing / unauthorized -> DO NOT stop_session even without polling
            monkeypatch.setattr(gdrive, "_has_remote", lambda _r: False)
            r2 = client.post(
                "/api/uvr/run",
                json={"batch_name": "b1", "auto_stop": True, "stages": [1, 2, 3]},
                headers=headers,
            )
            _wait_for_job(hub, r2.json()["job"]["id"])
            assert stop_calls == []

            # rclone authorized + verify True -> stop_session runs
            monkeypatch.setattr(gdrive, "_has_remote", lambda _r: True)

            async def verify_true(_cfg, rdir, files, **_kw):
                verify_calls.append((rdir, files))
                return True

            monkeypatch.setattr(gdrive, "wait_for_remote_files", verify_true)
            r3 = client.post(
                "/api/uvr/run",
                json={"batch_name": "b1", "auto_stop": True, "stages": [1, 2, 3]},
                headers=headers,
            )
            _wait_for_job(hub, r3.json()["job"]["id"])
            assert len(stop_calls) == 1
            assert verify_calls[-1][0] == ""
            assert verify_calls[-1][1][0]["rel_path"] == "De-reverb/b1/s_(No Reverb)_s3.wav"

        elif endpoint == "hf_verified":
            monkeypatch.setattr(colab, "exec_json_script", exec_hf)
            r1 = client.post(
                "/api/applio/import-hf",
                json={
                    "repo_url": "https://huggingface.co/owner/model/tree/main",
                    "folder_name": "mfolder",
                    "files": ["m.pth"],
                    "auto_stop": True,
                },
                headers=headers,
            )
            _wait_for_job(hub, r1.json()["job"]["id"])
            assert stop_calls == []
            assert scan_calls == []  # old 3x list_applio_models poll removed

            async def verify_true(_cfg, rdir, files, **_kw):
                verify_calls.append((rdir, files))
                return True

            monkeypatch.setattr(gdrive, "wait_for_remote_files", verify_true)
            r2 = client.post(
                "/api/applio/import-hf",
                json={
                    "repo_url": "https://huggingface.co/owner/model/tree/main",
                    "folder_name": "mfolder",
                    "files": ["m.pth"],
                    "auto_stop": True,
                },
                headers=headers,
            )
            _wait_for_job(hub, r2.json()["job"]["id"])
            assert len(stop_calls) == 1
            assert verify_calls[-1] == ("ApplioBackup/mfolder", [{"rel_path": "m.pth", "size": 4096}])

        elif endpoint == "hf_no_autostop":
            monkeypatch.setattr(colab, "exec_json_script", exec_hf)

            async def verify_true(_cfg, rdir, files, **_kw):
                verify_calls.append((rdir, files))
                return True

            monkeypatch.setattr(gdrive, "wait_for_remote_files", verify_true)
            r1 = client.post(
                "/api/applio/import-hf",
                json={
                    "repo_url": "https://huggingface.co/owner/model/tree/main",
                    "folder_name": "mfolder",
                    "files": ["m.pth"],
                    "auto_stop": False,
                },
                headers=headers,
            )
            _wait_for_job(hub, r1.json()["job"]["id"])
            assert scan_calls == []
            assert len(verify_calls) == 1
            assert verify_calls[0] == ("ApplioBackup/mfolder", [{"rel_path": "m.pth", "size": 4096}])
            assert stop_calls == []


# ==============================================================================
# P0-3: UVR 80-Hanzi filename & 181-byte Stage2->Stage3 <= 255B + resume hit
# ==============================================================================


def _load_uvr_worker_namespace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sep_records: list[str]) -> dict[str, Any]:
    """Compiles WORKER_SOURCE with lightweight stubs for torch & audio-separator."""
    torch_stub = types.ModuleType("torch")
    torch_stub.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: False,
        get_device_name=lambda _idx: "CPU",
        empty_cache=lambda: None,
    )

    class FakeSeparator:
        def __init__(self, model_file_dir: str, output_dir: str, output_format: str) -> None:
            self.output_dir = Path(output_dir)
            self.output_format = output_format.lower()
            self.model_filename = ""

        def load_model(self, model_filename: str) -> None:
            self.model_filename = model_filename

        def separate(self, input_audio_path: str) -> list[str]:
            import re

            p = Path(input_audio_path)
            sep_records.append(p.name)
            # Simulate audio-separator==0.47.0 sanitize_filename + >255B component rejection
            stem = re.sub(r"_+", "_", p.stem).strip("_. ")
            model_tag = Path(self.model_filename).stem
            if "karaoke" in self.model_filename:
                stems = [f"{stem}_(Vocals)_{model_tag}.{self.output_format}", f"{stem}_(Backing)_{model_tag}.{self.output_format}"]
            elif "dereverb" in self.model_filename:
                stems = [f"{stem}_(No Reverb)_{model_tag}.{self.output_format}", f"{stem}_(Reverb)_{model_tag}.{self.output_format}"]
            else:
                stems = [f"{stem}_(Vocals)_{model_tag}.{self.output_format}", f"{stem}_(Instrumental)_{model_tag}.{self.output_format}"]

            created: list[str] = []
            for fname in stems:
                if len(fname.encode("utf-8")) > 255:
                    raise OSError(36, "File name too long", fname)
                out_f = self.output_dir / fname
                out_f.write_bytes(b"RIFF" + b"\x01" * 4096)
                created.append(str(out_f))
            return created

    sep_mod = types.ModuleType("audio_separator.separator")
    sep_mod.Separator = FakeSeparator  # type: ignore[attr-defined]
    pkg_mod = types.ModuleType("audio_separator")
    pkg_mod.separator = sep_mod  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    monkeypatch.setitem(sys.modules, "audio_separator", pkg_mod)
    monkeypatch.setitem(sys.modules, "audio_separator.separator", sep_mod)

    # Allow symlink fallback on unprivileged Windows hosts while keeping Linux real symlinks
    orig_symlink_to = Path.symlink_to

    def compat_symlink_to(self: Path, target: Path, target_is_directory: bool = False) -> None:
        try:
            orig_symlink_to(self, target, target_is_directory=target_is_directory)
        except OSError:
            shutil.copyfile(target, self)

    monkeypatch.setattr(Path, "symlink_to", compat_symlink_to)

    tmp_in = tmp_path / "uvr_stage_in"
    tmp_out = tmp_path / "uvr_stage_out"
    model_dir = tmp_path / "uvr_models"
    patched = (
        uvr_mod.WORKER_SOURCE
        .replace('Path("/tmp/uvr_models")', f'Path({str(model_dir)!r})')
        .replace('Path("/tmp/uvr_stage_in")', f'Path({str(tmp_in)!r})')
        .replace('Path("/tmp/uvr_stage_out")', f'Path({str(tmp_out)!r})')
    )
    ns: dict[str, Any] = {}
    exec(compile(patched, "worker_uvr_test.py", "exec"), ns)
    ns["_TEST_TMP_IN"] = tmp_in
    return ns


def test_uvr_worker_80_hanzi_long_filename_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    sep_records: list[str] = []
    ns = _load_uvr_worker_namespace(tmp_path, monkeypatch, sep_records)
    assert ns["MAX_OUT_UTF8_BYTES"] == 165
    assert ns["MAX_OUT_CHARS"] == 145

    drive_root = tmp_path / "MyDrive"
    batch = "long_batch"
    music_dir = drive_root / "music" / batch
    vocal_outer = drive_root / "Vocal and Instrumental Separation"
    vocal_batch = vocal_outer / batch
    deharm_outer = drive_root / "De-harmony"
    deharm_batch = deharm_outer / batch
    derev_outer = drive_root / "De-reverb"
    derev_batch = derev_outer / batch
    music_dir.mkdir(parents=True, exist_ok=True)

    # 80 Chinese characters = 240 UTF-8 bytes stem (+4 bytes .wav = 244 bytes)
    long_song = music_dir / (("歌" * 80) + ".wav")
    long_song.write_bytes(b"RIFF" + b"\x02" * 4096)

    s1 = ns["run_stage"](
        stage_idx=1,
        stage_title="S1",
        model_filename="model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        drive_root=drive_root,
        input_dir=music_dir,
        outer_output_dir=vocal_outer,
        batch_output_dir=vocal_batch,
        primary_tokens=("(vocals)", "(vocal)"),
        output_format="WAV",
        overwrite=False,
    )
    s2 = ns["run_stage"](
        stage_idx=2,
        stage_title="S2",
        model_filename="bs_roformer_karaoke_anvuew.ckpt",
        drive_root=drive_root,
        input_dir=vocal_batch,
        outer_output_dir=deharm_outer,
        batch_output_dir=deharm_batch,
        primary_tokens=("(vocals)", "(vocal)"),
        output_format="WAV",
        overwrite=False,
    )
    s3 = ns["run_stage"](
        stage_idx=3,
        stage_title="S3",
        model_filename="dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt",
        drive_root=drive_root,
        input_dir=deharm_batch,
        outer_output_dir=derev_outer,
        batch_output_dir=derev_batch,
        primary_tokens=("(noreverb)", "(no reverb)", "(dry)"),
        output_format="WAV",
        overwrite=False,
        extra_skip_dirs=[derev_batch / "男声", derev_batch / "女声"],
    )

    assert s1["processed"] == 1 and s2["processed"] == 1 and s3["processed"] == 1
    assert sep_records == ["in_s1_1.wav", "in_s2_1.wav", "in_s3_1.wav"]
    assert list(ns["_TEST_TMP_IN"].iterdir()) == []

    for out_dir in (vocal_batch, deharm_batch, derev_batch):
        files = list(out_dir.glob("*.wav"))
        assert len(files) == 1
        fname = files[0].name
        assert len(fname.encode("utf-8")) <= 165
        assert len(fname) <= 145
        assert len(f".{fname}.part".encode("utf-8")) < 255

    # Written files reflect exact rel_path + size
    assert len(s3["written_files"]) == 1
    assert s3["written_files"][0]["rel_path"].startswith(f"De-reverb/{batch}/")

    # Re-running stages skips via find_existing_outputs (resume hit)
    s1_r = ns["run_stage"](
        stage_idx=1,
        stage_title="S1",
        model_filename="model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        drive_root=drive_root,
        input_dir=music_dir,
        outer_output_dir=vocal_outer,
        batch_output_dir=vocal_batch,
        primary_tokens=("(vocals)", "(vocal)"),
        output_format="WAV",
        overwrite=False,
    )
    s2_r = ns["run_stage"](
        stage_idx=2,
        stage_title="S2",
        model_filename="bs_roformer_karaoke_anvuew.ckpt",
        drive_root=drive_root,
        input_dir=vocal_batch,
        outer_output_dir=deharm_outer,
        batch_output_dir=deharm_batch,
        primary_tokens=("(vocals)", "(vocal)"),
        output_format="WAV",
        overwrite=False,
    )
    s3_r = ns["run_stage"](
        stage_idx=3,
        stage_title="S3",
        model_filename="dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt",
        drive_root=drive_root,
        input_dir=deharm_batch,
        outer_output_dir=derev_outer,
        batch_output_dir=derev_batch,
        primary_tokens=("(noreverb)", "(no reverb)", "(dry)"),
        output_format="WAV",
        overwrite=False,
        extra_skip_dirs=[derev_batch / "男声", derev_batch / "女声"],
    )
    assert s1_r["skipped"] == 1 and s1_r["processed"] == 0
    assert s2_r["skipped"] == 1 and s2_r["processed"] == 0
    assert s3_r["skipped"] == 1 and s3_r["processed"] == 0


def test_uvr_worker_181_byte_stage2_to_stage3_never_exceeds_255_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    sep_records: list[str] = []
    ns = _load_uvr_worker_namespace(tmp_path, monkeypatch, sep_records)

    drive_root = tmp_path / "MyDrive"
    batch = "edge181"
    deharm_batch = drive_root / "De-harmony" / batch
    derev_outer = drive_root / "De-reverb"
    derev_batch = derev_outer / batch
    deharm_batch.mkdir(parents=True, exist_ok=True)

    # Construct an exact 181-UTF8-byte Stage 2 output filename entering Stage 3
    suffix = "_(Vocals)_bs_roformer_karaoke_anvuew.wav"  # 41 bytes
    pad_len = 181 - len(suffix.encode("utf-8"))  # 140 ASCII bytes
    stage2_name = ("a" * pad_len) + suffix
    assert len(stage2_name.encode("utf-8")) == 181
    (deharm_batch / stage2_name).write_bytes(b"RIFF" + b"\x03" * 4096)

    s3 = ns["run_stage"](
        stage_idx=3,
        stage_title="S3",
        model_filename="dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt",
        drive_root=drive_root,
        input_dir=deharm_batch,
        outer_output_dir=derev_outer,
        batch_output_dir=derev_batch,
        primary_tokens=("(noreverb)", "(no reverb)", "(dry)"),
        output_format="WAV",
        overwrite=False,
        extra_skip_dirs=[derev_batch / "男声", derev_batch / "女声"],
    )
    assert s3["processed"] == 1
    assert s3["failed"] == 0
    assert sep_records == ["in_s3_1.wav"]
    assert list(ns["_TEST_TMP_IN"].iterdir()) == []

    out_files = list(derev_batch.glob("*.wav"))
    assert len(out_files) == 1
    out_name = out_files[0].name
    assert len(out_name.encode("utf-8")) <= 165
    assert len(out_name) <= 145
    assert len(f".{out_name}.part".encode("utf-8")) <= 255

    # Resume check hits immediately on re-run
    s3_resume = ns["run_stage"](
        stage_idx=3,
        stage_title="S3",
        model_filename="dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt",
        drive_root=drive_root,
        input_dir=deharm_batch,
        outer_output_dir=derev_outer,
        batch_output_dir=derev_batch,
        primary_tokens=("(noreverb)", "(no reverb)", "(dry)"),
        output_format="WAV",
        overwrite=False,
        extra_skip_dirs=[derev_batch / "男声", derev_batch / "女声"],
    )
    assert s3_resume["skipped"] == 1 and s3_resume["processed"] == 0


# ==============================================================================
# Batch 3: P1-3 / P1-4 / P1-5 / P2-1 / P2-3 / P2-4
# ==============================================================================


def test_write_remote_token_removes_stale_client_credentials_and_writes_atomically(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    gdrive: DriveManager = isolated_env["gdrive"]
    rclone_conf = isolated_env["tmp_path"] / "rclone.conf"
    monkeypatch.setattr(dm_mod, "RCLONE_CONF", rclone_conf)

    cfg_with_creds = AppConfig(
        rclone_remote="gdrive",
        rclone_client_id="cid-123",
        rclone_client_secret="sec-456",
        download_dir=str(isolated_env["dl_dir"]),
    )
    gdrive._write_remote_token(cfg_with_creds, '{"access_token":"tok1"}')

    cp = configparser.ConfigParser(interpolation=None)
    cp.read(rclone_conf, encoding="utf-8")
    assert cp.get("gdrive", "client_id") == "cid-123"
    assert cp.get("gdrive", "client_secret") == "sec-456"

    # Clearing only secret (or both) must remove BOTH stale client_id and client_secret
    cfg_partial = AppConfig(
        rclone_remote="gdrive",
        rclone_client_id="cid-only",
        rclone_client_secret="",
        download_dir=str(isolated_env["dl_dir"]),
    )
    gdrive._write_remote_token(cfg_partial, '{"access_token":"tok2"}')

    cp2 = configparser.ConfigParser(interpolation=None)
    cp2.read(rclone_conf, encoding="utf-8")
    assert cp2.get("gdrive", "token") == '{"access_token":"tok2"}'
    assert not cp2.has_option("gdrive", "client_id")
    assert not cp2.has_option("gdrive", "client_secret")

    # Clearing both keeps them absent and leaves no temporary files behind
    cfg_cleared = AppConfig(
        rclone_remote="gdrive",
        rclone_client_id="",
        rclone_client_secret="",
        download_dir=str(isolated_env["dl_dir"]),
    )
    gdrive._write_remote_token(cfg_cleared, '{"access_token":"tok3"}')

    cp3 = configparser.ConfigParser(interpolation=None)
    cp3.read(rclone_conf, encoding="utf-8")
    assert cp3.get("gdrive", "token") == '{"access_token":"tok3"}'
    assert not cp3.has_option("gdrive", "client_id")
    assert not cp3.has_option("gdrive", "client_secret")
    leftovers = [p.name for p in isolated_env["tmp_path"].iterdir() if p.name.startswith(".rclone.conf.")]
    assert leftovers == []


def test_list_applio_models_uses_ordered_filter_and_ignore_case(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    gdrive: DriveManager = isolated_env["gdrive"]
    cfg = cfg_mod.load_config()
    captured: list[dict[str, Any]] = []

    async def fake_lsjson(_cfg, _subpath, **kwargs):
        captured.append(kwargs)
        return [
            {"Path": "pack/charA__model.pth", "Name": "charA__model.pth", "Size": 2048, "ModTime": "2026-01-01T00:00:00Z"},
            {"Path": "pack/charA__added.index", "Name": "charA__added.index", "Size": 1024, "ModTime": "2026-01-01T00:00:00Z"},
            {"Path": "pack/charB__model.pth", "Name": "charB__model.pth", "Size": 4096, "ModTime": "2026-01-02T00:00:00Z"},
            {"Path": "pack/charB__added.index", "Name": "charB__added.index", "Size": 1024, "ModTime": "2026-01-02T00:00:00Z"},
            {"Path": "Reference/skip.pth", "Name": "skip.pth", "Size": 1024, "ModTime": "2026-01-01T00:00:00Z"},
        ]

    monkeypatch.setattr(gdrive, "_lsjson", fake_lsjson)
    res = asyncio.run(gdrive.list_applio_models(cfg, force=True))

    assert len(captured) == 1
    assert captured[0]["extra_flags"] == [
        "--ignore-case",
        "--filter", "- mute*/**",
        "--filter", "- reference/**",
        "--filter", "+ *.pth",
        "--filter", "+ *.index",
        "--filter", "- **",
    ]
    models = {m["pth_path"].split("/")[-1]: m for m in res["models"]}
    assert set(models.keys()) == {"charA__model.pth", "charB__model.pth"}
    assert models["charA__model.pth"]["index_path"].endswith("pack/charA__added.index")
    assert models["charB__model.pth"]["index_path"].endswith("pack/charB__added.index")


def test_hf_download_disambiguates_multidir_and_zip_filename_collisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    drive_root = tmp_path / "MyDrive"
    drive_root.mkdir(parents=True, exist_ok=True)
    payload = {
        "repo_id": "owner/multi",
        "revision": "main",
        "folder_name": "pack",
        "files": [
            "charA/model.pth",
            "charA/added.index",
            "charB/model.pth",
            "charB/added.index",
        ],
        "folders": {"drive_root": str(drive_root), "applio_backup_dir": "ApplioBackup"},
        "extract_zips": True,
        "overwrite": False,
    }
    monkeypatch.setenv("JOB_CONFIG_B64", base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii"))
    monkeypatch.setattr(hf_dl_mod, "TMP_DL_DIR", tmp_path / "_hf_dl")

    def fake_dl(_repo, _rev, rel_path: str, local_part: Path, **_kw):
        local_part.parent.mkdir(parents=True, exist_ok=True)
        local_part.write_bytes((f"DATA:{rel_path}:" * 128).encode("utf-8"))

    monkeypatch.setattr(hf_dl_mod, "download_hf_file", fake_dl)
    hf_dl_mod.main()
    out = capsys.readouterr().out
    parsed = json.loads(out.split("___JSON_START___")[1].split("___JSON_END___")[0])
    assert parsed["ok"] is True
    assert set(parsed["saved_files"]) == {
        "charA__model.pth",
        "charA__added.index",
        "charB__model.pth",
        "charB__added.index",
    }
    assert parsed["skipped_files"] == []
    target_dir = drive_root / "ApplioBackup" / "pack"
    assert b"charA/model.pth" in (target_dir / "charA__model.pth").read_bytes()
    assert b"charB/model.pth" in (target_dir / "charB__model.pth").read_bytes()
    assert b"charA/added.index" in (target_dir / "charA__added.index").read_bytes()
    assert b"charB/added.index" in (target_dir / "charB__added.index").read_bytes()

    # Also test ZIP extraction with colliding subdirectory model & index files
    zip_file = tmp_path / "models.zip"
    with zipfile.ZipFile(zip_file, "w") as zf:
        zf.writestr("sub1/voice.pth", b"V1" * 1024)
        zf.writestr("sub1/D_100.pth", b"DISC" * 512)
        zf.writestr("sub1/x.index", b"I1" * 1024)
        zf.writestr("sub2/voice.pth", b"V2" * 1024)
        zf.writestr("sub2/x.index", b"I2" * 1024)

    zip_out = tmp_path / "zip_out"
    zip_out.mkdir()
    saved, skipped = hf_dl_mod.extract_zip_models(
        zip_file, zip_out, overwrite=False, tmp_dir=tmp_path / "_zip_tmp"
    )
    assert skipped == []
    assert set(saved) == {
        "sub1__voice.pth",
        "sub1__x.index",
        "sub2__voice.pth",
        "sub2__x.index",
    }
    assert (zip_out / "sub1__voice.pth").read_bytes() == b"V1" * 1024
    assert (zip_out / "sub2__voice.pth").read_bytes() == b"V2" * 1024


def test_upload_model_zip_multidir_and_corrupt_or_encrypted_returns_400_without_leaks(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    tmp_uploads = isolated_env["tmp_path"] / "tmp_uploads"
    monkeypatch.setattr(srv_mod, "UPLOAD_TMP_DIR", tmp_uploads)
    gdrive: DriveManager = isolated_env["gdrive"]
    hub: LogHub = isolated_env["hub"]

    uploaded_records: list[list[dict[str, str]]] = []

    async def fake_upload_model_files(_cfg, folder_name, items, **_kwargs):
        uploaded_records.append(
            [{"original_name": it["original_name"], "size": Path(it["local_path"]).stat().st_size} for it in items]
        )
        return {"ok": True, "folder_name": folder_name, "uploaded": [it["original_name"] for it in items]}

    monkeypatch.setattr(gdrive, "upload_model_files", fake_upload_model_files)
    headers = {"X-Requested-With": "ai-cover-console"}

    # 1. Valid multi-subdir ZIP preserves all colliding entries with parent prefix
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("dirA/voice.pth", b"A" * 1500)
        zf.writestr("dirA/added.index", b"IA" * 300)
        zf.writestr("dirB/voice.pth", b"B" * 1600)
        zf.writestr("dirB/added.index", b"IB" * 400)

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        r_ok = client.post(
            "/api/drive/upload-model",
            data={"folder_name": "multi_pack"},
            files={"files": ("pack.zip", buf.getvalue(), "application/zip")},
            headers=headers,
        )
        assert r_ok.status_code == 200
        _wait_for_job(hub, r_ok.json()["job"]["id"])
        assert len(uploaded_records) == 1
        got_names = {it["original_name"]: it["size"] for it in uploaded_records[0]}
        assert got_names == {
            "dirA__voice.pth": 1500,
            "dirA__added.index": 600,
            "dirB__voice.pth": 1600,
            "dirB__added.index": 800,
        }
        assert list(tmp_uploads.iterdir()) == []

        # 2. BadZipFile -> HTTP 400 with zero leftover temp files
        r_bad = client.post(
            "/api/drive/upload-model",
            data={"folder_name": "bad_pack"},
            files={"files": ("corrupt.zip", b"not-a-zip-at-all", "application/zip")},
            headers=headers,
        )
        assert r_bad.status_code == 400
        assert list(tmp_uploads.iterdir()) == []

        # 3. Encrypted ZIP entry after a valid entry -> cleans extracted files, returns 400, zero leaks
        enc_buf = io.BytesIO()
        with zipfile.ZipFile(enc_buf, "w") as zf:
            zf.writestr("ok_first.pth", b"OK" * 512)
            zf.writestr("secret_second.pth", b"encrypted-bytes")
        with zipfile.ZipFile(io.BytesIO(enc_buf.getvalue()), "r") as zf_inspect:
            sec_offset = zf_inspect.getinfo("secret_second.pth").header_offset
        enc_raw = bytearray(enc_buf.getvalue())
        # Set bit 0 (encrypted) in local file header (+6) and second central directory header (+8)
        enc_raw[sec_offset + 6] |= 0x01
        cd_pos = enc_raw.find(b"PK\x01\x02", sec_offset)
        cd_second = enc_raw.find(b"PK\x01\x02", cd_pos + 4)
        enc_raw[cd_second + 8] |= 0x01

        r_enc = client.post(
            "/api/drive/upload-model",
            data={"folder_name": "enc_pack"},
            files={"files": ("enc.zip", bytes(enc_raw), "application/zip")},
            headers=headers,
        )
        assert r_enc.status_code == 400
        assert list(tmp_uploads.iterdir()) == []

        # 4. Real zlib.error / BadZipFile inside _extract_model_zip_sync after valid entry -> cleans extracted files, returns 400
        z_buf = io.BytesIO()
        with zipfile.ZipFile(z_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("ok_first.pth", b"OK_FIRST_" * 256)
            zf.writestr("bad_second.pth", b"COMPRESSIBLE_DATA_" * 256)
        with zipfile.ZipFile(io.BytesIO(z_buf.getvalue()), "r") as zf_inspect:
            bad_info = zf_inspect.getinfo("bad_second.pth")
            payload_start = bad_info.header_offset + 30 + len(bad_info.filename.encode("utf-8"))
        z_raw = bytearray(z_buf.getvalue())
        for i in range(payload_start, min(payload_start + 12, len(z_raw))):
            z_raw[i] ^= 0xFF

        r_zlib = client.post(
            "/api/drive/upload-model",
            data={"folder_name": "zlib_pack"},
            files={"files": ("zlib_bad.zip", bytes(z_raw), "application/zip")},
            headers=headers,
        )
        assert r_zlib.status_code == 400
        assert list(tmp_uploads.iterdir()) == []


def test_download_outputs_excludes_part_files(isolated_env, monkeypatch: pytest.MonkeyPatch):
    gdrive: DriveManager = isolated_env["gdrive"]
    cfg = cfg_mod.load_config()
    dest = isolated_env["tmp_path"] / "out_dir"
    captured_args: list[list[str]] = []

    async def fake_list_outputs(_cfg, _batch):
        return {
            "ok": True,
            "batch_name": "b1",
            "output_dir": "MyDrive/推理后音频/b1",
            "files": [{"filename": "song.wav", "size_mb": 1.0, "full_path": "/content/drive/MyDrive/推理后音频/b1/song.wav"}],
        }

    async def fake_run_rclone(_cfg, extra_args, **_kwargs):
        captured_args.append(list(extra_args))
        (dest / "song.wav").write_bytes(b"RIFF" + b"\x00" * 2048)
        return 0, "", ""

    monkeypatch.setattr(gdrive, "list_outputs", fake_list_outputs)
    monkeypatch.setattr(gdrive, "_run_rclone", fake_run_rclone)

    res = asyncio.run(gdrive.download_outputs(cfg, "b1", dest))
    assert res["ok"] is True
    args = captured_args[0]
    dash_idx = args.index("--")
    flags = args[:dash_idx]
    assert "--exclude" in flags
    pairs = [(flags[i], flags[i + 1]) for i in range(len(flags) - 1) if flags[i] == "--exclude"]
    assert ("--exclude", "*.part") in pairs
    assert ("--exclude", ".*.part") in pairs


def test_token_refresh_lock_and_gender_grouping_rel_path(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    gdrive: DriveManager = isolated_env["gdrive"]
    rclone_conf = isolated_env["tmp_path"] / "rclone.conf"
    monkeypatch.setattr(dm_mod, "RCLONE_CONF", rclone_conf)
    cfg = cfg_mod.load_config()

    # < 9s aligns with rclone / golang.org/x/oauth2 10s defaultExpiryDelta refresh window
    near_exp = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=5)).isoformat()
    far_exp = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=3600)).isoformat()
    gdrive._write_remote_token(cfg, json.dumps({"access_token": "old", "expiry": near_exp}))

    exec_calls: list[list[str]] = []

    async def fake_exec_rclone(_cfg, extra_args, **_kwargs):
        exec_calls.append(list(extra_args))
        if extra_args and extra_args[0] == "about":
            await asyncio.sleep(0.02)
            gdrive._write_remote_token(cfg, json.dumps({"access_token": "fresh", "expiry": far_exp}))
            return 0, "{}", ""
        return 0, "[]", ""

    monkeypatch.setattr(gdrive, "_exec_rclone", fake_exec_rclone)

    async def run_concurrent():
        await asyncio.gather(
            gdrive._run_rclone(cfg, ["lsjson", "gdrive:music"]),
            gdrive._run_rclone(cfg, ["lsjson", "gdrive:De-reverb"]),
            gdrive._run_rclone(cfg, ["lsjson", "gdrive:推理后音频"]),
        )

    asyncio.run(run_concurrent())
    about_calls = [c for c in exec_calls if c[0] == "about"]
    lsjson_calls = [c for c in exec_calls if c[0] == "lsjson"]
    assert len(about_calls) == 1
    assert len(lsjson_calls) == 3

    # Test rel_path-keyed apply_gender_grouping handles duplicate filenames & serializes moves
    dry_state = [
        {"filename": "dup.wav", "size_mb": 1.0, "group": "unassigned", "rel_path": "dup.wav"},
        {"filename": "dup.wav", "size_mb": 1.0, "group": "female", "rel_path": "女声/dup.wav"},
        {"filename": "other.wav", "size_mb": 1.0, "group": "unassigned", "rel_path": "other.wav"},
    ]

    async def fake_list_dry(_cfg, _batch):
        return {"ok": True, "batch_name": "b1", "files": dry_state, "exists": True}

    active_moves = 0
    max_concurrent_moves = 0
    moved_pairs: list[tuple[str, str]] = []

    async def fake_move_rclone(_cfg, extra_args, **_kwargs):
        nonlocal active_moves, max_concurrent_moves
        assert extra_args[0] == "moveto"
        active_moves += 1
        max_concurrent_moves = max(max_concurrent_moves, active_moves)
        await asyncio.sleep(0.01)
        moved_pairs.append((extra_args[1], extra_args[2]))
        active_moves -= 1
        return 0, "", ""

    monkeypatch.setattr(gdrive, "list_dry_vocals", fake_list_dry)
    monkeypatch.setattr(gdrive, "_run_rclone", fake_move_rclone)

    asyncio.run(
        gdrive.apply_gender_grouping(
            cfg,
            "b1",
            {
                "dup.wav": "male",
                "女声/dup.wav": "female",
                "other.wav": "female",
            },
        )
    )
    assert max_concurrent_moves == 1
    assert moved_pairs == [
        ("gdrive:De-reverb/b1/dup.wav", "gdrive:De-reverb/b1/男声/dup.wav"),
        ("gdrive:De-reverb/b1/other.wav", "gdrive:De-reverb/b1/女声/other.wav"),
    ]


def test_uvr_and_applio_worker_exceptions_propagate_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    # 1. UVR WORKER_SOURCE main() catches exception and outputs structured JSON + exit(1)
    torch_stub = types.ModuleType("torch")
    torch_stub.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    sep_mod = types.ModuleType("audio_separator.separator")
    sep_mod.Separator = object  # type: ignore[attr-defined]
    pkg_mod = types.ModuleType("audio_separator")
    pkg_mod.separator = sep_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    monkeypatch.setitem(sys.modules, "audio_separator", pkg_mod)
    monkeypatch.setitem(sys.modules, "audio_separator.separator", sep_mod)

    uvr_cfg = tmp_path / "uvr_err.json"
    uvr_cfg.write_text(
        json.dumps(
            {
                "folders": {"drive_root": str(tmp_path / "missing_drive")},
                "uvr": {
                    "stage1_vocal_model": "m1",
                    "stage2_karaoke_model": "m2",
                    "stage3_dereverb_model": "m3",
                    "output_format": "WAV",
                },
                "batch_name": "b1",
            }
        ),
        encoding="utf-8",
    )
    uvr_ns: dict[str, Any] = {}
    exec(
        compile(
            uvr_mod.WORKER_SOURCE.replace('Path("/tmp/_uvr_job_config.json")', f"Path({str(uvr_cfg)!r})"),
            "uvr_worker_err.py",
            "exec",
        ),
        uvr_ns,
    )
    with pytest.raises(SystemExit) as exc_u:
        uvr_ns["main"]()
    assert exc_u.value.code == 1
    out_u = capsys.readouterr().out
    err_json_u = json.loads(out_u.split("___JSON_START___")[1].split("___JSON_END___")[0])
    assert err_json_u["ok"] is False
    assert "Google Drive 未挂载" in err_json_u["error"]

    # 2. Applio WORKER_SOURCE main() catches exception and outputs structured JSON + exit(1)
    applio_dir = tmp_path / "Applio"
    applio_dir.mkdir(parents=True, exist_ok=True)
    core_stub = types.ModuleType("core")
    core_stub.run_infer_script = lambda **_kw: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "core", core_stub)
    applio_cfg = tmp_path / "applio_err.json"
    applio_cfg.write_text(
        json.dumps(
            {
                "folders": {"drive_root": str(tmp_path / "missing_drive"), "dereverb_dir": "De-reverb", "output_dir": "推理后音频"},
                "batch_name": "b1",
                "groups": [],
            }
        ),
        encoding="utf-8",
    )
    applio_ns: dict[str, Any] = {}
    orig_cwd = os.getcwd()
    try:
        patched_applio = (
            applio_mod.WORKER_SOURCE
            .replace('os.chdir("/content/Applio")', f"os.chdir({str(applio_dir)!r})")
            .replace('sys.path.insert(0, "/content/Applio")', "")
            .replace('Path("/tmp/_applio_job_config.json")', f"Path({str(applio_cfg)!r})")
        )
        exec(compile(patched_applio, "applio_worker_err.py", "exec"), applio_ns)
        with pytest.raises(SystemExit) as exc_a:
            applio_ns["main"]()
        assert exc_a.value.code == 1
    finally:
        os.chdir(orig_cwd)
    out_a = capsys.readouterr().out
    err_json_a = json.loads(out_a.split("___JSON_START___")[1].split("___JSON_END___")[0])
    assert err_json_a["ok"] is False
    assert "Google Drive 未挂载" in err_json_a["error"]

    # 3. Outer run_cmd preserves worker JSON error via SystemExit(rc) instead of RuntimeError wrapper
    worker_stub_code = (
        'import json, sys\n'
        'print("___JSON_START___", flush=True)\n'
        'print(json.dumps({"ok": False, "error": "ValueError: real worker error"}), flush=True)\n'
        'print("___JSON_END___", flush=True)\n'
        'sys.exit(2)\n'
    )
    for mod in (uvr_mod, applio_mod):
        with pytest.raises(SystemExit) as exc_cmd:
            mod.run_cmd([sys.executable, "-c", worker_stub_code], pid_file=None)
        assert exc_cmd.value.code == 2
        captured_out = capsys.readouterr().out
        parsed = json.loads(captured_out.split("___JSON_START___")[1].split("___JSON_END___")[0])
        assert parsed["error"] == "ValueError: real worker error"

        with pytest.raises(RuntimeError, match="命令失败"):
            mod.run_cmd([sys.executable, "-c", "import sys; sys.exit(3)"], pid_file=None)


def test_cross_platform_tool_paths_and_install_rclone(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab = isolated_env["colab"]
    gdrive: DriveManager = isolated_env["gdrive"]
    fake_home = isolated_env["tmp_path"] / "home"
    local_bin = fake_home / ".local" / "bin"
    local_bin.mkdir(parents=True, exist_ok=True)
    (local_bin / "colab").write_text("#!/bin/sh\n", encoding="utf-8")
    (local_bin / "uv").write_text("#!/bin/sh\n", encoding="utf-8")

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    monkeypatch.setattr(cm_mod, "os", types.SimpleNamespace(name="posix"))

    assert colab.is_installed() is True
    assert colab._resolve_colab_bin() == str(local_bin / "colab")
    assert colab._resolve_uv_bin() == str(local_bin / "uv")

    # On Windows ("nt"), .exe suffix is required
    (local_bin / "colab.exe").write_text("", encoding="utf-8")
    (local_bin / "uv.exe").write_text("", encoding="utf-8")
    monkeypatch.setattr(cm_mod, "os", types.SimpleNamespace(name="nt"))
    assert colab.is_installed() is True
    assert colab._resolve_colab_bin() == str(local_bin / "colab.exe")
    assert colab._resolve_uv_bin() == str(local_bin / "uv.exe")

    # Unsupported platform in install_rclone returns clear package-manager hint
    monkeypatch.setattr(platform, "system", lambda: "FreeBSD")
    cfg = cfg_mod.load_config()
    with pytest.raises(RuntimeError, match="brew install rclone"):
        asyncio.run(gdrive.install_rclone(cfg))

    # Linux install_rclone downloads linux zip & extracts `rclone` (not `rclone.exe`)
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    linux_bin = isolated_env["tmp_path"] / "bin" / "rclone"
    monkeypatch.setattr(dm_mod, "RCLONE_BIN", linux_bin)

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w") as zf:
        zf.writestr("rclone-v1.68.0-linux-amd64/rclone", b"#!/bin/sh\necho rclone v1.68.0\n")
    zip_bytes = zip_buf.getvalue()
    captured_urls: list[str] = []

    class FakeResp:
        def __init__(self, data: bytes) -> None:
            self._bio = io.BytesIO(data)
            self.headers = {"Content-Length": str(len(data))}

        def read(self, n: int = -1) -> bytes:
            return self._bio.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    class FakeOpener:
        def open(self, req, timeout=45):
            captured_urls.append(req.full_url)
            return FakeResp(zip_bytes)

    async def fake_ver(_cfg, extra_args, **_kwargs):
        assert extra_args == ["version"]
        return 0, "rclone v1.68.0", ""

    monkeypatch.setattr(dm_mod.urllib.request, "build_opener", lambda *_a: FakeOpener())
    monkeypatch.setattr(gdrive, "_run_rclone", fake_ver)

    res = asyncio.run(gdrive.install_rclone(cfg))
    assert res["ok"] is True
    assert captured_urls == ["https://downloads.rclone.org/rclone-current-linux-amd64.zip"]
    assert res["path"] == str(linux_bin)
    assert linux_bin.exists()
    assert not linux_bin.with_name("rclone.exe").exists()


def test_cancel_during_zip_extraction_thread_cleans_all_temp_files(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    tmp_uploads = isolated_env["tmp_path"] / "tmp_uploads"
    tmp_uploads.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(srv_mod, "UPLOAD_TMP_DIR", tmp_uploads)

    extract_entered = threading.Event()
    allow_extract_finish = threading.Event()

    def slow_extract(zip_path: Path, tmp_dir: Path, *_args):
        extract_entered.set()
        allow_extract_finish.wait(timeout=5.0)
        out_f = tmp_dir / "extracted_after_cancel.pth"
        out_f.write_bytes(b"PTH" * 128)
        return [{"local_path": str(out_f), "original_name": "voice.pth"}]

    monkeypatch.setattr(srv_mod, "_extract_model_zip_sync", slow_extract)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("voice.pth", b"PTH" * 128)
    headers = {"X-Requested-With": "ai-cover-console"}

    async def scenario() -> None:
        transport = httpx.ASGITransport(app=srv_mod.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            up_task = asyncio.create_task(
                client.post(
                    "/api/drive/upload-model",
                    data={"folder_name": "m_cancel"},
                    files={"files": ("m.zip", buf.getvalue(), "application/zip")},
                    headers=headers,
                )
            )
            for _ in range(100):
                if extract_entered.is_set():
                    break
                await asyncio.sleep(0.01)
            assert extract_entered.is_set()

            cancel_task = asyncio.create_task(client.post("/api/jobs/cancel", headers=headers))
            await asyncio.sleep(0.05)
            allow_extract_finish.set()
            r_cancel = await asyncio.wait_for(cancel_task, timeout=3.0)
            assert r_cancel.status_code == 200
            r_up = await asyncio.wait_for(up_task, timeout=3.0)
            assert r_up.status_code == 409
            assert list(tmp_uploads.iterdir()) == []

    asyncio.run(scenario())
