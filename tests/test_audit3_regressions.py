from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import os
import signal
import sys
import threading
import time
import types
import urllib.request
from pathlib import Path
from typing import Any, Optional

import httpx
import pytest
from fastapi.testclient import TestClient

from backend import config as cfg_mod
from backend import drive_manager as dm_mod
from backend import gpu_reaper as reaper_mod
from backend import server as srv_mod
from backend.colab_manager import ColabManager
from backend.config import AppConfig
from backend.drive_manager import DriveManager, validate_local_target_dir
from backend.jobs import LogHub
from colab_scripts import hf_download as hf_dl_mod
from colab_scripts import run_applio_batch as applio_mod
from colab_scripts import run_uvr_pipeline as uvr_mod

HDRS = {"X-Requested-With": "ai-cover-console"}


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolates server globals, config, downloads, GPU state, and temp uploads."""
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
    monkeypatch.setattr(srv_mod, "_grouping_in_progress", False)
    monkeypatch.setattr(srv_mod, "_pick_folder_proc", None)

    yield {
        "tmp_path": tmp_path,
        "cfg_file": cfg_file,
        "dl_dir": dl_dir,
        "tmp_up": tmp_up,
        "hub": fresh_hub,
        "colab": fresh_colab,
        "gdrive": fresh_gdrive,
    }


def _wait_for_job(hub: LogHub, job_id: str, timeout: float = 5.0) -> Any:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = hub.jobs.get(job_id)
        if job is not None and job.status != "running":
            return job
        time.sleep(0.01)
    raise AssertionError(f"Timed out waiting for job {job_id}")


class _DummyProc:
    def __init__(self, pid: int = 92001) -> None:
        self.pid = pid
        self.returncode: Optional[int] = None
        self.terminated = False
        self.killed = False
        self.stdin = None

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = -15

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    async def wait(self) -> int:
        return self.returncode if self.returncode is not None else -9

    async def communicate(self) -> tuple[bytes, bytes]:
        return b"{}", b""


# ==============================================================================
# 1. [P0-1] SSE Ctrl+C shutdown wakes active streams and restores on lifespan reentry
# ==============================================================================


def test_sse_ctrl_c_graceful_shutdown_and_reentry(isolated_env):
    hub: LogHub = isolated_env["hub"]

    class _FakeReq:
        def __init__(self, disconnect_after: Optional[int] = None) -> None:
            self.calls = 0
            self.disconnect_after = disconnect_after

        async def is_disconnected(self) -> bool:
            self.calls += 1
            return bool(self.disconnect_after is not None and self.calls >= self.disconnect_after)

    async def scenario() -> None:
        # A. Open /api/events subscription, call hub.close(), assert immediate exit & 0 subscribers
        resp = await srv_mod.stream_events(_FakeReq())  # type: ignore[arg-type]
        chunks: list[Any] = []

        async def _consume(it_obj: Any, out: list[Any]) -> None:
            async for chunk in it_obj:
                out.append(chunk)

        reader1 = asyncio.create_task(_consume(resp.body_iterator, chunks))
        await asyncio.sleep(0.03)
        assert any('"type": "hello"' in str(c) for c in chunks)
        assert len(hub._subscribers) == 1

        hub.close()
        assert hub._closing is True
        await asyncio.wait_for(reader1, timeout=1.0)
        assert len(hub._subscribers) == 0

        # B. Client disconnect closes SSE subscription via request.is_disconnected()
        hub.reset_shutdown()
        req_dc = _FakeReq(disconnect_after=2)
        resp_dc = await srv_mod.stream_events(req_dc)  # type: ignore[arg-type]
        chunks_dc: list[Any] = []
        reader_dc = asyncio.create_task(_consume(resp_dc.body_iterator, chunks_dc))
        await asyncio.sleep(0.02)
        hub.log("trigger disconnect check")
        await asyncio.wait_for(reader_dc, timeout=1.0)
        assert len(hub._subscribers) == 0

        # C. Entering lifespan resets _closing=False, installs main-thread SIGINT wrapper, closes on exit
        sigint_calls: list[int] = []
        orig_handler = signal.getsignal(signal.SIGINT)

        def sentinel_sigint(signum: int, _frame: Any) -> None:
            sigint_calls.append(signum)

        signal.signal(signal.SIGINT, sentinel_sigint)
        try:
            async with srv_mod.lifespan(srv_mod.app):
                assert hub._closing is False
                resp2 = await srv_mod.stream_events(_FakeReq())  # type: ignore[arg-type]
                chunks2: list[Any] = []
                reader2 = asyncio.create_task(_consume(resp2.body_iterator, chunks2))
                await asyncio.sleep(0.03)
                assert any('"type": "hello"' in str(c) for c in chunks2)
                assert len(hub._subscribers) == 1

                # Simulate main-thread SIGINT handler triggered while SSE client is connected
                cur_handler = signal.getsignal(signal.SIGINT)
                assert callable(cur_handler)
                cur_handler(signal.SIGINT, None)
                assert sigint_calls == [signal.SIGINT]

                await asyncio.wait_for(reader2, timeout=1.0)
                assert len(hub._subscribers) == 0
                assert hub._closing is True

            # Exiting lifespan restored original SIGINT handler
            assert signal.getsignal(signal.SIGINT) is sentinel_sigint

            # D. Re-entering lifespan resets _closing=False so new SSE connections succeed cleanly
            async with srv_mod.lifespan(srv_mod.app):
                assert hub._closing is False
                resp3 = await srv_mod.stream_events(_FakeReq())  # type: ignore[arg-type]
                chunks3: list[Any] = []
                reader3 = asyncio.create_task(_consume(resp3.body_iterator, chunks3))
                await asyncio.sleep(0.03)
                assert any('"type": "hello"' in str(c) for c in chunks3)
                assert len(hub._subscribers) == 1
            # Lifespan exit closes stream automatically
            await asyncio.wait_for(reader3, timeout=1.0)
            assert hub._closing is True
            assert len(hub._subscribers) == 0
        finally:
            signal.signal(signal.SIGINT, orig_handler)

    asyncio.run(scenario())


# ==============================================================================
# 2. [P1-1] UVR short filenames with '__' and leading/trailing spaces across 3 stages
# ==============================================================================


def test_uvr_double_underscore_and_spaces_short_stems_three_stage_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    sep_calls: list[tuple[str, str]] = []
    torch_stub = types.ModuleType("torch")
    torch_stub.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: False,
        get_device_name=lambda _idx: "CPU",
        empty_cache=lambda: None,
    )

    class RealisticSeparator:
        def __init__(self, model_file_dir: str, output_dir: str, output_format: str) -> None:
            self.output_dir = Path(output_dir)
            self.output_format = output_format.lower()
            self.model_filename = ""

        def load_model(self, model_filename: str) -> None:
            self.model_filename = model_filename

        def separate(self, input_audio_path: str) -> list[str]:
            import re

            p = Path(input_audio_path)
            sep_calls.append((self.model_filename, p.name))
            # Mirror audio-separator==0.47.0 CommonSeparator.sanitize_filename
            stem = re.sub(r"_+", "_", p.stem).strip("_. ")
            model_tag = Path(self.model_filename).stem
            if "karaoke" in self.model_filename:
                stems = [
                    f"{stem}_(Vocals)_{model_tag}.{self.output_format}",
                    f"{stem}_(Backing)_{model_tag}.{self.output_format}",
                ]
            elif "dereverb" in self.model_filename:
                stems = [
                    f"{stem}_(No Reverb)_{model_tag}.{self.output_format}",
                    f"{stem}_(Reverb)_{model_tag}.{self.output_format}",
                ]
            else:
                stems = [
                    f"{stem}_(Vocals)_{model_tag}.{self.output_format}",
                    f"{stem}_(Instrumental)_{model_tag}.{self.output_format}",
                ]
            out_list: list[str] = []
            for fname in stems:
                f = self.output_dir / fname
                f.write_bytes(b"RIFF" + fname.encode("utf-8") + b"\x00" * 2048)
                out_list.append(str(f))
            return out_list

    sep_mod = types.ModuleType("audio_separator.separator")
    sep_mod.Separator = RealisticSeparator  # type: ignore[attr-defined]
    pkg_mod = types.ModuleType("audio_separator")
    pkg_mod.separator = sep_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    monkeypatch.setitem(sys.modules, "audio_separator", pkg_mod)
    monkeypatch.setitem(sys.modules, "audio_separator.separator", sep_mod)

    orig_symlink_to = Path.symlink_to

    def compat_symlink_to(self: Path, target: Path, target_is_directory: bool = False) -> None:
        try:
            orig_symlink_to(self, target, target_is_directory=target_is_directory)
        except OSError:
            import shutil

            shutil.copyfile(target, self)

    monkeypatch.setattr(Path, "symlink_to", compat_symlink_to)

    cfg_json_path = tmp_path / "_uvr_job_config.json"
    tmp_in = tmp_path / "uvr_stage_in"
    tmp_out = tmp_path / "uvr_stage_out"
    model_dir = tmp_path / "uvr_models"
    patched = (
        uvr_mod.WORKER_SOURCE
        .replace('Path("/tmp/_uvr_job_config.json")', f"Path({str(cfg_json_path)!r})")
        .replace('Path("/tmp/uvr_models")', f"Path({str(model_dir)!r})")
        .replace('Path("/tmp/uvr_stage_in")', f"Path({str(tmp_in)!r})")
        .replace('Path("/tmp/uvr_stage_out")', f"Path({str(tmp_out)!r})")
    )
    ns: dict[str, Any] = {}
    exec(compile(patched, "worker_audit3_uvr.py", "exec"), ns)

    drive_root = tmp_path / "MyDrive"
    batch = "san_test"
    music_dir = drive_root / "music" / batch
    music_dir.mkdir(parents=True, exist_ok=True)
    name1 = "Artist__Song_(Vocals).wav"
    name2 = " Song .wav"
    assert len(name1.encode("utf-8")) <= 130
    assert len(name2.encode("utf-8")) <= 130
    (music_dir / name1).write_bytes(b"RIFF" + b"\x01" * 2048)
    (music_dir / name2).write_bytes(b"RIFF" + b"\x02" * 2048)

    job_cfg = {
        "folders": {
            "drive_root": str(drive_root),
            "music_dir": "music",
            "vocal_sep_dir": "Vocal and Instrumental Separation",
            "deharmony_dir": "De-harmony",
            "dereverb_dir": "De-reverb",
        },
        "uvr": {
            "stage1_vocal_model": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
            "stage2_karaoke_model": "bs_roformer_karaoke_anvuew.ckpt",
            "stage3_dereverb_model": "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt",
            "output_format": "WAV",
        },
        "batch_name": batch,
        "overwrite": False,
        "stages": [1, 2, 3],
    }
    cfg_json_path.write_text(json.dumps(job_cfg, ensure_ascii=False), encoding="utf-8")

    # Run 1: all 3 stages succeed for both tricky filenames without misclassification
    ns["main"]()
    out1 = capsys.readouterr().out
    parsed1 = json.loads(out1.split("___JSON_START___")[1].split("___JSON_END___")[0])
    assert parsed1["ok"] is True
    assert parsed1["failed_count"] == 0
    for st in ("stage1", "stage2", "stage3"):
        assert parsed1["summary"][st]["processed"] == 2
        assert parsed1["summary"][st]["failed"] == 0

    vocal_outer = list((drive_root / "Vocal and Instrumental Separation").glob("*.wav"))
    vocal_batch = list((drive_root / "Vocal and Instrumental Separation" / batch).glob("*.wav"))
    deharm_outer = list((drive_root / "De-harmony").glob("*.wav"))
    deharm_batch = list((drive_root / "De-harmony" / batch).glob("*.wav"))
    derev_outer = list((drive_root / "De-reverb").glob("*.wav"))
    derev_batch = list((drive_root / "De-reverb" / batch).glob("*.wav"))

    assert len(vocal_outer) == 2 and all("_(Instrumental)_" in f.name for f in vocal_outer)
    assert len(vocal_batch) == 2 and all("_(Vocals)_" in f.name for f in vocal_batch)
    assert len(deharm_outer) == 2 and all("_(Backing)_" in f.name for f in deharm_outer)
    assert len(deharm_batch) == 2 and all(not "_(Backing)_" in f.name for f in deharm_batch)
    assert len(derev_outer) == 2 and all("_(Reverb)_" in f.name for f in derev_outer)
    assert len(derev_batch) == 2 and all("_(No Reverb)_" in f.name for f in derev_batch)
    assert any(f.name.startswith("Artist__Song_(Vocals)_") for f in vocal_batch)
    assert any(f.name.startswith(" Song _") for f in vocal_batch)
    assert any(f.name.startswith("Artist__Song_(Vocals)_") for f in deharm_batch)
    assert any(f.name.startswith(" Song _") for f in deharm_batch)
    assert any(f.name.startswith("Artist__Song") for f in derev_batch)
    assert any("Song" in f.name and not f.name.startswith("Artist__Song") for f in derev_batch)

    assert len(parsed1["written_files"]) == 6
    assert len(parsed1["outer_written_files"]) == 6
    for wf in parsed1["outer_written_files"]:
        fp = drive_root / wf["rel_path"]
        assert fp.exists()
        assert wf["md5"] == hashlib.md5(fp.read_bytes()).hexdigest()

    # Run 2: overwrite=False hits [跳过/断点续跑] across all 6 file-stage pairs
    sep_calls.clear()
    ns["main"]()
    out2 = capsys.readouterr().out
    assert out2.count("[跳过/断点续跑]") == 6
    parsed2 = json.loads(out2.split("___JSON_START___")[1].split("___JSON_END___")[0])
    assert parsed2["ok"] is True
    for st in ("stage1", "stage2", "stage3"):
        assert parsed2["summary"][st]["processed"] == 0
        assert parsed2["summary"][st]["skipped"] == 2
    assert sep_calls == []
    assert parsed2["written_files"] == []
    assert parsed2["outer_written_files"] == []


# ==============================================================================
# 3. [P1-5] UVR outer_written_files remote MD5 verified before auto-stop
# ==============================================================================


def test_uvr_outer_written_files_remote_md5_verified_before_auto_stop(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]
    gdrive: DriveManager = isolated_env["gdrive"]
    hub: LogHub = isolated_env["hub"]

    dry_bytes = b"RIFF_DRY_TRACK"
    inst_bytes = b"RIFF_INSTR_TRACK"
    dry_md5 = hashlib.md5(dry_bytes).hexdigest()
    inst_md5 = hashlib.md5(inst_bytes).hexdigest()

    stop_calls: list[str] = []
    invalidated_filenames: list[Any] = []
    outer_ready = False

    async def fake_ensure_ready(*_a, **_kw):
        return None

    async def fake_stop_session(cfg, **_kw):
        stop_calls.append(cfg.session_name)
        return "stopped"

    async def fake_exec_uvr(*_a, **_kw):
        return {
            "ok": True,
            "written_files": [
                {
                    "rel_path": "De-reverb/b1/track_(No Reverb)_s3.wav",
                    "size": len(dry_bytes),
                    "md5": dry_md5,
                }
            ],
            "outer_written_files": [
                {
                    "rel_path": "Vocal and Instrumental Separation/track_(Instrumental)_s1.wav",
                    "size": len(inst_bytes),
                    "md5": inst_md5,
                }
            ],
        }

    async def fake_lsjson(_cfg, sub_dir: str, **_kw):
        if sub_dir == "De-reverb/b1":
            return [
                {
                    "Name": "track_(No Reverb)_s3.wav",
                    "Path": "track_(No Reverb)_s3.wav",
                    "Size": len(dry_bytes),
                    "IsDir": False,
                    "Hashes": {"md5": dry_md5},
                }
            ]
        if sub_dir == "Vocal and Instrumental Separation":
            if not outer_ready:
                # Wrong MD5 / stale placeholder simulates incomplete FUSE sync on outer file
                return [
                    {
                        "Name": "track_(Instrumental)_s1.wav",
                        "Path": "track_(Instrumental)_s1.wav",
                        "Size": len(inst_bytes),
                        "IsDir": False,
                        "Hashes": {"md5": "0" * 32},
                    }
                ]
            return [
                {
                    "Name": "track_(Instrumental)_s1.wav",
                    "Path": "track_(Instrumental)_s1.wav",
                    "Size": len(inst_bytes),
                    "IsDir": False,
                    "Hashes": {"md5": inst_md5},
                }
            ]
        return []

    orig_wait = gdrive.wait_for_remote_files

    async def fast_wait(cfg, rdir, files, **kw):
        kw["timeout"] = 0.05
        kw["interval"] = 0.01
        return await orig_wait(cfg, rdir, files, **kw)

    orig_invalidate = gdrive.invalidate_preview_cache

    def spy_invalidate(**kw):
        invalidated_filenames.append(kw.get("filenames"))
        return orig_invalidate(**kw)

    monkeypatch.setattr(colab, "ensure_ready", fake_ensure_ready)
    monkeypatch.setattr(colab, "stop_session", fake_stop_session)
    monkeypatch.setattr(colab, "exec_json_script", fake_exec_uvr)
    monkeypatch.setattr(gdrive, "is_installed", lambda: True)
    monkeypatch.setattr(gdrive, "_has_remote", lambda _r: True)
    monkeypatch.setattr(gdrive, "_lsjson", fake_lsjson)
    monkeypatch.setattr(gdrive, "wait_for_remote_files", fast_wait)
    monkeypatch.setattr(gdrive, "invalidate_preview_cache", spy_invalidate)

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        # Subcase A: outer Instrumental MD5 mismatch -> must NOT stop GPU & emits warning
        r1 = client.post(
            "/api/uvr/run",
            json={"batch_name": "b1", "auto_stop": True, "stages": [1]},
            headers=HDRS,
        )
        assert r1.status_code == 200
        job1 = _wait_for_job(hub, r1.json()["job"]["id"])
        assert job1.status == "succeeded"
        assert stop_calls == []
        assert any("核验超时" in e["message"] and e["level"] == "warn" for e in hub.recent_logs(20))
        # Preview cache invalidation only includes primary written_files, NOT outer_written_files
        assert invalidated_filenames[-1] == ["De-reverb/b1/track_(No Reverb)_s3.wav"]

        # Subcase B: outer MD5 now matches -> stop_session succeeds
        outer_ready = True
        r2 = client.post(
            "/api/uvr/run",
            json={"batch_name": "b1", "auto_stop": True, "stages": [1]},
            headers=HDRS,
        )
        assert r2.status_code == 200
        job2 = _wait_for_job(hub, r2.json()["job"]["id"])
        assert job2.status == "succeeded"
        assert len(stop_calls) == 1


# ==============================================================================
# 4. [P1-2 & P2-3] Gender grouping concurrency 409 guards & cycle .tmp rollback
# ==============================================================================


def test_gender_grouping_concurrency_lock_ui_and_cycle_rollback(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]
    gdrive: DriveManager = isolated_env["gdrive"]
    cfg = cfg_mod.load_config()

    async def scenario_concurrency() -> None:
        entered = asyncio.Event()
        release = asyncio.Event()
        stop_calls: list[str] = []

        async def slow_grouping(_cfg, batch_name: str, _assignments: dict[str, str]):
            entered.set()
            await release.wait()
            return {
                "ok": True,
                "batch_name": batch_name,
                "counts": {"female": 1, "male": 0, "unassigned": 0},
                "files": [],
            }

        async def fake_stop(*_a, **_kw):
            stop_calls.append("stop")
            return "stopped"

        with monkeypatch.context() as mp:
            mp.setattr(gdrive, "apply_gender_grouping", slow_grouping)
            mp.setattr(colab, "stop_session", fake_stop)
            colab.gpu_active = True

            transport = httpx.ASGITransport(app=srv_mod.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
                grp_task = asyncio.create_task(
                    client.post(
                        "/api/drive/group-gender",
                        json={"batch_name": "b1", "assignments": {"a.wav": "female"}},
                        headers=HDRS,
                    )
                )
                await asyncio.wait_for(entered.wait(), timeout=2.0)
                assert srv_mod._grouping_in_progress is True

                # Idle reaper must treat _grouping_in_progress as busy and skip GPU stop
                srv_mod._last_activity_ts = 0.0
                await srv_mod._idle_reaper_tick(now=99999.0)
                assert stop_calls == []

                # Concurrent conflicting endpoints all return 409
                r_dup_grp = await client.post(
                    "/api/drive/group-gender",
                    json={"batch_name": "b1", "assignments": {"a.wav": "male"}},
                    headers=HDRS,
                )
                r_applio = await client.post(
                    "/api/applio/run",
                    json={
                        "batch_name": "b1",
                        "groups": [{"group": "female", "enabled": True, "pth_path": "/m.pth"}],
                    },
                    headers=HDRS,
                )
                r_drive_auth = await client.post("/api/drive/auth", headers=HDRS)
                r_login = await client.post("/api/auth/login", headers=HDRS)
                r_logout = await client.post("/api/auth/logout", headers=HDRS)
                r_stop = await client.post("/api/session/stop", headers=HDRS)
                for resp in (r_dup_grp, r_applio, r_drive_auth, r_login, r_logout, r_stop):
                    assert resp.status_code == 409

                release.set()
                r_first = await grp_task
                assert r_first.status_code == 200
                assert srv_mod._grouping_in_progress is False
        colab.gpu_active = False

    asyncio.run(scenario_concurrency())

    # Part B: 2-cycle swap failure at step 2 rolls back ._swap_*.tmp back to original source
    async def scenario_cycle_rollback() -> None:
        files_state: dict[str, bytes] = {
            "女声/dup.wav": b"FEMALE_AUDIO",
            "男声/dup.wav": b"MALE_AUDIO",
        }
        moveto_ops: list[tuple[str, str, int]] = []
        base_prefix = "gdrive:De-reverb/b_cycle/"

        async def fake_list_dry(_cfg, batch_name: str, **_kw):
            return {
                "ok": True,
                "batch_name": batch_name,
                "exists": True,
                "files": [
                    {"filename": "dup.wav", "size_mb": 1.0, "group": "female", "rel_path": "女声/dup.wav"},
                    {"filename": "dup.wav", "size_mb": 1.0, "group": "male", "rel_path": "男声/dup.wav"},
                ],
            }

        async def fake_run_rclone(_cfg, extra_args, **_kw):
            assert extra_args[0] == "moveto"
            src_rel = extra_args[1][len(base_prefix):]
            dst_rel = extra_args[2][len(base_prefix):]
            if len(moveto_ops) == 1:
                # Fail on step 2 (the non-temp swap into freed slot)
                moveto_ops.append((src_rel, dst_rel, 1))
                return 1, "", "simulated transient move error"
            moveto_ops.append((src_rel, dst_rel, 0))
            files_state[dst_rel] = files_state.pop(src_rel)
            return 0, "", ""

        monkeypatch.setattr(gdrive, "list_dry_vocals", fake_list_dry)
        monkeypatch.setattr(gdrive, "_run_rclone", fake_run_rclone)

        with pytest.raises(RuntimeError, match="云盘移动失败"):
            await gdrive.apply_gender_grouping(
                cfg,
                "b_cycle",
                {"女声/dup.wav": "male", "男声/dup.wav": "female"},
            )

        assert len(moveto_ops) == 3
        step1_src, step1_tmp, rc1 = moveto_ops[0]
        assert rc1 == 0 and step1_src == "女声/dup.wav" and "._swap_" in step1_tmp and step1_tmp.endswith(".tmp")
        assert moveto_ops[1][2] == 1
        # Step 3 is the automatic rollback of step1_tmp -> 女声/dup.wav
        assert moveto_ops[2] == (step1_tmp, "女声/dup.wav", 0)
        assert files_state == {
            "女声/dup.wav": b"FEMALE_AUDIO",
            "男声/dup.wav": b"MALE_AUDIO",
        }
        assert not any(k.endswith(".tmp") for k in files_state)

    asyncio.run(scenario_cycle_rollback())


# ==============================================================================
# 5. [P1-3 & P2-4] Colab in-flight status probe epoch isolation & /api/auth/logout
# ==============================================================================


def test_colab_inflight_status_probe_does_not_clobber_stop_or_logout(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]
    hub: LogHub = isolated_env["hub"]
    cfg = cfg_mod.load_config()
    monkeypatch.setattr(colab, "is_installed", lambda: True)

    async def scenario() -> None:
        # Subcase A: _attempt == 0 blocked during stop_session retries with fresh stopped state;
        # secondary conflict on _attempt == 1 must NEVER clobber gpu_active / orphan_detected / _status_cache
        entered_0 = asyncio.Event()
        release_0 = asyncio.Event()
        entered_1 = asyncio.Event()
        release_1 = asyncio.Event()
        sess_calls = 0

        async def racing_run_simple(_cfg, args, **_kw):
            nonlocal sess_calls
            if args == ["whoami"]:
                return 0, "Email: user@example.com\n"
            if args == ["sessions"]:
                sess_calls += 1
                seq = sess_calls
                if seq == 1:
                    entered_0.set()
                    await release_0.wait()
                    return 0, "Session: ai-cover | Hardware: T4\n"
                entered_1.set()
                await release_1.wait()
                # Even if an old sessions call claims active before a secondary stop_session,
                # epoch mismatch must reject writing gpu_active / _status_cache
                return 0, "Session: ai-cover | Hardware: T4\n"
            if args[:2] == ["stop", "-s"]:
                return 0, "stopped"
            if args == ["logout"]:
                return 0, "logged out"
            return 0, ""

        monkeypatch.setattr(colab, "_run_simple", racing_run_simple)
        probe_task = asyncio.create_task(colab.get_account_status(cfg, force=True))
        await asyncio.wait_for(entered_0.wait(), timeout=2.0)

        # First stop_session completes while probe attempt 0 is in-flight
        await colab.stop_session(cfg)
        assert colab.gpu_active is False
        assert colab.orphan_detected is False
        assert reaper_mod.read_gpu_state()["gpu_active"] is False

        release_0.set()
        await asyncio.wait_for(entered_1.wait(), timeout=2.0)

        # Secondary state transition (logout) while attempt 1 retry is in-flight
        await colab.logout(cfg)
        release_1.set()
        st = await probe_task
        assert st["gpu_active"] is False
        assert colab.gpu_active is False
        assert colab.orphan_detected is False
        assert reaper_mod.read_gpu_state()["gpu_active"] is False
        assert colab._status_cache is None

        # Subcase B: [P2-4] active _auth_proc blocks HTTP /api/auth/logout with 409;
        # colab.logout() terminates non-mount _auth_proc directly;
        # HTTP /api/auth/logout maps rc!=0 to 502 and warns & clears GPU on rc==0
        auth_proc = _DummyProc(pid=99011)
        colab._auth_proc = auth_proc  # type: ignore[assignment]
        colab.gpu_active = True
        colab._mark_gpu_state(True, session_name=cfg.session_name, started_here=True, orphan=False)
        logout_rc = {"code": 0}

        async def logout_run(_cfg, args, **_kw):
            if args == ["logout"]:
                return logout_rc["code"], "network failure" if logout_rc["code"] != 0 else "bye"
            return 0, ""

        monkeypatch.setattr(colab, "_run_simple", logout_run)
        transport = httpx.ASGITransport(app=srv_mod.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            assert (await client.post("/api/auth/logout", headers=HDRS)).status_code == 409

            # Direct colab.logout() cleans up lingering non-mount _auth_proc
            await colab.logout(cfg)
            assert auth_proc.killed or auth_proc.terminated
            assert colab._auth_proc is None
            assert colab.gpu_active is False

            # Now test HTTP /api/auth/logout error mapping (502) and GPU warning clear (200)
            colab._mark_gpu_state(True, session_name=cfg.session_name, started_here=True, orphan=False)
            logout_rc["code"] = 1
            r_fail = await client.post("/api/auth/logout", headers=HDRS)
            assert r_fail.status_code == 502
            assert colab.gpu_active is True  # failed logout did not pretend success

            logout_rc["code"] = 0
            r_ok = await client.post("/api/auth/logout", headers=HDRS)
            assert r_ok.status_code == 200
            assert colab.gpu_active is False
            assert reaper_mod.read_gpu_state()["gpu_active"] is False
            assert any("未释放的 GPU 会话" in e["message"] and e["level"] == "warn" for e in hub.recent_logs(20))

    asyncio.run(scenario())


# ==============================================================================
# 6. [P1-4] exec_json_script rejects rc==0 without JSON block & skips auto_stop
# ==============================================================================


def test_exec_json_script_rejects_zero_exit_without_json_and_skips_auto_stop(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]
    hub: LogHub = isolated_env["hub"]
    cfg = cfg_mod.load_config()

    stop_calls: list[str] = []

    async def fake_ensure_ready(*_a, **_kw):
        return None

    async def fake_stop_session(c, **_kw):
        stop_calls.append(c.session_name)
        return "stopped"

    async def fake_run_simple(*_a, **_kw):
        return 0, "Killed (OOM truncated before ___JSON_START___)"

    monkeypatch.setattr(colab, "ensure_ready", fake_ensure_ready)
    monkeypatch.setattr(colab, "stop_session", fake_stop_session)
    monkeypatch.setattr(colab, "_run_simple", fake_run_simple)

    with pytest.raises(RuntimeError, match="远端脚本未返回有效 JSON 结果"):
        asyncio.run(colab.exec_json_script(cfg, Path("run_uvr_pipeline.py"), {"batch_name": "b1"}))

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        r = client.post(
            "/api/uvr/run",
            json={"batch_name": "b1", "auto_stop": True, "stages": [1]},
            headers=HDRS,
        )
        assert r.status_code == 200
        job = _wait_for_job(hub, r.json()["job"]["id"])
        assert job.status == "failed"
        assert "远端脚本未返回有效 JSON 结果" in (job.error or "")
        assert stop_calls == []


# ==============================================================================
# 7. [P1-6 & P1-7] hf_download Content-Length check + save_config atomic & bak guard
# ==============================================================================


def test_hf_download_truncation_detection_and_config_atomic_save_backup_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    # Subcase A: hf_download.py rejects truncated download & writes nothing to Drive target dir
    drive_root = tmp_path / "MyDrive"
    target_dir = drive_root / "ApplioBackup" / "voice_trunc"
    drive_root.mkdir(parents=True, exist_ok=True)
    tmp_dl = tmp_path / "_hf_dl"

    class _TruncResp:
        def __init__(self, body: bytes, content_len: int) -> None:
            self._bio = io.BytesIO(body)
            self.headers = {"Content-Length": str(content_len)}

        def read(self, n: int = -1) -> bytes:
            return self._bio.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    monkeypatch.setattr(urllib.request, "urlopen", lambda *_a, **_kw: _TruncResp(b"X" * 4000, 10000))
    local_part = tmp_dl / "part_model.pth.part"
    with pytest.raises(RuntimeError, match=r"下载不完整 \(4000/10000 bytes\)"):
        hf_dl_mod.download_hf_file("u/r", "main", "model.pth", local_part, idx=1, total_files=1)
    assert not local_part.exists()

    payload = {
        "repo_id": "u/r",
        "revision": "main",
        "folder_name": "voice_trunc",
        "files": ["model.pth"],
        "folders": {"drive_root": str(drive_root), "applio_backup_dir": "ApplioBackup"},
        "extract_zips": False,
        "overwrite": False,
    }
    monkeypatch.setenv("JOB_CONFIG_B64", base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii"))
    monkeypatch.setattr(hf_dl_mod, "TMP_DL_DIR", tmp_dl)
    with pytest.raises(SystemExit) as sys_exit:
        hf_dl_mod.main()
    assert sys_exit.value.code == 1
    parsed_err = json.loads(capsys.readouterr().out.split("___JSON_START___")[1].split("___JSON_END___")[0])
    assert parsed_err["ok"] is False
    assert "4000/10000" in parsed_err["error"]
    assert list(target_dir.glob("*")) == []

    # Subcase B: save_config atomic replace + thread safety + 0-byte file does not overwrite non-empty .bak
    cfg_dir = tmp_path / "cfg_atomic"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = cfg_dir / "config.json"
    bak_path = cfg_dir / "config.json.bak"
    monkeypatch.setattr(cfg_mod, "CONFIG_PATH", cfg_path)
    cfg_mod.consume_config_warning()

    errors: list[BaseException] = []

    def writer(tid: int) -> None:
        try:
            for i in range(25):
                c = AppConfig(session_name=f"sess_{tid}_{i}", download_dir=str(tmp_path / "dl"))
                cfg_mod.save_config(c)
        except BaseException as exc:
            errors.append(exc)

    def reader() -> None:
        try:
            for _ in range(30):
                loaded = cfg_mod.load_config()
                assert loaded.session_name
                assert cfg_mod.consume_config_warning() is None
        except BaseException as exc:
            errors.append(exc)

    cfg_mod.save_config(AppConfig(download_dir=str(tmp_path / "dl")))
    threads = [threading.Thread(target=writer, args=(i,)) for i in range(3)] + [
        threading.Thread(target=reader) for _ in range(3)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
    assert errors == []
    assert list(cfg_dir.glob("*.tmp")) == []

    # Empty 0-byte config.json must NOT clobber non-empty config.json.bak
    bak_path.write_text('{"preserved_backup": true}', encoding="utf-8")
    cfg_path.write_text("", encoding="utf-8")
    fallback_cfg = cfg_mod.load_config()
    assert isinstance(fallback_cfg, AppConfig)
    assert cfg_mod.consume_config_warning() is not None
    assert bak_path.read_text(encoding="utf-8") == '{"preserved_backup": true}'


# ==============================================================================
# 8. [P2-1, P2-2, P2-5, P2-6, P2-8] Preview isolation, eviction, config reset, UNC, Applio dup names
# ==============================================================================


def test_preview_same_name_isolation_config_invalidation_and_unc_guards(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    gdrive: DriveManager = isolated_env["gdrive"]
    tmp_path: Path = isolated_env["tmp_path"]
    tmp_up: Path = isolated_env["tmp_up"]

    # Subcase A: 同名不同子目录干音 (女声/dup.wav vs 男声/dup.wav) 互不串播 + LRU 上限淘汰 + stale lock 清理
    payload_map = {
        "gdrive:De-reverb/b_iso/女声/dup.wav": b"RIFF_FEMALE_BYTES",
        "gdrive:De-reverb/b_iso/男声/dup.wav": b"RIFF_MALE_BYTES",
    }

    async def iso_rclone(_cfg, extra_args, **_kw):
        src_remote = extra_args[-2]
        dst = Path(extra_args[-1])
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(payload_map.get(src_remote, b"RIFF_OTHER_" + src_remote.encode("utf-8")))
        return 0, "", ""

    monkeypatch.setattr(gdrive, "_run_rclone", iso_rclone)
    monkeypatch.setattr(dm_mod, "RCLONE_CONF", tmp_path / "rclone.conf")

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        rf = client.get(
            "/api/drive/preview-audio",
            params={"kind": "dry", "batch_name": "b_iso", "rel_path": "女声/dup.wav"},
        )
        rm = client.get(
            "/api/drive/preview-audio",
            params={"kind": "dry", "batch_name": "b_iso", "rel_path": "男声/dup.wav"},
        )
        assert rf.status_code == 200 and rf.content == b"RIFF_FEMALE_BYTES"
        assert rm.status_code == 200 and rm.content == b"RIFF_MALE_BYTES"

        # Eviction: fetching 15 distinct output files bounds preview_cache <= 12 files & cleans stale locks
        for i in range(15):
            r_i = client.get(
                "/api/drive/preview-audio",
                params={"kind": "output", "batch_name": "b_lru", "rel_path": f"track_{i:02d}.wav"},
            )
            assert r_i.status_code == 200
        cached_after_lru = list((tmp_up / "preview_cache").iterdir())
        assert len(cached_after_lru) <= gdrive._PREVIEW_CACHE_MAX_FILES
        # Every remaining entry in _preview_locks points to an existing cached file
        for lock_p in gdrive._preview_locks:
            assert lock_p.exists()

        # Subcase B: PUT /api/config changing folders.dereverb_dir invalidates preview cache
        assert len(list((tmp_up / "preview_cache").iterdir())) > 0
        cfg_data = cfg_mod.load_config().model_dump()
        cfg_data["folders"]["dereverb_dir"] = "De-reverb-v2"
        r_cfg_ok = client.put("/api/config", json=cfg_data, headers=HDRS)
        assert r_cfg_ok.status_code == 200
        assert not (tmp_up / "preview_cache").exists()

        # Subcase C: Mixed-slash UNC rejected BEFORE Path.resolve + PUT /api/config rejects UNC download_dir
        orig_resolve = Path.resolve

        def no_network_resolve(self: Path, *args, **kwargs):
            s = str(self)
            assert not s.startswith(("\\\\", "//", "/\\", "\\/")), f"UNC reached Path.resolve: {s}"
            return orig_resolve(self, *args, **kwargs)

        monkeypatch.setattr(Path, "resolve", no_network_resolve)
        for bad_unc in ("/\\192.168.1.1\\share", "\\/192.168.1.1/share", "\\\\192.168.1.1\\share"):
            with pytest.raises(ValueError):
                validate_local_target_dir(bad_unc)
            bad_cfg = cfg_mod.load_config().model_dump()
            bad_cfg["download_dir"] = bad_unc
            assert client.put("/api/config", json=bad_cfg, headers=HDRS).status_code == 400

        # Subcase D: pick_local_folder sanitizes UNC initial_dir & rejects UNC chosen result
        seen_init_args: list[str] = []
        chosen_payload = {"path": str(tmp_path / "picked_ok")}

        class _PickProc(_DummyProc):
            def __init__(self, chosen_ref: dict[str, str]) -> None:
                super().__init__(pid=93001)
                self._ref = chosen_ref
                self.returncode = 0

            async def communicate(self) -> tuple[bytes, bytes]:
                return json.dumps(self._ref).encode("utf-8"), b""

        async def fake_spawn(*args, **_kw):
            seen_init_args.append(str(args[3]))
            return _PickProc(chosen_payload)

        monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
        r_pick_ok = client.post(
            "/api/local/pick-folder",
            json={"initial_dir": "/\\192.168.1.1\\share", "save_as_default": False},
            headers=HDRS,
        )
        assert r_pick_ok.status_code == 200
        assert seen_init_args[-1] == str(Path.home())

        chosen_payload["path"] = "\\\\192.168.1.1\\evil_share"
        r_pick_bad = client.post(
            "/api/local/pick-folder",
            json={"initial_dir": str(tmp_path), "save_as_default": True},
            headers=HDRS,
        )
        assert r_pick_bad.status_code == 400

        # Subcase E: [P2-5] pick_local_folder kills Tk proc on asyncio.CancelledError
        hung_tk_proc = _DummyProc(pid=93002)

        async def hang_comm() -> tuple[bytes, bytes]:
            await asyncio.sleep(60)
            return b"{}", b""

        hung_tk_proc.communicate = hang_comm  # type: ignore[method-assign]

        async def spawn_hung(*_args, **_kw):
            return hung_tk_proc

        monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn_hung)

        async def cancel_pick_scenario() -> None:
            t = asyncio.create_task(
                srv_mod.pick_local_folder(srv_mod.PickFolderRequest(initial_dir=str(tmp_path)))
            )
            await asyncio.sleep(0.05)
            t.cancel()
            with pytest.raises(asyncio.CancelledError):
                await t
            assert hung_tk_proc.killed or hung_tk_proc.terminated
            assert srv_mod._pick_folder_proc is None

        asyncio.run(cancel_pick_scenario())

    # Subcase F: [P2-8] start_auth passes `--` before `drive` & [P2-1] _await_thread_cancel_safe converts RuntimeError
    auth_cmds: list[list[str]] = []

    class _FakeAuthProc(_DummyProc):
        def __init__(self) -> None:
            super().__init__(pid=93003)
            self.stdout = asyncio.StreamReader()
            self.stdout.feed_data(b"Go to http://127.0.0.1:53682/auth?state=ok\n")
            self.stdout.feed_eof()
            self.returncode = 0

    async def spy_auth_spawn(*args, **_kw):
        auth_cmds.append([str(a) for a in args])
        return _FakeAuthProc()

    monkeypatch.setattr(gdrive, "_resolve_rclone", lambda: "rclone")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spy_auth_spawn)
    auth_cfg = cfg_mod.load_config()
    auth_cfg.rclone_client_id = "-leading-dash-id"
    auth_cfg.rclone_client_secret = "-leading-dash-secret"
    asyncio.run(gdrive.start_auth(auth_cfg, timeout=5.0))
    if gdrive._auth_reader_task is not None:
        asyncio.run(asyncio.sleep(0.02))
    assert auth_cmds[0][:4] == ["rclone", "authorize", "--", "drive"]
    assert auth_cmds[0][4:6] == ["-leading-dash-id", "-leading-dash-secret"]

    ev = threading.Event()

    def raise_runtime_on_cancel(cancel_event: threading.Event) -> None:
        cancel_event.set()
        raise RuntimeError("upload staging cancelled")

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(srv_mod._await_thread_cancel_safe(raise_runtime_on_cancel, cancel_event=ev))

    # Subcase G: [P2-6] run_applio_batch.py disambiguates cross-group & same-group duplicate stems
    drive_ap = tmp_path / "DriveApplio"
    for rel in ("De-reverb/b_ap/女声/song.wav", "De-reverb/b_ap/男声/song.wav", "De-reverb/b_ap/女声/song.flac"):
        p = drive_ap / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"DRY" * 512)
    pth = drive_ap / "ApplioBackup" / "m1" / "v.pth"
    pth.parent.mkdir(parents=True, exist_ok=True)
    pth.write_bytes(b"PTH" * 512)

    ap_dir = tmp_path / "ApplioRoot"
    ap_dir.mkdir(parents=True, exist_ok=True)
    ap_cfg_path = tmp_path / "ap_cfg.json"
    ap_cfg_path.write_text(
        json.dumps(
            {
                "folders": {"drive_root": str(drive_ap), "dereverb_dir": "De-reverb", "output_dir": "推理后音频"},
                "batch_name": "b_ap",
                "overwrite": False,
                "append_model_name": False,
                "groups": [
                    {"group": "female", "enabled": True, "pth_path": str(pth)},
                    {"group": "male", "enabled": True, "pth_path": str(pth)},
                ],
            }
        ),
        encoding="utf-8",
    )
    core_stub = types.ModuleType("core")
    core_stub.run_infer_script = lambda *, output_path, input_path, **_kw: Path(output_path).write_bytes(  # type: ignore[attr-defined]
        b"OUT_" + Path(input_path).name.encode("utf-8") + b"\x00" * 1200
    )
    monkeypatch.setitem(sys.modules, "core", core_stub)
    orig_cwd = os.getcwd()
    try:
        patched_ap = (
            applio_mod.WORKER_SOURCE
            .replace('os.chdir("/content/Applio")', f"os.chdir({str(ap_dir)!r})")
            .replace('sys.path.insert(0, "/content/Applio")', "")
            .replace('Path("/tmp/_applio_stage_out")', f"Path({str(tmp_path / 'ap_stage')!r})")
            .replace('Path("/tmp/_applio_job_config.json")', f"Path({str(ap_cfg_path)!r})")
            .replace("time.sleep(1.5)", "pass")
        )
        ap_ns: dict[str, Any] = {}
        exec(compile(patched_ap, "worker_ap_dup.py", "exec"), ap_ns)
        ap_ns["main"]()
    finally:
        os.chdir(orig_cwd)

    out_dir_ap = drive_ap / "推理后音频" / "b_ap"
    produced_names = sorted(p.name for p in out_dir_ap.glob("*.wav"))
    assert len(produced_names) == 3
    assert set(produced_names) == {"song_output.wav", "song_女声_output.wav", "song_男声_output.wav"}
