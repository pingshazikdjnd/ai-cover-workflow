from __future__ import annotations

import asyncio
import base64
import datetime
import hashlib
import io
import json
import shutil
import socket
import sys
import threading
import time
import types
import zipfile
from pathlib import Path
from typing import Any, Optional

import httpx
import pytest

from backend import config as cfg_mod
from backend import drive_manager as dm_mod
from backend import server as srv_mod
from backend.colab_manager import ColabManager
from backend.config import AppConfig
from backend.drive_manager import DriveManager
from backend.jobs import LogHub
from colab_scripts import hf_download as hf_dl_mod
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


def _wait_for_job(hub: LogHub, job_id: str, timeout: float = 5.0) -> Any:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = hub.jobs.get(job_id)
        if job is not None and job.status != "running":
            return job
        time.sleep(0.01)
    raise AssertionError(f"Timed out waiting for job {job_id}")


class _FakeReader:
    def __init__(self) -> None:
        self._ev = asyncio.Event()

    async def read(self, _n: int = 8192) -> bytes:
        await self._ev.wait()
        return b""

    async def readline(self) -> bytes:
        await self._ev.wait()
        return b""


class _FakeProc:
    def __init__(self) -> None:
        self.pid = 91999
        self.returncode: Optional[int] = None
        self.stdout = _FakeReader()
        self.stdin = None

    def terminate(self) -> None:
        self.returncode = -15

    def kill(self) -> None:
        self.returncode = -9

    async def wait(self) -> int:
        return self.returncode if self.returncode is not None else -9


def _load_uvr_worker_namespace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sep_records: list[str]
) -> dict[str, Any]:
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
            p = Path(input_audio_path)
            sep_records.append(p.name)
            stem = p.stem
            model_tag = Path(self.model_filename).stem
            out_f = self.output_dir / f"{stem}_(Vocals)_{model_tag}.{self.output_format}"
            out_f.write_bytes(b"RIFF" + b"\x01" * 4096)
            return [str(out_f)]

    sep_mod = types.ModuleType("audio_separator.separator")
    sep_mod.Separator = FakeSeparator  # type: ignore[attr-defined]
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
            shutil.copyfile(target, self)

    monkeypatch.setattr(Path, "symlink_to", compat_symlink_to)

    tmp_in = tmp_path / "uvr_stage_in"
    tmp_out = tmp_path / "uvr_stage_out"
    model_dir = tmp_path / "uvr_models"
    patched = (
        uvr_mod.WORKER_SOURCE
        .replace('Path("/tmp/uvr_models")', f"Path({str(model_dir)!r})")
        .replace('Path("/tmp/uvr_stage_in")', f"Path({str(tmp_in)!r})")
        .replace('Path("/tmp/uvr_stage_out")', f"Path({str(tmp_out)!r})")
    )
    ns: dict[str, Any] = {}
    exec(compile(patched, "worker_uvr_md5_test.py", "exec"), ns)
    return ns


# ==============================================================================
# P1-1: MD5 verification on overwrite=True re-runs before auto-stop
# ==============================================================================


def test_p1_1_wait_for_remote_files_md5_and_overwrite_rerun(
    isolated_env, monkeypatch: pytest.MonkeyPatch, capsys
):
    colab: ColabManager = isolated_env["colab"]
    gdrive: DriveManager = isolated_env["gdrive"]
    hub: LogHub = isolated_env["hub"]
    cfg = cfg_mod.load_config()

    old_md5 = hashlib.md5(b"OLD_WAV_BYTES" * 300).hexdigest()
    new_md5 = hashlib.md5(b"NEW_WAV_BYTES" * 300).hexdigest()
    assert len(old_md5) == 32 and len(new_md5) == 32 and old_md5 != new_md5
    same_size = 4500

    lsjson_flags: list[Optional[list[str]]] = []
    polls = iter(
        [
            [{"Path": "song_output.wav", "Name": "song_output.wav", "Size": same_size, "Hashes": {"md5": old_md5}}],
            [{"Path": "song_output.wav", "Name": "song_output.wav", "Size": same_size, "Hashes": {"md5": old_md5}}],
            [{"Path": "song_output.wav", "Name": "song_output.wav", "Size": same_size, "Hashes": {"md5": new_md5}}],
        ]
    )

    async def fake_lsjson(_cfg, _subpath, **kwargs):
        lsjson_flags.append(kwargs.get("extra_flags"))
        return next(polls)

    monkeypatch.setattr(gdrive, "_lsjson", fake_lsjson)
    matched = asyncio.run(
        gdrive.wait_for_remote_files(
            cfg,
            "推理后音频/b1",
            [{"rel_path": "song_output.wav", "size": same_size, "md5": new_md5}],
            timeout=1.0,
            interval=0.005,
        )
    )
    assert matched is True
    assert len(lsjson_flags) == 3
    assert all(f == ["--no-modtime", "--hash", "--hash-type", "md5"] for f in lsjson_flags)

    # Full POST /api/applio/run flow: stale MD5 -> timeout -> DO NOT stop_session; updated MD5 -> stop_session
    monkeypatch.setattr(srv_mod, "save_config", cfg_mod.save_config)
    monkeypatch.setattr(gdrive, "is_installed", lambda: True)
    monkeypatch.setattr(gdrive, "_has_remote", lambda _r: True)

    stop_calls: list[str] = []

    async def fake_ensure_ready(*_a, **_kw):
        return None

    async def fake_stop_session(c, **_kw):
        stop_calls.append(c.session_name)
        return "stopped"

    async def fake_exec_json(*_a, **_kw):
        return {
            "ok": True,
            "written_files": [{"rel_path": "song_output.wav", "size": same_size, "md5": new_md5}],
        }

    orig_wait = DriveManager.wait_for_remote_files

    async def fast_wait(self_dm, c, rdir, expected, *, timeout=90.0, interval=3.0, job_id=None):
        return await orig_wait(self_dm, c, rdir, expected, timeout=0.03, interval=0.005, job_id=job_id)

    monkeypatch.setattr(colab, "ensure_ready", fake_ensure_ready)
    monkeypatch.setattr(colab, "stop_session", fake_stop_session)
    monkeypatch.setattr(colab, "exec_json_script", fake_exec_json)
    monkeypatch.setattr(DriveManager, "wait_for_remote_files", fast_wait)

    async def always_old_lsjson(_cfg, _subpath, **_kwargs):
        return [{"Path": "song_output.wav", "Name": "song_output.wav", "Size": same_size, "Hashes": {"md5": old_md5}}]

    monkeypatch.setattr(gdrive, "_lsjson", always_old_lsjson)

    from fastapi.testclient import TestClient

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        r1 = client.post(
            "/api/applio/run",
            json={
                "batch_name": "b1",
                "overwrite": True,
                "auto_stop": True,
                "groups": [{"group": "female", "enabled": True, "pth_path": "/content/drive/MyDrive/ApplioBackup/m/v.pth"}],
            },
            headers=HDRS,
        )
        _wait_for_job(hub, r1.json()["job"]["id"])
        assert stop_calls == []
        assert any(e["level"] == "warn" for e in hub.recent_logs(20))

        poll_seq = iter(
            [
                [{"Path": "song_output.wav", "Name": "song_output.wav", "Size": same_size, "Hashes": {"md5": old_md5}}],
                [{"Path": "song_output.wav", "Name": "song_output.wav", "Size": same_size, "Hashes": {"md5": new_md5}}],
            ]
        )

        async def transitioning_lsjson(_cfg, _subpath, **_kwargs):
            try:
                return next(poll_seq)
            except StopIteration:
                return [{"Path": "song_output.wav", "Name": "song_output.wav", "Size": same_size, "Hashes": {"md5": new_md5}}]

        monkeypatch.setattr(gdrive, "_lsjson", transitioning_lsjson)
        r2 = client.post(
            "/api/applio/run",
            json={
                "batch_name": "b1",
                "overwrite": True,
                "auto_stop": True,
                "groups": [{"group": "female", "enabled": True, "pth_path": "/content/drive/MyDrive/ApplioBackup/m/v.pth"}],
            },
            headers=HDRS,
        )
        _wait_for_job(hub, r2.json()["job"]["id"])
        assert len(stop_calls) == 1

    # Also verify hf_download.py ZIP extraction & UVR WORKER_SOURCE emit exact md5
    tmp_path = isolated_env["tmp_path"]
    drive_root = tmp_path / "MyDrive"
    drive_root.mkdir(parents=True, exist_ok=True)
    zip_bytes_buf = io.BytesIO()
    pth_data = b"ZIPPED_PTH_DATA" * 200
    with zipfile.ZipFile(zip_bytes_buf, "w") as zf:
        zf.writestr("voice/char.pth", pth_data)

    hf_payload = {
        "repo_id": "owner/z",
        "revision": "main",
        "folder_name": "zfolder",
        "files": ["bundle.zip"],
        "folders": {"drive_root": str(drive_root), "applio_backup_dir": "ApplioBackup"},
        "extract_zips": True,
        "overwrite": True,
    }
    monkeypatch.setenv("JOB_CONFIG_B64", base64.b64encode(json.dumps(hf_payload).encode("utf-8")).decode("ascii"))
    monkeypatch.setattr(hf_dl_mod, "TMP_DL_DIR", tmp_path / "_hf_zip_dl")
    monkeypatch.setattr(
        hf_dl_mod,
        "download_hf_file",
        lambda _r, _rev, _rel, local_part, **_kw: (
            local_part.parent.mkdir(parents=True, exist_ok=True),
            local_part.write_bytes(zip_bytes_buf.getvalue()),
        ),
    )
    hf_dl_mod.main()
    out_hf = capsys.readouterr().out
    parsed_hf = json.loads(out_hf.split("___JSON_START___")[1].split("___JSON_END___")[0])
    assert parsed_hf["written_files"] == [
        {
            "rel_path": "char.pth",
            "size": len(pth_data),
            "md5": hashlib.md5(pth_data).hexdigest(),
        }
    ]

    # UVR stage written_files includes md5
    uvr_ns = _load_uvr_worker_namespace(tmp_path / "uvr_md5", monkeypatch, [])
    m_dir = drive_root / "music" / "md5b"
    m_dir.mkdir(parents=True, exist_ok=True)
    (m_dir / "track.wav").write_bytes(b"SRC" * 1024)
    st1 = uvr_ns["run_stage"](
        stage_idx=1,
        stage_title="S1",
        model_filename="model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        drive_root=drive_root,
        input_dir=m_dir,
        outer_output_dir=drive_root / "Vocal and Instrumental Separation",
        batch_output_dir=drive_root / "Vocal and Instrumental Separation" / "md5b",
        primary_tokens=("(vocals)", "(vocal)"),
        output_format="WAV",
        overwrite=False,
    )
    assert len(st1["written_files"]) == 1
    uvr_entry = st1["written_files"][0]
    expected_uvr_bytes = (drive_root / uvr_entry["rel_path"]).read_bytes()
    assert uvr_entry["size"] == len(expected_uvr_bytes)
    assert uvr_entry["md5"] == hashlib.md5(expected_uvr_bytes).hexdigest()


# ==============================================================================
# P1-2: cancel_job exec_session race & aligned timeout budget
# ==============================================================================


def test_p1_2_cancel_job_restarts_kernel_after_old_task_clears_session_and_aligned_timeouts(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]
    cfg = cfg_mod.load_config()

    async def scenario() -> None:
        # 1. Verify _restart_kernel_best_effort passes timeout=35.0 to _run_simple
        simple_timeouts: list[Optional[float]] = []

        async def spy_run_simple(_cfg, args, *, timeout=None, **_kw):
            assert args[:3] == ["restart-kernel", "-s", cfg.session_name]
            simple_timeouts.append(timeout)
            return 0, ""

        monkeypatch.setattr(colab, "_run_simple", spy_run_simple)
        assert await colab._restart_kernel_best_effort(cfg, cfg.session_name) is True
        assert simple_timeouts == [35.0]

        # 2. Simulate race: old_task unwinds on cancel, kills proc, and clears _active_exec_session BEFORE cancel_active
        exec_entered = asyncio.Event()
        restart_calls: list[str] = []
        observed_wait_for_timeouts: list[float] = []

        restart_entered = asyncio.Event()

        async def spy_restart(_cfg, session_name: str, **_kw):
            restart_calls.append(session_name)
            restart_entered.set()
            await asyncio.sleep(0.05)
            return True

        async def fake_ensure_ready(*_a, **_kw):
            return None

        async def racing_exec_json_script(c, *_a, **_kw):
            colab._active_exec_session = c.session_name
            colab._active_proc = _FakeProc()  # type: ignore[assignment]
            exec_entered.set()
            try:
                await asyncio.sleep(30.0)
            except asyncio.CancelledError:
                # Race: old_task tears down proc and clears _active_exec_session immediately
                colab._active_proc = None
                colab._active_exec_session = None
                raise
            return {"ok": True}

        monkeypatch.setattr(colab, "ensure_ready", fake_ensure_ready)
        monkeypatch.setattr(colab, "exec_json_script", racing_exec_json_script)
        monkeypatch.setattr(colab, "_restart_kernel_best_effort", spy_restart)

        orig_wait_for = asyncio.wait_for

        async def spy_wait_for(aw, timeout=None, *a, **kw):
            if timeout is not None:
                observed_wait_for_timeouts.append(float(timeout))
            return await orig_wait_for(aw, timeout=timeout, *a, **kw)

        monkeypatch.setattr(srv_mod.asyncio, "wait_for", spy_wait_for)

        transport = httpx.ASGITransport(app=srv_mod.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            r_start = await client.post(
                "/api/uvr/run",
                json={"batch_name": "race_b", "stages": [1]},
                headers=HDRS,
            )
            assert r_start.status_code == 200
            await asyncio.wait_for(exec_entered.wait(), timeout=2.0)

            assert colab._active_exec_session == cfg.session_name
            c1 = asyncio.create_task(client.post("/api/jobs/cancel", headers=HDRS))
            await asyncio.wait_for(restart_entered.wait(), timeout=2.0)
            c2 = asyncio.create_task(client.post("/api/jobs/cancel", headers=HDRS))
            r_cancel, r_cancel2 = await asyncio.gather(c1, c2)
            assert r_cancel.status_code == 200
            assert r_cancel2.status_code == 200
            assert r_cancel.json()["killed"] is True

        # Even though old_task cleared _active_exec_session before cancel_active ran, restart-kernel STILL ran!
        assert restart_calls == [cfg.session_name]
        # Both outer _do_cleanup() and concurrent wait_event.wait() use timeout=65.0 > kill(5s)+restart(35s/25s)
        assert observed_wait_for_timeouts.count(65.0) >= 2

    asyncio.run(scenario())


# ==============================================================================
# P1-3: apply_gender_grouping fail-fast sequential moves & cycle-breaking
# ==============================================================================


def test_p1_3_gender_grouping_aborts_on_step1_failure_and_breaks_swap_cycles(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    gdrive: DriveManager = isolated_env["gdrive"]
    cfg = cfg_mod.load_config()

    # Subcase A: Dependent step 1 fails -> step 2 must NEVER be invoked
    async def chain_list_dry(_cfg, _batch):
        return {
            "ok": True,
            "batch_name": "b1",
            "files": [
                {"filename": "s.wav", "size_mb": 1.0, "group": "female", "rel_path": "女声/s.wav"},
                {"filename": "s.wav", "size_mb": 1.0, "group": "unassigned", "rel_path": "s.wav"},
            ],
            "exists": True,
        }

    step_calls: list[tuple[str, str]] = []

    async def fail_first_move(_cfg, extra_args, **_kw):
        assert extra_args[0] == "moveto"
        step_calls.append((extra_args[1], extra_args[2]))
        return 1, "", "500 Internal Server Error"

    monkeypatch.setattr(gdrive, "list_dry_vocals", chain_list_dry)
    monkeypatch.setattr(gdrive, "_run_rclone", fail_first_move)

    with pytest.raises(RuntimeError, match="云盘移动失败"):
        asyncio.run(
            gdrive.apply_gender_grouping(
                cfg,
                "b1",
                {"女声/s.wav": "male", "s.wav": "female"},
            )
        )
    assert step_calls == [("gdrive:De-reverb/b1/女声/s.wav", "gdrive:De-reverb/b1/男声/s.wav")]

    # Subcase B: Same-name swap 女声/a.wav <-> 男声/a.wav uses 3 non-overwriting moves via .tmp
    prefix = "gdrive:De-reverb/b1/"
    remote_fs: dict[str, bytes] = {
        "女声/a.wav": b"FEMALE_AUDIO_DATA",
        "男声/a.wav": b"MALE_AUDIO_DATA",
    }
    swap_moves: list[tuple[str, str]] = []

    async def dynamic_list_dry(_cfg, batch_name):
        files = []
        for rel in sorted(remote_fs.keys()):
            if not rel.lower().endswith(".wav"):
                continue
            parts = rel.split("/")
            group = "female" if parts[0] == "女声" else ("male" if parts[0] == "男声" else "unassigned")
            files.append({"filename": parts[-1], "size_mb": 1.0, "group": group, "rel_path": rel})
        return {"ok": True, "batch_name": batch_name, "files": files, "exists": True}

    async def non_overwriting_moveto(_cfg, extra_args, **_kw):
        assert extra_args[0] == "moveto"
        src_rel = extra_args[1].removeprefix(prefix)
        dst_rel = extra_args[2].removeprefix(prefix)
        assert src_rel in remote_fs, f"missing source: {src_rel}"
        assert dst_rel not in remote_fs, f"WOULD OVERWRITE EXISTING FILE: {dst_rel}"
        remote_fs[dst_rel] = remote_fs.pop(src_rel)
        swap_moves.append((src_rel, dst_rel))
        return 0, "", ""

    monkeypatch.setattr(gdrive, "list_dry_vocals", dynamic_list_dry)
    monkeypatch.setattr(gdrive, "_run_rclone", non_overwriting_moveto)

    res = asyncio.run(
        gdrive.apply_gender_grouping(
            cfg,
            "b1",
            {"女声/a.wav": "male", "男声/a.wav": "female"},
        )
    )
    assert len(swap_moves) == 3
    first_src, first_tmp = swap_moves[0]
    assert first_src == "女声/a.wav"
    assert first_tmp.startswith("女声/._swap_") and first_tmp.endswith(".tmp")
    assert swap_moves[1] == ("男声/a.wav", "女声/a.wav")
    assert swap_moves[2] == (first_tmp, "男声/a.wav")
    assert remote_fs == {
        "男声/a.wav": b"FEMALE_AUDIO_DATA",
        "女声/a.wav": b"MALE_AUDIO_DATA",
    }
    assert res["counts"] == {"male": 1, "female": 1, "unassigned": 0}


# ==============================================================================
# P2-1: Cooperative cancellation in _copy_upload_sync / _extract_model_zip_sync
# ==============================================================================


def test_p2_1_zip_extraction_and_upload_cooperative_cancel_cleans_all_temp_files(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    hub: LogHub = isolated_env["hub"]
    tmp_uploads: Path = isolated_env["tmp_up"]

    # Build multi-entry ZIP with multi-chunk entries (>512KB) to exercise the chunk loop
    p1_data = b"MODEL_ONE_" * 70_000   # ~700KB (> 512KB)
    p2_data = b"MODEL_TWO_" * 70_000
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w") as zf:
        zf.writestr("first.pth", p1_data)
        zf.writestr("second.pth", p2_data)
    zip_bytes = zip_buf.getvalue()

    def build_paced_zipfile_opener(entered_ev: threading.Event, release_ev: threading.Event):
        orig_zf_open = zipfile.ZipFile.open

        class PacedEntry:
            def __init__(self, inner, slow: bool) -> None:
                self._inner = inner
                self._slow = slow

            def read(self, n: int = -1) -> bytes:
                chunk = self._inner.read(n)
                if self._slow and chunk:
                    entered_ev.set()
                    release_ev.wait(timeout=2.0)
                return chunk

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return self._inner.__exit__(*args)

        def paced_open(self, name, mode="r", *args, **kwargs):
            inner = orig_zf_open(self, name, mode, *args, **kwargs)
            fname = name.filename if isinstance(name, zipfile.ZipInfo) else str(name)
            return PacedEntry(inner, slow=fname.endswith("second.pth"))

        return paced_open

    # Subcase A: /api/jobs/cancel during multi-entry ZIP extraction using REAL _extract_model_zip_sync
    entry2_entered = threading.Event()
    allow_entry2_continue = threading.Event()
    monkeypatch.setattr(
        zipfile.ZipFile,
        "open",
        build_paced_zipfile_opener(entry2_entered, allow_entry2_continue),
    )

    extract_outcomes: list[str] = []
    captured_events: list[threading.Event] = []
    orig_extract = srv_mod._extract_model_zip_sync

    def spy_extract(*args, cancel_event=None, **kwargs):
        if cancel_event is not None:
            captured_events.append(cancel_event)
        try:
            return orig_extract(*args, cancel_event=cancel_event, **kwargs)
        except Exception as exc:
            extract_outcomes.append(str(exc))
            raise

    monkeypatch.setattr(srv_mod, "_extract_model_zip_sync", spy_extract)

    async def scenario_job_cancel() -> None:
        transport = httpx.ASGITransport(app=srv_mod.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            up_task = asyncio.create_task(
                client.post(
                    "/api/drive/upload-model",
                    data={"folder_name": "zip_coop_cancel"},
                    files={"files": ("pack.zip", zip_bytes, "application/zip")},
                    headers=HDRS,
                )
            )
            for _ in range(200):
                if entry2_entered.is_set():
                    break
                await asyncio.sleep(0.01)
            assert entry2_entered.is_set()

            r_cancel = await client.post("/api/jobs/cancel", headers=HDRS)
            allow_entry2_continue.set()
            assert r_cancel.status_code == 200
            r_up = await asyncio.wait_for(up_task, timeout=3.0)
            assert r_up.status_code == 409
            assert captured_events and captured_events[0].is_set()
            assert extract_outcomes == ["upload staging cancelled"]
            assert list(tmp_uploads.iterdir()) == []

    asyncio.run(scenario_job_cancel())

    # Subcase B: Direct client disconnect (request task CancelledError) during multi-entry ZIP extraction
    entry2_entered.clear()
    allow_entry2_continue.clear()
    extract_outcomes.clear()
    captured_events.clear()
    thread_done = threading.Event()
    orig_spy_extract = srv_mod._extract_model_zip_sync

    def spy_extract_done(*args, cancel_event=None, **kwargs):
        try:
            return orig_spy_extract(*args, cancel_event=cancel_event, **kwargs)
        finally:
            thread_done.set()

    monkeypatch.setattr(srv_mod, "_extract_model_zip_sync", spy_extract_done)

    async def scenario_client_disconnect() -> None:
        transport = httpx.ASGITransport(app=srv_mod.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            req_task = asyncio.create_task(
                client.post(
                    "/api/drive/upload-model",
                    data={"folder_name": "zip_disconnect"},
                    files={"files": ("pack.zip", zip_bytes, "application/zip")},
                    headers=HDRS,
                )
            )
            for _ in range(200):
                if entry2_entered.is_set():
                    break
                await asyncio.sleep(0.01)
            assert entry2_entered.is_set()

            # Simulate HTTP client disconnecting mid-request
            req_task.cancel()
            allow_entry2_continue.set()
            with pytest.raises(asyncio.CancelledError):
                await req_task

            assert thread_done.wait(timeout=3.0) is True
            await asyncio.sleep(0.05)
            assert captured_events and captured_events[0].is_set()
            assert extract_outcomes == ["upload staging cancelled"]
            assert list(tmp_uploads.iterdir()) == []

    asyncio.run(scenario_client_disconnect())

    # Subcase C: Real _copy_upload_sync cooperative cancellation cleans half-written file cleanly
    tmp_dst = tmp_uploads / "half.wav"
    ev = threading.Event()

    class MultiChunkFile:
        def __init__(self) -> None:
            self.calls = 0

        def read(self, n: int = -1) -> bytes:
            self.calls += 1
            if self.calls == 2:
                ev.set()
            return b"X" * min(n, 524288)

    with pytest.raises(RuntimeError, match="upload staging cancelled"):
        srv_mod._copy_upload_sync(MultiChunkFile(), tmp_dst, cancel_event=ev)
    assert not tmp_dst.exists()
    assert list(tmp_uploads.iterdir()) == []

    # Subcase D: POST /api/drive/upload cooperative cancel via client disconnect cleans half-written upload
    copy_mid = threading.Event()
    copy_release = threading.Event()
    copy_done = threading.Event()
    copy_outcomes: list[str] = []
    orig_copy_sync = srv_mod._copy_upload_sync

    def spy_paced_copy(src_file, dst_path: Path, cancel_event=None):
        class PacedUploadReader:
            def __init__(self, inner) -> None:
                self._inner = inner

            def read(self, n: int = -1) -> bytes:
                chunk = self._inner.read(n)
                if chunk:
                    copy_mid.set()
                    copy_release.wait(timeout=2.0)
                return chunk

        try:
            return orig_copy_sync(PacedUploadReader(src_file), dst_path, cancel_event=cancel_event)
        except Exception as exc:
            copy_outcomes.append(str(exc))
            raise
        finally:
            copy_done.set()

    monkeypatch.setattr(srv_mod, "_copy_upload_sync", spy_paced_copy)

    async def scenario_upload_disconnect() -> None:
        transport = httpx.ASGITransport(app=srv_mod.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            req = asyncio.create_task(
                client.post(
                    "/api/drive/upload",
                    data={"batch_name": "up_disc"},
                    files=[("files", ("track.wav", b"RIFF" + b"Z" * 700_000, "audio/wav"))],
                    headers=HDRS,
                )
            )
            for _ in range(200):
                if copy_mid.is_set():
                    break
                await asyncio.sleep(0.01)
            assert copy_mid.is_set()

            req.cancel()
            copy_release.set()
            with pytest.raises(asyncio.CancelledError):
                await req
            assert copy_done.wait(timeout=3.0) is True
            await asyncio.sleep(0.05)
            assert copy_outcomes == ["upload staging cancelled"]
            assert list(tmp_uploads.iterdir()) == []

    asyncio.run(scenario_upload_disconnect())
    assert hub.active_job_id is None


# ==============================================================================
# P2-2: Token refresh failure cooldown prevents serial 35s timeout storms
# ==============================================================================


def test_p2_2_expired_token_refresh_failure_cooldown_and_get_status_no_double_about(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    gdrive: DriveManager = isolated_env["gdrive"]
    rclone_conf = isolated_env["tmp_path"] / "rclone.conf"
    monkeypatch.setattr(dm_mod, "RCLONE_CONF", rclone_conf)
    cfg = cfg_mod.load_config()

    expired_ts = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=10)).isoformat()
    gdrive._write_remote_token(cfg, json.dumps({"access_token": "expired", "expiry": expired_ts}))

    exec_calls: list[list[str]] = []

    async def fake_exec_rclone(_cfg, extra_args, **_kw):
        exec_calls.append(list(extra_args))
        if extra_args and extra_args[0] == "about":
            await asyncio.sleep(0.01)
            return 1, "", "invalid_grant: token expired or network down"
        return 0, "[]", ""

    monkeypatch.setattr(gdrive, "_exec_rclone", fake_exec_rclone)
    monkeypatch.setattr(gdrive, "is_installed", lambda: True)

    async def scenario() -> None:
        # 3 concurrent list_batches with expired token + failing `rclone about` -> ONLY 1 pre-refresh `about`
        await asyncio.gather(
            gdrive.list_batches(cfg),
            gdrive.list_batches(cfg),
            gdrive.list_batches(cfg),
        )
        # Immediate follow-up within cooldown -> 0 additional `about` calls
        await gdrive.list_batches(cfg)

        about_calls = [c for c in exec_calls if c[0] == "about"]
        assert len(about_calls) == 1
        assert gdrive._last_token_refresh_fail_ts > 0.0

        # Calling get_status(force=True) triggers ONLY 1 `about` (never double `about` via _run_rclone pre-refresh)
        before_status = len(about_calls)
        st = await gdrive.get_status(cfg, force=True, fast=False)
        assert st["connected"] is False
        about_after_status = [c for c in exec_calls if c[0] == "about"]
        assert len(about_after_status) == before_status + 1

        # Resetting cooldown via invalidate_cache() / _write_remote_token() allows refresh retry again
        gdrive.invalidate_cache()
        assert gdrive._last_token_refresh_fail_ts == 0.0
        await gdrive.list_batches(cfg)
        assert len([c for c in exec_calls if c[0] == "about"]) == before_status + 2

        # _write_remote_token also resets cooldown flag; TimeoutError exception sets cooldown too
        gdrive._write_remote_token(cfg, json.dumps({"access_token": "expired2", "expiry": expired_ts}))
        assert gdrive._last_token_refresh_fail_ts == 0.0

        async def timeout_exec_rclone(_cfg, extra_args, **_kw):
            exec_calls.append(list(extra_args))
            if extra_args and extra_args[0] == "about":
                raise TimeoutError("simulated timeout")
            return 0, "[]", ""

        monkeypatch.setattr(gdrive, "_exec_rclone", timeout_exec_rclone)
        count_before_timeout = len([c for c in exec_calls if c[0] == "about"])
        await asyncio.gather(
            gdrive.list_batches(cfg),
            gdrive.list_batches(cfg),
        )
        assert len([c for c in exec_calls if c[0] == "about"]) == count_before_timeout + 1
        assert gdrive._last_token_refresh_fail_ts > 0.0

    asyncio.run(scenario())


# ==============================================================================
# Live Windows Uvicorn Smoke (Case 4): >500MB ZIP disconnect cleanup
# ==============================================================================


def test_case4_real_uvicorn_windows_large_zip_browser_refresh_cleanup(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    """Real TCP uvicorn server on Windows: closing client socket mid->500MB ZIP extraction frees handles, .tmp_uploads, and active_job_id."""
    import uvicorn

    hub: LogHub = isolated_env["hub"]
    gdrive: DriveManager = isolated_env["gdrive"]
    tmp_uploads: Path = isolated_env["tmp_up"]

    monkeypatch.setattr(gdrive, "is_installed", lambda: True)
    monkeypatch.setattr(gdrive, "_has_remote", lambda _r: True)

    async def fake_upload_models(_cfg, _folder, items, **_kw):
        for it in items:
            assert Path(it["local_path"]).exists()
        return {"ok": True, "uploaded": len(items)}

    monkeypatch.setattr(gdrive, "upload_model_files", fake_upload_models)

    # Spy on REAL _extract_model_zip_sync without mocking zipfile or extraction logic
    orig_extract = srv_mod._extract_model_zip_sync
    extract_entered = threading.Event()
    extract_finished = threading.Event()
    extract_outcomes: list[str] = []

    def spy_real_extract(*args, **kwargs):
        extract_entered.set()
        try:
            res = orig_extract(*args, **kwargs)
            extract_outcomes.append("ok")
            return res
        except Exception as exc:
            extract_outcomes.append(str(exc))
            raise
        finally:
            extract_finished.set()

    monkeypatch.setattr(srv_mod, "_extract_model_zip_sync", spy_real_extract)

    # Start real uvicorn server in background thread bound to ephemeral loopback port
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    ready_ev = threading.Event()
    server_err: list[BaseException] = []
    config = uvicorn.Config(srv_mod.app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)

    def _run_server() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            async def _serve_with_ready() -> None:
                async def _wait_ready() -> None:
                    while not server.started:
                        await asyncio.sleep(0.01)
                    ready_ev.set()

                wt = asyncio.create_task(_wait_ready())
                try:
                    await server.serve()
                finally:
                    if not wt.done():
                        wt.cancel()

            loop.run_until_complete(_serve_with_ready())
        except BaseException as exc:
            server_err.append(exc)
            ready_ev.set()
        finally:
            loop.close()

    srv_thread = threading.Thread(target=_run_server, daemon=True)
    srv_thread.start()
    assert ready_ev.wait(timeout=5.0), "uvicorn failed to start"
    assert not server_err, f"uvicorn startup error: {server_err[0]}"

    try:
        # Subcase A: Build real >500MB uncompressed multi-entry ZIP (4 x 130MB = 520MB)
        zip_buf = io.BytesIO()
        one_mb = b"M" * (1024 * 1024)
        with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
            for idx in range(4):
                zf.writestr(f"big_voice/part_{idx}.pth", one_mb * 130)
        zip_bytes = zip_buf.getvalue()

        boundary = "----Case4Boundary"
        multipart_body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="folder_name"\r\n\r\n'
            f"big_model_pack\r\n"
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="files"; filename="huge520mb.zip"\r\n'
            f"Content-Type: application/zip\r\n\r\n"
        ).encode("utf-8") + zip_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

        raw_req = (
            f"POST /api/drive/upload-model HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            f"X-Requested-With: ai-cover-console\r\n"
            f"Content-Type: multipart/form-data; boundary={boundary}\r\n"
            f"Content-Length: {len(multipart_body)}\r\n\r\n"
        ).encode("ascii") + multipart_body

        client_sock = socket.create_connection(("127.0.0.1", port), timeout=5.0)
        try:
            client_sock.sendall(raw_req)
            assert extract_entered.wait(timeout=5.0), "ZIP extraction never started"
        finally:
            # Simulate browser refresh / tab close mid-extraction
            client_sock.close()

        assert extract_finished.wait(timeout=5.0), "Worker thread did not exit within 5s after socket close"
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if hub.active_job_id is None and list(tmp_uploads.iterdir()) == []:
                break
            time.sleep(0.02)

        assert extract_outcomes == ["upload staging cancelled"]
        assert hub.active_job_id is None
        assert list(tmp_uploads.iterdir()) == []

        # Subcase B: Abort client socket mid-HTTP-body transfer before staging finishes
        part_hdr = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="files"; filename="aborted.zip"\r\n'
            f"Content-Type: application/zip\r\n\r\n"
            + ("PK\x03\x04" + "A" * 1024)
        ).encode("latin1")
        declared_len = 600 * 1024 * 1024
        partial_req = (
            f"POST /api/drive/upload-model HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            f"X-Requested-With: ai-cover-console\r\n"
            f"Content-Type: multipart/form-data; boundary={boundary}\r\n"
            f"Content-Length: {declared_len}\r\n\r\n"
        ).encode("ascii") + part_hdr
        abort_sock = socket.create_connection(("127.0.0.1", port), timeout=5.0)
        abort_sock.sendall(partial_req)
        time.sleep(0.05)
        abort_sock.close()
        time.sleep(0.15)
        assert hub.active_job_id is None
        assert list(tmp_uploads.iterdir()) == []

        # Subcase C: New upload-model job starts & succeeds immediately on the same live server
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=5.0) as http_client:
            r_new = http_client.post(
                "/api/drive/upload-model",
                data={"folder_name": "fresh_after_abort"},
                files={"files": ("clean.pth", b"PTH_OK" * 100, "application/octet-stream")},
                headers=HDRS,
            )
            assert r_new.status_code == 200
            job_id = r_new.json()["job"]["id"]
            job = _wait_for_job(hub, job_id)
            assert job.status == "succeeded"
            assert hub.active_job_id is None
            assert list(tmp_uploads.iterdir()) == []
    finally:
        server.should_exit = True
        srv_thread.join(timeout=5.0)


# ==============================================================================
# Case 5: >70-Hanzi 3-stage UVR + Less Aggressive Dereverb (WAV/FLAC) & Resume
# ==============================================================================


@pytest.mark.parametrize("output_format", ["WAV", "FLAC"])
@pytest.mark.parametrize("dereverb_tag", ["No Reverb", "noreverb"])
def test_case5_long_hanzi_three_stage_uvr_less_aggressive_and_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
    output_format: str,
    dereverb_tag: str,
):
    """Full _run_main() 3-stage pipeline with >70 Chinese chars song, Less Aggressive dereverb, WAV/FLAC, and resume hit."""
    sep_calls: list[tuple[str, str]] = []
    torch_stub = types.ModuleType("torch")
    torch_stub.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        get_device_name=lambda _idx: "Tesla T4",
        empty_cache=lambda: None,
    )

    magic = b"RIFF" if output_format == "WAV" else b"fLaC"
    dereverb_model = "dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt"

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
            # Mirror audio-separator==0.47.0 CommonSeparator.sanitize_filename (strips leading/trailing '_. ')
            stem = re.sub(r"_+", "_", p.stem).strip("_. ")
            model_tag = Path(self.model_filename).stem
            if "karaoke" in self.model_filename:
                stems = [
                    f"{stem}_(Vocals)_{model_tag}.{self.output_format}",
                    f"{stem}_(Backing)_{model_tag}.{self.output_format}",
                ]
            elif "dereverb" in self.model_filename:
                stems = [
                    f"{stem}_({dereverb_tag})_{model_tag}.{self.output_format}",
                    f"{stem}_(Reverb)_{model_tag}.{self.output_format}",
                ]
            else:
                stems = [
                    f"{stem}_(Vocals)_{model_tag}.{self.output_format}",
                    f"{stem}_(Instrumental)_{model_tag}.{self.output_format}",
                ]
            created: list[str] = []
            for fname in stems:
                if len(fname.encode("utf-8")) > 255:
                    raise OSError(36, "File name too long", fname)
                out_f = self.output_dir / fname
                out_f.write_bytes(magic + b"\x11" * 4096)
                created.append(str(out_f))
            return created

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
    exec(compile(patched, "worker_case5_test.py", "exec"), ns)

    drive_root = tmp_path / "MyDrive"
    batch = "hanzi75"
    music_batch = drive_root / "music" / batch
    music_batch.mkdir(parents=True, exist_ok=True)
    # 75 Chinese chars = 225 UTF-8 bytes stem (>70 Hanzi)
    long_stem = "深海夜色回响" * 12 + "吟唱版"
    assert len(long_stem) == 75
    ext = f".{output_format.lower()}"
    (music_batch / f"{long_stem}{ext}").write_bytes(magic + b"\x05" * 4096)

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
            "stage3_dereverb_model": dereverb_model,
            "output_format": output_format,
        },
        "batch_name": batch,
        "overwrite": False,
        "stages": [1, 2, 3],
    }
    cfg_json_path.write_text(json.dumps(job_cfg, ensure_ascii=False), encoding="utf-8")

    # Run 1: full 3-stage separation
    ns["main"]()
    out1 = capsys.readouterr().out
    assert "Errno 36" not in out1
    parsed1 = json.loads(out1.split("___JSON_START___")[1].split("___JSON_END___")[0])
    assert parsed1["ok"] is True
    assert parsed1["failed_count"] == 0
    for st in ("stage1", "stage2", "stage3"):
        assert parsed1["summary"][st]["processed"] == 1
        assert parsed1["summary"][st]["skipped"] == 0
        assert parsed1["summary"][st]["failed"] == 0

    assert sep_calls == [
        ("model_bs_roformer_ep_317_sdr_12.9755.ckpt", f"in_s1_1{ext}"),
        ("bs_roformer_karaoke_anvuew.ckpt", f"in_s2_1{ext}"),
        (dereverb_model, f"in_s3_1{ext}"),
    ]
    assert list(tmp_in.iterdir()) == []

    derev_batch = drive_root / "De-reverb" / batch
    dry_files = list(derev_batch.glob(f"*{ext}"))
    assert len(dry_files) == 1
    dry_bytes = dry_files[0].read_bytes()
    assert dry_bytes.startswith(magic) and len(dry_bytes) > 1024
    assert len(dry_files[0].name.encode("utf-8")) <= 165

    assert len(parsed1["written_files"]) == 3
    for wf in parsed1["written_files"]:
        fp = drive_root / wf["rel_path"]
        assert fp.exists()
        raw = fp.read_bytes()
        assert wf["size"] == len(raw)
        assert wf["md5"] == hashlib.md5(raw).hexdigest()

    # Run 2: overwrite=False hits [跳过/断点续跑] across all 3 stages with 0 recomputation
    sep_calls.clear()
    ns["main"]()
    out2 = capsys.readouterr().out
    assert out2.count("[跳过/断点续跑]") == 3
    parsed2 = json.loads(out2.split("___JSON_START___")[1].split("___JSON_END___")[0])
    assert parsed2["ok"] is True
    assert parsed2["failed_count"] == 0
    for st in ("stage1", "stage2", "stage3"):
        assert parsed2["summary"][st]["processed"] == 0
        assert parsed2["summary"][st]["skipped"] == 1
        assert parsed2["summary"][st]["failed"] == 0
    assert sep_calls == []
    assert parsed2["written_files"] == []
