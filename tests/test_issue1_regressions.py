from __future__ import annotations

import asyncio
import base64
import http.client
import io
import json
import platform
import re
import shutil
import subprocess
import time
import tomllib
import urllib.error
import zipfile
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend import config as cfg_mod
from backend import drive_manager as dm_mod
from backend import server as srv_mod
from backend.colab_manager import ColabManager
from backend.config import AppConfig, PROJECT_ROOT
from backend.drive_manager import DriveManager
from backend.jobs import LogHub
from colab_scripts import drive_ops as drive_ops_mod
from colab_scripts import hf_download as hf_dl_mod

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
        "hub": fresh_hub,
        "colab": fresh_colab,
        "gdrive": fresh_gdrive,
    }


def _wait_for_job(hub: LogHub, job_id: str, timeout: float = 5.0) -> Any:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        j = hub.jobs.get(job_id)
        if j and j.status in ("succeeded", "failed", "cancelled"):
            return j
        time.sleep(0.02)
    raise AssertionError(f"Job {job_id} did not finish within {timeout}s")


def _make_rclone_zip(entry_name: str, payload: bytes = b"#!/bin/sh\necho rclone v1.68.2\n") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(entry_name, payload)
    return buf.getvalue()


class _FakeResp:
    def __init__(self, data: bytes, headers: dict[str, str] | None = None) -> None:
        self._bio = io.BytesIO(data)
        self.headers = headers if headers is not None else {"Content-Length": str(len(data))}

    def read(self, n: int = -1) -> bytes:
        return self._bio.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False


# ==============================================================================
# 1. install_rclone Content-Type, ZIP magic, BadZipFile & GitHub Releases fallback
# ==============================================================================


def test_install_rclone_html_content_type_falls_back_to_github_releases(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    gdrive: DriveManager = isolated_env["gdrive"]
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    linux_bin = isolated_env["tmp_path"] / "bin" / "rclone"
    monkeypatch.setattr(dm_mod, "RCLONE_BIN", linux_bin)

    expected_bin_bytes = b"#!/bin/sh\necho rclone v1.68.2\n"
    valid_zip = _make_rclone_zip("rclone-v1.68.2-linux-amd64/rclone", payload=expected_bin_bytes)
    gh_dl_url = "https://github.com/rclone/rclone/releases/download/v1.68.2/rclone-v1.68.2-linux-amd64.zip"
    gh_api_payload = json.dumps(
        {
            "tag_name": "v1.68.2",
            "assets": [
                {
                    "name": "rclone-v1.68.2-windows-amd64.zip",
                    "browser_download_url": "https://github.com/rclone/rclone/releases/download/v1.68.2/rclone-v1.68.2-windows-amd64.zip",
                },
                {
                    "name": "rclone-v1.68.2-linux-amd64.zip",
                    "browser_download_url": gh_dl_url,
                },
            ],
        }
    ).encode("utf-8")

    requested_urls: list[str] = []

    class FakeOpener:
        def open(self, req, timeout=45):
            requested_urls.append(req.full_url)
            if req.full_url == "https://downloads.rclone.org/rclone-current-linux-amd64.zip":
                return _FakeResp(
                    b"<html><title>Just a moment...</title></html>",
                    headers={"Content-Type": "text/html; charset=utf-8", "Content-Length": "46"},
                )
            if req.full_url == "https://api.github.com/repos/rclone/rclone/releases/latest":
                return _FakeResp(gh_api_payload, headers={"Content-Type": "application/json"})
            if req.full_url == gh_dl_url:
                return _FakeResp(valid_zip, headers={"Content-Type": "application/zip", "Content-Length": str(len(valid_zip))})
            raise AssertionError(f"Unexpected URL: {req.full_url}")

    async def fake_ver(_cfg, extra_args, **_kwargs):
        assert extra_args == ["version"]
        assert linux_bin.read_bytes() == expected_bin_bytes
        return 0, "rclone v1.68.2", ""

    monkeypatch.setattr(dm_mod.urllib.request, "build_opener", lambda *_a: FakeOpener())
    monkeypatch.setattr(gdrive, "_run_rclone", fake_ver)

    res = asyncio.run(gdrive.install_rclone(cfg_mod.load_config()))
    assert res["ok"] is True
    assert res["version"] == "rclone v1.68.2"
    assert linux_bin.read_bytes() == expected_bin_bytes
    assert requested_urls == [
        "https://downloads.rclone.org/rclone-current-linux-amd64.zip",
        "https://api.github.com/repos/rclone/rclone/releases/latest",
        gh_dl_url,
    ]


def test_install_rclone_bad_magic_and_corrupt_fallback_raise_clear_runtime_error(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    gdrive: DriveManager = isolated_env["gdrive"]
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    monkeypatch.setattr(platform, "machine", lambda: "AMD64")
    win_bin = isolated_env["tmp_path"] / "bin" / "rclone.exe"
    monkeypatch.setattr(dm_mod, "RCLONE_BIN", win_bin)

    gh_dl_url = "https://github.com/rclone/rclone/releases/download/v1.68.2/rclone-v1.68.2-windows-amd64.zip"
    gh_api_payload = json.dumps(
        {
            "assets": [
                {
                    "name": "rclone-v1.68.2-windows-amd64.zip",
                    "browser_download_url": gh_dl_url,
                }
            ]
        }
    ).encode("utf-8")

    class FakeOpener:
        def open(self, req, timeout=45):
            if req.full_url.startswith("https://downloads.rclone.org/"):
                # Octet-stream header, but HTML payload lacking PK\x03\x04 magic
                return _FakeResp(
                    b"<!DOCTYPE html><body>Blocked</body>",
                    headers={"Content-Type": "application/octet-stream"},
                )
            if req.full_url == "https://api.github.com/repos/rclone/rclone/releases/latest":
                return _FakeResp(gh_api_payload, headers={"Content-Type": "application/json"})
            if req.full_url == gh_dl_url:
                # Starts with PK\x03\x04 magic but truncated/corrupt so ZipFile raises BadZipFile
                return _FakeResp(
                    b"PK\x03\x04corrupted-zip-body",
                    headers={"Content-Type": "application/zip"},
                )
            raise AssertionError(f"Unexpected URL: {req.full_url}")

    monkeypatch.setattr(dm_mod.urllib.request, "build_opener", lambda *_a: FakeOpener())

    with pytest.raises(RuntimeError) as exc_info:
        asyncio.run(gdrive.install_rclone(cfg_mod.load_config()))

    msg = str(exc_info.value)
    assert not isinstance(exc_info.value, zipfile.BadZipFile)
    assert "文件头魔数" in msg
    assert "GitHub Releases" in msg
    assert "代理" in msg
    assert not win_bin.exists()


def test_install_rclone_short_body_and_cancelled_job(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    gdrive: DriveManager = isolated_env["gdrive"]
    hub: LogHub = isolated_env["hub"]
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    linux_bin = isolated_env["tmp_path"] / "bin" / "rclone"
    monkeypatch.setattr(dm_mod, "RCLONE_BIN", linux_bin)

    # Case A: < 4 bytes from primary + network error on GitHub fallback
    class ShortBodyOpener:
        def open(self, req, timeout=45):
            if req.full_url.startswith("https://downloads.rclone.org/"):
                return _FakeResp(b"PK", headers={"Content-Type": "application/zip"})
            raise urllib.error.URLError("network unreachable")

    monkeypatch.setattr(dm_mod.urllib.request, "build_opener", lambda *_a: ShortBodyOpener())
    with pytest.raises(RuntimeError, match="缺少 PK\\\\x03\\\\x04 文件头"):
        asyncio.run(gdrive.install_rclone(cfg_mod.load_config()))

    # Case B: Cancelled job must NOT open primary or GitHub Releases fallback
    requested_urls: list[str] = []
    job = hub.create_job("install", "test cancel")
    hub.begin_cancel_active_job()

    class CancelOpener:
        def open(self, req, timeout=45):
            requested_urls.append(req.full_url)
            return _FakeResp(b"PK\x03\x04" + b"x" * 1024, headers={"Content-Type": "application/zip"})

    monkeypatch.setattr(dm_mod.urllib.request, "build_opener", lambda *_a: CancelOpener())
    with pytest.raises(RuntimeError, match="下载已取消"):
        asyncio.run(gdrive.install_rclone(cfg_mod.load_config(), job_id=job.id))
    assert requested_urls == []


def test_install_rclone_incomplete_read_missing_exe_malformed_cl_and_untrusted_host(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    gdrive: DriveManager = isolated_env["gdrive"]
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    linux_bin = isolated_env["tmp_path"] / "bin" / "rclone"
    monkeypatch.setattr(dm_mod, "RCLONE_BIN", linux_bin)

    expected_bin = b"#!/bin/sh\necho ok\n"
    valid_zip = _make_rclone_zip("rclone-v1.68.2-linux-amd64/rclone", payload=expected_bin)
    missing_exe_zip = _make_rclone_zip("rclone-v1.68.2-linux-amd64/README.txt", payload=b"no binary here")
    gh_dl_url = "https://github.com/rclone/rclone/releases/download/v1.68.2/rclone-v1.68.2-linux-amd64.zip"
    gh_api_payload = json.dumps(
        {
            "assets": [
                {
                    "name": "rclone-v1.68.2-linux-amd64.zip",
                    "browser_download_url": "https://evil.example.com/rclone-v1.68.2-linux-amd64.zip",
                },
                {
                    "name": "rclone-v1.68.2-linux-amd64.zip",
                    "browser_download_url": gh_dl_url,
                },
            ]
        }
    ).encode("utf-8")

    # Subcase A: Primary raises http.client.IncompleteRead; GitHub skips untrusted host and succeeds with malformed Content-Length
    class IncompleteReadResp(_FakeResp):
        def read(self, n: int = -1) -> bytes:
            raise http.client.IncompleteRead(b"PK\x03\x04", 100)

    requested_urls: list[str] = []

    class FallbackOpener:
        def open(self, req, timeout=45):
            requested_urls.append(req.full_url)
            if req.full_url.startswith("https://downloads.rclone.org/"):
                return IncompleteReadResp(b"", headers={"Content-Length": "not-a-number"})
            if req.full_url == "https://api.github.com/repos/rclone/rclone/releases/latest":
                return _FakeResp(gh_api_payload, headers={"Content-Type": "application/json"})
            if req.full_url == gh_dl_url:
                return _FakeResp(valid_zip, headers={"Content-Type": "application/zip", "Content-Length": "invalid"})
            raise AssertionError(f"Unexpected URL: {req.full_url}")

    async def fake_ver(_cfg, extra_args, **_kwargs):
        return 0, "rclone v1.68.2", ""

    monkeypatch.setattr(dm_mod.urllib.request, "build_opener", lambda *_a: FallbackOpener())
    monkeypatch.setattr(gdrive, "_run_rclone", fake_ver)
    res = asyncio.run(gdrive.install_rclone(cfg_mod.load_config()))
    assert res["ok"] is True
    assert linux_bin.read_bytes() == expected_bin
    assert "https://evil.example.com/rclone-v1.68.2-linux-amd64.zip" not in requested_urls

    # Subcase B: Primary valid ZIP missing expected binary still falls back to GitHub Releases
    linux_bin.unlink()
    requested_urls.clear()

    class MissingExeOpener:
        def open(self, req, timeout=45):
            requested_urls.append(req.full_url)
            if req.full_url.startswith("https://downloads.rclone.org/"):
                return _FakeResp(missing_exe_zip, headers={"Content-Type": "application/zip"})
            if req.full_url == "https://api.github.com/repos/rclone/rclone/releases/latest":
                return _FakeResp(gh_api_payload, headers={"Content-Type": "application/json"})
            if req.full_url == gh_dl_url:
                return _FakeResp(valid_zip, headers={"Content-Type": "application/zip"})
            raise AssertionError(f"Unexpected URL: {req.full_url}")

    monkeypatch.setattr(dm_mod.urllib.request, "build_opener", lambda *_a: MissingExeOpener())
    res2 = asyncio.run(gdrive.install_rclone(cfg_mod.load_config()))
    assert res2["ok"] is True
    assert linux_bin.read_bytes() == expected_bin
    assert requested_urls == [
        "https://downloads.rclone.org/rclone-current-linux-amd64.zip",
        "https://api.github.com/repos/rclone/rclone/releases/latest",
        gh_dl_url,
    ]

    # Subcase C: Primary encrypted ZIP entry (ZipFile.open raises RuntimeError) falls back to GitHub Releases
    linux_bin.unlink()
    requested_urls.clear()
    enc_raw = bytearray(_make_rclone_zip("rclone-v1.68.2-linux-amd64/rclone", payload=b"secret"))
    # Set bit 0 (encrypted flag) in local file header and central directory header
    enc_raw[6] |= 0x01
    cd_pos = enc_raw.index(b"PK\x01\x02")
    enc_raw[cd_pos + 8] |= 0x01
    encrypted_zip = bytes(enc_raw)

    class EncryptedPrimaryOpener:
        def open(self, req, timeout=45):
            requested_urls.append(req.full_url)
            if req.full_url.startswith("https://downloads.rclone.org/"):
                return _FakeResp(encrypted_zip, headers={"Content-Type": "application/zip"})
            if req.full_url == "https://api.github.com/repos/rclone/rclone/releases/latest":
                return _FakeResp(gh_api_payload, headers={"Content-Type": "application/json"})
            if req.full_url == gh_dl_url:
                return _FakeResp(valid_zip, headers={"Content-Type": "application/zip"})
            raise AssertionError(f"Unexpected URL: {req.full_url}")

    monkeypatch.setattr(dm_mod.urllib.request, "build_opener", lambda *_a: EncryptedPrimaryOpener())
    res3 = asyncio.run(gdrive.install_rclone(cfg_mod.load_config()))
    assert res3["ok"] is True
    assert linux_bin.read_bytes() == expected_bin
    assert requested_urls == [
        "https://downloads.rclone.org/rclone-current-linux-amd64.zip",
        "https://api.github.com/repos/rclone/rclone/releases/latest",
        gh_dl_url,
    ]


def test_install_rclone_local_write_error_does_not_fallback_and_cancel_prevents_replace(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    gdrive: DriveManager = isolated_env["gdrive"]
    hub: LogHub = isolated_env["hub"]
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    monkeypatch.setattr(platform, "machine", lambda: "AMD64")
    win_bin = isolated_env["tmp_path"] / "bin" / "rclone.exe"
    win_bin.parent.mkdir(parents=True, exist_ok=True)
    win_bin.write_bytes(b"OLD_BINARY")
    monkeypatch.setattr(dm_mod, "RCLONE_BIN", win_bin)

    valid_zip = _make_rclone_zip("rclone-v1.68.2-windows-amd64/rclone.exe", payload=b"NEW_BINARY")
    requested_urls: list[str] = []

    class PrimaryOnlyOpener:
        def open(self, req, timeout=45):
            requested_urls.append(req.full_url)
            return _FakeResp(valid_zip, headers={"Content-Type": "application/zip"})

    orig_replace = Path.replace

    def locked_replace(self: Path, target: Path):
        if target == win_bin:
            raise PermissionError("rclone.exe is locked by another process")
        return orig_replace(self, target)

    monkeypatch.setattr(dm_mod.urllib.request, "build_opener", lambda *_a: PrimaryOnlyOpener())
    monkeypatch.setattr(Path, "replace", locked_replace)

    with pytest.raises(PermissionError, match="locked"):
        asyncio.run(gdrive.install_rclone(cfg_mod.load_config()))
    # Must NOT fall back to GitHub Releases on local filesystem error
    assert requested_urls == ["https://downloads.rclone.org/rclone-current-windows-amd64.zip"]
    assert win_bin.read_bytes() == b"OLD_BINARY"

    # Cancellation during GitHub resolution must not open fallback asset URL
    monkeypatch.setattr(Path, "replace", orig_replace)
    requested_urls.clear()
    job_gh = hub.create_job("install", "cancel during gh api")
    gh_dl_url = "https://github.com/rclone/rclone/releases/download/v1.68.2/rclone-v1.68.2-windows-amd64.zip"

    class CancelDuringGhOpener:
        def open(self, req, timeout=45):
            requested_urls.append(req.full_url)
            if req.full_url.startswith("https://downloads.rclone.org/"):
                return _FakeResp(b"<html>blocked</html>", headers={"Content-Type": "text/html"})
            if req.full_url == "https://api.github.com/repos/rclone/rclone/releases/latest":
                hub.begin_cancel_active_job()
                return _FakeResp(
                    json.dumps(
                        {"assets": [{"name": "rclone-v1.68.2-windows-amd64.zip", "browser_download_url": gh_dl_url}]}
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
            raise AssertionError(f"Fallback asset should not be opened after cancel: {req.full_url}")

    monkeypatch.setattr(dm_mod.urllib.request, "build_opener", lambda *_a: CancelDuringGhOpener())
    with pytest.raises(RuntimeError, match="下载已取消"):
        asyncio.run(gdrive.install_rclone(cfg_mod.load_config(), job_id=job_gh.id))
    assert requested_urls == [
        "https://downloads.rclone.org/rclone-current-windows-amd64.zip",
        "https://api.github.com/repos/rclone/rclone/releases/latest",
    ]
    assert win_bin.read_bytes() == b"OLD_BINARY"

    # Cancellation during extraction must NOT replace target_bin
    hub.finish_job(job_gh.id, status="cancelled")
    job_ext = hub.create_job("install", "cancel before replace")

    class CancelOnExtractZipFile(zipfile.ZipFile):
        def open(self, name, mode="r", pwd=None, *, force_zip64=False):
            hub.begin_cancel_active_job()
            return super().open(name, mode=mode, pwd=pwd, force_zip64=force_zip64)

    monkeypatch.setattr(dm_mod.urllib.request, "build_opener", lambda *_a: PrimaryOnlyOpener())
    monkeypatch.setattr(dm_mod.zipfile, "ZipFile", CancelOnExtractZipFile)
    with pytest.raises(RuntimeError, match="下载已取消"):
        asyncio.run(gdrive.install_rclone(cfg_mod.load_config(), job_id=job_ext.id))
    assert win_bin.read_bytes() == b"OLD_BINARY"
    assert not win_bin.with_name(".rclone.exe.tmp").exists()


# ==============================================================================
# 2. frontend/app.js escapeHtml(null / undefined)
# ==============================================================================


def test_frontend_escape_html_handles_null_and_undefined():
    app_js = (PROJECT_ROOT / "frontend" / "app.js").read_text(encoding="utf-8")
    m = re.search(r"function\s+escapeHtml\s*\([^)]*\)\s*\{[\s\S]*?\n\}", app_js)
    assert m is not None, "escapeHtml function not found in frontend/app.js"
    fn_src = m.group(0)
    assert "s ?? \"\"" in fn_src or "s ?? ''" in fn_src

    node_bin = shutil.which("node")
    if node_bin:
        script = (
            f"{fn_src}\n"
            "const out = {\n"
            "  nil: escapeHtml(null),\n"
            "  undef: escapeHtml(undefined),\n"
            "  zero: escapeHtml(0),\n"
            "  falseVal: escapeHtml(false),\n"
            "  xss: escapeHtml(`<a href=\"x\" title='y'>&</a>`),\n"
            "};\n"
            "console.log(JSON.stringify(out));\n"
        )
        proc = subprocess.run([node_bin, "-e", script], capture_output=True, text=True, check=True)
        res = json.loads(proc.stdout)
        assert res["nil"] == ""
        assert res["undef"] == ""
        assert res["zero"] == "0"
        assert res["falseVal"] == "false"
        assert res["xss"] == "&lt;a href=&quot;x&quot; title=&#39;y&#39;&gt;&amp;&lt;/a&gt;"


# ==============================================================================
# 3. import_hf_models & hf_download path traversal vs legitimate `..` filenames
# ==============================================================================


def test_import_hf_allows_double_dot_filename_and_blocks_traversal_segments(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]
    gdrive: DriveManager = isolated_env["gdrive"]
    hub: LogHub = isolated_env["hub"]

    captured_payloads: list[dict[str, Any]] = []

    async def fake_ready(*_a, **_kw):
        return None

    async def fake_exec(_cfg, _script, payload, **_kw):
        captured_payloads.append(payload)
        return {
            "ok": True,
            "saved_files": [Path(f).name for f in payload["files"]],
            "written_files": [{"rel_path": Path(f).name, "size": 128} for f in payload["files"]],
        }

    async def fake_verify(*_a, **_kw):
        return True

    monkeypatch.setattr(colab, "ensure_ready", fake_ready)
    monkeypatch.setattr(colab, "exec_json_script", fake_exec)
    monkeypatch.setattr(gdrive, "wait_for_remote_files", fake_verify)

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        # Legitimate filenames containing consecutive dots must be accepted
        good_files = ["vocal..v2.pth", "sub..dir/model..200e.index", "pack..1.zip"]
        r_ok = client.post(
            "/api/applio/import-hf",
            json={
                "repo_url": "https://huggingface.co/owner/model/tree/main",
                "folder_name": "mfolder",
                "files": good_files,
                "auto_stop": False,
            },
            headers=HDRS,
        )
        assert r_ok.status_code == 200, r_ok.text
        job = _wait_for_job(hub, r_ok.json()["job"]["id"])
        assert job.status == "succeeded"
        assert captured_payloads[-1]["files"] == good_files

        # Path traversal segments, leading/trailing slash, backslash, `.`, and empty segments must be rejected
        bad_cases = [
            "../secret.pth",
            "sub/../secret.pth",
            "sub/..",
            "/abs/model.pth",
            "model.pth/",
            "model.pth//",
            "sub\\win.pth",
            "./rel.pth",
            "sub/./model.pth",
            "sub//double.pth",
        ]
        for bad_rel in bad_cases:
            r_bad = client.post(
                "/api/applio/import-hf",
                json={
                    "repo_url": "https://huggingface.co/owner/model/tree/main",
                    "folder_name": "mfolder",
                    "files": [bad_rel],
                    "auto_stop": False,
                },
                headers=HDRS,
            )
            assert r_bad.status_code == 400, f"Expected 400 for {bad_rel!r}, got {r_bad.status_code}"
            assert "非法仓库文件路径" in r_bad.json()["detail"]


def test_hf_download_script_blocks_traversal_segments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    for bad_path in ("sub/../evil.pth", "/abs/evil.pth", "model.pth/", "model.pth//"):
        payload = {
            "repo_id": "owner/model",
            "revision": "main",
            "folder_name": "mfolder",
            "files": [bad_path],
            "folders": {"drive_root": str(tmp_path), "applio_backup_dir": "ApplioBackup"},
        }
        monkeypatch.setenv(
            "JOB_CONFIG_B64",
            base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii"),
        )
        with pytest.raises(SystemExit) as exc_info:
            hf_dl_mod.main()
        assert exc_info.value.code == 1
        out = capsys.readouterr().out
        assert "非法仓库文件路径" in out, f"Expected rejection for {bad_path!r}, got {out!r}"


# ==============================================================================
# 4. pyproject.toml pytest configuration
# ==============================================================================


def test_pyproject_contains_pytest_ini_options():
    data = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    pytest_opts = data.get("tool", {}).get("pytest", {}).get("ini_options", {})
    assert pytest_opts.get("pythonpath") == ["."]
    assert pytest_opts.get("asyncio_default_fixture_loop_scope") == "function"


# ==============================================================================
# 5. colab_scripts/drive_ops.py regression coverage
# ==============================================================================


def _parse_emitted_json(stdout: str) -> dict[str, Any]:
    start = stdout.index("___JSON_START___") + len("___JSON_START___")
    end = stdout.index("___JSON_END___")
    return json.loads(stdout[start:end].strip())


def test_drive_ops_handle_check_mount(tmp_path: Path):
    existing_dir = tmp_path / "MyDrive"
    existing_dir.mkdir()
    res_ok = drive_ops_mod.handle_check_mount({"drive_root": str(existing_dir)})
    assert res_ok == {"ok": True, "mounted": True, "drive_root": str(existing_dir)}

    missing_dir = tmp_path / "NotMounted"
    res_missing = drive_ops_mod.handle_check_mount({"drive_root": str(missing_dir)})
    assert res_missing == {"ok": True, "mounted": False, "drive_root": str(missing_dir)}

    # A file (not a directory) should not report mounted=True
    a_file = tmp_path / "regular_file"
    a_file.write_text("x", encoding="utf-8")
    res_file = drive_ops_mod.handle_check_mount({"drive_root": str(a_file)})
    assert res_file["mounted"] is False


def test_drive_ops_main_check_mount_unknown_action_and_missing_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    drive_dir = tmp_path / "drive"
    drive_dir.mkdir()

    # Valid check_mount
    payload_ok = {"action": "check_mount", "folders": {"drive_root": str(drive_dir)}}
    monkeypatch.setenv(
        "JOB_CONFIG_B64",
        base64.b64encode(json.dumps(payload_ok).encode("utf-8")).decode("ascii"),
    )
    drive_ops_mod.main()
    parsed = _parse_emitted_json(capsys.readouterr().out)
    assert parsed == {"ok": True, "mounted": True, "drive_root": str(drive_dir)}

    # Unknown action exits 1 with structured JSON error
    payload_bad = {"action": "drop_database", "folders": {"drive_root": str(drive_dir)}}
    monkeypatch.setenv(
        "JOB_CONFIG_B64",
        base64.b64encode(json.dumps(payload_bad).encode("utf-8")).decode("ascii"),
    )
    with pytest.raises(SystemExit) as exc_info:
        drive_ops_mod.main()
    assert exc_info.value.code == 1
    parsed_bad = _parse_emitted_json(capsys.readouterr().out)
    assert parsed_bad["ok"] is False
    assert "未知操作" in parsed_bad["error"]

    # Missing JOB_CONFIG_B64 exits 1 with structured JSON error
    monkeypatch.delenv("JOB_CONFIG_B64", raising=False)
    with pytest.raises(SystemExit) as exc_info2:
        drive_ops_mod.main()
    assert exc_info2.value.code == 1
    parsed_missing = _parse_emitted_json(capsys.readouterr().out)
    assert parsed_missing["ok"] is False
    assert "Missing JOB_CONFIG_B64" in parsed_missing["error"]
