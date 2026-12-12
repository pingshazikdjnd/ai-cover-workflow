from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import HTTPException

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import config as cfg_mod
from backend import drive_manager as dm_mod
from backend import server as srv_mod
from backend.colab_manager import ColabManager
from backend.drive_manager import DriveManager
from backend.jobs import LogHub


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg_path = tmp_path / "config.json"
    dl_dir = tmp_path / "downloads"
    up_dir = tmp_path / "tmp_uploads"
    rclone_conf = tmp_path / "rclone.conf"
    dl_dir.mkdir(parents=True, exist_ok=True)
    up_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(cfg_mod, "CONFIG_PATH", cfg_path)
    monkeypatch.setattr(cfg_mod, "DOWNLOADS_DIR", dl_dir)
    monkeypatch.setattr(srv_mod, "DOWNLOADS_DIR", dl_dir)
    monkeypatch.setattr(srv_mod, "UPLOAD_TMP_DIR", up_dir)
    monkeypatch.setattr(dm_mod, "RCLONE_CONF", rclone_conf)

    hub = LogHub()
    colab = ColabManager(hub)
    gdrive = DriveManager(hub)
    monkeypatch.setattr(srv_mod, "hub", hub)
    monkeypatch.setattr(srv_mod, "colab", colab)
    monkeypatch.setattr(srv_mod, "gdrive", gdrive)
    srv_mod._active_drive_read_tasks.clear()

    cfg = cfg_mod.AppConfig(download_dir=str(dl_dir))
    cfg_mod.save_config(cfg)
    yield {"hub": hub, "colab": colab, "gdrive": gdrive, "tmp_path": tmp_path, "cfg": cfg}
    srv_mod._active_drive_read_tasks.clear()


def test_batch_detail_supersede_cancels_stale_request_and_subtasks(
    isolated_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    gdrive: DriveManager = isolated_env["gdrive"]
    hub: LogHub = isolated_env["hub"]

    first_started = asyncio.Event()
    cancelled_targets: list[str] = []

    async def fake_run_rclone(_cfg, extra_args, **_kwargs):
        target = extra_args[1]
        if "batchA" in target:
            first_started.set()
            try:
                await asyncio.sleep(30.0)
            except asyncio.CancelledError:
                cancelled_targets.append(target)
                raise
        if "batchB" in target and target.startswith("gdrive:music/"):
            return 0, json.dumps([{"Name": "songB.flac", "Size": 2048, "IsDir": False}]), ""
        return 0, "[]", ""

    monkeypatch.setattr(gdrive, "_run_rclone", fake_run_rclone)

    async def _run() -> tuple[httpx.Response, httpx.Response]:
        transport = httpx.ASGITransport(app=srv_mod.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            req1 = asyncio.create_task(
                client.get("/api/drive/batch-detail", params={"batch_name": "batchA", "manual": "1"})
            )
            await asyncio.wait_for(first_started.wait(), timeout=3.0)
            resp2 = await client.get("/api/drive/batch-detail", params={"batch_name": "batchB", "manual": "1"})
            resp1 = await asyncio.wait_for(req1, timeout=3.0)
            return resp1, resp2

    resp1, resp2 = asyncio.run(_run())
    assert resp1.status_code == 499
    assert resp2.status_code == 200
    assert resp2.json()["batch"]["name"] == "batchB"
    assert resp2.json()["batch"]["music_count"] == 1
    assert cancelled_targets, "Expected stale batchA rclone subtasks to be cancelled"

    logs = hub.recent_logs(100)
    assert any("已取消读取批次「batchA」详情的旧请求" in e["message"] for e in logs)
    assert not any(e["level"] == "error" and "batchA" in e["message"] for e in logs)
    assert srv_mod._active_drive_read_tasks == {}


def test_drive_read_endpoints_cancel_on_client_disconnect(
    isolated_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    gdrive: DriveManager = isolated_env["gdrive"]
    hub: LogHub = isolated_env["hub"]

    class _FakeRequest:
        def __init__(self) -> None:
            self.disconnected = False

        async def is_disconnected(self) -> bool:
            return self.disconnected

    async def _run_disconnect_case(kind: str) -> None:
        started = asyncio.Event()
        cancelled = False

        async def fake_run_rclone(_cfg, _extra_args, **_kwargs):
            nonlocal cancelled
            started.set()
            try:
                await asyncio.sleep(30.0)
            except asyncio.CancelledError:
                cancelled = True
                raise

        monkeypatch.setattr(gdrive, "_run_rclone", fake_run_rclone)
        req = _FakeRequest()
        if kind == "detail":
            call_task = asyncio.create_task(
                srv_mod.get_drive_batch_detail(req, batch_name="slow_batch", manual=True)  # type: ignore[arg-type]
            )
        else:
            call_task = asyncio.create_task(
                srv_mod.list_drive_batches(req, manual=True)  # type: ignore[arg-type]
            )
        await asyncio.wait_for(started.wait(), timeout=3.0)
        req.disconnected = True
        with pytest.raises(HTTPException) as exc_info:
            await asyncio.wait_for(call_task, timeout=3.0)
        assert exc_info.value.status_code == 499
        assert cancelled is True

    asyncio.run(_run_disconnect_case("detail"))
    asyncio.run(_run_disconnect_case("list"))

    logs = hub.recent_logs(100)
    assert any("已取消读取批次「slow_batch」详情的旧请求" in e["message"] for e in logs)
    assert any("已取消上一次刷新云盘批次列表的请求" in e["message"] for e in logs)
    assert not any(e["level"] == "error" for e in logs)
    assert srv_mod._active_drive_read_tasks == {}


def test_list_operation_stream_tracker_uses_listing_wording(
    isolated_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    gdrive: DriveManager = isolated_env["gdrive"]
    hub: LogHub = isolated_env["hub"]
    cfg = isolated_env["cfg"]

    async def fake_run_rclone(_cfg, extra_args, **kwargs):
        tracker = kwargs.get("stream_tracker")
        if tracker is not None and extra_args[1].startswith("gdrive:music/"):
            tracker.handle_line(
                "2026/12/12 14:00:00 DEBUG : pacer: low level retry 1/10 "
                "(error googleapi: Error 403: rateLimitExceeded)"
            )
            # Advance shared throttle window so second message is also emitted
            if tracker._shared_rate_warn_state is not None:
                tracker._shared_rate_warn_state[0] -= 20.0
            tracker.handle_line(
                "2026/12/12 14:00:15 DEBUG : pacer: low level retry 2/10 (connection reset by peer)"
            )
        return 0, "[]", ""

    monkeypatch.setattr(gdrive, "_run_rclone", fake_run_rclone)
    detail = asyncio.run(gdrive.get_batch_detail(cfg, "demo_batch", manual=True))
    assert detail["ok"] is True

    warns = [e["message"] for e in hub.recent_logs(100) if e["level"] == "warn"]
    rate_warns = [m for m in warns if "触发接口限流" in m]
    net_warns = [m for m in warns if "网络波动" in m]
    assert len(rate_warns) == 1
    assert "读取目录较慢属正常限流等待" in rate_warns[0]
    assert "同一文件重传叠加" not in rate_warns[0]
    assert "并非额外文件" not in rate_warns[0]
    assert len(net_warns) == 1
    assert "读取云盘遇到网络波动" in net_warns[0]
    assert "传输遇到网络波动" not in net_warns[0]


def test_frontend_batch_abort_and_dedupe_guards() -> None:
    app_js = ROOT / "frontend" / "app.js"
    src = app_js.read_text(encoding="utf-8")
    assert "batchDetailAbort" in src
    assert "batchDetailTarget" in src
    assert "refreshBatchesAbort" in src
    assert "new AbortController()" in src
    assert 'err?.name === "AbortError"' in src
    assert "正在读取中，请稍候" in src

    node_bin = shutil.which("node")
    if node_bin:
        proc = subprocess.run([node_bin, "--check", str(app_js)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"node --check failed: {proc.stderr}"
