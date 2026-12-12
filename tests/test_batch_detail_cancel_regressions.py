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


def test_batch_detail_supersede_scoped_per_client_and_cancels_subtasks(
    isolated_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    gdrive: DriveManager = isolated_env["gdrive"]
    hub: LogHub = isolated_env["hub"]

    first_started = asyncio.Event()
    other_tab_started = asyncio.Event()
    release_other_tab = asyncio.Event()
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
        if "batchOther" in target:
            other_tab_started.set()
            await release_other_tab.wait()
            if target.startswith("gdrive:music/"):
                return 0, json.dumps([{"Name": "other.flac", "Size": 1024, "IsDir": False}]), ""
            return 0, "[]", ""
        if "batchB" in target and target.startswith("gdrive:music/"):
            return 0, json.dumps([{"Name": "songB.flac", "Size": 2048, "IsDir": False}]), ""
        return 0, "[]", ""

    monkeypatch.setattr(gdrive, "_run_rclone", fake_run_rclone)

    async def _run() -> tuple[httpx.Response, httpx.Response, httpx.Response]:
        transport = httpx.ASGITransport(app=srv_mod.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            req_tab1_a = asyncio.create_task(
                client.get(
                    "/api/drive/batch-detail",
                    params={"batch_name": "batchA", "manual": "1"},
                    headers={"X-Client-Id": "tab-1"},
                )
            )
            req_tab2 = asyncio.create_task(
                client.get(
                    "/api/drive/batch-detail",
                    params={"batch_name": "batchOther", "manual": "1"},
                    headers={"X-Client-Id": "tab-2"},
                )
            )
            await asyncio.wait_for(first_started.wait(), timeout=3.0)
            await asyncio.wait_for(other_tab_started.wait(), timeout=3.0)

            # Same tab switching from batchA -> batchB cancels batchA, NOT tab-2's batchOther
            resp_tab1_b = await client.get(
                "/api/drive/batch-detail",
                params={"batch_name": "batchB", "manual": "1"},
                headers={"X-Client-Id": "tab-1"},
            )
            resp_tab1_a = await asyncio.wait_for(req_tab1_a, timeout=3.0)
            release_other_tab.set()
            resp_tab2 = await asyncio.wait_for(req_tab2, timeout=3.0)
            return resp_tab1_a, resp_tab1_b, resp_tab2

    resp1, resp2, resp_other = asyncio.run(_run())
    assert resp1.status_code == 499
    assert resp2.status_code == 200
    assert resp2.json()["batch"]["name"] == "batchB"
    assert resp2.json()["batch"]["music_count"] == 1
    assert resp_other.status_code == 200
    assert resp_other.json()["batch"]["name"] == "batchOther"
    assert resp_other.json()["batch"]["music_count"] == 1
    assert cancelled_targets, "Expected stale batchA rclone subtasks to be cancelled"

    logs = hub.recent_logs(100)
    assert any("已取消读取批次「batchA」详情的请求" in e["message"] for e in logs)
    assert not any(e["level"] == "error" and "batchA" in e["message"] for e in logs)
    assert srv_mod._active_drive_read_tasks == {}


def test_real_exec_rclone_cancellation_terminates_subprocess_tree(
    isolated_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    gdrive: DriveManager = isolated_env["gdrive"]
    cfg = isolated_env["cfg"]

    started = asyncio.Event()
    killed_pids: list[int] = []

    class _BlockingStream:
        async def read(self, _n: int = 65536) -> bytes:
            started.set()
            await asyncio.sleep(30.0)
            return b""

        async def readline(self) -> bytes:
            await asyncio.sleep(30.0)
            return b""

    class _FakeProc:
        def __init__(self) -> None:
            self.pid = 77889
            self.returncode: int | None = None
            self.stdout = _BlockingStream()
            self.stderr = _BlockingStream()

        async def wait(self) -> int:
            return 1

    async def fake_spawn(*_args, **_kwargs):
        return _FakeProc()

    async def fake_kill_tree(proc, **_kwargs):
        killed_pids.append(proc.pid)
        proc.returncode = -9

    monkeypatch.setattr(gdrive, "_resolve_rclone", lambda: "rclone")
    monkeypatch.setattr(gdrive, "_ensure_fresh_token", lambda _cfg: asyncio.sleep(0))
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    monkeypatch.setattr(dm_mod, "kill_proc_tree_async", fake_kill_tree)

    async def _run() -> None:
        task = asyncio.create_task(gdrive.get_batch_detail(cfg, "cancel_proc_batch", manual=True))
        await asyncio.wait_for(started.wait(), timeout=3.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=3.0)

    asyncio.run(_run())
    assert killed_pids, "Expected real _exec_rclone cancellation to invoke kill_proc_tree_async"
    assert 77889 in killed_pids
    assert len(gdrive._live_procs) == 0


def test_drive_read_endpoints_cancel_on_client_disconnect(
    isolated_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    gdrive: DriveManager = isolated_env["gdrive"]
    hub: LogHub = isolated_env["hub"]

    class _FakeRequest:
        def __init__(self) -> None:
            self.disconnected = False
            self.headers: dict[str, str] = {"x-client-id": "disconnect-tab"}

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
    assert any("已取消读取批次「slow_batch」详情的请求" in e["message"] for e in logs)
    assert any("已取消刷新云盘批次列表的请求" in e["message"] for e in logs)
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
        if tracker is not None and (
            extra_args[1] == f"gdrive:{cfg.folders.music_dir}"
            or extra_args[1].startswith(f"gdrive:{cfg.folders.music_dir}/")
        ):
            tracker.handle_line(
                "2026/12/12 14:00:00 DEBUG : pacer: low level retry 1/10 "
                "(error googleapi: Error 403: rateLimitExceeded)"
            )
            if tracker._shared_rate_warn_state is not None:
                tracker._shared_rate_warn_state[0] -= 20.0
            tracker.handle_line(
                "2026/12/12 14:00:15 DEBUG : pacer: low level retry 2/10 (connection reset by peer)"
            )
        return 0, "[]", ""

    monkeypatch.setattr(gdrive, "_run_rclone", fake_run_rclone)
    listed = asyncio.run(gdrive.list_batches(cfg, manual=True))
    assert listed["ok"] is True
    detail = asyncio.run(gdrive.get_batch_detail(cfg, "demo_batch", manual=True))
    assert detail["ok"] is True

    warns = [e["message"] for e in hub.recent_logs(100) if e["level"] == "warn"]
    rate_warns = [m for m in warns if "触发接口限流" in m]
    net_warns = [m for m in warns if "网络波动" in m]
    assert len(rate_warns) == 2
    assert any("刷新云盘批次" in m for m in rate_warns)
    assert any("读取批次「demo_batch」" in m for m in rate_warns)
    for m in rate_warns:
        assert "读取目录较慢属正常限流等待" in m
        assert "同一文件重传叠加" not in m
        assert "并非额外文件" not in m
    assert len(net_warns) == 2
    for m in net_warns:
        assert "读取云盘遇到网络波动" in m
        assert "传输遇到网络波动" not in m


def test_frontend_batch_abort_and_dedupe_guards() -> None:
    app_js = ROOT / "frontend" / "app.js"
    src = app_js.read_text(encoding="utf-8")
    assert "batchDetailAbort" in src
    assert "batchDetailTarget" in src
    assert "refreshBatchesAbort" in src
    assert "X-Client-Id" in src
    assert "new AbortController()" in src
    assert 'err?.name === "AbortError"' in src

    node_bin = shutil.which("node")
    if node_bin:
        proc = subprocess.run([node_bin, "--check", str(app_js)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"node --check failed: {proc.stderr}"

        # Execute real frontend/app.js batch selection & refresh flows in an isolated Node vm
        harness = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const src = fs.readFileSync(process.argv[1], "utf8");
const calls = [];

function makeEl() {
  return {
    innerHTML: "",
    textContent: "",
    value: "",
    href: "",
    title: "",
    disabled: false,
    checked: false,
    dataset: {},
    style: {},
    children: [],
    classList: {
      add() {},
      remove() {},
      toggle() {},
      contains() { return false; },
    },
    appendChild(c) { this.children.push(c); },
    remove() {},
    addEventListener() {},
    querySelectorAll() { return []; },
  };
}
const els = new Map();
const getEl = (id) => {
  if (!els.has(id)) els.set(id, makeEl());
  return els.get(id);
};

const ctx = {
  console,
  setTimeout,
  clearTimeout,
  setInterval,
  clearInterval,
  Date,
  Math,
  JSON,
  Promise,
  Headers,
  AbortController,
  encodeURIComponent,
  crypto: { randomUUID: () => "test-tab-uuid" },
  window: { addEventListener() {}, location: { reload() {} } },
  document: {
    hidden: false,
    getElementById: getEl,
    createElement: () => makeEl(),
    addEventListener() {},
    documentElement: { setAttribute() {}, getAttribute() { return "light"; } },
  },
  localStorage: { getItem: () => null, setItem() {} },
  EventSource: function () { return { onmessage: null, onerror: null }; },
  fetch: (url, opts = {}) => {
    const rec = { url, signal: opts.signal, headers: opts.headers };
    return new Promise((resolve, reject) => {
      rec.resolve = (payload) => resolve({ ok: true, status: 200, json: async () => payload });
      rec.reject = reject;
      if (opts.signal) {
        opts.signal.addEventListener("abort", () => {
          const e = new Error("Aborted");
          e.name = "AbortError";
          reject(e);
        });
      }
      calls.push(rec);
    });
  },
};
vm.createContext(ctx);
// Strip init() invocation and expose lexical state for deterministic testing
const testableSrc = src.replace(/init\(\);\s*$/, "\nthis.__state = state;");
vm.runInContext(testableSrc, ctx);

(async () => {
  ctx.__state.status = { gdrive: { connected: true, installed: true } };
  ctx.__state.batches = [{ name: "batchA" }, { name: "batchB" }];
  ctx.__state.applioModels = [{ name: "m1" }];
  ctx.renderBatches = () => {};
  ctx.renderDryVocals = () => {};
  ctx.renderOutputs = () => {};
  ctx.updateGuideAndFocus = () => {};

  // 1. Selecting batchA starts request with AbortSignal + X-Client-Id
  const pA = ctx.onSelectBatch("batchA", false);
  assert.strictEqual(calls.length, 1);
  assert.ok(calls[0].url.includes("batch_name=batchA"));
  assert.ok(calls[0].signal, "Expected AbortSignal passed to fetch");
  assert.strictEqual(calls[0].headers.get("X-Client-Id"), "test-tab-uuid");
  assert.strictEqual(calls[0].signal.aborted, false);

  // 2. Duplicate click on loading batchA does not issue a second request
  await ctx.onSelectBatch("batchA", false);
  assert.strictEqual(calls.length, 1);

  // 3. Switching to batchB aborts batchA request and starts batchB
  const pB = ctx.onSelectBatch("batchB", false);
  assert.strictEqual(calls.length, 2);
  assert.strictEqual(calls[0].signal.aborted, true);
  assert.strictEqual(calls[1].signal.aborted, false);
  calls[1].resolve({
    ok: true,
    batch: { name: "batchB", music_count: 2, summary_only: false },
    dry_vocals: [],
    outputs: [],
    output_dir: "out/batchB",
  });
  await Promise.all([pA, pB]);
  assert.strictEqual(ctx.__state.activeBatch, "batchB");
  assert.strictEqual(ctx.__state.loadingBatchDetail, false);

  // 4. Overlapping refreshBatches aborts prior refresh request
  const r1 = ctx.refreshBatches(true);
  const r2 = ctx.refreshBatches(true);
  assert.strictEqual(calls.length, 4);
  assert.strictEqual(calls[2].signal.aborted, true);
  assert.strictEqual(calls[3].signal.aborted, false);
  calls[3].resolve({ ok: true, batches: [{ name: "batchB" }] });
  await Promise.all([r1, r2]);
  console.log("JS_BATCH_FLOW_OK");
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
        run = subprocess.run(
            [node_bin, "-e", harness, str(app_js)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert run.returncode == 0, f"Node batch flow test failed:\n{run.stdout}\n{run.stderr}"
        assert "JS_BATCH_FLOW_OK" in run.stdout


def test_reads_without_client_id_do_not_supersede_each_other(
    isolated_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    gdrive: DriveManager = isolated_env["gdrive"]
    first_started = asyncio.Event()
    release_first = asyncio.Event()

    async def fake_run_rclone(_cfg, extra_args, **_kwargs):
        target = extra_args[1]
        if "batchOne" in target:
            first_started.set()
            await release_first.wait()
            if target.startswith("gdrive:music/"):
                return 0, json.dumps([{"Name": "a.flac", "Size": 100, "IsDir": False}]), ""
            return 0, "[]", ""
        if "batchTwo" in target and target.startswith("gdrive:music/"):
            return 0, json.dumps([{"Name": "b.flac", "Size": 200, "IsDir": False}]), ""
        return 0, "[]", ""

    monkeypatch.setattr(gdrive, "_run_rclone", fake_run_rclone)

    async def _run() -> tuple[httpx.Response, httpx.Response]:
        transport = httpx.ASGITransport(app=srv_mod.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            r1_task = asyncio.create_task(
                client.get("/api/drive/batch-detail", params={"batch_name": "batchOne", "manual": "1"})
            )
            await asyncio.wait_for(first_started.wait(), timeout=3.0)
            r2 = await client.get("/api/drive/batch-detail", params={"batch_name": "batchTwo", "manual": "1"})
            release_first.set()
            r1 = await asyncio.wait_for(r1_task, timeout=3.0)
            return r1, r2

    r1, r2 = asyncio.run(_run())
    assert r1.status_code == 200
    assert r1.json()["batch"]["name"] == "batchOne"
    assert r2.status_code == 200
    assert r2.json()["batch"]["name"] == "batchTwo"


def test_cancellable_drive_read_starts_cleanup_deadline_on_cancel(isolated_env: dict[str, Any]) -> None:
    import time

    class _DisconnectSoonRequest:
        def __init__(self) -> None:
            self.disconnected = False

        async def is_disconnected(self) -> bool:
            return self.disconnected

    async def _run() -> float:
        req = _DisconnectSoonRequest()
        cleanup_started = asyncio.Event()
        release_cleanup = asyncio.Event()
        cleanup_finished = asyncio.Event()
        cancel_count = 0

        async def slow_cleanup_coro() -> dict[str, Any]:
            nonlocal cancel_count
            try:
                await asyncio.sleep(30.0)
            except asyncio.CancelledError:
                cancel_count += 1
                cleanup_started.set()
                try:
                    await release_cleanup.wait()
                    cleanup_finished.set()
                except asyncio.CancelledError:
                    cancel_count += 1
                    raise
                raise
            return {"ok": True}

        async def trigger_disconnect() -> None:
            await asyncio.sleep(0.05)
            req.disconnected = True

        t0 = time.monotonic()
        trig = asyncio.create_task(trigger_disconnect())
        try:
            with pytest.raises(HTTPException) as exc_info:
                await srv_mod._run_cancellable_drive_read(
                    req,  # type: ignore[arg-type]
                    slow_cleanup_coro(),
                    cancel_detail="cancelled",
                    cleanup_timeout=0.15,
                )
            elapsed = time.monotonic() - t0
            assert exc_info.value.status_code == 499
            assert cleanup_started.is_set()
            assert not cleanup_finished.is_set(), "Handler should return 499 while cleanup is still pending"
            assert cancel_count == 1, f"Expected single cancellation signal, got {cancel_count}"
            # Now release cleanup and verify it finishes uninterrupted before the loop closes
            release_cleanup.set()
            await asyncio.wait_for(cleanup_finished.wait(), timeout=1.0)
            assert cancel_count == 1, f"Cleanup must not be interrupted by a second cancellation, got {cancel_count}"
            return elapsed
        finally:
            release_cleanup.set()
            await trig

    elapsed = asyncio.run(_run())
    assert elapsed < 0.7, f"Expected cleanup_timeout (0.15s) to bound wait, but took {elapsed:.2f}s"


def test_wait_for_remote_files_runs_dirs_with_bounded_concurrency_and_logs_rate_limit_hint(
    isolated_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    gdrive: DriveManager = isolated_env["gdrive"]
    hub: LogHub = isolated_env["hub"]
    cfg = isolated_env["cfg"]

    in_flight = 0
    max_in_flight = 0
    seen_timeouts: list[float] = []

    async def fake_lsjson(_cfg, subpath: str, **kwargs):
        nonlocal in_flight, max_in_flight
        seen_timeouts.append(float(kwargs["timeout"]))
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        try:
            await asyncio.sleep(0.05)
            return [{"Path": "f.wav", "Name": "f.wav", "Size": 100, "Hashes": {"md5": "abc"}}]
        finally:
            in_flight -= 1

    monkeypatch.setattr(gdrive, "_lsjson", fake_lsjson)
    files = [{"rel_path": f"dir{i}/f.wav", "size": 100, "md5": "abc"} for i in range(6)]
    ok = asyncio.run(gdrive.wait_for_remote_files(cfg, "", files, timeout=240.0, interval=0.01))
    assert ok is True
    assert 2 <= max_in_flight <= 3, f"Expected bounded concurrency (2..3), got {max_in_flight}"
    assert all(t == 60.0 for t in seen_timeouts)

    # Timeout diagnostic lists remaining dirs & shared client_id rate-limit hint
    async def failing_lsjson(_cfg, _subpath: str, **_kwargs):
        raise RuntimeError("rclone 命令超时: lsjson")

    monkeypatch.setattr(gdrive, "_lsjson", failing_lsjson)
    ok_fail = asyncio.run(
        gdrive.wait_for_remote_files(
            cfg, "", [{"rel_path": "De-harmony/b1/x.wav", "size": 100, "md5": "abc"}], timeout=0.02, interval=0.005
        )
    )
    assert ok_fail is False
    logs = [e["message"] for e in hub.recent_logs(100)]
    assert any("De-harmony/b1" in m and "个人 OAuth Client ID" in m for m in logs)

    # Non-timeout/non-rate-limit errors must NOT falsely claim client_id rate-limit timeouts
    async def auth_failing_lsjson(_cfg, _subpath: str, **_kwargs):
        raise RuntimeError("读取云盘目录失败: invalid_grant token expired")

    monkeypatch.setattr(gdrive, "_lsjson", auth_failing_lsjson)
    before_auth_logs = len(hub.recent_logs(200))
    ok_auth_fail = asyncio.run(
        gdrive.wait_for_remote_files(
            cfg, "", [{"rel_path": "Vocal/b2/y.wav", "size": 100, "md5": "abc"}], timeout=0.02, interval=0.005
        )
    )
    assert ok_auth_fail is False
    new_auth_logs = [e["message"] for e in hub.recent_logs(200)[before_auth_logs:]]
    assert any("Vocal/b2" in m and "部分云盘目录查询失败" in m for m in new_auth_logs)
    assert not any("Vocal/b2" in m and "个人 OAuth Client ID" in m for m in new_auth_logs)

    # One transient unrelated error followed by clean empty listings must NOT claim timeouts
    calls_transient = {"n": 0}

    async def transient_then_empty_lsjson(_cfg, _subpath: str, **_kwargs):
        calls_transient["n"] += 1
        if calls_transient["n"] == 1:
            raise RuntimeError("malformed json payload")
        return []

    monkeypatch.setattr(gdrive, "_lsjson", transient_then_empty_lsjson)
    before_tr_logs = len(hub.recent_logs(200))
    ok_tr_fail = asyncio.run(
        gdrive.wait_for_remote_files(
            cfg, "", [{"rel_path": "De-reverb/b3/z.wav", "size": 100, "md5": "abc"}], timeout=0.06, interval=0.005
        )
    )
    assert ok_tr_fail is False
    assert calls_transient["n"] >= 2
    new_tr_logs = [e["message"] for e in hub.recent_logs(200)[before_tr_logs:]]
    assert any("De-reverb/b3" in m for m in new_tr_logs)
    assert not any("De-reverb/b3" in m and ("个人 OAuth Client ID" in m or "查询失败" in m) for m in new_tr_logs)


def test_verify_remote_and_auto_stop_scales_timeout_by_dir_count(
    isolated_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    gdrive: DriveManager = isolated_env["gdrive"]
    colab: ColabManager = isolated_env["colab"]
    cfg = isolated_env["cfg"]

    monkeypatch.setattr(gdrive, "is_installed", lambda: True)
    monkeypatch.setattr(gdrive, "_has_remote", lambda _r: True)

    recorded_timeouts: list[float] = []
    stopped: list[bool] = []

    async def fake_wait(_cfg, _remote_dir, _files, *, timeout=90.0, **_kwargs):
        recorded_timeouts.append(float(timeout))
        return True

    async def fake_stop(_cfg):
        stopped.append(True)
        return "stopped"

    monkeypatch.setattr(gdrive, "wait_for_remote_files", fake_wait)
    monkeypatch.setattr(colab, "stop_session", fake_stop)

    six_dir_files = [
        {"rel_path": "Vocal/b1/a.wav", "size": 10, "md5": "1"},
        {"rel_path": "Vocal/a_inst.wav", "size": 10, "md5": "2"},
        {"rel_path": "De-harmony/b1/a.wav", "size": 10, "md5": "3"},
        {"rel_path": "De-harmony/a_back.wav", "size": 10, "md5": "4"},
        {"rel_path": "De-reverb/b1/a.wav", "size": 10, "md5": "5"},
        {"rel_path": "De-reverb/a_rev.wav", "size": 10, "md5": "6"},
    ]
    one_dir_files = [{"rel_path": "song_output.wav", "size": 10, "md5": "7"}]

    async def _run() -> None:
        await srv_mod._verify_remote_and_auto_stop(
            cfg, "", six_dir_files, auto_stop=True, stop_log_msg="stop6", job_id="j1"
        )
        await srv_mod._verify_remote_and_auto_stop(
            cfg, "推理后音频/b1", one_dir_files, auto_stop=True, stop_log_msg="stop1", job_id="j2"
        )

    asyncio.run(_run())
    assert recorded_timeouts == [240.0, 180.0]
    assert stopped == [True, True]


def test_wait_for_remote_files_error_classification_and_round_counting(
    isolated_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    gdrive: DriveManager = isolated_env["gdrive"]
    hub: LogHub = isolated_env["hub"]
    cfg = isolated_env["cfg"]

    # 1. Non-first-round error still logs warning and includes brief non-RL reason (storageQuotaExceeded is NOT rate-limit)
    calls_r2 = {"n": 0}

    async def empty_then_storage_quota_lsjson(_cfg, _subpath: str, **_kwargs):
        calls_r2["n"] += 1
        if calls_r2["n"] == 1:
            return []
        raise RuntimeError("lsjson failed: 403 storageQuotaExceeded")

    monkeypatch.setattr(gdrive, "_lsjson", empty_then_storage_quota_lsjson)
    before_logs = len(hub.recent_logs(200))
    ok = asyncio.run(
        gdrive.wait_for_remote_files(
            cfg, "De-reverb/b_quota", [{"rel_path": "x.wav", "size": 100, "md5": "abc"}], timeout=0.04, interval=0.005
        )
    )
    assert ok is False
    assert calls_r2["n"] >= 2
    logs = [e["message"] for e in hub.recent_logs(200)[before_logs:]]
    assert any("轮询云盘落盘状态遇到临时波动" in m and "storageQuotaExceeded" in m for m in logs)
    assert any("部分云盘目录查询失败" in m and "storageQuotaExceeded" in m for m in logs)
    assert not any("个人 OAuth Client ID" in m or "频繁超时/限流" in m for m in logs)

    # 2. Directory name containing "403" + 403 Forbidden permission error must NOT trigger rate-limit/Client ID hint
    async def perm_403_lsjson(_cfg, _subpath: str, **_kwargs):
        raise RuntimeError("lsjson gdrive:De-harmony/batch_403 failed: 403 Forbidden insufficientFilePermissions")

    monkeypatch.setattr(gdrive, "_lsjson", perm_403_lsjson)
    before_logs = len(hub.recent_logs(200))
    ok = asyncio.run(
        gdrive.wait_for_remote_files(
            cfg, "", [{"rel_path": "De-harmony/batch_403/a.wav", "size": 100, "md5": "abc"}], timeout=0.02, interval=0.005
        )
    )
    assert ok is False
    logs = [e["message"] for e in hub.recent_logs(200)[before_logs:]]
    assert any("部分云盘目录查询失败" in m for m in logs)
    assert not any("个人 OAuth Client ID" in m or "频繁超时/限流" in m for m in logs)

    # 3. Custom rclone_client_id configured + timeout -> neutral network/proxy hint (no shared client_id suggestion)
    cfg_custom = cfg.model_copy(update={"rclone_client_id": "custom-id.apps.googleusercontent.com"})

    async def timeout_lsjson(_cfg, _subpath: str, **_kwargs):
        raise TimeoutError("rclone 命令超时")

    monkeypatch.setattr(gdrive, "_lsjson", timeout_lsjson)
    before_logs = len(hub.recent_logs(200))
    ok = asyncio.run(
        gdrive.wait_for_remote_files(
            cfg_custom, "推理后音频/b_custom", [{"rel_path": "out.wav", "size": 100, "md5": "abc"}], timeout=0.02, interval=0.005
        )
    )
    assert ok is False
    logs = [e["message"] for e in hub.recent_logs(200)[before_logs:]]
    assert any("请检查网络/代理状态或稍后重试" in m for m in logs)
    assert not any("个人 OAuth Client ID" in m or "公共共享 client_id" in m for m in logs)

    # 4. Multi-dir round-1 transient timeout followed by multiple clean empty rounds must NOT blame rate-limit
    dir_calls: dict[str, int] = {}

    async def first_round_timeout_then_empty(_cfg, subpath: str, **_kwargs):
        dir_calls[subpath] = dir_calls.get(subpath, 0) + 1
        if dir_calls[subpath] == 1:
            raise RuntimeError("rclone 命令超时: lsjson")
        return []

    monkeypatch.setattr(gdrive, "_lsjson", first_round_timeout_then_empty)
    before_logs = len(hub.recent_logs(200))
    ok = asyncio.run(
        gdrive.wait_for_remote_files(
            cfg,
            "",
            [
                {"rel_path": "d1/a.wav", "size": 100, "md5": "1"},
                {"rel_path": "d2/b.wav", "size": 100, "md5": "2"},
                {"rel_path": "d3/c.wav", "size": 100, "md5": "3"},
            ],
            timeout=0.08,
            interval=0.005,
        )
    )
    assert ok is False
    assert all(c >= 3 for c in dir_calls.values())
    logs = [e["message"] for e in hub.recent_logs(200)[before_logs:]]
    assert any("仍有 3 个新文件未在" in m for m in logs)
    assert not any("频繁超时/限流" in m or "个人 OAuth Client ID" in m for m in logs)

    # 5. [P2-3] Single-dir: earlier timeout + subsequent storageQuotaExceeded must still log warn & prioritize non-RL hint
    calls_to_quota = {"n": 0}

    async def timeout_then_quota_lsjson(_cfg, _subpath: str, **_kwargs):
        calls_to_quota["n"] += 1
        if calls_to_quota["n"] <= 2:
            raise TimeoutError("rclone 命令超时")
        raise RuntimeError("lsjson failed: 403 storageQuotaExceeded")

    monkeypatch.setattr(gdrive, "_lsjson", timeout_then_quota_lsjson)
    before_logs = len(hub.recent_logs(200))
    ok = asyncio.run(
        gdrive.wait_for_remote_files(
            cfg, "De-reverb/b_to_quota", [{"rel_path": "q.wav", "size": 100, "md5": "abc"}], timeout=0.15, interval=0.005
        )
    )
    assert ok is False
    assert calls_to_quota["n"] >= 3
    logs = [e["message"] for e in hub.recent_logs(200)[before_logs:]]
    assert any("轮询云盘落盘状态遇到临时波动" in m and "storageQuotaExceeded" in m for m in logs)
    assert any("部分云盘目录查询失败" in m and "storageQuotaExceeded" in m for m in logs)

    # 6. [P2-3] Multi-dir: concurrent TimeoutError + insufficientFilePermissions must log non-RL warn & append failure summary
    async def multi_dir_mixed_lsjson(_cfg, subpath: str, **_kwargs):
        if subpath == "d1":
            raise TimeoutError("rclone 命令超时")
        await asyncio.sleep(0.002)
        raise RuntimeError("lsjson failed: 403 insufficientFilePermissions")

    monkeypatch.setattr(gdrive, "_lsjson", multi_dir_mixed_lsjson)
    before_logs = len(hub.recent_logs(200))
    ok = asyncio.run(
        gdrive.wait_for_remote_files(
            cfg,
            "",
            [
                {"rel_path": "d1/a.wav", "size": 100, "md5": "1"},
                {"rel_path": "d2/b.wav", "size": 100, "md5": "2"},
            ],
            timeout=0.03,
            interval=0.005,
        )
    )
    assert ok is False
    logs = [e["message"] for e in hub.recent_logs(200)[before_logs:]]
    assert any("轮询云盘落盘状态遇到临时波动" in m and "insufficientFilePermissions" in m for m in logs)
    assert any("另有目录查询失败" in m and "insufficientFilePermissions" in m for m in logs)

    # 7. Reverse order: non-RL error first, then TimeoutError must NOT suppress timeout warning log
    async def multi_dir_reverse_lsjson(_cfg, subpath: str, **_kwargs):
        if subpath == "d1":
            raise RuntimeError("lsjson failed: 403 insufficientFilePermissions")
        await asyncio.sleep(0.002)
        raise TimeoutError("rclone 命令超时")

    monkeypatch.setattr(gdrive, "_lsjson", multi_dir_reverse_lsjson)
    before_logs = len(hub.recent_logs(200))
    ok = asyncio.run(
        gdrive.wait_for_remote_files(
            cfg,
            "",
            [
                {"rel_path": "d1/a.wav", "size": 100, "md5": "1"},
                {"rel_path": "d2/b.wav", "size": 100, "md5": "2"},
            ],
            timeout=0.05,
            interval=0.005,
        )
    )
    assert ok is False
    logs = [e["message"] for e in hub.recent_logs(200)[before_logs:]]
    assert any("轮询云盘落盘状态遇到临时波动" in m and "insufficientFilePermissions" in m for m in logs)
    assert any("轮询云盘落盘状态遇到临时波动" in m and "rclone 命令超时" in m for m in logs)
    assert any("另有目录查询失败" in m and "insufficientFilePermissions" in m for m in logs)
