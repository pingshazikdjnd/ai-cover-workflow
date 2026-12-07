from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any, Optional

import httpx
import pytest
from fastapi.testclient import TestClient

from backend import config as cfg_mod
from backend import gpu_reaper as reaper_mod
from backend import hf_manager as hf_mod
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


class _DummyProc:
    def __init__(self, pid: int = 94001) -> None:
        self.pid = pid
        self.returncode: Optional[int] = None
        self.terminated = False
        self.killed = False
        self.stdin = None
        self.stdout: Any = None

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = -15

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    async def wait(self) -> int:
        return self.returncode if self.returncode is not None else -9


# ==============================================================================
# 1. [P0-1] apply_gender_grouping rollback failure aborts immediately
# ==============================================================================


@pytest.mark.parametrize("raise_on_rollback", [False, True])
def test_p0_1_gender_grouping_cycle_rollback_aborts_on_failure_to_prevent_overwrite(
    isolated_env, monkeypatch: pytest.MonkeyPatch, raise_on_rollback: bool
):
    gdrive: DriveManager = isolated_env["gdrive"]
    hub: LogHub = isolated_env["hub"]
    cfg = cfg_mod.load_config()
    prefix = "gdrive:De-reverb/b_rb/"

    files_state: dict[str, bytes] = {
        "女声/a.wav": b"FEMALE_AUDIO",
        "男声/a.wav": b"MALE_AUDIO",
    }
    moveto_log: list[tuple[str, str]] = []

    async def fake_list_dry(_cfg, batch_name: str, **_kw):
        return {
            "ok": True,
            "batch_name": batch_name,
            "exists": True,
            "files": [
                {"filename": "a.wav", "size_mb": 1.0, "group": "female", "rel_path": "女声/a.wav"},
                {"filename": "a.wav", "size_mb": 1.0, "group": "male", "rel_path": "男声/a.wav"},
            ],
        }

    async def fake_run_rclone(_cfg, extra_args, **_kw):
        assert extra_args[0] == "moveto"
        src_rel = extra_args[1][len(prefix):]
        dst_rel = extra_args[2][len(prefix):]
        moveto_log.append((src_rel, dst_rel))
        call_idx = len(moveto_log)
        if call_idx <= 2:
            # Step 1: 女声/a.wav -> .tmp ; Step 2: 男声/a.wav -> 女声/a.wav
            files_state[dst_rel] = files_state.pop(src_rel)
            return 0, "", ""
        if call_idx == 3:
            # Step 3 (.tmp -> 男声/a.wav) fails -> enters rollback
            return 1, "", "simulated tail step failure"
        if call_idx == 4:
            # First rollback step (女声/a.wav -> 男声/a.wav) fails or raises
            if raise_on_rollback:
                raise RuntimeError("simulated rollback exception")
            return 1, "", "simulated rollback rclone failure"
        raise AssertionError(f"Subsequent rollback move MUST NOT run, got: {src_rel} -> {dst_rel}")

    monkeypatch.setattr(gdrive, "list_dry_vocals", fake_list_dry)
    monkeypatch.setattr(gdrive, "_run_rclone", fake_run_rclone)

    with pytest.raises(RuntimeError, match="云盘移动失败"):
        asyncio.run(
            gdrive.apply_gender_grouping(
                cfg,
                "b_rb",
                {"女声/a.wav": "male", "男声/a.wav": "female"},
            )
        )

    assert len(moveto_log) == 4
    tmp_rel = moveto_log[0][1]
    assert tmp_rel.endswith(".tmp")
    assert moveto_log[3] == ("女声/a.wav", "男声/a.wav")
    # Original male file still at 女声/a.wav and was NEVER overwritten by .tmp
    assert files_state["女声/a.wav"] == b"MALE_AUDIO"
    assert files_state[tmp_rel] == b"FEMALE_AUDIO"
    err_logs = [e for e in hub.recent_logs(20) if e["level"] == "error"]
    assert any("中止后续回滚" in e["message"] and ".tmp" in e["message"] for e in err_logs)


# ==============================================================================
# 2. [P1-1] ColabManager.get_account_status distinguishes network error vs unauth
# ==============================================================================


def test_p1_1_colab_whoami_nonzero_network_error_vs_unauth_and_ensure_ready_retry(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]
    hub: LogHub = isolated_env["hub"]
    cfg = cfg_mod.load_config()
    monkeypatch.setattr(colab, "is_installed", lambda: True)

    async def scenario() -> None:
        # A. rc != 0 with ProxyError -> returns error, caches 15s _last_failed_status, NOT 60s _status_cache
        async def fail_whoami(_cfg, args, **_kw):
            if args == ["whoami"]:
                return 1, "ProxyError: Unable to connect to proxy"
            return 1, "ProxyError: Unable to connect to proxy"

        monkeypatch.setattr(colab, "_run_simple", fail_whoami)
        st_err = await colab.get_account_status(cfg, force=True, fast=False)
        assert st_err["logged_in"] is False
        assert "ProxyError" in st_err["error"]
        assert colab._status_cache is None
        assert colab._last_failed_status is not None

        # Non-force poll within 15s keeps reporting error from _last_failed_status
        st_cached_err = await colab.get_account_status(cfg, force=False, fast=False)
        assert st_cached_err["logged_in"] is False
        assert "ProxyError" in st_cached_err["error"]

        # B. ensure_ready retries when first whoami hits transient rc != 0 network error
        colab._last_failed_status = None
        colab._status_cache = None
        colab.drive_mounted = True
        calls = {"whoami": 0}

        async def flaky_then_ok(_cfg, args, **_kw):
            if args == ["whoami"]:
                calls["whoami"] += 1
                if calls["whoami"] == 1:
                    return 1, "WinError 10054 An existing connection was forcibly closed"
                return 0, "Email: user@example.com\nExpires in: 1h\n"
            if args == ["sessions"]:
                return 0, f"{cfg.session_name} | Hardware: T4\n"
            return 0, ""

        monkeypatch.setattr(colab, "_run_simple", flaky_then_ok)
        await colab.ensure_ready(cfg, need_gpu=True)
        assert calls["whoami"] == 2
        assert colab._status_cache is not None
        assert colab._status_cache[1]["session_active"] is True

        # C. Valid unexpired same-session _status_cache preserves session_active + warning without refreshing timestamp
        orig_ts = colab._status_cache[0]
        monkeypatch.setattr(colab, "_run_simple", fail_whoami)
        st_warn = await colab.get_account_status(cfg, force=True, fast=False)
        assert st_warn["logged_in"] is True
        assert st_warn["session_active"] is True
        assert "warning" in st_warn
        assert "error" not in st_warn
        assert colab._status_cache[0] == orig_ts

        # Expired _status_cache (>= 60s) must NOT mask whoami failure -> returns error & triggers ensure_ready fail msg
        colab._status_cache = (time.time() - 120.0, colab._status_cache[1])
        st_expired = await colab.get_account_status(cfg, force=True, fast=False)
        assert st_expired["logged_in"] is False
        assert "error" in st_expired
        with pytest.raises(RuntimeError, match="网络/代理异常"):
            await colab.ensure_ready(cfg, need_gpu=True)
        assert any("临时网络波动" in e["message"] for e in hub.recent_logs(20))

        # D. Compatibility: rc == 0 without Email or rc != 0 with EOFError -> logged_in=False, no error
        colab._status_cache = None
        colab._last_failed_status = None

        async def unauth_eof(_cfg, args, **_kw):
            if args == ["whoami"]:
                return 1, "EOFError: EOF when reading a line"
            return 0, ""

        monkeypatch.setattr(colab, "_run_simple", unauth_eof)
        st_eof = await colab.get_account_status(cfg, force=True, fast=False)
        assert st_eof["logged_in"] is False
        assert "error" not in st_eof

        async def unauth_zero(_cfg, args, **_kw):
            return 0, "Not logged in.\n"

        monkeypatch.setattr(colab, "_run_simple", unauth_zero)
        st_zero = await colab.get_account_status(cfg, force=True, fast=False)
        assert st_zero["logged_in"] is False
        assert "error" not in st_zero

    asyncio.run(scenario())


# ==============================================================================
# 3. [P1-2] start.ps1 decouples .venv creation from dependency verification
# ==============================================================================


def test_p1_2_start_ps1_valid_syntax_and_heals_partial_venv():
    ps1_path = Path(__file__).resolve().parent.parent / "start.ps1"
    content = ps1_path.read_text(encoding="utf-8")

    # Dependency probe must live outside `-not (Test-Path $VenvPython)` so half-built .venv self-heals
    assert "import fastapi, uvicorn, multipart, pydantic" in content
    venv_idx = content.index("-not (Test-Path $VenvPython)")
    deps_idx = content.index("-not $DepsReady")
    assert deps_idx > venv_idx
    assert "pip install --python $VenvPython" in content[deps_idx:]

    pwsh_bin = shutil.which("pwsh") or shutil.which("powershell")
    if pwsh_bin:
        parse_cmd = (
            f"$errs = $null; "
            f"[System.Management.Automation.Language.Parser]::ParseFile({str(ps1_path)!r}, [ref]$null, [ref]$errs) | Out-Null; "
            f"if ($errs) {{ $errs | ForEach-Object {{ Write-Error $_.Message }}; exit 1 }}"
        )
        res = subprocess.run([pwsh_bin, "-NoProfile", "-Command", parse_cmd], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr


# ==============================================================================
# 4. [P1-3] frontend saveGenderGrouping & togglePreviewAudio sync <audio>.src
# ==============================================================================


def test_p1_3_frontend_preview_audio_src_updates_after_gender_grouping():
    app_js = Path(__file__).resolve().parent.parent / "frontend" / "app.js"
    js_text = app_js.read_text(encoding="utf-8")
    assert "buildPreviewAudioUrl" in js_text
    assert "loadedmetadata" in js_text

    node_bin = shutil.which("node")
    if not node_bin:
        return

    # Extract buildPreviewAudioUrl, stopPreview, togglePreviewAudio, saveGenderGrouping and test in Node
    harness = r"""
const fs = require("fs");
const vm = require("vm");
const code = fs.readFileSync(process.argv[1], "utf8");
const assert = (cond, msg) => { if (!cond) throw new Error(msg || "assertion failed"); };

function makeAudioEl() {
  const attrs = {};
  const listeners = {};
  return {
    paused: true,
    ended: false,
    currentTime: 0,
    duration: 120,
    loadCalls: 0,
    playCalls: 0,
    pauseCalls: 0,
    get src() { return attrs.src || ""; },
    set src(v) { attrs.src = String(v); },
    getAttribute(k) { return k in attrs ? attrs[k] : null; },
    removeAttribute(k) { delete attrs[k]; },
    addEventListener(ev, fn) { (listeners[ev] = listeners[ev] || []).push(fn); },
    removeEventListener(ev, fn) {
      if (!listeners[ev]) return;
      listeners[ev] = listeners[ev].filter((f) => f !== fn);
    },
    emit(ev) {
      const list = [...(listeners[ev] || [])];
      for (const fn of list) fn();
      if (ev === "loadedmetadata") listeners[ev] = [];
    },
    load() { this.loadCalls += 1; },
    async play() { this.paused = false; this.playCalls += 1; },
    pause() { this.paused = true; this.pauseCalls += 1; },
  };
}

const dryAudio = makeAudioEl();
const outAudio = makeAudioEl();
const els = {
  dryPreviewBar: { classList: { add() {}, remove() {} } },
  dryPreviewTitle: { textContent: "" },
  dryPreviewStatus: { textContent: "" },
  dryPreviewAudio: dryAudio,
  btnCloseDryPreview: {},
  dryVocalList: { querySelectorAll: () => [] },
  outputPreviewBar: { classList: { add() {}, remove() {} } },
  outputPreviewTitle: { textContent: "" },
  outputPreviewStatus: { textContent: "" },
  outputPreviewAudio: outAudio,
  btnCloseOutputPreview: {},
  outputList: { querySelectorAll: () => [] },
  btnSaveGrouping: { disabled: false, textContent: "保存分组", classList: { remove() {}, toggle() {} } },
};

const fetchUrls = [];
const sandbox = {
  encodeURIComponent,
  Number,
  AbortController,
  state: {
    activeBatch: "b1",
    dryVocals: [{ filename: "song.wav", rel_path: "song.wav", group: "unassigned" }],
    genderAssignments: { "song.wav": "female" },
    batches: [{ name: "b1" }],
    savingGrouping: false,
    status: {},
    activeJob: null,
    preview: {
      dry: { key: "", relPath: "", batch: "", title: "", loading: false, playing: false, seq: 0, abort: null, cacheVer: 0 },
      output: { key: "", relPath: "", batch: "", title: "", loading: false, playing: false, seq: 0, abort: null, cacheVer: 0 },
    },
  },
  $: (id) => els[id] || { textContent: "", disabled: false, classList: { add() {}, remove() {}, toggle() {} }, querySelectorAll: () => [] },
  dryKey: (f) => f.rel_path || f.filename,
  extractSongTitle: (n) => n,
  notifyUserActivity: () => {},
  syncPreviewButtonsUI: () => {},
  renderDryVocals: () => {},
  renderBatches: () => {},
  updateGuideAndFocus: () => {},
  syncUnsavedGroupingUI: () => {},
  renderStatus: () => {},
  toast: () => {},
  fetch: async (url) => {
    fetchUrls.push(url);
    return { ok: true, json: async () => ({}) };
  },
  api: async (url) => {
    if (url === "/api/drive/group-gender") {
      return {
        ok: true,
        counts: { female: 1, male: 0, unassigned: 0 },
        files: [{ filename: "song.wav", rel_path: "女声/song.wav", group: "female" }],
      };
    }
    return {};
  },
};

function sliceFn(name) {
  const asyncMarker = `\nasync function ${name}(`;
  const syncMarker = `\nfunction ${name}(`;
  let idx = code.indexOf(asyncMarker);
  if (idx !== -1) {
    idx += 1;
  } else {
    idx = code.indexOf(syncMarker);
    if (idx !== -1) idx += 1;
  }
  assert(idx !== -1, `missing ${name}`);
  let depth = 0, inStr = null, esc = false, began = false;
  for (let i = idx; i < code.length; i++) {
    const ch = code[i];
    if (inStr) {
      if (esc) { esc = false; continue; }
      if (ch === "\\") { esc = true; continue; }
      if (ch === inStr) inStr = null;
      continue;
    }
    if (ch === '"' || ch === "'" || ch === "`") { inStr = ch; continue; }
    if (ch === "{") { depth++; began = true; }
    else if (ch === "}") { depth--; if (began && depth === 0) return code.slice(idx, i + 1); }
  }
  throw new Error(`unclosed ${name}`);
}

const scriptSrc = [
  "getPreviewRefs",
  "buildPreviewAudioUrl",
  "clearPreviewReloadHandler",
  "stopPreview",
  "togglePreviewAudio",
  "saveGenderGrouping",
].map(sliceFn).join("\n");

vm.runInNewContext(scriptSrc, sandbox);

(async () => {
  // 1. Start preview on unassigned song.wav
  await sandbox.togglePreviewAudio("dry", "song.wav", "song.wav", "song");
  assert(dryAudio.getAttribute("src").includes("rel_path=song.wav"), "initial src should use song.wav");
  dryAudio.currentTime = 42.5;
  assert(dryAudio.paused === false, "should be playing");

  // 2. Save grouping moving song.wav -> 女声/song.wav
  const ok = await sandbox.saveGenderGrouping();
  assert(ok === true, "saveGenderGrouping should return true");
  assert(sandbox.state.preview.dry.relPath === "女声/song.wav", "relPath should update");
  const expectedMovedSrc = sandbox.buildPreviewAudioUrl("dry", "b1", "女声/song.wav", 0);
  assert(dryAudio.getAttribute("src") === expectedMovedSrc, "audio.src must update to moved relPath");

  // Emulate browser loading metadata after src change
  dryAudio.paused = true;
  dryAudio.currentTime = 0;
  dryAudio.emit("loadedmetadata");
  assert(dryAudio.currentTime === 42.5, "should restore currentTime after loadedmetadata");
  assert(dryAudio.paused === false, "should resume playing after loadedmetadata");

  // 3. togglePreviewAudio with matching relPath pauses; with stale relPath reloads
  await sandbox.togglePreviewAudio("dry", "女声/song.wav", "女声/song.wav", "song");
  assert(dryAudio.paused === true, "matching relPath should toggle pause");

  const prevFetchCount = fetchUrls.length;
  await sandbox.togglePreviewAudio("dry", "女声/song.wav", "song.wav", "song");
  assert(fetchUrls.length === prevFetchCount + 1, "mismatched relPath must force reload instead of play/pause");
})().catch((e) => { console.error(e); process.exit(1); });
"""
    res = subprocess.run([node_bin, "-e", harness, str(app_js)], capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + "\n" + res.stderr


# ==============================================================================
# 5. [P1-4] Cross-manager auth 409 mutex & same-manager reentry & status_refresh
# ==============================================================================


def test_p1_4_cross_manager_auth_409_mutex_and_same_manager_reentry(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]
    gdrive: DriveManager = isolated_env["gdrive"]
    hub: LogHub = isolated_env["hub"]

    class _StreamProc(_DummyProc):
        def __init__(self, pid: int, first_line: bytes) -> None:
            super().__init__(pid=pid)
            self._killed = asyncio.Event()
            self._sent = False
            self._first_line = first_line
            self.stdout = self

        async def readline(self) -> bytes:
            if not self._sent:
                self._sent = True
                return self._first_line
            await self._killed.wait()
            return b""

        async def read(self, _n: int = 8192) -> bytes:
            return await self.readline()

        def terminate(self) -> None:
            super().terminate()
            self._killed.set()

        def kill(self) -> None:
            super().kill()
            self._killed.set()

        async def wait(self) -> int:
            await self._killed.wait()
            return self.returncode if self.returncode is not None else -9

    monkeypatch.setattr(gdrive, "_resolve_rclone", lambda: "rclone")
    monkeypatch.setattr(colab, "_resolve_colab_bin", lambda: "colab")

    spawned_drive: list[_StreamProc] = []
    spawned_colab: list[_StreamProc] = []

    async def fake_spawn(*args, **_kw):
        cmd_str = " ".join(str(a) for a in args)
        if "rclone" in cmd_str:
            p = _StreamProc(
                81000 + len(spawned_drive),
                f"Go to http://127.0.0.1:53682/auth?state=d{len(spawned_drive)}\n".encode("utf-8"),
            )
            spawned_drive.append(p)
            return p
        p = _StreamProc(
            82000 + len(spawned_colab),
            f"Go to https://accounts.google.com/o/oauth2/auth?c={len(spawned_colab)}\n".encode("utf-8"),
        )
        spawned_colab.append(p)
        return p

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)

    events: list[str] = []
    orig_emit = hub.emit_event

    def spy_emit(ev_type: str, payload: Any) -> None:
        events.append(ev_type)
        orig_emit(ev_type, payload)

    monkeypatch.setattr(hub, "emit_event", spy_emit)

    async def scenario() -> None:
        transport = httpx.ASGITransport(app=srv_mod.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            # 1. Start drive auth -> cross-manager /api/auth/login returns 409; same-manager /api/drive/auth returns 200
            r_d1 = await client.post("/api/drive/auth", headers=HDRS)
            assert r_d1.status_code == 200
            assert gdrive.pending_auth is not None

            r_cross_login = await client.post("/api/auth/login", headers=HDRS)
            assert r_cross_login.status_code == 409

            r_d2 = await client.post("/api/drive/auth", headers=HDRS)
            assert r_d2.status_code == 200
            assert len(spawned_drive) == 2
            assert spawned_drive[0].returncode is not None
            assert gdrive._auth_proc is spawned_drive[1]

            # Killing active drive auth process simulates exit/failure -> reader finally clears pending_auth & emits status_refresh
            events.clear()
            spawned_drive[1].returncode = 1
            spawned_drive[1]._killed.set()
            assert gdrive._auth_reader_task is not None
            await asyncio.wait_for(gdrive._auth_reader_task, timeout=2.0)
            assert gdrive.pending_auth is None
            assert "status_refresh" in events

            # 2. Now start Colab OAuth login -> cross-manager /api/drive/auth returns 409; same-manager /api/auth/login returns 200
            r_c1 = await client.post("/api/auth/login", headers=HDRS)
            assert r_c1.status_code == 200
            assert colab.pending_auth is not None

            r_cross_drive = await client.post("/api/drive/auth", headers=HDRS)
            assert r_cross_drive.status_code == 409

            r_c2 = await client.post("/api/auth/login", headers=HDRS)
            assert r_c2.status_code == 200
            assert len(spawned_colab) == 2
            assert spawned_colab[0].returncode is not None
            assert colab._auth_proc is spawned_colab[1]

            # Simulate colab auth process exit(1) -> reader finally clears pending_auth & emits status_refresh
            events.clear()
            spawned_colab[1].returncode = 1
            spawned_colab[1]._killed.set()
            assert colab._auth_reader_task is not None
            await asyncio.wait_for(colab._auth_reader_task, timeout=2.0)
            assert colab.pending_auth is None
            assert "status_refresh" in events

            # 3. Also test _auth_starting race guard between managers
            gdrive._auth_starting = 1
            assert (await client.post("/api/auth/login", headers=HDRS)).status_code == 409
            gdrive._auth_starting = 0

            colab._auth_starting = 1
            assert (await client.post("/api/drive/auth", headers=HDRS)).status_code == 409
            colab._auth_starting = 0

    asyncio.run(scenario())


# ==============================================================================
# 6. [P1-5] wait_for_remote_files incremental convergence & bounded _lsjson timeout
# ==============================================================================


def test_p1_5_wait_for_remote_files_incremental_convergence_and_timeout_budget(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    gdrive: DriveManager = isolated_env["gdrive"]
    cfg = cfg_mod.load_config()

    md5_a = hashlib.md5(b"A" * 100).hexdigest()
    md5_b = hashlib.md5(b"B" * 200).hexdigest()
    md5_c = hashlib.md5(b"C" * 300).hexdigest()

    dir_calls: dict[str, int] = {"dirA": 0, "dirB": 0, "dirC": 0}
    timeouts_seen: list[float] = []

    async def incremental_lsjson(_cfg, subpath: str, **kwargs):
        timeouts_seen.append(float(kwargs["timeout"]))
        dir_calls[subpath] += 1
        n = dir_calls[subpath]
        if subpath == "dirA":
            return [{"Path": "a.wav", "Name": "a.wav", "Size": 100, "Hashes": {"md5": md5_a}}]
        if subpath == "dirB":
            if n == 1:
                raise RuntimeError("403 rateLimitExceeded")
            return [{"Path": "b.wav", "Name": "b.wav", "Size": 200, "Hashes": {"md5": md5_b}}]
        if subpath == "dirC":
            if n < 3:
                return [{"Path": "c.wav", "Name": "c.wav", "Size": 300, "Hashes": {"md5": "0" * 32}}]
            return [{"Path": "c.wav", "Name": "c.wav", "Size": 300, "Hashes": {"md5": md5_c}}]
        return []

    monkeypatch.setattr(gdrive, "_lsjson", incremental_lsjson)
    ok = asyncio.run(
        gdrive.wait_for_remote_files(
            cfg,
            "",
            [
                {"rel_path": "dirA/a.wav", "size": 100, "md5": md5_a},
                {"rel_path": "dirB/b.wav", "size": 200, "md5": md5_b},
                {"rel_path": "dirC/c.wav", "size": 300, "md5": md5_c},
            ],
            timeout=90.0,
            interval=0.005,
        )
    )
    assert ok is True
    # dirA verified on round 1 -> NOT re-scanned in rounds 2/3
    # dirB verified on round 2 despite round 1 exception -> NOT re-scanned in round 3
    assert dir_calls == {"dirA": 1, "dirB": 2, "dirC": 3}
    assert all(5.0 <= t <= 30.0 for t in timeouts_seen)

    # Small test timeout (e.g. 0.03s) keeps bounded _lsjson timeout small and exits promptly
    small_timeouts: list[float] = []

    async def slow_stale_lsjson(_cfg, _subpath, **kwargs):
        small_timeouts.append(float(kwargs["timeout"]))
        return []

    monkeypatch.setattr(gdrive, "_lsjson", slow_stale_lsjson)
    t0 = time.monotonic()
    res_false = asyncio.run(
        gdrive.wait_for_remote_files(
            cfg,
            "",
            [{"rel_path": "dirC/c.wav", "size": 300, "md5": md5_c}],
            timeout=0.03,
            interval=0.005,
        )
    )
    elapsed = time.monotonic() - t0
    assert res_false is False
    assert elapsed < 1.0
    assert all(t <= 0.031 for t in small_timeouts)


# ==============================================================================
# 7. [P2-1] inspect_hf_repo dedups training weights & avoids D_* discriminators
# ==============================================================================


def test_p2_1_inspect_hf_repo_dedup_training_weights_and_skip_discriminator(
    monkeypatch: pytest.MonkeyPatch,
):
    cfg = AppConfig()
    entries = [
        {"type": "file", "path": "D_200e_2000s.pth", "size": 50 * 1024 * 1024},
        {"type": "file", "path": "f0D_200e_2000s.pth", "size": 50 * 1024 * 1024},
        {"type": "file", "path": "G_100e_1000s.pth", "size": 50 * 1024 * 1024},
        {"type": "file", "path": "f0G_150e_1500s.pth", "size": 50 * 1024 * 1024},
        {"type": "file", "path": "added.index", "size": 10 * 1024 * 1024},
    ]
    monkeypatch.setattr(hf_mod, "_fetch_tree_sync", lambda *_a, **_kw: entries)

    res = asyncio.run(hf_mod.inspect_hf_repo(cfg, "owner/train-only-repo"))
    paths = [f["path"] for f in res["files"]]
    assert len(paths) == len(entries)
    assert len(set(paths)) == len(entries)
    assert res["recommended_pth"] == "f0G_150e_1500s.pth"
    assert res["recommended_index"] == "added.index"


# ==============================================================================
# 8. [P2-2] UVR format-aware resume & unconditional short symlink input
# ==============================================================================


def test_p2_2_uvr_format_switch_resume_and_unconditional_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    sep_calls: list[tuple[str, str]] = []
    torch_stub = types.ModuleType("torch")
    torch_stub.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: False,
        get_device_name=lambda _idx: "CPU",
        empty_cache=lambda: None,
    )

    class SanitizingSeparator:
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
            # Emulate aggressive audio-separator filename sanitization (strips punctuation like ' ! &)
            stem = re.sub(r"[^A-Za-z0-9_()\- ]+", "", p.stem)
            stem = re.sub(r"_+", "_", stem).strip("_. ")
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
    sep_mod.Separator = SanitizingSeparator  # type: ignore[attr-defined]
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
        .replace("time.sleep(1.5)", "pass")
    )
    ns: dict[str, Any] = {}
    exec(compile(patched, "worker_audit4_uvr.py", "exec"), ns)

    drive_root = tmp_path / "MyDrive"
    batch = "fmt_test"
    music_dir = drive_root / "music" / batch
    music_dir.mkdir(parents=True, exist_ok=True)
    # Short normal-looking filename with punctuation that audio-separator strips
    (music_dir / "Rock'n'Roll! & Roll.wav").write_bytes(b"RIFF" + b"\x01" * 2048)

    def _write_cfg(fmt: str, overwrite: bool) -> None:
        cfg_json_path.write_text(
            json.dumps(
                {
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
                        "output_format": fmt,
                    },
                    "batch_name": batch,
                    "overwrite": overwrite,
                    "stages": [1, 2, 3],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    # 1. Run with MP3 -> unconditional short symlink used across all 3 stages
    _write_cfg("MP3", overwrite=False)
    ns["main"]()
    out1 = capsys.readouterr().out
    parsed1 = json.loads(out1.split("___JSON_START___")[1].split("___JSON_END___")[0])
    assert parsed1["ok"] is True
    assert all(name == f"in_s{idx}_1.wav" or name == f"in_s{idx}_1.mp3" for idx, (_m, name) in enumerate(sep_calls, 1))
    assert len(list((drive_root / "De-reverb" / batch).glob("*.mp3"))) == 1

    # 2. Switch from MP3 -> WAV with overwrite=False -> MUST NOT skip Stage 1/2/3!
    sep_calls.clear()
    _write_cfg("WAV", overwrite=False)
    ns["main"]()
    out2 = capsys.readouterr().out
    parsed2 = json.loads(out2.split("___JSON_START___")[1].split("___JSON_END___")[0])
    assert parsed2["ok"] is True
    assert parsed2["summary"]["stage1"]["processed"] == 1
    assert parsed2["summary"]["stage1"]["skipped"] == 0
    assert parsed2["summary"]["stage3"]["processed"] >= 1
    assert len(list((drive_root / "De-reverb" / batch).glob("*.wav"))) >= 1

    # 3. Overwrite=True with FLAC cleans up previous .mp3 and .wav files in batch dir
    _write_cfg("FLAC", overwrite=True)
    ns["main"]()
    out3 = capsys.readouterr().out
    parsed3 = json.loads(out3.split("___JSON_START___")[1].split("___JSON_END___")[0])
    assert parsed3["ok"] is True
    derev_files = [p.name for p in (drive_root / "De-reverb" / batch).iterdir() if p.is_file()]
    assert all(name.endswith(".flac") for name in derev_files)
    assert not any(name.endswith((".mp3", ".wav")) for name in derev_files)


# ==============================================================================
# 9. [P2-3] Applio single male group run avoids overwriting/skipping female same-name
# ==============================================================================


def test_p2_3_applio_single_male_group_preserves_female_same_name_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    drive_ap = tmp_path / "DriveApplio"
    for rel in (
        "De-reverb/b_split/女声/song.wav",
        "De-reverb/b_split/男声/song.wav",
        "De-reverb/b_split/男声/unique_male.wav",
    ):
        p = drive_ap / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"DRY" * 512)

    pth_f = drive_ap / "ApplioBackup" / "f_model" / "f.pth"
    pth_m = drive_ap / "ApplioBackup" / "m_model" / "m.pth"
    for pth in (pth_f, pth_m):
        pth.parent.mkdir(parents=True, exist_ok=True)
        pth.write_bytes(b"PTH" * 512)

    ap_dir = tmp_path / "ApplioRoot"
    ap_dir.mkdir(parents=True, exist_ok=True)
    ap_cfg_path = tmp_path / "ap_cfg.json"

    core_stub = types.ModuleType("core")
    core_stub.run_infer_script = lambda *, output_path, pth_path, **_kw: Path(output_path).write_bytes(  # type: ignore[attr-defined]
        f"OUT_{Path(pth_path).stem}_".encode("utf-8") + b"\x00" * 1200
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
        exec(compile(patched_ap, "worker_ap_single.py", "exec"), ap_ns)

        # Pass 1: female only
        ap_cfg_path.write_text(
            json.dumps(
                {
                    "folders": {"drive_root": str(drive_ap), "dereverb_dir": "De-reverb", "output_dir": "推理后音频"},
                    "batch_name": "b_split",
                    "overwrite": False,
                    "append_model_name": False,
                    "groups": [{"group": "female", "enabled": True, "pth_path": str(pth_f)}],
                }
            ),
            encoding="utf-8",
        )
        ap_ns["main"]()
        capsys.readouterr()

        # Pass 2: male only (female disabled/omitted)
        ap_cfg_path.write_text(
            json.dumps(
                {
                    "folders": {"drive_root": str(drive_ap), "dereverb_dir": "De-reverb", "output_dir": "推理后音频"},
                    "batch_name": "b_split",
                    "overwrite": False,
                    "append_model_name": False,
                    "groups": [{"group": "male", "enabled": True, "pth_path": str(pth_m)}],
                }
            ),
            encoding="utf-8",
        )
        ap_ns["main"]()
        out_m = capsys.readouterr().out
        parsed_m = json.loads(out_m.split("___JSON_START___")[1].split("___JSON_END___")[0])
        assert parsed_m["results"][0]["done"] == 2
        assert parsed_m["results"][0]["skipped"] == 0
    finally:
        os.chdir(orig_cwd)

    out_dir = drive_ap / "推理后音频" / "b_split"
    assert (out_dir / "song_output.wav").read_bytes().startswith(b"OUT_f_")
    assert (out_dir / "song_男声_output.wav").read_bytes().startswith(b"OUT_m_")
    assert (out_dir / "unique_male_output.wav").read_bytes().startswith(b"OUT_m_")


# ==============================================================================
# 10. [P2-4] Preview cache true LRU & in_use refcount prevents TOCTOU eviction
# ==============================================================================


def test_p2_4_preview_cache_true_lru_and_in_use_prevents_eviction(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    gdrive: DriveManager = isolated_env["gdrive"]
    tmp_up: Path = isolated_env["tmp_up"]
    cfg = cfg_mod.load_config()

    async def fake_rclone(_cfg, extra_args, **_kw):
        dst = Path(extra_args[-1])
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"RIFF" + b"X" * 128)
        return 0, "", ""

    monkeypatch.setattr(gdrive, "_run_rclone", fake_rclone)

    async def scenario() -> None:
        paths: list[Path] = []
        base_ns = int(time.time() * 1_000_000_000) - 60_000_000_000
        for i in range(12):
            p = await gdrive.fetch_preview_audio(cfg, "output", "b_lru", f"t{i:02d}.wav")
            # Set deterministic increasing mtimes: t00 is oldest, t01 is second oldest
            ts_ns = base_ns + i * 1_000_000_000
            os.utime(p, ns=(ts_ns, ts_ns))
            paths.append(p)

        # Cache hit on t00 refreshes its mtime via os.utime -> t01 becomes the true LRU
        hit_p = await gdrive.fetch_preview_audio(cfg, "output", "b_lru", "t00.wav")
        assert hit_p == paths[0]
        assert hit_p.stat().st_mtime_ns > paths[1].stat().st_mtime_ns

        # Adding t12 evicts t01 (LRU), NOT t00
        p12 = await gdrive.fetch_preview_audio(cfg, "output", "b_lru", "t12.wav")
        assert paths[0].exists()
        assert not paths[1].exists()
        assert p12.exists()

        # Pin t02 (oldest remaining) as in_use -> adding t13 skips t02 and evicts t03 instead
        gdrive.acquire_preview_use(paths[2])
        p13 = await gdrive.fetch_preview_audio(cfg, "output", "b_lru", "t13.wav")
        assert paths[2].exists()
        assert not paths[3].exists()
        assert p13.exists()

        # After release, adding t14 evicts t02
        gdrive.release_preview_use(paths[2])
        assert gdrive._preview_in_use.get(paths[2], 0) == 0
        await gdrive.fetch_preview_audio(cfg, "output", "b_lru", "t14.wav")
        assert not paths[2].exists()

    asyncio.run(scenario())

    # HTTP FileResponse releases refcount after streaming & on disconnect error
    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        r = client.get(
            "/api/drive/preview-audio",
            params={"kind": "output", "batch_name": "b_lru", "rel_path": "t00.wav"},
        )
        assert r.status_code == 200
        assert sum(gdrive._preview_in_use.values()) == 0
        assert len(list((tmp_up / "preview_cache").iterdir())) <= gdrive._PREVIEW_CACHE_MAX_FILES


# ==============================================================================
# 11. [P2-5] list_applio_models avoids cross-model .index mismatch in same dir
# ==============================================================================


def test_p2_5_list_applio_models_no_cross_model_index_mismatch(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    gdrive: DriveManager = isolated_env["gdrive"]
    cfg = cfg_mod.load_config()

    async def fake_lsjson(_cfg, _subpath, **_kw):
        return [
            # Multi-model dir: alice has index, bob has NO index -> bob must NOT steal alice.index
            {"Path": "mixed/alice_200e.pth", "Name": "alice_200e.pth", "Size": 1024, "ModTime": "2026-01-01T00:00:00Z"},
            {"Path": "mixed/alice.index", "Name": "alice.index", "Size": 512, "ModTime": "2026-01-01T00:00:00Z"},
            {"Path": "mixed/bob_200e.pth", "Name": "bob_200e.pth", "Size": 1024, "ModTime": "2026-01-02T00:00:00Z"},
            # Multi-pack prefix mismatch in single-model dir -> must NOT fallback to charA's index
            {"Path": "single_pack/charB__m.pth", "Name": "charB__m.pth", "Size": 1024, "ModTime": "2026-01-01T00:00:00Z"},
            {"Path": "single_pack/charA__added.index", "Name": "charA__added.index", "Size": 512, "ModTime": "2026-01-01T00:00:00Z"},
            # Legitimate single-model dir -> fallback to added_*.index still works
            {"Path": "solo/voice_e300.pth", "Name": "voice_e300.pth", "Size": 1024, "ModTime": "2026-01-01T00:00:00Z"},
            {"Path": "solo/added_IVF256_v2.index", "Name": "added_IVF256_v2.index", "Size": 512, "ModTime": "2026-01-01T00:00:00Z"},
        ]

    monkeypatch.setattr(gdrive, "_lsjson", fake_lsjson)
    res = asyncio.run(gdrive.list_applio_models(cfg, force=True))
    by_name = {m["pth_path"].split("/")[-1]: m for m in res["models"]}

    assert by_name["alice_200e.pth"]["index_path"].endswith("mixed/alice.index")
    assert by_name["bob_200e.pth"]["index_path"] == ""
    assert by_name["charB__m.pth"]["index_path"] == ""
    assert by_name["voice_e300.pth"]["index_path"].endswith("solo/added_IVF256_v2.index")


# ==============================================================================
# 12. [P2-6] session_name change preserves active session for emergency/idle/manual stop
# ==============================================================================


def test_p2_6_session_name_change_emergency_shutdown_and_stop_use_active_session(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]
    monkeypatch.setattr(colab, "is_installed", lambda: True)

    stopped_cmds: list[list[str]] = []

    async def fake_run_simple(_cfg, args, **_kw):
        if args[0] == "new":
            return 0, "started"
        if args == ["whoami"]:
            return 0, "Email: user@example.com\n"
        if args == ["sessions"]:
            return 0, "Session: orig-gpu-sess | Hardware: T4\n"
        if args[0] == "stop":
            stopped_cmds.append(list(args))
            return 0, "stopped"
        return 0, ""

    monkeypatch.setattr(colab, "_run_simple", fake_run_simple)

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        # 1. Start session with orig-gpu-sess
        cfg = cfg_mod.load_config()
        cfg.session_name = "orig-gpu-sess"
        cfg_mod.save_config(cfg)
        asyncio.run(colab.start_session(cfg))
        colab.drive_mounted = True
        assert colab.active_session_name == "orig-gpu-sess"
        assert reaper_mod.read_gpu_state()["session_name"] == "orig-gpu-sess"

        # 2. Change session_name via PUT /api/config -> 200, resets drive_mounted, keeps active session
        cfg_data = cfg_mod.load_config().model_dump()
        cfg_data["session_name"] = "renamed-sess"
        r_cfg = client.put("/api/config", json=cfg_data, headers=HDRS)
        assert r_cfg.status_code == 200
        assert colab.drive_mounted is False
        assert colab.active_session_name == "orig-gpu-sess"

        # Status probe still detects orig-gpu-sess as active
        st = asyncio.run(colab.get_account_status(cfg_mod.load_config(), force=True))
        assert st["session_active"] is True
        assert st["gpu_active"] is True
        assert colab.active_session_name == "orig-gpu-sess"

        # 3. _emergency_shutdown_sync spawns reaper for orig-gpu-sess (both via active_session_name and ledger fallback)
        spawned_sessions: list[str] = []
        monkeypatch.setattr(
            srv_mod,
            "spawn_detached_gpu_reaper",
            lambda s=None: spawned_sessions.append(s or "") or None,
        )
        srv_mod._shutdown_triggered = False
        srv_mod._emergency_shutdown_sync("test_active_attr")
        assert spawned_sessions[-1] == "orig-gpu-sess"

        # Even if active_session_name is None (e.g. crashed/cold state), ledger gpu_active=True uses orig-gpu-sess
        colab.active_session_name = None
        srv_mod._shutdown_triggered = False
        srv_mod._emergency_shutdown_sync("test_ledger_fallback")
        assert spawned_sessions[-1] == "orig-gpu-sess"
        colab.active_session_name = "orig-gpu-sess"

        # 4. Manual POST /api/session/stop stops orig-gpu-sess
        r_stop = client.post("/api/session/stop", headers=HDRS)
        assert r_stop.status_code == 200
        assert stopped_cmds[-1] == ["stop", "-s", "orig-gpu-sess"]
        assert colab.active_session_name is None
        assert colab.gpu_active is False

        # 5. Idle reaper also stops orig-gpu-sess when renamed in config
        cfg2 = cfg_mod.load_config()
        cfg2.session_name = "orig-gpu-sess"
        cfg2.idle_timeout_minutes = 1
        cfg_mod.save_config(cfg2)
        asyncio.run(colab.start_session(cfg2))
        cfg2.session_name = "renamed-sess-2"
        cfg_mod.save_config(cfg2)

        srv_mod._last_activity_ts = 0.0
        asyncio.run(srv_mod._idle_reaper_tick(now=99999.0))
        assert stopped_cmds[-1] == ["stop", "-s", "orig-gpu-sess"]
        assert colab.active_session_name is None
