from __future__ import annotations

import asyncio
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import colab_manager as cm_mod
from backend import config as cfg_mod
from backend import server as srv_mod
from backend.colab_manager import ColabManager
from backend.jobs import LogHub


class _FakeStdout:
    def __init__(self, payload: bytes) -> None:
        self._buf = payload
        self._pos = 0

    async def read(self, n: int = 8192) -> bytes:
        if self._pos >= len(self._buf):
            return b""
        chunk = self._buf[self._pos : self._pos + n]
        self._pos += len(chunk)
        return chunk


class _FakeProc:
    def __init__(self, output: str, rc: int = 1) -> None:
        self.pid = 43210
        self.returncode: int | None = rc
        self.stdout = _FakeStdout(output.encode("utf-8"))
        self.stdin = None

    async def wait(self) -> int:
        return self.returncode if self.returncode is not None else 0


@pytest.fixture
def isolated_colab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    dl_dir = tmp_path / "downloads"
    up_dir = tmp_path / "tmp_uploads"
    dl_dir.mkdir(parents=True, exist_ok=True)
    up_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(cfg_mod, "CONFIG_PATH", tmp_path / "config.json")
    monkeypatch.setattr(cfg_mod, "GPU_STATE_PATH", tmp_path / ".gpu_state.json")
    monkeypatch.setattr(cfg_mod, "GPU_REAPER_LOG_PATH", tmp_path / ".gpu_reaper.log")
    monkeypatch.setattr(cfg_mod, "DOWNLOADS_DIR", dl_dir)
    monkeypatch.setattr(srv_mod, "DOWNLOADS_DIR", dl_dir)
    monkeypatch.setattr(srv_mod, "UPLOAD_TMP_DIR", up_dir)
    hub = LogHub()
    colab = ColabManager(hub)
    monkeypatch.setattr(colab, "_resolve_colab_bin", lambda: "colab")
    cfg = cfg_mod.AppConfig(download_dir=str(dl_dir))
    return {"hub": hub, "colab": colab, "cfg": cfg}


def test_colab_build_env_sets_request_timeout_floor(
    isolated_colab: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    colab: ColabManager = isolated_colab["colab"]
    cfg: cfg_mod.AppConfig = isolated_colab["cfg"]

    monkeypatch.delenv("REQUEST_TIMEOUT", raising=False)
    assert colab._build_env(cfg)["REQUEST_TIMEOUT"] == "30"

    monkeypatch.setenv("REQUEST_TIMEOUT", "10")
    assert colab._build_env(cfg)["REQUEST_TIMEOUT"] == "30"

    monkeypatch.setenv("REQUEST_TIMEOUT", "invalid")
    assert colab._build_env(cfg)["REQUEST_TIMEOUT"] == "30"

    monkeypatch.setenv("REQUEST_TIMEOUT", "nan")
    assert colab._build_env(cfg)["REQUEST_TIMEOUT"] == "30"

    monkeypatch.setenv("REQUEST_TIMEOUT", "inf")
    assert colab._build_env(cfg)["REQUEST_TIMEOUT"] == "30"

    monkeypatch.setenv("REQUEST_TIMEOUT", "60")
    assert colab._build_env(cfg)["REQUEST_TIMEOUT"] == "60"

    # Float strings are normalized to integer strings because upstream uses int(os.getenv(...))
    monkeypatch.setenv("REQUEST_TIMEOUT", "60.5")
    assert colab._build_env(cfg)["REQUEST_TIMEOUT"] == "60"


def test_mount_drive_tls_handshake_timeout_no_false_cred_msg_and_clean_summary(
    isolated_colab: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    hub: LogHub = isolated_colab["hub"]
    colab: ColabManager = isolated_colab["colab"]
    cfg: cfg_mod.AppConfig = isolated_colab["cfg"]
    colab.gpu_active = True
    colab.active_session_name = cfg.session_name

    rich_timeout_out = "\n".join(
        [
            "[colab] Mounting Google Drive to '/content/drive' on ai-cover...",
            "┌───────────────────── Traceback (most recent call last) ─────────────────────┐",
            "│ C:\\Python\\Lib\\ssl.py:1075 in _create                                        │",
            "│   1075 │ raise ValueError('do_handshake_on_connect should not be specified') │",
            "│ > 1076 │ self.do_handshake()                                                │",
            "└─────────────────────────────────────────────────────────────────────────────┘",
            "TimeoutError: _ssl.c:1011: The handshake operation timed out",
            "The above exception was the direct cause of the following exception:",
            "┌───────────────────── Traceback (most recent call last) ─────────────────────┐",
            "│   742 │ raise ReadTimeout(e, request=request)                               │",
            "└─────────────────────────────────────────────────────────────────────────────┘",
            "ReadTimeout:",
            "HTTPSConnectionPool(host='8080-gpu-t4-s-abc.us-central1.p",
            "rod.r.colab.dev', port=443): Read timed out. (read timeout=10)",
        ]
    )

    calls = 0

    async def fake_spawn(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        return _FakeProc(rich_timeout_out, rc=1)

    async def fast_sleep(_sec: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    monkeypatch.setattr(asyncio, "sleep", fast_sleep)

    with pytest.raises(RuntimeError) as exc_info:
        asyncio.run(colab.mount_drive(cfg))

    assert calls == 2
    err_msg = str(exc_info.value)
    assert "Google Drive 挂载失败 (exit=1):" in err_msg
    assert "ReadTimeout" in err_msg
    assert "│" not in err_msg
    assert "colab.dev" in err_msg
    assert "代理分流规则" in err_msg

    logs = [e["message"] for e in hub.recent_logs(100)]
    assert not any("首次授权凭据已生效" in m for m in logs)
    assert any("网络或握手波动" in m for m in logs)
    assert not any(m.lstrip().startswith(cm_mod.RICH_BOX_PREFIXES) for m in logs)


def test_mount_drive_rich_box_fatal_token_ignored_and_retry_log_priorities(
    isolated_colab: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    hub: LogHub = isolated_colab["hub"]
    colab: ColabManager = isolated_colab["colab"]
    cfg: cfg_mod.AppConfig = isolated_colab["cfg"]
    colab.gpu_active = True
    colab.active_session_name = cfg.session_name

    # 1. Rich box line containing FATAL_HUNG_LINE_TOKENS must NOT kill proc or trigger transient retry
    kill_calls = 0

    async def spy_kill(_proc) -> None:
        nonlocal kill_calls
        kill_calls += 1

    monkeypatch.setattr(colab, "_kill_proc_tree_async", spy_kill)

    box_only_out = "\n".join(
        [
            "┌── Traceback ──┐",
            "│ 12 │ raise RuntimeError: Connection was lost │",
            "└──┘",
            "PermissionError: denied",
        ]
    )

    async def spawn_box_only(*_args, **_kwargs):
        return _FakeProc(box_only_out, rc=1)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn_box_only)
    with pytest.raises(RuntimeError, match="PermissionError: denied"):
        asyncio.run(colab.mount_drive(cfg))
    assert kill_calls == 0

    # 2. If Credentials propagated AND transient network error both occur, log network diagnosis
    attempts_net = [
        _FakeProc("Credentials propagated\nReadTimeout: timed out\n", rc=1),
        _FakeProc("Mounted at /content/drive\n", rc=0),
    ]

    async def spawn_net(*_args, **_kwargs):
        return attempts_net.pop(0)

    async def fast_sleep(_sec: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn_net)
    monkeypatch.setattr(asyncio, "sleep", fast_sleep)
    assert asyncio.run(colab.mount_drive(cfg)) == {"ok": True, "mounted": True}
    logs = [e["message"] for e in hub.recent_logs(100)]
    assert any("网络或握手波动" in m for m in logs)
    assert not any("首次授权凭据已生效" in m for m in logs)

    # 3. Standalone "mount failed" without Credentials propagated uses neutral mount-retry log
    hub2 = LogHub()
    colab2 = ColabManager(hub2)
    colab2.gpu_active = True
    colab2.active_session_name = cfg.session_name
    monkeypatch.setattr(colab2, "_resolve_colab_bin", lambda: "colab")
    attempts_mf = [
        _FakeProc("ValueError: mount failed\n", rc=0),
        _FakeProc("Mounted at /content/drive\n", rc=0),
    ]

    async def spawn_mf(*_args, **_kwargs):
        return attempts_mf.pop(0)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn_mf)
    assert asyncio.run(colab2.mount_drive(cfg)) == {"ok": True, "mounted": True}
    logs2 = [e["message"] for e in hub2.recent_logs(100)]
    assert any("Google Drive 挂载返回异常" in m for m in logs2)
    assert not any("首次授权凭据已生效" in m for m in logs2)


def test_mount_drive_real_auth_timeout_still_retries_with_cred_message(
    isolated_colab: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    hub: LogHub = isolated_colab["hub"]
    colab: ColabManager = isolated_colab["colab"]
    cfg: cfg_mod.AppConfig = isolated_colab["cfg"]
    colab.gpu_active = True
    colab.active_session_name = cfg.session_name

    attempts = [
        _FakeProc(
            "[colab] Mounting Google Drive to '/content/drive' on ai-cover...\n"
            "Credentials propagated\n"
            "ValueError: mount failed\n",
            rc=0,
        ),
        _FakeProc(
            "[colab] Mounting Google Drive to '/content/drive' on ai-cover...\n"
            "Mounted at /content/drive\n",
            rc=0,
        ),
    ]

    async def fake_spawn(*_args, **_kwargs):
        return attempts.pop(0)

    async def fast_sleep(_sec: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    monkeypatch.setattr(asyncio, "sleep", fast_sleep)

    res = asyncio.run(colab.mount_drive(cfg))
    assert res == {"ok": True, "mounted": True}
    assert colab.drive_mounted is True
    logs = [e["message"] for e in hub.recent_logs(100)]
    assert any("首次授权凭据已生效" in m for m in logs)


def test_mount_drive_auto_probe_reprompts_and_rejects_stale_prompt_id(
    isolated_colab: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    hub: LogHub = isolated_colab["hub"]
    colab: ColabManager = isolated_colab["colab"]
    cfg: cfg_mod.AppConfig = isolated_colab["cfg"]
    colab.gpu_active = True
    colab.active_session_name = cfg.session_name

    captured_prompts: list[dict[str, Any]] = []
    orig_set_pending = colab._set_pending_auth

    class _InteractiveStdin:
        def __init__(self, event: asyncio.Event) -> None:
            self.event = event
            self.written: list[bytes] = []

        def write(self, data: bytes) -> None:
            self.written.append(data)
            self.event.set()

        async def drain(self) -> None:
            return None

    class _InteractiveStdout:
        def __init__(self, before: bytes, after: bytes, stdin_event: asyncio.Event) -> None:
            self._parts = [before, after]
            self._idx = 0
            self._stdin_event = stdin_event

        async def read(self, _n: int = 8192) -> bytes:
            if self._idx == 0:
                self._idx = 1
                return self._parts[0]
            if self._idx == 1:
                await self._stdin_event.wait()
                self._idx = 2
                return self._parts[1]
            return b""

    class _InteractiveProc:
        def __init__(self, before: str, after: str, rc: int) -> None:
            self.pid = 54321
            self.returncode: int | None = None
            self._final_rc = rc
            ev = asyncio.Event()
            self.stdin = _InteractiveStdin(ev)
            self.stdout = _InteractiveStdout(before.encode("utf-8"), after.encode("utf-8"), ev)

        async def wait(self) -> int:
            self.returncode = self._final_rc
            return self._final_rc

    prompts_ready: list[asyncio.Event] = [asyncio.Event(), asyncio.Event()]
    attempt_idx = 0

    def notify_set_pending(payload: dict[str, Any] | None) -> None:
        if payload is not None:
            captured_prompts.append(dict(payload))
        orig_set_pending(payload)
        if payload is not None and attempt_idx <= len(prompts_ready):
            prompts_ready[attempt_idx - 1].set()

    monkeypatch.setattr(colab, "_set_pending_auth", notify_set_pending)

    procs = [
        _InteractiveProc(
            "[colab] Mounting Google Drive to '/content/drive' on ai-cover...\n"
            "Visit https://accounts.google.com/o/oauth2/auth?attempt=1\n",
            "[colab] Authorizing VM...\n[colab] Failed to propagate credentials (401)\n",
            rc=1,
        ),
        _InteractiveProc(
            "[colab] Mounting Google Drive to '/content/drive' on ai-cover...\n"
            "Visit https://accounts.google.com/o/oauth2/auth?attempt=2\n",
            "[colab] Authorizing VM...\n[colab] Credentials propagated. Resuming mount...\nMounted at /content/drive\n",
            rc=0,
        ),
    ]

    async def fake_spawn(*_args, **_kwargs):
        nonlocal attempt_idx
        proc = procs[attempt_idx]
        attempt_idx += 1
        return proc

    async def fast_sleep(_sec: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    monkeypatch.setattr(asyncio, "sleep", fast_sleep)

    async def _run() -> dict[str, Any]:
        mount_task = asyncio.create_task(colab.mount_drive(cfg, auto_probe_retries=3))
        await asyncio.wait_for(prompts_ready[0].wait(), timeout=3.0)
        pid1 = captured_prompts[0]["prompt_id"]
        res1 = await colab.submit_auth_input("", auto=True, prompt_id=pid1)
        assert res1["ok"] is True

        await asyncio.wait_for(prompts_ready[1].wait(), timeout=3.0)
        pid2 = captured_prompts[1]["prompt_id"]
        assert pid1 != pid2

        # Stale prompt_id from attempt 1 must be rejected without writing to attempt 2's stdin
        stale = await colab.submit_auth_input("", auto=True, prompt_id=pid1)
        assert stale["ok"] is False
        assert procs[1].stdin.written == []

        res2 = await colab.submit_auth_input("", auto=True, prompt_id=pid2)
        assert res2["ok"] is True

        return await asyncio.wait_for(mount_task, timeout=3.0)

    res = asyncio.run(_run())
    assert res == {"ok": True, "mounted": True}
    assert colab.drive_mounted is True
    assert len(captured_prompts) == 2
    assert captured_prompts[0]["auto_probe_remaining"] == 3
    assert captured_prompts[1]["auto_probe_remaining"] == 2
    assert "尚未检测到 Google Drive 授权生效" in captured_prompts[1]["message"]

    logs = [e["message"] for e in hub.recent_logs(100)]
    assert any("自动检测尚未发现 Google Drive 授权生效" in m for m in logs)
    assert any("Google Drive 挂载成功" in m for m in logs)


def test_submit_auth_input_rejects_prompt_id_when_cleared_but_allows_idless_oauth(
    isolated_colab: dict[str, Any],
) -> None:
    colab: ColabManager = isolated_colab["colab"]

    class _FakeStdin:
        def __init__(self) -> None:
            self.written: list[bytes] = []

        def write(self, data: bytes) -> None:
            self.written.append(data)

        async def drain(self) -> None:
            return None

    class _RunningProc:
        def __init__(self) -> None:
            self.returncode: int | None = None
            self.stdin = _FakeStdin()

    drive_proc = _RunningProc()
    oauth_proc = _RunningProc()

    async def _run() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        # 1. Delayed manual Drive confirmation after pending_auth cleared is rejected
        colab._auth_proc = drive_proc  # type: ignore[assignment]
        colab._mount_in_progress = True
        colab._set_pending_auth(None)
        delayed_manual = await colab.submit_auth_input("", auto=False, prompt_id="drive-1")

        # 2. Automatic Drive confirmation without a matching prompt_id is rejected
        colab._set_pending_auth(
            {"kind": "drive", "url": "https://accounts.google.com/o/oauth2/auth?x=2", "prompt_id": "drive-2", "message": "ok"}
        )
        missing_pid_auto = await colab.submit_auth_input("", auto=True, prompt_id="")

        # 3. ID-less manual OAuth submission against a separate live OAuth login process succeeds
        colab._auth_proc = oauth_proc  # type: ignore[assignment]
        colab._mount_in_progress = False
        colab._set_pending_auth(
            {"kind": "oauth", "url": "https://accounts.google.com/o/oauth2/auth?login=1", "message": "paste code"}
        )
        idless_oauth = await colab.submit_auth_input("4/0AcvDMr-oauth-code", auto=False, prompt_id="")
        return delayed_manual, missing_pid_auto, idless_oauth

    delayed_manual, missing_pid_auto, idless_oauth = asyncio.run(_run())
    assert delayed_manual["ok"] is False
    assert missing_pid_auto["ok"] is False
    assert drive_proc.stdin.written == []
    assert idless_oauth == {"ok": True}
    assert oauth_proc.stdin.written == [b"4/0AcvDMr-oauth-code\n"]


def test_submit_auth_input_blocks_idless_drive_manual_bypass(
    isolated_colab: dict[str, Any],
) -> None:
    colab: ColabManager = isolated_colab["colab"]

    class _FakeStdin:
        def __init__(self) -> None:
            self.written: list[bytes] = []

        def write(self, data: bytes) -> None:
            self.written.append(data)

        async def drain(self) -> None:
            return None

    class _RunningProc:
        def __init__(self) -> None:
            self.returncode: int | None = None
            self.stdin = _FakeStdin()

    drive_proc = _RunningProc()

    async def _run() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        colab._auth_proc = drive_proc  # type: ignore[assignment]
        colab._mount_in_progress = True

        # 1. Active Drive prompt with prompt_id: manual submit with empty prompt_id must be rejected
        colab._set_pending_auth(
            {"kind": "drive", "url": "https://accounts.google.com/o/oauth2/auth?x=9", "prompt_id": "drive-9", "message": "ok"}
        )
        active_idless = await colab.submit_auth_input("", auto=False, prompt_id="")

        # 2. Cleared pending_auth while mount still in progress: manual submit with empty prompt_id must be rejected
        colab._set_pending_auth(None)
        cleared_mounting_idless = await colab.submit_auth_input("", auto=False, prompt_id="")

        # 3. Cleared pending_auth and not mounting: manual submit with empty prompt_id must also be rejected
        colab._mount_in_progress = False
        cleared_idle_idless = await colab.submit_auth_input("", auto=False, prompt_id="")
        return active_idless, cleared_mounting_idless, cleared_idle_idless

    active_idless, cleared_mounting_idless, cleared_idle_idless = asyncio.run(_run())
    assert active_idless["ok"] is False
    assert "过期" in active_idless["message"]
    assert cleared_mounting_idless["ok"] is False
    assert "没有匹配" in cleared_mounting_idless["message"]
    assert cleared_idle_idless["ok"] is False
    assert "没有匹配" in cleared_idle_idless["message"]
    assert drive_proc.stdin.written == []


def test_auth_submit_api_forwards_auto_and_prompt_id_and_rejects_idle(
    isolated_colab: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    colab: ColabManager = isolated_colab["colab"]
    hub: LogHub = isolated_colab["hub"]
    monkeypatch.setattr(srv_mod, "colab", colab)
    monkeypatch.setattr(srv_mod, "hub", hub)

    recorded: list[dict[str, Any]] = []

    async def _run() -> tuple[httpx.Response, httpx.Response]:
        # ASGITransport avoids running app lifespan (preventing any side effects on repo dirs)
        transport = httpx.ASGITransport(app=srv_mod.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            # 1. Idle manager rejects auto probe
            r_idle = await client.post(
                "/api/auth/submit",
                headers={"X-Requested-With": "ai-cover-console"},
                json={"value": "", "auto": True, "prompt_id": "drive-99"},
            )

            # 2. Recording spy confirms value, auto, and prompt_id are forwarded
            async def spy_submit(value: str = "", *, auto: bool = False, prompt_id: str = "") -> dict[str, Any]:
                recorded.append({"value": value, "auto": auto, "prompt_id": prompt_id})
                return {"ok": True}

            monkeypatch.setattr(colab, "submit_auth_input", spy_submit)
            r_fwd = await client.post(
                "/api/auth/submit",
                headers={"X-Requested-With": "ai-cover-console"},
                json={"value": "", "auto": True, "prompt_id": "drive-99"},
            )
            return r_idle, r_fwd

    r_idle, r_fwd = asyncio.run(_run())
    assert r_idle.status_code == 200
    assert r_idle.json()["ok"] is False
    assert r_fwd.status_code == 200
    assert r_fwd.json() == {"ok": True}
    assert recorded == [{"value": "", "auto": True, "prompt_id": "drive-99"}]


def test_frontend_auth_modal_and_auto_return_guards() -> None:
    html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    css = (ROOT / "frontend" / "styles.css").read_text(encoding="utf-8")
    js_path = ROOT / "frontend" / "app.js"
    js = js_path.read_text(encoding="utf-8")

    for token in (
        'id="authModal"',
        'id="btnMinimizeAuth"',
        'id="authAutoBox"',
        'id="authAutoBoxQuick"',
        'id="btnPauseAutoAuthQuick"',
        'id="btnJobAuthResume"',
        'aria-label="Google 授权码"',
        "auth-banner-sticky",
    ):
        assert token in html
    assert "--shadow-md" not in css
    assert css.index(".modal-card.auth-modal-card") > css.index(".modal-card {")
    assert "calc(var(--topbar-h, 76px) + 8px)" in css
    for token in ("authWatch", "scheduleAutoDriveSubmit", "handleAuthReturnToPage", "handleAuthLeavePage", "visibilitychange", "submitAuthConfirmation"):
        assert token in js

    node_bin = shutil.which("node")
    if node_bin:
        proc = subprocess.run([node_bin, "--check", str(js_path)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"node --check failed: {proc.stderr}"

        # Execute real frontend/app.js auth modal + CLI-opened auto-return + departure cancel + focus/inert + stale submit/cancel races
        harness = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const src = fs.readFileSync(process.argv[1], "utf8");
const fetches = [];
const winListeners = {};
const docListeners = {};
const intervals = new Map();
let nextTimerId = 1;
let focusedEl = null;

const authBannerChildren = new Set(["btnExpandAuthModal", "authBannerLinkQuick", "btnSubmitAuthQuick", "btnCancelAuthQuick"]);
const authModalChildren = new Set(["authBannerLink", "authCodeInput", "btnSubmitAuth", "btnCancelAuth", "btnMinimizeAuth"]);

function makeEl(id = "") {
  const classes = new Set();
  const el = {
    id,
    innerHTML: "",
    textContent: "",
    value: "",
    href: "",
    title: "",
    disabled: false,
    checked: false,
    inert: false,
    isConnected: true,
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
    focus() { focusedEl = el; ctx.document.activeElement = el; },
    contains(child) {
      if (!child) return false;
      if (id === "authBanner") return authBannerChildren.has(child.id);
      if (id === "authModal") return authModalChildren.has(child.id);
      return false;
    },
    closest(sel) {
      if (sel === ".hidden") {
        if (classes.has("hidden")) return el;
        if (authBannerChildren.has(id) && getEl("authBanner").classList.contains("hidden")) return getEl("authBanner");
        if (authModalChildren.has(id) && getEl("authModal").classList.contains("hidden")) return getEl("authModal");
      }
      return null;
    },
    appendChild() {},
    remove() {},
    addEventListener() {},
    getBoundingClientRect() { return { height: 64 }; },
  };
  return el;
}
const els = new Map();
const getEl = (id) => {
  if (!els.has(id)) els.set(id, makeEl(id));
  return els.get(id);
};
const appShell = makeEl("appShell");
const topbar = makeEl("topbar");
const triggerBtn = getEl("btnStartSession");

let fetchResponder = async (url, opts) => ({ ok: true, status: 200, json: async () => ({ ok: true }) });

const ctx = {
  console,
  setTimeout: () => 1,
  clearTimeout() {},
  setInterval: (fn) => { const id = nextTimerId++; intervals.set(id, fn); return id; },
  clearInterval: (id) => { intervals.delete(id); },
  Date,
  Math,
  JSON,
  Promise,
  Headers,
  AbortController,
  encodeURIComponent,
  crypto: { randomUUID: () => "auth-tab-1" },
  window: {
    addEventListener(ev, fn) { (winListeners[ev] = winListeners[ev] || []).push(fn); },
    location: { reload() {} },
  },
  document: {
    hidden: false,
    activeElement: triggerBtn,
    body: makeEl("body"),
    hasFocus: () => true,
    getElementById: getEl,
    querySelector: (sel) => (sel === ".app-shell" ? appShell : sel === ".topbar" ? topbar : null),
    querySelectorAll: () => [],
    createElement: () => makeEl(),
    addEventListener(ev, fn) { (docListeners[ev] = docListeners[ev] || []).push(fn); },
    documentElement: { setAttribute() {}, getAttribute() { return "light"; }, style: { setProperty() {} } },
  },
  localStorage: { getItem: () => null, setItem() {} },
  EventSource: function () { return { onmessage: null, onerror: null }; },
  fetch: async (url, opts = {}) => {
    const rec = { url, body: opts.body ? JSON.parse(opts.body) : null };
    fetches.push(rec);
    return fetchResponder(url, opts, rec);
  },
};
vm.createContext(ctx);
const testableSrc = src.replace(/init\(\);\s*$/, "\nthis.__state = state;");
vm.runInContext(testableSrc, ctx);

(async () => {
  ctx.__state.status = { pending_auth: null };
  ctx.renderJobCard = () => {};
  ctx.updateGuideAndFocus = () => {};
  ctx.bindEvents();

  // Initialize hidden state like real DOM
  getEl("authModal").classList.add("hidden");
  getEl("authBanner").classList.add("hidden");
  triggerBtn.focus();

  const prompt1 = {
    kind: "drive",
    url: "https://accounts.google.com/o/oauth2/auth?x=1",
    prompt_id: "drive-7",
    auto_probe_remaining: 3,
    message: "Please approve",
  };
  // 1. Opening auth modal hides an open settings modal, sets inert, moves focus, and arms openedAt
  getEl("settingsModal").classList.remove("hidden");
  ctx.__state.status.pending_auth = prompt1;
  ctx.renderAuthBanner(prompt1);

  assert.strictEqual(getEl("settingsModal").classList.contains("hidden"), true, "Settings modal must be hidden when auth modal opens");
  assert.strictEqual(getEl("authModal").classList.contains("hidden"), false);
  assert.strictEqual(getEl("authBanner").classList.contains("hidden"), true);
  assert.strictEqual(appShell.inert, true);
  assert.strictEqual(focusedEl, getEl("authBannerLink"));
  assert.ok(ctx.__state.authWatch.openedAt > 0, "Expected first drive prompt to arm openedAt for CLI-opened browser tab");

  // 2. Minimize to sticky banner restores background interactivity and focuses expand button
  ctx.__state.authWatch.minimized = true;
  ctx.renderAuthBanner(prompt1);
  assert.strictEqual(getEl("authModal").classList.contains("hidden"), true);
  assert.strictEqual(getEl("authBanner").classList.contains("hidden"), false);
  assert.strictEqual(appShell.inert, false);
  assert.strictEqual(focusedEl, getEl("btnExpandAuthModal"));

  // 3. CLI-opened tab flow (without clicking link #1): leave -> return starts countdown -> leaving again clears countdown
  ctx.__state.authWatch.openedAt -= 2500;
  ctx.handleAuthLeavePage();
  ctx.handleAuthReturnToPage();
  assert.strictEqual(getEl("authAutoBoxQuick").classList.contains("hidden"), false);
  assert.strictEqual(getEl("authAutoActionsQuick").classList.contains("hidden"), false);
  assert.strictEqual(intervals.size, 1);

  // User leaves again mid-countdown: timer must be cleared so no premature submission occurs
  ctx.handleAuthLeavePage();
  assert.strictEqual(intervals.size, 0);
  assert.strictEqual(ctx.__state.authWatch.countdownTimer, null);

  // Return again restarts countdown and completes auto-submit
  ctx.handleAuthReturnToPage();
  assert.strictEqual(intervals.size, 1);
  const tickFn = [...intervals.values()][0];
  tickFn();
  tickFn();
  await new Promise((r) => setImmediate(r));
  assert.strictEqual(fetches.length, 1);
  assert.strictEqual(fetches[0].url, "/api/auth/submit");
  assert.deepStrictEqual(fetches[0].body, { value: "", auto: true, prompt_id: "drive-7" });

  // 4. Stale submit rejection from prompt A must NOT clear submitting flag of prompt B
  let rejectA;
  let resolveB;
  let submitCall = 0;
  fetchResponder = (url) => {
    if (url === "/api/auth/submit") {
      submitCall += 1;
      if (submitCall === 1) return new Promise((_, rej) => { rejectA = rej; });
      return new Promise((res) => { resolveB = res; });
    }
    return Promise.resolve({ ok: true, status: 200, json: async () => ({ ok: true }) });
  };
  const promptA = { kind: "drive", url: "https://accounts.google.com/a", prompt_id: "drive-10", auto_probe_remaining: 3 };
  const promptB = { kind: "drive", url: "https://accounts.google.com/b", prompt_id: "drive-11", auto_probe_remaining: 2 };
  ctx.__state.status.pending_auth = promptA;
  ctx.renderAuthBanner(promptA);
  const subA = ctx.submitAuthConfirmation(false);
  ctx.__state.status.pending_auth = promptB;
  ctx.renderAuthBanner(promptB);
  const subB = ctx.submitAuthConfirmation(false);
  assert.strictEqual(ctx.__state.authWatch.submitting, true);
  rejectA(new Error("old network error"));
  await subA;
  assert.strictEqual(ctx.__state.authWatch.submitting, true, "Stale rejection from A must not clear B's submitting state");
  resolveB({ ok: true, status: 200, json: async () => ({ ok: true }) });
  await subB;

  // 5. Cancel response for prompt B must NOT wipe prompt C that arrives while cancel is in flight (including when state.status is null)
  let resolveCancel;
  fetchResponder = (url) => {
    if (url === "/api/auth/cancel") {
      return new Promise((res) => { resolveCancel = res; });
    }
    return Promise.resolve({ ok: true, status: 200, json: async () => ({ ok: true }) });
  };
  ctx.__state.status = null; // test banner-only path too
  ctx.renderAuthBanner(promptB);
  const cancelPromise = getEl("btnCancelAuth").onclick();
  const promptC = { kind: "drive", url: "https://accounts.google.com/c", prompt_id: "drive-12", auto_probe_remaining: 3 };
  ctx.renderAuthBanner(promptC);
  resolveCancel({ ok: true, status: 200, json: async () => ({ ok: true }) });
  await cancelPromise;
  assert.strictEqual(ctx.__state.authWatch.key, "drive-12", "Newer prompt C must survive stale cancel response");
  assert.strictEqual(getEl("authModal").classList.contains("hidden"), false);

  // 6. Cancel clears state.status.pending_auth even if a status poll replaced it with a new object for the same prompt
  let resolveCancelSame;
  fetchResponder = (url) => {
    if (url === "/api/auth/cancel") {
      return new Promise((res) => { resolveCancelSame = res; });
    }
    return Promise.resolve({ ok: true, status: 200, json: async () => ({ ok: true }) });
  };
  const promptCClone = { ...promptC };
  ctx.__state.status = { pending_auth: promptC };
  const cancelSamePromise = getEl("btnCancelAuth").onclick();
  // Simulate mid-cancel status refresh with a fresh JSON object for the same prompt
  ctx.__state.status = { pending_auth: promptCClone };
  ctx.renderAuthBanner(promptCClone);
  resolveCancelSame({ ok: true, status: 200, json: async () => ({ ok: true }) });
  await cancelSamePromise;
  assert.strictEqual(ctx.__state.status.pending_auth, null, "Same prompt_id/url must still be cleared after status refresh");
  assert.strictEqual(getEl("authModal").classList.contains("hidden"), true);
  assert.strictEqual(appShell.inert, false);
  assert.strictEqual(focusedEl, triggerBtn);

  // 7. Auth completing while minimized restores focus if activeElement was inside banner, but not if user is working elsewhere
  const promptD = { kind: "drive", url: "https://accounts.google.com/d", prompt_id: "drive-13", auto_probe_remaining: 3 };
  triggerBtn.focus();
  ctx.__state.status = { pending_auth: promptD };
  ctx.renderAuthBanner(promptD);
  ctx.__state.authWatch.minimized = true;
  ctx.renderAuthBanner(promptD);
  assert.strictEqual(focusedEl, getEl("btnExpandAuthModal"));
  ctx.renderAuthBanner(null);
  assert.strictEqual(focusedEl, triggerBtn, "Focus in disappearing minimized banner must be restored");

  const otherWorkBtn = getEl("btnOtherWork");
  ctx.__state.status = { pending_auth: promptD };
  ctx.renderAuthBanner(promptD);
  ctx.__state.authWatch.minimized = true;
  ctx.renderAuthBanner(promptD);
  otherWorkBtn.focus();
  ctx.renderAuthBanner(null);
  assert.strictEqual(focusedEl, otherWorkBtn, "Focus outside banner must not be stolen on completion");

  console.log("JS_AUTH_FLOW_OK");
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
        run = subprocess.run(
            [node_bin, "-e", harness, str(js_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert run.returncode == 0, f"Node auth flow test failed:\n{run.stdout}\n{run.stderr}"
        assert "JS_AUTH_FLOW_OK" in run.stdout


def test_frontend_step4_hf_quick_checkbox_and_dropdown_flow(tmp_path: Path) -> None:
    html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    css = (ROOT / "frontend" / "styles.css").read_text(encoding="utf-8")
    js_path = ROOT / "frontend" / "app.js"
    js = js_path.read_text(encoding="utf-8")

    for token in (
        'id="hfQuickCard"',
        'id="chkHfQuickDownload"',
        'id="hfQuickRepoSelect"',
        'id="hfQuickModelSelect"',
        'id="btnHfQuickImport"',
        'id="btnHfQuickRefresh"',
        'id="hfQuickRepoLabel"',
        'id="chkHfSaveRepo"',
        'id="cfgHfRepoList"',
        'id="cfgHfRepoNewName"',
        'id="cfgHfRepoNewUrl"',
        'id="btnAddCfgHfRepo"',
    ):
        assert token in html
    assert ".hf-quick-card" in css
    # Ensure responsive .auth-banner-sticky override comes AFTER base rule so it wins CSS cascade
    base_sticky_pos = css.find(".auth-banner-sticky {")
    media_sticky_pos = css.rfind(".auth-banner-sticky { top: calc(var(--topbar-h")
    assert base_sticky_pos != -1 and media_sticky_pos > base_sticky_pos
    assert "syncHfQuickUI" in js

    node_bin = shutil.which("node")
    if not node_bin:
        return

    proc = subprocess.run([node_bin, "--check", str(js_path)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"node --check failed: {proc.stderr}"

    harness = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const src = fs.readFileSync(process.argv[2], "utf8");
const fetches = [];

function removeIds(node) {
  if (!node) return;
  if (node.id && els.get(node.id) === node) els.delete(node.id);
  for (const c of node.children || []) removeIds(c);
}

function makeEl(id = "") {
  const classes = new Set();
  const listeners = {};
  let _id = id;
  let _innerHTML = "";
  const el = {
    get id() { return _id; },
    set id(v) {
      if (_id && els.get(_id) === el) els.delete(_id);
      _id = String(v || "");
      if (_id) els.set(_id, el);
    },
    get innerHTML() { return _innerHTML; },
    set innerHTML(v) {
      _innerHTML = String(v ?? "");
      if (!_innerHTML) {
        for (const c of el.children) removeIds(c);
        el.children = [];
      }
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
    type: "",
    placeholder: "",
    maxLength: 0,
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
    appendChild(child) {
      el.children.push(child);
      if (child && child.selected) el.value = child.value;
    },
    remove() {},
    focus() {},
    addEventListener(ev, fn) { (listeners[ev] = listeners[ev] || []).push(fn); },
    dispatch(ev) {
      for (const fn of listeners[ev] || []) fn({ target: el, preventDefault() {} });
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

const inspectResp = {
  repo_id: "demo/models",
  revision: "main",
  input_url: "https://huggingface.co/demo/models/tree/main",
  canonical_url: "https://huggingface.co/demo/models/tree/main",
  suggested_folder_name: "models",
  folders: ["singerA", "singerB"],
  recommended_pth: "singerA/voiceA.pth",
  recommended_index: "singerA/voiceA.index",
  recommended_files: ["singerA/voiceA.pth", "singerA/voiceA.index"],
  files: [
    { path: "singerA/voiceA.pth", name: "voiceA.pth", folder: "singerA", ext: ".pth", size_mb: 52.1, is_training_weight: false },
    { path: "singerA/voiceA.index", name: "voiceA.index", folder: "singerA", ext: ".index", size_mb: 12.0, is_training_weight: false },
    { path: "singerA/voiceA2.pth", name: "voiceA2.pth", folder: "singerA", ext: ".pth", size_mb: 50.0, is_training_weight: false },
    { path: "singerA/voiceA2.index", name: "voiceA2.index", folder: "singerA", ext: ".index", size_mb: 10.5, is_training_weight: false },
    { path: "singerB/voiceB.pth", name: "voiceB.pth", folder: "singerB", ext: ".pth", size_mb: 48.5, is_training_weight: false },
    { path: "singerB/voiceB.index", name: "voiceB.index", folder: "singerB", ext: ".index", size_mb: 11.4, is_training_weight: false },
  ],
};
const inspectRespB = {
  repo_id: "other/repoB",
  revision: "main",
  input_url: "https://huggingface.co/other/repoB/tree/main",
  canonical_url: "https://huggingface.co/other/repoB/tree/main",
  suggested_folder_name: "repoB",
  folders: [],
  recommended_pth: "alt.pth",
  recommended_index: "alt.index",
  recommended_files: ["alt.pth", "alt.index"],
  files: [
    { path: "alt.pth", name: "alt.pth", folder: "", ext: ".pth", size_mb: 40.0, is_training_weight: false },
    { path: "alt.index", name: "alt.index", folder: "", ext: ".index", size_mb: 8.0, is_training_weight: false },
  ],
};
const inspectRespC = {
  repo_id: "third/repoC",
  revision: "main",
  input_url: "https://huggingface.co/third/repoC/tree/main",
  canonical_url: "https://huggingface.co/third/repoC/tree/main",
  suggested_folder_name: "repoC",
  folders: [],
  recommended_pth: "c_voice.pth",
  recommended_index: "c_voice.index",
  recommended_files: ["c_voice.pth", "c_voice.index"],
  files: [
    { path: "c_voice.pth", name: "c_voice.pth", folder: "", ext: ".pth", size_mb: 35.0, is_training_weight: false },
    { path: "c_voice.index", name: "c_voice.index", folder: "", ext: ".index", size_mb: 7.0, is_training_weight: false },
  ],
};
let pendingInspectResolver = null;
let pendingImportResolver = null;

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
  crypto: { randomUUID: () => "hf-tab-1" },
  window: { addEventListener() {}, location: { reload() {} } },
  document: {
    hidden: false,
    activeElement: null,
    body: makeEl("body"),
    hasFocus: () => true,
    getElementById: getEl,
    querySelector: () => null,
    querySelectorAll: () => [],
    createElement: () => makeEl(),
    addEventListener() {},
    documentElement: { setAttribute() {}, getAttribute() { return "light"; }, style: { setProperty() {} } },
  },
  localStorage: { getItem: () => null, setItem() {} },
  EventSource: function () { return { onmessage: null, onerror: null }; },
  fetch: async (url, opts = {}) => {
    const body = opts.body ? JSON.parse(opts.body) : null;
    fetches.push({ url, method: opts.method || "GET", body });
    if (url === "/api/hf/inspect") {
      if (pendingInspectResolver) {
        const fn = pendingInspectResolver;
        pendingInspectResolver = null;
        return fn(body);
      }
      if (body && body.repo_url && body.repo_url.includes("other/repoB")) {
        return { ok: true, status: 200, json: async () => inspectRespB };
      }
      if (body && body.repo_url && body.repo_url.includes("third/repoC")) {
        return { ok: true, status: 200, json: async () => inspectRespC };
      }
      return { ok: true, status: 200, json: async () => inspectResp };
    }
    if (url === "/api/applio/import-hf") {
      if (pendingImportResolver) {
        const fn = pendingImportResolver;
        pendingImportResolver = null;
        return fn(body);
      }
      const curCfg = ctx.__state.config || {};
      const existingRepos = Array.isArray(curCfg.hf_model_repos)
        ? curCfg.hf_model_repos.map((x) => ({ ...x }))
        : (curCfg.hf_model_repo ? [{ name: "", url: curCfg.hf_model_repo }] : []);
      let defaultRepo = (curCfg.hf_model_repo || "").trim();
      let repoSaved = false;
      if (body && body.save_to_repos && body.repo_url) {
        const normIn = ctx.normalizeHfRepoIdentity(body.repo_url);
        const dup = existingRepos.some((it) => ctx.normalizeHfRepoIdentity(it.url) === normIn);
        if (!dup) {
          existingRepos.push({ name: "", url: body.repo_url });
          if (!defaultRepo) defaultRepo = body.repo_url;
          repoSaved = true;
        }
      }
      return {
        ok: true,
        status: 200,
        json: async () => ({
          ok: true,
          hf_model_repo: defaultRepo,
          hf_model_repos: existingRepos,
          repo_saved: repoSaved,
        }),
      };
    }
    if (url === "/api/config" && opts.method === "PUT") {
      return {
        ok: true,
        status: 200,
        json: async () => ({
          config: body,
          has_rclone_client_secret: false,
          reauth_required: false,
        }),
      };
    }
    return { ok: true, status: 200, json: async () => ({ ok: true }) };
  },
};
vm.createContext(ctx);
const testableSrc = src.replace(/init\(\);\s*$/, "\nthis.__state = state;");
vm.runInContext(testableSrc, ctx);

(async () => {
  ctx.__state.status = { logged_in: true, pending_auth: null };
  getEl("btnInspectHf").textContent = "解析仓库模型";
  getEl("hfQuickBody").classList.add("hidden");
  getEl("settingsModal").classList.add("hidden");
  getEl("chkHfExtractZip").checked = true;
  getEl("chkHfSaveRepo").checked = true;
  ctx.bindEvents();

  // 0. Checking quick checkbox BEFORE initial config loads triggers inspection once config arrives
  getEl("chkHfQuickDownload").checked = true;
  getEl("chkHfQuickDownload").dispatch("change");
  assert.strictEqual(fetches.length, 0);

  ctx.__state.config = {
    last_batch: "batch_init",
    hf_model_repo: "https://huggingface.co/demo/models/tree/main",
    uvr: { stage1_vocal_model: "", stage2_karaoke_model: "", stage3_dereverb_model: "", output_format: "WAV" },
    folders: { music_dir: "music", vocal_sep_dir: "v", deharmony_dir: "h", dereverb_dir: "Dry Vocals", output_dir: "o", applio_backup_dir: "ApplioBackup" },
  };
  ctx.syncConfigToUI(true);
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  // [P1-2] Dry listen path immediately reflects last_batch + configured dereverb_dir on initial sync
  assert.strictEqual(ctx.__state.activeBatch, "batch_init");
  assert.strictEqual(getEl("dryListenPath").textContent, "Dry Vocals/batch_init/");

  // [P1-2] outputsPathHint updates when output_dir changes even when outputs are already loaded
  ctx.__state.outputs = [{ filename: "a.wav" }, { filename: "b.wav" }];
  ctx.__state.config = {
    ...ctx.__state.config,
    folders: { ...ctx.__state.config.folders, output_dir: "CustomOut" },
  };
  ctx.syncConfigToUI(false);
  assert.strictEqual(getEl("outputsPathHint").textContent, "MyDrive/CustomOut/batch_init（共 2 首）");

  // Badge shows default HF repo from config and auto-inspected on initial config sync
  assert.strictEqual(getEl("hfQuickRepoLabel").textContent, "demo/models");
  assert.strictEqual(getEl("hfQuickBody").classList.contains("hidden"), false);
  assert.strictEqual(fetches.length, 1);
  assert.strictEqual(fetches[0].url, "/api/hf/inspect");
  assert.strictEqual(fetches[0].body.repo_url, "https://huggingface.co/demo/models/tree/main");
  assert.strictEqual(getEl("hfQuickModelSelect").value, "singerA/voiceA.pth");
  assert.strictEqual(getEl("btnHfQuickImport").disabled, false);

  // 1b. Same-folder non-recommended .pth (voiceA2.pth) pairs with its own stem index (voiceA2.index), NOT recommended voiceA.index
  getEl("hfQuickModelSelect").value = "singerA/voiceA2.pth";
  getEl("hfQuickModelSelect").dispatch("change");
  assert.deepStrictEqual(
    Array.from(ctx.__state.hfSelectedFiles).sort(),
    ["singerA/voiceA2.index", "singerA/voiceA2.pth"]
  );

  // 2. Selecting singerB/voiceB.pth auto-pairs singerB/voiceB.index and updates folder
  getEl("hfQuickModelSelect").value = "singerB/voiceB.pth";
  getEl("hfQuickModelSelect").dispatch("change");
  assert.strictEqual(getEl("hfTargetFolder").value, "singerB");
  assert.deepStrictEqual(
    Array.from(ctx.__state.hfSelectedFiles).sort(),
    ["singerB/voiceB.index", "singerB/voiceB.pth"]
  );

  // 3. Clicking quick download button triggers /api/applio/import-hf with paired files (and save_to_repos=false)
  await getEl("btnHfQuickImport").onclick();
  assert.strictEqual(fetches.length, 2);
  assert.strictEqual(fetches[1].url, "/api/applio/import-hf");
  assert.strictEqual(fetches[1].body.repo_url, "https://huggingface.co/demo/models/tree/main");
  assert.strictEqual(fetches[1].body.folder_name, "singerB");
  assert.strictEqual(fetches[1].body.save_to_repos, false);
  assert.deepStrictEqual(fetches[1].body.files.slice().sort(), ["singerB/voiceB.index", "singerB/voiceB.pth"]);

  // 4. Typing repo B into advanced field does NOT hijack quick card refresh; quick card stays bound to configured repo A
  getEl("hfRepoUrl").value = "https://huggingface.co/other/repoB/tree/main";
  getEl("hfRepoUrl").dispatch("input");
  assert.strictEqual(getEl("hfQuickRepoLabel").textContent, "demo/models");
  assert.strictEqual(getEl("btnHfQuickImport").disabled, true);
  // Advanced inspect loads B, quick download remains disabled until quick refresh loads A
  await getEl("btnInspectHf").onclick();
  assert.strictEqual(fetches[2].body.repo_url, "https://huggingface.co/other/repoB/tree/main");
  assert.strictEqual(getEl("btnHfQuickImport").disabled, true);
  assert.strictEqual(getEl("btnImportHf").disabled, false);
  // Quick refresh explicitly inspects configured default repo A (not B)
  await getEl("btnHfQuickRefresh").onclick();
  assert.strictEqual(fetches[3].body.repo_url, "https://huggingface.co/demo/models/tree/main");
  assert.strictEqual(getEl("btnHfQuickImport").disabled, false);

  // 5. Clearing default repo in Settings invalidates an in-flight inspection and restores button text (never stuck on "解析中...")
  let resolveStale;
  pendingInspectResolver = () => new Promise((res) => { resolveStale = res; });
  const inFlightA = ctx.inspectHfRepo("https://huggingface.co/demo/models/tree/main");
  assert.strictEqual(getEl("btnInspectHf").textContent, "解析中...");
  ctx.__state.config = { ...ctx.__state.config, hf_model_repo: "", hf_model_repos: [] };
  ctx.syncConfigToUI(false);
  assert.strictEqual(ctx.__state.hfInspectLoading, false);
  assert.strictEqual(getEl("btnInspectHf").textContent, "解析仓库模型");
  resolveStale({ ok: true, status: 200, json: async () => inspectResp });
  await inFlightA;
  assert.strictEqual(ctx.__state.hfInspect, null, "Stale inspection response must not repopulate after clearing default repo");
  assert.strictEqual(getEl("btnInspectHf").textContent, "解析仓库模型");

  // 6. Unchecking hides quick body cleanly
  getEl("chkHfQuickDownload").checked = false;
  getEl("chkHfQuickDownload").dispatch("change");
  assert.strictEqual(getEl("hfQuickBody").classList.contains("hidden"), true);

  // 7. [P2-2] normalizeHfRepoIdentity & hfInspectMatchesDefaultRepo handle mirror/shorthand/trailing-slash & reject non-default branch
  ctx.__state.hfInspect = inspectResp;
  ctx.__state.config = { ...ctx.__state.config, hf_model_repo: "https://hf-mirror.com/demo/models/" };
  assert.strictEqual(ctx.hfInspectMatchesDefaultRepo(), true);
  ctx.__state.config = { ...ctx.__state.config, hf_model_repo: "demo/models" };
  assert.strictEqual(ctx.hfInspectMatchesDefaultRepo(), true);
  ctx.__state.config = { ...ctx.__state.config, hf_model_repo: "https://huggingface.co/demo/models/tree/dev" };
  assert.strictEqual(ctx.hfInspectMatchesDefaultRepo(), false);

  // 8. [P2-3] findMatchingHfIndex prefers word-boundary and shorter stem over substring prefix collision (voiceA2)
  const matchedBoundary = ctx.findMatchingHfIndex(
    { path: "s/voiceA.pth", name: "voiceA.pth", folder: "s", ext: ".pth" },
    [
      { path: "s/voiceA2.index", name: "voiceA2.index", folder: "s", ext: ".index" },
      { path: "s/added_IVF_voiceA_v2.index", name: "added_IVF_voiceA_v2.index", folder: "s", ext: ".index" },
    ],
    "",
    ""
  );
  assert.strictEqual(matchedBoundary.path, "s/added_IVF_voiceA_v2.index");
  const matchedShorter = ctx.findMatchingHfIndex(
    { path: "s/voiceA.pth", name: "voiceA.pth", folder: "s", ext: ".pth" },
    [
      { path: "s/added_IVF9999_voiceA_extra_long.index", name: "added_IVF9999_voiceA_extra_long.index", folder: "s", ext: ".index" },
      { path: "s/voiceA_v2.index", name: "voiceA_v2.index", folder: "s", ext: ".index" },
    ],
    "",
    ""
  );
  assert.strictEqual(matchedShorter.path, "s/voiceA_v2.index");

  // 9. [P1-1] & [P1-4] Quick refresh preserves advanced custom URL, shows true target while loading, and resists advanced input interruption
  ctx.__state.config = {
    ...ctx.__state.config,
    hf_model_repo: "https://huggingface.co/demo/models/tree/main",
    hf_model_repos: [{ name: "", url: "https://huggingface.co/demo/models/tree/main" }],
  };
  ctx.__state.selectedHfQuickRepo = "https://huggingface.co/demo/models/tree/main";
  ctx.__state.lastConfigHfRepo = "https://huggingface.co/demo/models/tree/main";
  ctx.__state.hfInspect = null;
  getEl("chkHfQuickDownload").checked = true;
  getEl("hfRepoUrl").value = "https://huggingface.co/custom/userRepo/tree/main";

  let resolveQuick;
  pendingInspectResolver = () => new Promise((res) => { resolveQuick = res; });
  const quickReq = getEl("btnHfQuickRefresh").onclick();
  assert.strictEqual(getEl("hfRepoUrl").value, "https://huggingface.co/custom/userRepo/tree/main");
  assert.ok(getEl("hfQuickStatus").textContent.includes("demo/models"));
  // Editing advanced input while quick inspect is in-flight must NOT cancel quick inspect
  getEl("hfRepoUrl").value = "https://huggingface.co/other/repoB/tree/main";
  getEl("hfRepoUrl").dispatch("input");
  assert.strictEqual(ctx.__state.hfInspectLoading, true);
  resolveQuick({ ok: true, status: 200, json: async () => inspectResp });
  await quickReq;
  assert.strictEqual(ctx.__state.hfInspect && ctx.__state.hfInspect.repo_id, "demo/models");
  assert.strictEqual(getEl("hfRepoUrl").value, "https://huggingface.co/other/repoB/tree/main");

  // Advanced inspect displays actual target repoB in status while loading; importing with chkHfSaveRepo=true appends repoB to list WITHOUT overwriting default demo/models
  let resolveAdv;
  pendingInspectResolver = () => new Promise((res) => { resolveAdv = res; });
  const advReq = getEl("btnInspectHf").onclick();
  assert.ok(getEl("hfQuickStatus").textContent.includes("other/repoB"));
  resolveAdv({ ok: true, status: 200, json: async () => inspectRespB });
  await advReq;
  assert.strictEqual(getEl("btnHfQuickImport").disabled, true);
  assert.strictEqual(getEl("hfRepoSavedBadge").classList.contains("hidden"), true);
  const fetchCountBeforeImportB = fetches.length;
  await getEl("btnImportHf").onclick();
  assert.strictEqual(fetches[fetchCountBeforeImportB].url, "/api/applio/import-hf");
  assert.strictEqual(fetches[fetchCountBeforeImportB].body.save_to_repos, true);
  assert.strictEqual(ctx.__state.config.hf_model_repo, "https://huggingface.co/demo/models/tree/main");
  assert.strictEqual(ctx.__state.config.hf_model_repos.length, 2);
  assert.strictEqual(getEl("hfQuickRepoLabel").textContent, "demo/models");
  assert.strictEqual(getEl("hfQuickRepoSelect").children.length, 2);
  assert.strictEqual(getEl("hfRepoSavedBadge").classList.contains("hidden"), false);

  // 10. [P2-1] Subpath / single-file links under default repo must NOT falsely match default repo, and hf-mirror short name works
  assert.strictEqual(ctx.formatHfRepoShort("https://hf-mirror.com/demo/models/tree/main"), "demo/models");
  ctx.__state.config = { ...ctx.__state.config, hf_model_repo: "https://huggingface.co/demo/models/tree/main" };
  ctx.__state.hfInspect = {
    ...inspectResp,
    input_url: "https://huggingface.co/demo/models/tree/main/singerB",
    canonical_url: "https://huggingface.co/demo/models/tree/main",
  };
  assert.strictEqual(ctx.hfInspectMatchesDefaultRepo(), false);
  ctx.__state.hfInspect = {
    ...inspectResp,
    input_url: "https://huggingface.co/demo/models/blob/main/singerB/voiceB.pth",
    canonical_url: "https://huggingface.co/demo/models/tree/main",
  };
  assert.strictEqual(ctx.hfInspectMatchesDefaultRepo(), false);
  ctx.__state.hfInspect = {
    ...inspectResp,
    input_url: "https://huggingface.co/models/demo/models?tab=readme#top",
    canonical_url: "https://huggingface.co/demo/models/tree/main",
  };
  assert.strictEqual(ctx.hfInspectMatchesDefaultRepo(), true);
  // Non-default branch with subpath normalized across mirror/trailing-slash must still match even though canonical_url omits subpath
  ctx.__state.config = { ...ctx.__state.config, hf_model_repo: "https://hf-mirror.com/demo/models/tree/v2/singerA/" };
  ctx.__state.hfInspect = {
    ...inspectResp,
    input_url: "https://huggingface.co/demo/models/tree/v2/singerA",
    canonical_url: "https://huggingface.co/demo/models/tree/v2",
  };
  assert.strictEqual(ctx.hfInspectMatchesDefaultRepo(), true);
  ctx.__state.config = { ...ctx.__state.config, hf_model_repo: "https://huggingface.co/demo/models/tree/main" };

  // 11. [P2-2] Editing #hfRepoUrl while advanced panel inspects default repo URL must cancel in-flight request
  getEl("hfRepoUrl").value = "https://huggingface.co/demo/models/tree/main";
  let resolveAdvDefault;
  pendingInspectResolver = () => new Promise((res) => { resolveAdvDefault = res; });
  const advDefaultReq = getEl("btnInspectHf").onclick();
  assert.strictEqual(ctx.__state.hfInspectLoading, true);
  assert.strictEqual(ctx.__state.hfInspectSource, "advanced");
  getEl("hfRepoUrl").value = "https://huggingface.co/other/edited/tree/main";
  getEl("hfRepoUrl").dispatch("input");
  assert.strictEqual(ctx.__state.hfInspectLoading, false);
  resolveAdvDefault({ ok: true, status: 200, json: async () => inspectResp });
  await advDefaultReq;

  // 12. [P2-4] refreshBatches(true) clearing missing last_batch also resets dryListenPath and outputsPathHint
  ctx.__state.activeBatch = "batch_missing";
  ctx.__state.outputs = [{ filename: "stale.wav" }];
  ctx.syncDriveFolderHints();
  assert.strictEqual(getEl("dryListenPath").textContent, "Dry Vocals/batch_missing/");
  assert.strictEqual(getEl("outputsPathHint").textContent, "MyDrive/CustomOut/batch_missing（共 1 首）");
  await ctx.refreshBatches(true);
  assert.strictEqual(ctx.__state.activeBatch, "");
  assert.strictEqual(getEl("dryListenPath").textContent, "Dry Vocals/<批次名>/");
  assert.strictEqual(getEl("outputsPathHint").textContent, "MyDrive/CustomOut/-");

  // 13. [P2-5] findMatchingHfIndex strips training epoch suffix (_200e_1000s) before stem matching
  const matchedEpoch = ctx.findMatchingHfIndex(
    { path: "voiceB_200e_1000s.pth", name: "voiceB_200e_1000s.pth", folder: "", ext: ".pth" },
    [
      { path: "added_IVF1024_Flat_nprobe_1_voiceA_v2.index", name: "added_IVF1024_Flat_nprobe_1_voiceA_v2.index", folder: "", ext: ".index" },
      { path: "added_IVF1024_Flat_nprobe_1_voiceB_v2.index", name: "added_IVF1024_Flat_nprobe_1_voiceB_v2.index", folder: "", ext: ".index" },
    ],
    "",
    ""
  );
  assert.strictEqual(matchedEpoch.path, "added_IVF1024_Flat_nprobe_1_voiceB_v2.index");
  const matchedCleanOverReverse = ctx.findMatchingHfIndex(
    { path: "singerB_40k_200e_1000s.pth", name: "singerB_40k_200e_1000s.pth", folder: "", ext: ".pth" },
    [
      { path: "40k.index", name: "40k.index", folder: "", ext: ".index" },
      { path: "added_IVF256_singerB_40k.index", name: "added_IVF256_singerB_40k.index", folder: "", ext: ".index" },
    ],
    "",
    ""
  );
  assert.strictEqual(matchedCleanOverReverse.path, "added_IVF256_singerB_40k.index");

  // 14. Step 4 quick repo dropdown switching hits cache, cancels stale in-flight requests, and #btnHfQuickRefresh bypasses cache
  ctx.__state.config = {
    ...ctx.__state.config,
    hf_model_repo: "https://huggingface.co/demo/models/tree/main",
    hf_model_repos: [
      { name: "默认歌手", url: "https://huggingface.co/demo/models/tree/main" },
      { name: "歌手B", url: "https://huggingface.co/other/repoB/tree/main" },
      { name: "歌手C", url: "https://huggingface.co/third/repoC/tree/main" },
    ],
  };
  ctx.syncConfigToUI(false);
  getEl("chkHfQuickDownload").checked = true;
  const fetchesBeforeSwitch = fetches.length;
  // Switch to cached other/repoB -> 0 network fetches!
  getEl("hfQuickRepoSelect").value = "https://huggingface.co/other/repoB/tree/main";
  getEl("hfQuickRepoSelect").dispatch("change");
  assert.strictEqual(fetches.length, fetchesBeforeSwitch);
  assert.strictEqual(getEl("hfQuickRepoLabel").textContent, "歌手B · other/repoB");
  assert.strictEqual(getEl("hfQuickModelSelect").value, "alt.pth");
  assert.strictEqual(getEl("btnHfQuickImport").disabled, false);

  // Switch to uncached third/repoC (starts async inspect), then immediately switch back to cached other/repoB -> cancels repoC
  let resolveRepoC;
  pendingInspectResolver = () => new Promise((res) => { resolveRepoC = res; });
  getEl("hfQuickRepoSelect").value = "https://huggingface.co/third/repoC/tree/main";
  getEl("hfQuickRepoSelect").dispatch("change");
  assert.strictEqual(ctx.__state.hfInspectLoading, true);
  assert.strictEqual(fetches.length, fetchesBeforeSwitch + 1);
  // Switching back to cached repoB resolves synchronously from cache and bumps seq to invalidate repoC
  getEl("hfQuickRepoSelect").value = "https://huggingface.co/other/repoB/tree/main";
  getEl("hfQuickRepoSelect").dispatch("change");
  assert.strictEqual(ctx.__state.hfInspectLoading, false);
  assert.strictEqual(ctx.__state.hfInspect.repo_id, "other/repoB");
  resolveRepoC({ ok: true, status: 200, json: async () => inspectRespC });
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  assert.strictEqual(ctx.__state.hfInspect.repo_id, "other/repoB");
  assert.strictEqual(fetches.length, fetchesBeforeSwitch + 1);

  // Explicit #btnHfQuickRefresh passes force=true and fetches fresh data despite cache
  await getEl("btnHfQuickRefresh").onclick();
  assert.strictEqual(fetches.length, fetchesBeforeSwitch + 2);
  assert.strictEqual(fetches[fetches.length - 1].url, "/api/hf/inspect");
  assert.strictEqual(fetches[fetches.length - 1].body.repo_url, "https://huggingface.co/other/repoB/tree/main");

  // 15. Settings Modal draft flow: subpath entries allowed, duplicates blocked, cancel discards, save commits pending input & handles deleting active quick repo
  getEl("btnOpenSettings").onclick();
  assert.strictEqual(getEl("settingsModal").classList.contains("hidden"), false);
  assert.strictEqual(ctx.__state.settingsHfReposDraft.length, 3);

  // Add subpath singerA
  getEl("cfgHfRepoNewName").value = "子目录A";
  getEl("cfgHfRepoNewUrl").value = "https://huggingface.co/demo/models/tree/main/singerA";
  getEl("btnAddCfgHfRepo").onclick();
  assert.strictEqual(ctx.__state.settingsHfReposDraft.length, 4);

  // Duplicate mirror URL must be rejected in draft
  getEl("cfgHfRepoNewUrl").value = "https://hf-mirror.com/demo/models/tree/main/singerA/";
  getEl("btnAddCfgHfRepo").onclick();
  assert.strictEqual(ctx.__state.settingsHfReposDraft.length, 4);

  // Cancel discards draft changes
  getEl("btnCancelSettings").onclick();
  assert.strictEqual(getEl("settingsModal").classList.contains("hidden"), true);
  assert.strictEqual(ctx.__state.config.hf_model_repos.length, 3);

  // Re-open, add singerA + leave singerB pending in input, save auto-adds singerB and sets new default
  getEl("btnOpenSettings").onclick();
  getEl("cfgHfRepoNewName").value = "子目录A";
  getEl("cfgHfRepoNewUrl").value = "https://huggingface.co/demo/models/tree/main/singerA";
  getEl("btnAddCfgHfRepo").onclick();
  ctx.__state.settingsHfDefaultUrl = "https://huggingface.co/demo/models/tree/main/singerA";
  getEl("cfgHfRepoNewName").value = "子目录B";
  getEl("cfgHfRepoNewUrl").value = "https://huggingface.co/demo/models/tree/main/singerB";
  await getEl("btnSaveSettings").onclick();
  const putCall = fetches.filter((f) => f.url === "/api/config" && f.method === "PUT").pop();
  assert.ok(putCall);
  assert.strictEqual(putCall.url, "/api/config");
  assert.strictEqual(putCall.method, "PUT");
  assert.strictEqual(putCall.body.hf_model_repos.length, 5);
  assert.strictEqual(putCall.body.hf_model_repo, "https://huggingface.co/demo/models/tree/main/singerA");
  assert.strictEqual(ctx.__state.config.hf_model_repos.length, 5);

  // Switch quick dropdown to singerB, then delete singerB in Settings -> quick selection falls back to default (singerA)
  getEl("hfQuickRepoSelect").value = "https://huggingface.co/demo/models/tree/main/singerB";
  getEl("hfQuickRepoSelect").dispatch("change");
  assert.strictEqual(ctx.getSelectedHfQuickRepo(), "https://huggingface.co/demo/models/tree/main/singerB");
  getEl("btnOpenSettings").onclick();
  ctx.__state.settingsHfReposDraft = ctx.__state.settingsHfReposDraft.filter((it) => !it.url.endsWith("/singerB"));
  await getEl("btnSaveSettings").onclick();
  assert.strictEqual(ctx.getSelectedHfQuickRepo(), "https://huggingface.co/demo/models/tree/main/singerA");
  assert.strictEqual(getEl("hfQuickRepoLabel").textContent, "子目录A · demo/models/singerA");

  // 16. Frontend normalizeHfRepoIdentity decodes percent-encoding, preserves branch/subpath case, and keeps lowercase main/master root collapse
  assert.strictEqual(
    ctx.normalizeHfRepoIdentity("https://huggingface.co/Owner/Repo/tree/main/singer%41"),
    "owner/repo/tree/main/singerA"
  );
  assert.strictEqual(
    ctx.normalizeHfRepoIdentity("https://hf-mirror.com/owner/repo/tree/main/%E6%AD%8C%E6%89%8BA"),
    "owner/repo/tree/main/歌手A"
  );
  assert.notStrictEqual(
    ctx.normalizeHfRepoIdentity("owner/repo/tree/main/SingerA"),
    ctx.normalizeHfRepoIdentity("owner/repo/tree/main/singera")
  );
  assert.strictEqual(
    ctx.normalizeHfRepoIdentity("owner/repo/tree/Release-V2/SubDir"),
    "owner/repo/tree/Release-V2/SubDir"
  );
  assert.strictEqual(
    ctx.normalizeHfRepoIdentity("https://huggingface.co/owner/repo/tree/master"),
    "owner/repo"
  );
  assert.strictEqual(
    ctx.normalizeHfRepoIdentity("https://huggingface.co/owner/repo/tree/Main"),
    "owner/repo/tree/Main"
  );
  assert.strictEqual(
    ctx.normalizeHfRepoIdentity("https://huggingface.co/owner/repo/tree/main/%E0%A4%A"),
    "owner/repo/tree/main/%E0%A4%A"
  );

  // 17. importHfModels snapshots state.hfInspect before await so mid-flight repo switches cannot poison cache for usedUrl
  ctx.__state.status = { logged_in: true, pending_auth: null };
  ctx.__state.hfInspectCache.clear();
  ctx.__state.hfInspect = inspectResp;
  ctx.__state.hfSelectedFiles = new Set(["singerA/voiceA.pth"]);
  getEl("hfTargetFolder").value = "singerA";
  let resolveSlowImport;
  pendingImportResolver = () => new Promise((res) => { resolveSlowImport = res; });
  const slowImportPromise = ctx.importHfModels(false);
  // Switch active inspect to repoB while import-hf is in flight
  ctx.__state.hfInspect = inspectRespB;
  resolveSlowImport({
    ok: true,
    status: 200,
    json: async () => ({
      ok: true,
      hf_model_repo: ctx.__state.config.hf_model_repo,
      hf_model_repos: ctx.__state.config.hf_model_repos,
      repo_saved: false,
    }),
  });
  await slowImportPromise;
  assert.strictEqual(ctx.__state.hfInspectCache.get("demo/models").repo_id, "demo/models");

  // 18. importHfModels while settingsModal is open preserves draft, top inputs, and active inline edit while appending repo_saved=true
  getEl("btnOpenSettings").onclick();
  assert.strictEqual(getEl("settingsModal").classList.contains("hidden"), false);
  getEl("cfgHfRepoNewName").value = "正在输入的名字";
  getEl("cfgHfRepoNewUrl").value = "https://huggingface.co/draft/pending";
  // Click "编辑" on row 0 (not default, or whichever row has 编辑 button)
  const findRowAction = (rowIdx, btnText) => {
    const row = getEl("cfgHfRepoList").children[rowIdx];
    const acts = row.children[1];
    return acts.children.find((b) => b.textContent === btnText);
  };
  findRowAction(0, "编辑").onclick();
  assert.strictEqual(ctx.__state.settingsHfEditIdx, 0);
  getEl("cfgHfEditName_0").value = "未保存的行内备注";

  ctx.__state.hfInspect = inspectRespC;
  ctx.__state.hfSelectedFiles = new Set(["c_voice.pth"]);
  getEl("hfTargetFolder").value = "repoC";
  getEl("chkHfSaveRepo").checked = true;
  await ctx.importHfModels(false);
  assert.strictEqual(getEl("settingsModal").classList.contains("hidden"), false);
  assert.strictEqual(getEl("cfgHfRepoNewName").value, "正在输入的名字");
  assert.strictEqual(getEl("cfgHfRepoNewUrl").value, "https://huggingface.co/draft/pending");
  assert.strictEqual(ctx.__state.settingsHfEditIdx, 0);
  assert.strictEqual(getEl("cfgHfEditName_0").value, "未保存的行内备注");
  assert.ok(ctx.__state.settingsHfReposDraft.some((it) => it.url === "https://huggingface.co/third/repoC/tree/main"));

  // 19. Inline edit commits before list ops / addHfRepoToDraft; invalid edit blocks op and preserves input; cancel discards
  getEl("cfgHfEditUrl_0").value = "invalid url without slash";
  const countDuringBadEdit = ctx.__state.settingsHfReposDraft.length;
  const defDuringBadEdit = ctx.__state.settingsHfDefaultUrl;
  findRowAction(1, "编辑").onclick();
  assert.strictEqual(ctx.__state.settingsHfEditIdx, 0);
  assert.strictEqual(getEl("cfgHfEditUrl_0").value, "invalid url without slash");
  findRowAction(1, "↑").onclick();
  assert.strictEqual(ctx.__state.settingsHfEditIdx, 0);
  findRowAction(1, "删除").onclick();
  assert.strictEqual(ctx.__state.settingsHfReposDraft.length, countDuringBadEdit);
  assert.strictEqual(ctx.__state.settingsHfEditIdx, 0);
  const nonDefIdx = ctx.__state.settingsHfReposDraft.findIndex(
    (it, i) => i > 0 && it.url !== ctx.__state.settingsHfDefaultUrl
  );
  assert.ok(nonDefIdx > 0);
  findRowAction(nonDefIdx, "设为默认").onclick();
  assert.strictEqual(ctx.__state.settingsHfDefaultUrl, defDuringBadEdit);
  assert.strictEqual(ctx.__state.settingsHfEditIdx, 0);
  getEl("btnAddCfgHfRepo").onclick();
  assert.strictEqual(ctx.__state.settingsHfReposDraft.length, countDuringBadEdit);
  assert.strictEqual(ctx.__state.settingsHfEditIdx, 0);

  // Cancel discards invalid edit
  const cancelEditBtn = getEl("cfgHfRepoList").children[0].children[0].children[1].children.find(
    (b) => b.textContent === "取消"
  );
  cancelEditBtn.onclick();
  assert.strictEqual(ctx.__state.settingsHfEditIdx, -1);

  // Valid inline edit on row 0 is committed automatically before moving row 1 up
  findRowAction(0, "编辑").onclick();
  getEl("cfgHfEditName_0").value = "已提交编辑";
  const row1OrigUrl = ctx.__state.settingsHfReposDraft[1].url;
  findRowAction(1, "↑").onclick();
  assert.strictEqual(ctx.__state.settingsHfEditIdx, -1);
  assert.strictEqual(ctx.__state.settingsHfReposDraft[0].url, row1OrigUrl);
  assert.strictEqual(ctx.__state.settingsHfReposDraft[1].name, "已提交编辑");

  console.log("JS_HF_QUICK_FLOW_OK");
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    harness_path = tmp_path / "hf_quick_flow_harness.js"
    harness_path.write_text(harness, encoding="utf-8")
    run = subprocess.run([node_bin, str(harness_path), str(js_path)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"Node HF quick flow test failed:\n{run.stdout}\n{run.stderr}"
    assert "JS_HF_QUICK_FLOW_OK" in run.stdout
