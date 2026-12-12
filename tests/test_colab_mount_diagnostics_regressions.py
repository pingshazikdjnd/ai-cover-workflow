from __future__ import annotations

import asyncio
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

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
    monkeypatch.setattr(cfg_mod, "CONFIG_PATH", tmp_path / "config.json")
    monkeypatch.setattr(cfg_mod, "GPU_STATE_PATH", tmp_path / ".gpu_state.json")
    monkeypatch.setattr(cfg_mod, "GPU_REAPER_LOG_PATH", tmp_path / ".gpu_reaper.log")
    hub = LogHub()
    colab = ColabManager(hub)
    monkeypatch.setattr(colab, "_resolve_colab_bin", lambda: "colab")
    cfg = cfg_mod.AppConfig(download_dir=str(tmp_path / "downloads"))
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


def test_auth_submit_api_forwards_auto_and_prompt_id_and_rejects_idle(
    isolated_colab: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    colab: ColabManager = isolated_colab["colab"]
    hub: LogHub = isolated_colab["hub"]
    monkeypatch.setattr(srv_mod, "colab", colab)
    monkeypatch.setattr(srv_mod, "hub", hub)

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        # 1. Idle manager rejects auto probe
        r_idle = client.post(
            "/api/auth/submit",
            headers={"X-Requested-With": "ai-cover-console"},
            json={"value": "", "auto": True, "prompt_id": "drive-99"},
        )
        assert r_idle.status_code == 200
        assert r_idle.json()["ok"] is False

        # 2. Recording spy confirms value, auto, and prompt_id are forwarded
        recorded: list[dict[str, Any]] = []

        async def spy_submit(value: str = "", *, auto: bool = False, prompt_id: str = "") -> dict[str, Any]:
            recorded.append({"value": value, "auto": auto, "prompt_id": prompt_id})
            return {"ok": True}

        monkeypatch.setattr(colab, "submit_auth_input", spy_submit)
        r_fwd = client.post(
            "/api/auth/submit",
            headers={"X-Requested-With": "ai-cover-console"},
            json={"value": "", "auto": True, "prompt_id": "drive-99"},
        )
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
    for token in ("authWatch", "scheduleAutoDriveSubmit", "handleAuthReturnToPage", "visibilitychange", "submitAuthConfirmation"):
        assert token in js

    node_bin = shutil.which("node")
    if node_bin:
        proc = subprocess.run([node_bin, "--check", str(js_path)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"node --check failed: {proc.stderr}"

        # Execute real frontend/app.js auth modal + minimized countdown + auto-return submission flow
        harness = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const src = fs.readFileSync(process.argv[1], "utf8");
const fetches = [];
const winListeners = {};
const docListeners = {};
const intervals = [];

function makeEl() {
  const classes = new Set();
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
    appendChild() {},
    remove() {},
    addEventListener() {},
  };
}
const els = new Map();
const getEl = (id) => {
  if (!els.has(id)) els.set(id, makeEl());
  return els.get(id);
};

const ctx = {
  console,
  setTimeout: () => 1,
  clearTimeout() {},
  setInterval: (fn) => { intervals.push(fn); return intervals.length; },
  clearInterval() {},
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
    getElementById: getEl,
    createElement: () => makeEl(),
    addEventListener(ev, fn) { (docListeners[ev] = docListeners[ev] || []).push(fn); },
    documentElement: { setAttribute() {}, getAttribute() { return "light"; } },
  },
  localStorage: { getItem: () => null, setItem() {} },
  EventSource: function () { return { onmessage: null, onerror: null }; },
  fetch: async (url, opts = {}) => {
    fetches.push({ url, body: opts.body ? JSON.parse(opts.body) : null });
    return { ok: true, status: 200, json: async () => ({ ok: true }) };
  },
};
vm.createContext(ctx);
const testableSrc = src.replace(/init\(\);\s*$/, "\nthis.__state = state;");
vm.runInContext(testableSrc, ctx);

(async () => {
  ctx.__state.status = { pending_auth: null };
  ctx.renderJobCard = () => {};
  ctx.updateGuideAndFocus = () => {};

  const prompt = {
    kind: "drive",
    url: "https://accounts.google.com/o/oauth2/auth?x=1",
    prompt_id: "drive-7",
    auto_probe_remaining: 3,
    message: "Please approve",
  };
  ctx.__state.status.pending_auth = prompt;
  ctx.renderAuthBanner(prompt);

  // Centered modal shown, top bar hidden
  assert.strictEqual(getEl("authModal").classList.contains("hidden"), false);
  assert.strictEqual(getEl("authBanner").classList.contains("hidden"), true);

  // Minimize to sticky banner & open auth link
  ctx.__state.authWatch.minimized = true;
  ctx.renderAuthBanner(prompt);
  assert.strictEqual(getEl("authModal").classList.contains("hidden"), true);
  assert.strictEqual(getEl("authBanner").classList.contains("hidden"), false);

  ctx.markAuthLinkOpened();
  ctx.__state.authWatch.openedAt -= 2500;
  ctx.__state.authWatch.leftPage = true;
  ctx.handleAuthReturnToPage();

  // Countdown + pause/continue controls must be visible on minimized banner too
  assert.strictEqual(getEl("authAutoBoxQuick").classList.contains("hidden"), false);
  assert.strictEqual(getEl("authAutoActionsQuick").classList.contains("hidden"), false);
  assert.strictEqual(intervals.length, 1);

  // Advance 2 ticks to trigger automatic submission with auto=true & prompt_id
  intervals[0]();
  intervals[0]();
  await new Promise((r) => setImmediate(r));

  assert.strictEqual(fetches.length, 1);
  assert.strictEqual(fetches[0].url, "/api/auth/submit");
  assert.deepStrictEqual(fetches[0].body, { value: "", auto: true, prompt_id: "drive-7" });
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
