from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Optional

import httpx
import pytest
from fastapi.testclient import TestClient

from backend import colab_manager as cm_mod
from backend import config as cfg_mod
from backend import drive_manager as dm_mod
from backend import gpu_reaper as reaper_mod
from backend import server as srv_mod
from backend.colab_manager import ColabManager
from backend.config import AppConfig, PROJECT_ROOT
from backend.drive_manager import DriveManager
from backend.jobs import LogHub

HDRS = {"X-Requested-With": "ai-cover-console"}


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolates server globals, config, rclone.conf, downloads, GPU state, and temp uploads."""
    cfg_file = tmp_path / "config.json"
    dl_dir = tmp_path / "downloads"
    tmp_up = tmp_path / ".tmp_uploads"
    rclone_conf = tmp_path / "rclone.conf"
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
    monkeypatch.setattr(dm_mod, "RCLONE_CONF", rclone_conf)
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
        "gpu_state_path": tmp_path / ".gpu_state.json",
        "hub": fresh_hub,
        "colab": fresh_colab,
        "gdrive": fresh_gdrive,
    }


class _DummyProc:
    def __init__(self, pid: int = 96001) -> None:
        self.pid = pid
        self.returncode: Optional[int] = None
        self.terminated = False
        self.killed = False
        self.stdin: Any = None
        self.stdout: Any = None

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = -15

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    async def wait(self) -> int:
        return self.returncode if self.returncode is not None else -9

    async def communicate(self):
        return b"", b""


# ==============================================================================
# 1. Free account active/running: string & int remainingTokens, live hours, observed rate
# ==============================================================================


@pytest.mark.parametrize("tokens_val", ["4187", 4187])
def test_quota_free_account_live_and_observed_rate_persistence(
    isolated_env, monkeypatch: pytest.MonkeyPatch, tokens_val: Any
):
    colab: ColabManager = isolated_env["colab"]
    cfg = cfg_mod.load_config()
    monkeypatch.setattr(colab, "is_installed", lambda: True)
    colab._status_cache = (
        time.time(),
        {"logged_in": True, "session_active": True, "session_hardware": "T4"},
    )
    colab.gpu_active = True

    async def fake_fetch(_cfg):
        return {
            "currentBalance": 0,
            "consumptionRateHourly": 1.25,
            "assignmentsCount": 1,
            "eligibleGpus": ["T4"],
            "ineligibleGpus": ["L4", "A100", "H100"],
            "freeCcuQuotaInfo": {
                "remainingTokens": tokens_val,
                "nextRefillTimestampSec": "1790000000",
            },
        }

    monkeypatch.setattr(colab, "_fetch_raw_ccu_info", fake_fetch)
    res = asyncio.run(colab.get_quota_info(cfg, force=True))

    assert res["available"] is True
    assert res["tier"] == "free"
    assert res["balance_cu"] == 0.0
    assert res["free_tokens"] == 4187
    assert res["free_cu"] == pytest.approx(4.187)
    assert res["effective_cu"] == pytest.approx(4.187)
    assert res["consumption_rate_hourly"] == pytest.approx(1.25)
    assert res["assignments_count"] == 1
    assert res["target_gpu"] == "T4"
    assert res["target_gpu_eligible"] is True
    assert res["next_refill_ts"] == 1790000000
    assert res["estimate_mode"] == "live"
    assert res["estimate_rate_used"] == pytest.approx(1.25)
    assert res["estimated_hours"] == pytest.approx(4.187 / 1.25, rel=1e-3)

    # Observed rate recorded both in memory and in isolated .gpu_state.json
    assert colab._observed_gpu_rates["T4"] == pytest.approx(1.25)
    ledger = reaper_mod.read_gpu_state()
    assert ledger["observed_gpu_rates"]["T4"] == pytest.approx(1.25)


# ==============================================================================
# 2. Free account standby: default_rate first, then observed_rate after live run
# ==============================================================================


def test_quota_free_standby_default_then_observed_rate_and_undisclosed_free(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]
    cfg = cfg_mod.load_config()
    monkeypatch.setattr(colab, "is_installed", lambda: True)

    # A. Standby with freeCcuQuotaInfo and no prior observed rate -> default_rate (T4=1.2)
    async def standby_with_tokens(_cfg):
        return {
            "currentBalance": 0,
            "consumptionRateHourly": 0,
            "assignmentsCount": 0,
            "eligibleGpus": ["T4"],
            "ineligibleGpus": ["L4", "A100", "H100"],
            "freeCcuQuotaInfo": {"remainingTokens": "6000"},
        }

    monkeypatch.setattr(colab, "_fetch_raw_ccu_info", standby_with_tokens)
    q_default = asyncio.run(colab.get_quota_info(cfg, force=True))
    assert q_default["tier"] == "free"
    assert q_default["estimate_mode"] == "default_rate"
    assert q_default["estimate_rate_used"] == pytest.approx(1.2)
    assert q_default["estimated_hours"] == pytest.approx(6.0 / 1.2, rel=1e-3)

    # B. Live run with valid active T4 session records observed rate 1.5 for T4
    colab._status_cache = (
        time.time(),
        {"logged_in": True, "session_active": True, "session_hardware": "T4"},
    )
    colab.gpu_active = True

    async def live_run(_cfg):
        return {
            "currentBalance": 0,
            "consumptionRateHourly": 1.5,
            "assignmentsCount": 1,
            "eligibleGpus": ["T4"],
            "ineligibleGpus": ["L4", "A100", "H100"],
            "freeCcuQuotaInfo": {"remainingTokens": "6000"},
        }

    monkeypatch.setattr(colab, "_fetch_raw_ccu_info", live_run)
    q_live = asyncio.run(colab.get_quota_info(cfg, force=True))
    assert q_live["estimate_mode"] == "live"

    # C. Back to standby (even on a fresh ColabManager reading .gpu_state.json) -> uses observed_rate 1.5
    fresh_colab = ColabManager(isolated_env["hub"])
    monkeypatch.setattr(fresh_colab, "is_installed", lambda: True)
    monkeypatch.setattr(fresh_colab, "_fetch_raw_ccu_info", standby_with_tokens)
    q_obs = asyncio.run(fresh_colab.get_quota_info(cfg, force=True))
    assert q_obs["estimate_mode"] == "observed_rate"
    assert q_obs["estimate_rate_used"] == pytest.approx(1.5)
    assert q_obs["estimated_hours"] == pytest.approx(6.0 / 1.5, rel=1e-3)

    # D. Real-world free standby where Google omits freeCcuQuotaInfo while T4 is in eligibleGpus
    async def standby_omitted_free_info(_cfg):
        return {
            "currentBalance": 0,
            "consumptionRateHourly": 0,
            "assignmentsCount": 0,
            "eligibleGpus": ["T4"],
            "ineligibleGpus": ["H100", "G4", "A100", "L4"],
        }

    monkeypatch.setattr(fresh_colab, "_fetch_raw_ccu_info", standby_omitted_free_info)
    q_undisclosed = asyncio.run(fresh_colab.get_quota_info(cfg, force=True))
    assert q_undisclosed["available"] is True
    assert q_undisclosed["tier"] == "free"
    assert q_undisclosed["target_gpu_eligible"] is True
    assert q_undisclosed["effective_cu"] is None
    assert q_undisclosed["estimated_hours"] is None
    assert q_undisclosed["estimate_mode"] == "none"


# ==============================================================================
# 3. Exhausted / ineligible target GPU + next_refill_ts
# ==============================================================================


def test_quota_exhausted_and_ineligible_gpu_preserve_refill_and_avoid_positive_hours(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]
    cfg = cfg_mod.load_config()
    monkeypatch.setattr(colab, "is_installed", lambda: True)

    # Case A: remainingTokens == 0
    async def zero_tokens(_cfg):
        return {
            "currentBalance": 0,
            "consumptionRateHourly": 0,
            "assignmentsCount": 0,
            "eligibleGpus": ["T4"],
            "ineligibleGpus": ["L4", "A100", "H100"],
            "freeCcuQuotaInfo": {
                "remainingTokens": "0",
                "nextRefillTimestampSec": 1791234567,
            },
        }

    monkeypatch.setattr(colab, "_fetch_raw_ccu_info", zero_tokens)
    q_zero = asyncio.run(colab.get_quota_info(cfg, force=True))
    assert q_zero["tier"] == "exhausted"
    assert q_zero["effective_cu"] == 0.0
    assert q_zero["estimated_hours"] == 0.0
    assert q_zero["estimate_mode"] == "none"
    assert q_zero["next_refill_ts"] == 1791234567

    # Case B: T4 not in eligibleGpus (in ineligibleGpus) even if tokens > 0
    async def t4_ineligible(_cfg):
        return {
            "currentBalance": 0,
            "consumptionRateHourly": 0,
            "assignmentsCount": 0,
            "eligibleGpus": [],
            "ineligibleGpus": ["T4", "L4", "A100", "H100"],
            "freeCcuQuotaInfo": {
                "remainingTokens": "2500",
                "nextRefillTimestampSec": "1791999999",
            },
        }

    monkeypatch.setattr(colab, "_fetch_raw_ccu_info", t4_ineligible)
    q_inel = asyncio.run(colab.get_quota_info(cfg, force=True))
    assert q_inel["tier"] == "exhausted"
    assert q_inel["target_gpu_eligible"] is False
    assert q_inel["estimated_hours"] == 0.0
    assert q_inel["estimate_mode"] == "none"
    assert q_inel["next_refill_ts"] == 1791999999


# ==============================================================================
# 4. Paid account (currentBalance > 0) live and standby
# ==============================================================================


def test_quota_paid_account_live_and_standby(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]
    cfg = cfg_mod.load_config().model_copy(update={"gpu_type": "L4"})
    monkeypatch.setattr(colab, "is_installed", lambda: True)

    async def paid_standby(_cfg):
        return {
            "currentBalance": 85.4,
            "consumptionRateHourly": 0,
            "assignmentsCount": 0,
            "eligibleGpus": ["T4", "L4", "A100"],
            "ineligibleGpus": ["H100"],
        }

    monkeypatch.setattr(colab, "_fetch_raw_ccu_info", paid_standby)
    q_standby = asyncio.run(colab.get_quota_info(cfg, force=True))
    assert q_standby["available"] is True
    assert q_standby["tier"] == "paid"
    assert q_standby["balance_cu"] == pytest.approx(85.4)
    assert q_standby["effective_cu"] == pytest.approx(85.4)
    assert q_standby["target_gpu_eligible"] is True
    assert q_standby["estimate_mode"] == "default_rate"
    assert q_standby["estimate_rate_used"] == pytest.approx(2.0)
    assert q_standby["estimated_hours"] == pytest.approx(85.4 / 2.0, rel=1e-3)

    async def paid_live(_cfg):
        return {
            "currentBalance": 85.4,
            "consumptionRateHourly": 2.135,
            "assignmentsCount": 1,
            "eligibleGpus": ["T4", "L4", "A100"],
            "ineligibleGpus": ["H100"],
            "freeCcuQuotaInfo": {"remainingTokens": "600"},
        }

    monkeypatch.setattr(colab, "_fetch_raw_ccu_info", paid_live)
    q_live = asyncio.run(colab.get_quota_info(cfg, force=True))
    assert q_live["tier"] == "paid"
    assert q_live["free_cu"] == pytest.approx(0.6)
    assert q_live["effective_cu"] == pytest.approx(86.0)
    assert q_live["estimate_mode"] == "live"
    assert q_live["estimated_hours"] == pytest.approx(86.0 / 2.135, rel=1e-3)


# ==============================================================================
# 5. Probe failure / timeout / bad JSON degrades silently without affecting /api/status
# ==============================================================================


def test_quota_probe_failures_degrade_silently_without_touching_login_status(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]
    cfg = cfg_mod.load_config()
    monkeypatch.setattr(colab, "is_installed", lambda: True)

    async def fake_run_simple(_cfg, args, **_kw):
        if args == ["whoami"]:
            return 0, "Email: user@example.com\nExpires in: 1h\n"
        if args == ["sessions"]:
            return 0, ""
        return 0, ""

    monkeypatch.setattr(colab, "_run_simple", fake_run_simple)

    # Establish logged_in=True status
    st = asyncio.run(colab.get_account_status(cfg, force=True, fast=False))
    assert st["logged_in"] is True

    # A. Timeout / exception with sensitive token text gets redacted and cached 15s
    calls = {"n": 0}

    async def fail_timeout(_cfg):
        calls["n"] += 1
        raise TimeoutError("Bearer ya29.supersecret123 timed out")

    monkeypatch.setattr(colab, "_fetch_raw_ccu_info", fail_timeout)
    q1 = asyncio.run(colab.get_quota_info(cfg, force=True))
    q2 = asyncio.run(colab.get_quota_info(cfg, force=False))
    assert q1["available"] is False
    assert q2["available"] is False
    assert "ya29.supersecret123" not in (q1.get("error") or "")
    assert "[REDACTED]" in (q1.get("error") or "")
    assert calls["n"] == 1  # 15s failure cache prevents stampede

    # Main Colab login status remains completely intact
    st_after = asyncio.run(colab.get_account_status(cfg, force=False, fast=False))
    assert st_after["logged_in"] is True
    assert st_after["email"] == "user@example.com"
    assert "error" not in st_after

    # B. Malformed non-dict payload also degrades silently
    monkeypatch.setattr(colab, "_fetch_raw_ccu_info", lambda _cfg: asyncio.sleep(0, result="bad-json"))  # type: ignore[arg-type]
    q_bad = asyncio.run(colab.get_quota_info(cfg, force=True))
    assert q_bad["available"] is False
    assert q_bad["reason"] == "probe_failed"


# ==============================================================================
# 6. Cache invalidation on logout / oauth login / start_session / stop_session
# ==============================================================================


def test_quota_cache_invalidation_on_lifecycle_transitions(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]
    cfg = cfg_mod.load_config()
    monkeypatch.setattr(colab, "is_installed", lambda: True)
    monkeypatch.setattr(colab, "_resolve_colab_bin", lambda: "colab")

    fetch_count = {"n": 0}

    async def fake_fetch(_cfg):
        fetch_count["n"] += 1
        return {
            "currentBalance": 0,
            "consumptionRateHourly": 0,
            "assignmentsCount": 0,
            "eligibleGpus": ["T4"],
            "freeCcuQuotaInfo": {"remainingTokens": "3000"},
        }

    monkeypatch.setattr(colab, "_fetch_raw_ccu_info", fake_fetch)

    async def fake_run_simple(_cfg, args, **_kw):
        if args == ["logout"]:
            return 0, "Logged out"
        if args[:1] == ["new"]:
            return 0, "Session started"
        if args[:1] == ["stop"]:
            return 0, "Session stopped"
        return 0, ""

    monkeypatch.setattr(colab, "_run_simple", fake_run_simple)

    async def scenario() -> None:
        # 1. Initial fetch caches for 60s
        await colab.get_quota_info(cfg, force=False)
        await colab.get_quota_info(cfg, force=False)
        assert fetch_count["n"] == 1

        # 2. start_session invalidates quota cache
        await colab.start_session(cfg)
        assert colab._quota_cache is None
        await colab.get_quota_info(cfg, force=False)
        assert fetch_count["n"] == 2

        # 3. stop_session invalidates quota cache
        await colab.stop_session(cfg)
        assert colab._quota_cache is None
        await colab.get_quota_info(cfg, force=False)
        assert fetch_count["n"] == 3

        # 4. logout invalidates quota cache
        await colab.logout(cfg)
        assert colab._quota_cache is None

        # 5. OAuth login completion invalidates quota cache
        colab._quota_cache = (time.time(), {"available": True, "target_gpu": "T4"})

        class _OkLoginProc(_DummyProc):
            def __init__(self) -> None:
                super().__init__(pid=96100)
                self._lines = [b"Email: fresh@example.com\n"]
                self.stdout = self

            async def read(self, _n: int = 8192) -> bytes:
                return self._lines.pop(0) if self._lines else b""

            async def wait(self) -> int:
                self.returncode = 0
                return 0

        async def fake_spawn(*_a, **_kw):
            return _OkLoginProc()

        monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
        await colab.start_oauth_login(cfg, timeout=5.0)
        assert colab._auth_reader_task is not None
        await asyncio.wait_for(colab._auth_reader_task, timeout=2.0)
        assert colab._quota_cache is None

    asyncio.run(scenario())


# ==============================================================================
# 7. GET /api/colab/quota HTTP route + LocalOriginGuard + unready states
# ==============================================================================


def test_api_colab_quota_route_guard_and_unready_states(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        # Host guard rejects untrusted Host
        r_bad_host = client.get("/api/colab/quota", headers={"Host": "evil.example.com"})
        assert r_bad_host.status_code == 403

        # Not installed -> immediate unready response without spawning
        monkeypatch.setattr(colab, "is_installed", lambda: False)
        r_uninst = client.get("/api/colab/quota")
        assert r_uninst.status_code == 200
        j_uninst = r_uninst.json()
        assert j_uninst["available"] is False
        assert j_uninst["reason"] == "not_installed"

        # Known logged out -> immediate unready response without calling _fetch_raw_ccu_info
        monkeypatch.setattr(colab, "is_installed", lambda: True)
        colab._status_cache = (time.time(), {"logged_in": False})
        called = {"fetch": 0}

        async def should_not_run(_cfg):
            called["fetch"] += 1
            return {}

        monkeypatch.setattr(colab, "_fetch_raw_ccu_info", should_not_run)
        r_logged_out = client.get("/api/colab/quota")
        assert r_logged_out.status_code == 200
        assert r_logged_out.json()["available"] is False
        assert r_logged_out.json()["reason"] == "not_logged_in"
        assert called["fetch"] == 0

        # Logged in -> returns computed quota payload
        colab._status_cache = (time.time(), {"logged_in": True, "session_active": False})

        async def ok_fetch(_cfg):
            return {
                "currentBalance": 0,
                "consumptionRateHourly": 0,
                "assignmentsCount": 0,
                "eligibleGpus": ["T4"],
                "freeCcuQuotaInfo": {"remainingTokens": "3600"},
            }

        monkeypatch.setattr(colab, "_fetch_raw_ccu_info", ok_fetch)
        r_ok = client.get("/api/colab/quota?force=true")
        assert r_ok.status_code == 200
        j_ok = r_ok.json()
        assert j_ok["available"] is True
        assert j_ok["tier"] == "free"
        assert j_ok["free_cu"] == pytest.approx(3.6)
        assert j_ok["estimated_hours"] == pytest.approx(3.0)


# ==============================================================================
# 8. _resolve_colab_python (uv tool dir / colab_bin parent / colab usage fallback)
# ==============================================================================


def test_resolve_colab_python_and_usage_cli_fallback(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]
    cfg = cfg_mod.load_config()
    tmp_path: Path = isolated_env["tmp_path"]

    # Case A: locates python via `uv tool dir`
    uv_tools = tmp_path / "uv_tools"
    py_rel = Path("Scripts") / "python.exe" if os.name == "nt" else Path("bin") / "python"
    uv_py = uv_tools / "google-colab-cli" / py_rel
    uv_py.parent.mkdir(parents=True, exist_ok=True)
    uv_py.write_text("", encoding="utf-8")

    monkeypatch.setattr(colab, "_resolve_uv_bin", lambda: "uv")

    class _UvDirProc(_DummyProc):
        async def communicate(self):
            self.returncode = 0
            return (str(uv_tools) + "\n").encode("utf-8"), b""

    async def spawn_uv_dir(*_a, **_kw):
        return _UvDirProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn_uv_dir)
    resolved = asyncio.run(colab._resolve_colab_python(cfg))
    assert resolved == str(uv_py)

    # Case B: no python interpreter anywhere -> graceful fallback to `colab usage`
    colab._colab_python_cache = None
    monkeypatch.setattr(colab, "is_installed", lambda: True)
    monkeypatch.setattr(colab, "_resolve_colab_python", lambda _cfg=None: asyncio.sleep(0, result=None))

    async def fake_usage_run(_cfg, args, **_kw):
        assert args == ["usage"]
        return 0, "Current balance: 12.50 compute units\nUsage rate: 2.50/hr\nActive assignments: 1\n"

    monkeypatch.setattr(colab, "_run_simple", fake_usage_run)
    q_cli = asyncio.run(colab.get_quota_info(cfg, force=True))
    assert q_cli["available"] is True
    assert q_cli["tier"] == "paid"
    assert q_cli["balance_cu"] == pytest.approx(12.5)
    assert q_cli["consumption_rate_hourly"] == pytest.approx(2.5)
    assert q_cli["assignments_count"] == 1
    assert q_cli["estimate_mode"] == "live"
    assert q_cli["estimated_hours"] == pytest.approx(5.0)


# ==============================================================================
# 9. Frontend app.js quota UI rendering, click refresh, logout clear & polling
# ==============================================================================


def test_frontend_quota_ui_render_click_and_polling():
    app_js = PROJECT_ROOT / "frontend" / "app.js"
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node not installed")

    chk = subprocess.run([node_bin, "--check", str(app_js)], capture_output=True, text=True, check=False)
    assert chk.returncode == 0, chk.stderr

    harness = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const src = fs.readFileSync(process.argv[1], "utf8");
const fetchCalls = [];
const intervalRegistry = [];
let nextTimerId = 1;
const clearedIntervals = [];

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
    children: [],
    classList: {
      add(...xs) { xs.forEach((x) => classes.add(x)); },
      remove(...xs) { xs.forEach((x) => classes.delete(x)); },
      toggle(x, force) {
        if (force === undefined) {
          if (classes.has(x)) classes.delete(x);
          else classes.add(x);
        } else if (force) classes.add(x);
        else classes.delete(x);
      },
      contains(x) { return classes.has(x); },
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

let quotaResponse = null;
const visibilityHandlers = [];

const ctx = {
  console,
  setTimeout,
  clearTimeout,
  setInterval: (fn, ms) => {
    const id = nextTimerId++;
    intervalRegistry.push({ id, fn, ms });
    return id;
  },
  clearInterval: (id) => { clearedIntervals.push(id); },
  Date,
  Math,
  JSON,
  Promise,
  Headers,
  AbortController,
  encodeURIComponent,
  crypto: { randomUUID: () => "quota-test-tab" },
  window: { addEventListener() {}, location: { reload() {} } },
  document: {
    hidden: false,
    getElementById: getEl,
    createElement: () => makeEl(),
    querySelector: () => null,
    querySelectorAll: () => [],
    addEventListener(ev, fn) {
      if (ev === "visibilitychange") visibilityHandlers.push(fn);
    },
    documentElement: { setAttribute() {}, getAttribute() { return "light"; } },
  },
  localStorage: { getItem: () => null, setItem() {} },
  EventSource: function () { return { onmessage: null, onerror: null }; },
  fetch: async (url, opts = {}) => {
    fetchCalls.push(url);
    if (url.startsWith("/api/colab/quota")) {
      return { ok: true, status: 200, json: async () => quotaResponse };
    }
    return { ok: true, status: 200, json: async () => ({}) };
  },
};
vm.createContext(ctx);
const testableSrc = src.replace(/init\(\);\s*$/, "\nthis.__state = state;");
vm.runInContext(testableSrc, ctx);

(async () => {
  ctx.bindEvents();
  ctx.__state.config = { gpu_type: "T4", folders: { music_dir: "music" } };
  ctx.__state.autoLoadedOnce = true;
  ctx.renderBatches = () => {};
  ctx.renderDryVocals = () => {};
  ctx.renderOutputs = () => {};
  ctx.renderApplioModels = () => {};
  ctx.updateGuideAndFocus = () => {};
  ctx.renderAuthBanner = () => {};
  ctx.renderGpuGuardBanner = () => {};
  ctx.syncRcloneOAuthUI = () => {};
  ctx.updateHfImportBtnState = () => {};
  ctx.updateEmptyDriveAndModelHints = () => {};
  ctx.renderLooseMusicBanner = () => {};
  ctx.renderNestedMusicNotice = () => {};

  // 1. Standby free account shows estimated remaining hours in #accountText and full tooltip
  quotaResponse = {
    available: true,
    tier: "free",
    balance_cu: 0,
    free_tokens: 6000,
    free_cu: 6.0,
    effective_cu: 6.0,
    consumption_rate_hourly: 0,
    assignments_count: 0,
    eligible_gpus: ["T4"],
    ineligible_gpus: ["L4", "A100", "H100"],
    target_gpu: "T4",
    target_gpu_eligible: true,
    next_refill_ts: Math.floor(Date.now() / 1000) + 3600,
    estimated_hours: 5.0,
    estimate_mode: "default_rate",
    estimate_rate_used: 1.2,
  };
  ctx.renderStatus({
    installed: true,
    logged_in: true,
    checking: false,
    email: "alice@gmail.com",
    session_active: false,
    gdrive: { installed: true, connected: true, email: "alice@gmail.com" },
  }, null);
  await new Promise((r) => setTimeout(r, 20));
  assert.ok(getEl("accountText").textContent.includes("约剩 5.0h"), getEl("accountText").textContent);
  assert.ok(getEl("accountPill").title.includes("6.00 CU (6000 tokens)"), getEl("accountPill").title);
  assert.ok(getEl("accountPill").title.includes("下次免费额度补充"), getEl("accountPill").title);
  assert.strictEqual(intervalRegistry.length, 0, "Should not poll quota while GPU is standby");

  // 2. Active GPU shows live remaining time in #sessionText and starts 75s polling
  quotaResponse = {
    available: true,
    tier: "free",
    balance_cu: 0,
    free_tokens: 4400,
    free_cu: 4.4,
    effective_cu: 4.4,
    consumption_rate_hourly: 1.2,
    assignments_count: 1,
    eligible_gpus: ["T4"],
    ineligible_gpus: ["L4", "A100", "H100"],
    target_gpu: "T4",
    target_gpu_eligible: true,
    estimated_hours: 3.6667,
    estimate_mode: "live",
    estimate_rate_used: 1.2,
  };
  ctx.renderStatus({
    installed: true,
    logged_in: true,
    checking: false,
    email: "alice@gmail.com",
    session_active: true,
    session_hardware: "T4",
    drive_mounted: true,
    gdrive: { installed: true, connected: true, email: "alice@gmail.com" },
  }, null);
  await new Promise((r) => setTimeout(r, 20));
  assert.strictEqual(getEl("sessionText").textContent, "T4 运行中 · 已挂盘 · 剩约 3h 40m");
  assert.strictEqual(intervalRegistry.length, 1);
  assert.ok(intervalRegistry[0].ms >= 60000 && intervalRegistry[0].ms <= 90000);

  // 3. Exhausted / <30m adds pill-warn-box warning
  quotaResponse = {
    available: true,
    tier: "exhausted",
    balance_cu: 0,
    free_tokens: 0,
    free_cu: 0,
    effective_cu: 0,
    consumption_rate_hourly: 0,
    assignments_count: 0,
    eligible_gpus: [],
    ineligible_gpus: ["T4"],
    target_gpu: "T4",
    target_gpu_eligible: false,
    estimated_hours: 0,
    estimate_mode: "none",
  };
  ctx.__state.lastQuotaFetchAt = 0;
  const beforeClickCalls = fetchCalls.length;
  getEl("accountPill").onclick();
  getEl("accountPill").onclick(); // immediate second click must be debounced
  await new Promise((r) => setTimeout(r, 20));
  assert.strictEqual(fetchCalls.length, beforeClickCalls + 1);
  assert.ok(getEl("sessionPill").classList.contains("pill-warn-box"));
  assert.ok(getEl("accountPill").classList.contains("pill-warn-box"));

  // 3b. Running T4 with target_gpu="A100" (ineligible) still shows T4 remaining time in sessionPill,
  //     keeps warning on accountPill/tooltip without showing GPU 额度耗尽 on running sessionPill
  quotaResponse = {
    available: true,
    tier: "free",
    balance_cu: 0,
    free_tokens: 4500,
    free_cu: 4.5,
    effective_cu: 4.5,
    consumption_rate_hourly: 1.5,
    assignments_count: 1,
    eligible_gpus: ["T4"],
    ineligible_gpus: ["L4", "A100", "H100"],
    target_gpu: "A100",
    target_gpu_eligible: false,
    estimated_hours: 3.0,
    estimate_mode: "live",
    estimate_rate_used: 1.5,
  };
  ctx.__state.lastQuotaFetchAt = 0;
  getEl("sessionPill").onclick();
  await new Promise((r) => setTimeout(r, 20));
  assert.strictEqual(getEl("sessionText").textContent, "T4 运行中 · 已挂盘 · 剩约 3h");
  assert.ok(!getEl("sessionText").textContent.includes("额度耗尽"));
  assert.ok(!getEl("sessionPill").classList.contains("pill-warn-box"));
  assert.ok(getEl("sessionDot").className.includes("dot-ok"));
  assert.ok(getEl("accountPill").classList.contains("pill-warn-box"));
  assert.ok(getEl("sessionPill").title.includes("目标 GPU (A100)：当前账号不可申请"));
  assert.ok(getEl("sessionPill").title.includes("预计可用时长：约 3 小时"));

  // 4. document.hidden stops polling
  ctx.document.hidden = true;
  visibilityHandlers.forEach((fn) => fn());
  assert.ok(clearedIntervals.includes(intervalRegistry[0].id));

  // 5. Logout clears colabQuota and stops polling
  ctx.renderStatus({
    installed: true,
    logged_in: false,
    checking: false,
    session_active: false,
    gdrive: { installed: true, connected: true, email: "alice@gmail.com" },
  }, null);
  assert.strictEqual(ctx.__state.colabQuota, null);
  assert.strictEqual(getEl("accountText").textContent, "Colab 未登录");
  console.log("JS_QUOTA_UI_OK");
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    run = subprocess.run([node_bin, "-e", harness, str(app_js)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"Node quota UI test failed:\n{run.stdout}\n{run.stderr}"
    assert "JS_QUOTA_UI_OK" in run.stdout


# ==============================================================================
# 10. _fetch_raw_ccu_info subprocess env, _live_procs lifecycle & XSSI strip
# ==============================================================================


def test_fetch_raw_ccu_info_subprocess_env_xssi_and_no_token_leak(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    import sys

    colab: ColabManager = isolated_env["colab"]
    tmp_path: Path = isolated_env["tmp_path"]
    monkeypatch.setenv("ALL_PROXY", "socks5://127.0.0.1:10808")
    cfg = cfg_mod.load_config().model_copy(update={"proxy_url": "http://127.0.0.1:7897"})

    # Create stub colab_cli & google packages under tmp_path and prepend PYTHONPATH
    stub_pkg = tmp_path / "stub_site"
    (stub_pkg / "colab_cli").mkdir(parents=True)
    (stub_pkg / "google" / "auth" / "transport").mkdir(parents=True)
    (stub_pkg / "google" / "oauth2").mkdir(parents=True)

    (stub_pkg / "colab_cli" / "__init__.py").write_text("", encoding="utf-8")
    (stub_pkg / "colab_cli" / "auth.py").write_text(
        "LEGACY_TOKEN_PATH = '/nonexistent'\n"
        "def _get_token_from_keyring():\n"
        "    return '{\"token\": \"ya29.SECRET_TEST_TOKEN\"}'\n"
        "def _save_token_to_keyring(_v):\n"
        "    pass\n",
        encoding="utf-8",
    )
    (stub_pkg / "colab_cli" / "client.py").write_text(
        "TUN_ENDPOINT = '/tun/m'\n"
        "class Prod:\n"
        "    domain = 'https://colab.research.google.com'\n",
        encoding="utf-8",
    )
    (stub_pkg / "google" / "__init__.py").write_text("", encoding="utf-8")
    (stub_pkg / "google" / "auth" / "__init__.py").write_text("", encoding="utf-8")
    (stub_pkg / "google" / "auth" / "transport" / "__init__.py").write_text("", encoding="utf-8")
    (stub_pkg / "google" / "auth" / "transport" / "requests.py").write_text(
        "import os\n"
        "class Request: pass\n"
        "class _Resp:\n"
        "    ok = True\n"
        "    status_code = 200\n"
        "    reason = 'OK'\n"
        "    text = \")]}'\\n{\\\"currentBalance\\\": 0, \\\"consumptionRateHourly\\\": 0, \\\"assignmentsCount\\\": 0, \\\"eligibleGpus\\\": [\\\"T4\\\"], \\\"freeCcuQuotaInfo\\\": {\\\"remainingTokens\\\": \\\"5000\\\"}}\"\n"
        "class AuthorizedSession:\n"
        "    def __init__(self, creds):\n"
        "        self.creds = creds\n"
        "    def get(self, url, headers=None, params=None, timeout=None):\n"
        "        assert 'ALL_PROXY' not in os.environ\n"
        "        assert os.environ.get('HTTP_PROXY') == 'http://127.0.0.1:7897'\n"
        "        assert url == 'https://colab.research.google.com/tun/m/ccu-info'\n"
        "        assert params == {'authuser': '0'}\n"
        "        assert headers.get('X-Colab-Client-Agent') == 'colab-cli'\n"
        "        return _Resp()\n",
        encoding="utf-8",
    )
    (stub_pkg / "google" / "oauth2" / "__init__.py").write_text("", encoding="utf-8")
    (stub_pkg / "google" / "oauth2" / "credentials.py").write_text(
        "class Credentials:\n"
        "    valid = True\n"
        "    expired = False\n"
        "    refresh_token = 'rt'\n"
        "    @classmethod\n"
        "    def from_authorized_user_info(cls, _info):\n"
        "        return cls()\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("PYTHONPATH", str(stub_pkg))
    monkeypatch.setattr(colab, "_resolve_colab_python", lambda _cfg=None: asyncio.sleep(0, result=sys.executable))

    raw = asyncio.run(colab._fetch_raw_ccu_info(cfg))
    assert raw["currentBalance"] == 0
    assert raw["eligibleGpus"] == ["T4"]
    assert raw["freeCcuQuotaInfo"]["remainingTokens"] == "5000"
    assert "SECRET_TEST_TOKEN" not in json.dumps(raw)
    assert len(colab._live_procs) == 0


# ==============================================================================
# 11. observed_gpu_rates guard (CPU / multi-session) & _quota_epoch + route redaction
# ==============================================================================


def test_observed_gpu_rates_guard_quota_epoch_and_route_redaction(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]
    cfg = cfg_mod.load_config()
    monkeypatch.setattr(colab, "is_installed", lambda: True)

    # 1. Browser CPU session (session_active=False, low rate 0.08) must NOT pollute observed_gpu_rates
    colab._status_cache = (time.time(), {"logged_in": True, "session_active": False, "session_hardware": ""})

    async def browser_cpu_fetch(_cfg):
        return {
            "currentBalance": 0,
            "consumptionRateHourly": 0.08,
            "assignmentsCount": 1,
            "eligibleGpus": ["T4"],
            "freeCcuQuotaInfo": {"remainingTokens": "4000"},
        }

    monkeypatch.setattr(colab, "_fetch_raw_ccu_info", browser_cpu_fetch)
    asyncio.run(colab.get_quota_info(cfg, force=True))
    assert "T4" not in colab._observed_gpu_rates
    assert "observed_gpu_rates" not in reaper_mod.read_gpu_state()

    # 2. Active CPU session (session_hardware="CPU") must NOT pollute observed_gpu_rates
    colab._status_cache = (time.time(), {"logged_in": True, "session_active": True, "session_hardware": "CPU"})

    async def active_cpu_high_rate(_cfg):
        return {
            "currentBalance": 0,
            "consumptionRateHourly": 0.5,
            "assignmentsCount": 1,
            "eligibleGpus": ["T4"],
            "freeCcuQuotaInfo": {"remainingTokens": "4000"},
        }

    monkeypatch.setattr(colab, "_fetch_raw_ccu_info", active_cpu_high_rate)
    asyncio.run(colab.get_quota_info(cfg, force=True))
    assert "T4" not in colab._observed_gpu_rates
    assert "observed_gpu_rates" not in reaper_mod.read_gpu_state()

    # 3. Multi-session (assignmentsCount > 1) must NOT pollute observed_gpu_rates
    colab._status_cache = (time.time(), {"logged_in": True, "session_active": True, "session_hardware": "T4"})
    colab.gpu_active = True

    async def multi_session_fetch(_cfg):
        return {
            "currentBalance": 0,
            "consumptionRateHourly": 2.4,
            "assignmentsCount": 2,
            "eligibleGpus": ["T4"],
            "freeCcuQuotaInfo": {"remainingTokens": "4000"},
        }

    monkeypatch.setattr(colab, "_fetch_raw_ccu_info", multi_session_fetch)
    asyncio.run(colab.get_quota_info(cfg, force=True))
    assert "T4" not in colab._observed_gpu_rates
    assert "observed_gpu_rates" not in reaper_mod.read_gpu_state()

    # 4. Rate < 0.3 even on single T4 session must NOT pollute observed_gpu_rates
    async def too_low_rate_fetch(_cfg):
        return {
            "currentBalance": 0,
            "consumptionRateHourly": 0.29,
            "assignmentsCount": 1,
            "eligibleGpus": ["T4"],
            "freeCcuQuotaInfo": {"remainingTokens": "4000"},
        }

    monkeypatch.setattr(colab, "_fetch_raw_ccu_info", too_low_rate_fetch)
    asyncio.run(colab.get_quota_info(cfg, force=True))
    assert "T4" not in colab._observed_gpu_rates

    # 5. _quota_epoch rejects stale response AND prevents memory/disk observed_gpu_rates & cache writes
    probe_entered = asyncio.Event()
    probe_release = asyncio.Event()

    async def gated_fetch(_cfg):
        probe_entered.set()
        await probe_release.wait()
        return {
            "currentBalance": 0,
            "consumptionRateHourly": 1.45,
            "assignmentsCount": 1,
            "eligibleGpus": ["T4"],
            "freeCcuQuotaInfo": {"remainingTokens": "5000"},
        }

    monkeypatch.setattr(colab, "_fetch_raw_ccu_info", gated_fetch)

    async def run_epoch_race() -> None:
        task = asyncio.create_task(colab.get_quota_info(cfg, force=True))
        await asyncio.wait_for(probe_entered.wait(), timeout=2.0)
        colab.invalidate_quota_cache()
        probe_release.set()
        res = await task
        assert res["available"] is False
        assert res["reason"] == "stale"
        assert colab._quota_cache is None
        assert colab._last_failed_quota is None
        assert "T4" not in colab._observed_gpu_rates
        assert "observed_gpu_rates" not in reaper_mod.read_gpu_state()

    asyncio.run(run_epoch_race())

    # 5b. No-invalidation control records observed rate normally
    probe_entered.clear()
    probe_release.set()
    control_res = asyncio.run(colab.get_quota_info(cfg, force=True))
    assert control_res["available"] is True
    assert control_res["estimate_mode"] == "live"
    assert colab._observed_gpu_rates["T4"] == pytest.approx(1.45)
    assert reaper_mod.read_gpu_state()["observed_gpu_rates"]["T4"] == pytest.approx(1.45)

    # 6. Outer exception fallback on GET /api/colab/quota redacts sensitive tokens
    async def boom_quota(_cfg, *, force: bool = False):
        raise RuntimeError("Authorization: Bearer ya29.LEAKED_ROUTE_TOKEN failed")

    monkeypatch.setattr(colab, "get_quota_info", boom_quota)
    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        r = client.get("/api/colab/quota")
        assert r.status_code == 200
        body = r.json()
        assert body["available"] is False
        assert "ya29.LEAKED_ROUTE_TOKEN" not in body["error"]
        assert "[REDACTED]" in body["error"]


# ==============================================================================
# 12. Review fixes: config invalidation, legacy fallback, transient whoami,
#     gpu_hardware gates, probe_setup_error fallback, queued waiter epoch,
#     running T4 vs A100 target, and stop-all orphan timeout
# ==============================================================================


def test_put_config_quota_invalidation_for_proxy_gpu_and_unrelated(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]
    monkeypatch.setattr(colab, "is_installed", lambda: True)
    seen_proxies: list[str] = []

    async def tracking_fetch(cfg: AppConfig):
        seen_proxies.append(cfg.proxy_url)
        return {
            "currentBalance": 0,
            "consumptionRateHourly": 0,
            "assignmentsCount": 0,
            "eligibleGpus": ["T4", "L4"],
            "freeCcuQuotaInfo": {"remainingTokens": "4000"},
        }

    monkeypatch.setattr(colab, "_fetch_raw_ccu_info", tracking_fetch)

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        cur_cfg = cfg_mod.load_config().model_dump()

        # Prime cache
        r1 = client.get("/api/colab/quota")
        assert r1.status_code == 200 and r1.json()["available"] is True
        assert len(seen_proxies) == 1

        # Cached on non-force GET
        r2 = client.get("/api/colab/quota")
        assert r2.status_code == 200 and len(seen_proxies) == 1

        # Change only proxy_url while keeping gpu_type identical -> invalidates quota cache
        cur_cfg["proxy_url"] = "http://127.0.0.1:8899"
        p1 = client.put("/api/config", json=cur_cfg, headers=HDRS)
        assert p1.status_code == 200
        r3 = client.get("/api/colab/quota")
        assert r3.status_code == 200 and len(seen_proxies) == 2
        assert seen_proxies[-1] == "http://127.0.0.1:8899"

        # Change unrelated field (download_dir / music_dir) -> keeps quota cache & epoch intact
        epoch_before_unrelated = colab._quota_epoch
        cur_cfg["folders"]["music_dir"] = "music-v2"
        p2 = client.put("/api/config", json=cur_cfg, headers=HDRS)
        assert p2.status_code == 200
        assert colab._quota_epoch == epoch_before_unrelated
        r4 = client.get("/api/colab/quota")
        assert r4.status_code == 200 and len(seen_proxies) == 2

        # Change gpu_type -> invalidates quota cache and bumps _quota_epoch BEFORE next GET
        epoch_before_gpu_change = colab._quota_epoch
        cur_cfg["gpu_type"] = "L4"
        p3 = client.put("/api/config", json=cur_cfg, headers=HDRS)
        assert p3.status_code == 200
        assert colab._quota_epoch > epoch_before_gpu_change
        assert colab._quota_cache is None
        r5 = client.get("/api/colab/quota")
        assert r5.status_code == 200 and len(seen_proxies) == 3
        assert r5.json()["target_gpu"] == "L4"


def test_probe_keyring_error_falls_back_to_legacy_and_never_writes_keyring(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    import sys

    colab: ColabManager = isolated_env["colab"]
    tmp_path: Path = isolated_env["tmp_path"]
    cfg = cfg_mod.load_config().model_copy(update={"proxy_url": ""})
    legacy_file = tmp_path / "legacy_creds.json"
    legacy_file.write_text('{"token": "legacy-tok", "refresh_token": "legacy-rt"}', encoding="utf-8")

    stub_pkg = tmp_path / "stub_legacy_site"
    (stub_pkg / "colab_cli").mkdir(parents=True)
    (stub_pkg / "google" / "auth" / "transport").mkdir(parents=True)
    (stub_pkg / "google" / "oauth2").mkdir(parents=True)
    (stub_pkg / "colab_cli" / "__init__.py").write_text("", encoding="utf-8")
    (stub_pkg / "colab_cli" / "auth.py").write_text(
        f"LEGACY_TOKEN_PATH = {json.dumps(str(legacy_file))}\n"
        "def _get_token_from_keyring():\n"
        "    raise RuntimeError('keyring backend locked')\n"
        "def _save_token_to_keyring(_v):\n"
        "    raise AssertionError('probe must never write back to keyring')\n",
        encoding="utf-8",
    )
    (stub_pkg / "colab_cli" / "client.py").write_text(
        "TUN_ENDPOINT = '/tun/m'\nclass Prod:\n    domain = 'https://colab.research.google.com'\n",
        encoding="utf-8",
    )
    (stub_pkg / "google" / "__init__.py").write_text("", encoding="utf-8")
    (stub_pkg / "google" / "auth" / "__init__.py").write_text("", encoding="utf-8")
    (stub_pkg / "google" / "auth" / "transport" / "__init__.py").write_text("", encoding="utf-8")
    (stub_pkg / "google" / "auth" / "transport" / "requests.py").write_text(
        "class Request: pass\n"
        "class _Resp:\n"
        "    ok = True\n    status_code = 200\n    reason = 'OK'\n"
        "    text = '{\"currentBalance\": 0, \"consumptionRateHourly\": 0, \"assignmentsCount\": 0, \"eligibleGpus\": [\"T4\"]}'\n"
        "class AuthorizedSession:\n"
        "    def __init__(self, creds):\n        assert creds.valid is True\n"
        "    def get(self, *_a, **_kw):\n        return _Resp()\n",
        encoding="utf-8",
    )
    (stub_pkg / "google" / "oauth2" / "__init__.py").write_text("", encoding="utf-8")
    (stub_pkg / "google" / "oauth2" / "credentials.py").write_text(
        "class Credentials:\n"
        "    def __init__(self):\n"
        "        self.valid = False\n        self.expired = True\n        self.refresh_token = 'legacy-rt'\n"
        "    def refresh(self, _req):\n        self.valid = True\n"
        "    def to_json(self):\n        return '{\"token\": \"refreshed\"}'\n"
        "    @classmethod\n    def from_authorized_user_info(cls, _info):\n        return cls()\n"
        "    @classmethod\n    def from_authorized_user_file(cls, _path):\n        return cls()\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("PYTHONPATH", str(stub_pkg))
    monkeypatch.setattr(colab, "_resolve_colab_python", lambda _cfg=None: asyncio.sleep(0, result=sys.executable))

    # Keyring failed + valid legacy file -> succeeds without calling _save_token_to_keyring
    raw = asyncio.run(colab._fetch_raw_ccu_info(cfg))
    assert raw["eligibleGpus"] == ["T4"]

    # Keyring failed + no legacy file -> raises probe failure (not _ColabNotLoggedInError)
    legacy_file.unlink()
    with pytest.raises(RuntimeError, match="keyring backend locked"):
        asyncio.run(colab._fetch_raw_ccu_info(cfg))


def test_transient_whoami_failure_does_not_block_forced_quota_probe(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]
    cfg = cfg_mod.load_config()
    monkeypatch.setattr(colab, "is_installed", lambda: True)

    colab._last_failed_status = (
        time.time(),
        {"installed": True, "logged_in": False, "error": "transient network hiccup"},
    )
    assert colab._is_known_logged_out() is False

    called = {"n": 0}

    async def fake_fetch(_cfg):
        called["n"] += 1
        return {
            "currentBalance": 0,
            "consumptionRateHourly": 0,
            "assignmentsCount": 0,
            "eligibleGpus": ["T4"],
            "freeCcuQuotaInfo": {"remainingTokens": "2000"},
        }

    monkeypatch.setattr(colab, "_fetch_raw_ccu_info", fake_fetch)
    res = asyncio.run(colab.get_quota_info(cfg, force=True))
    assert res["available"] is True
    assert called["n"] == 1


def test_probe_setup_error_clears_python_cache_and_falls_back_while_not_logged_in_does_not(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    import sys

    colab: ColabManager = isolated_env["colab"]
    tmp_path: Path = isolated_env["tmp_path"]
    cfg = cfg_mod.load_config().model_copy(update={"proxy_url": ""})
    monkeypatch.setattr(colab, "is_installed", lambda: True)

    # Case A: python exists, google imports succeed, colab_cli import fails -> probe_setup_error -> fallback to `colab usage`
    stub_missing = tmp_path / "stub_missing_site"
    (stub_missing / "google" / "auth" / "transport").mkdir(parents=True)
    (stub_missing / "google" / "oauth2").mkdir(parents=True)
    (stub_missing / "google" / "__init__.py").write_text("", encoding="utf-8")
    (stub_missing / "google" / "auth" / "__init__.py").write_text("", encoding="utf-8")
    (stub_missing / "google" / "auth" / "transport" / "__init__.py").write_text("", encoding="utf-8")
    (stub_missing / "google" / "auth" / "transport" / "requests.py").write_text(
        "class AuthorizedSession: pass\nclass Request: pass\n",
        encoding="utf-8",
    )
    (stub_missing / "google" / "oauth2" / "__init__.py").write_text("", encoding="utf-8")
    (stub_missing / "google" / "oauth2" / "credentials.py").write_text("class Credentials: pass\n", encoding="utf-8")
    (stub_missing / "colab_cli.py").write_text("raise ModuleNotFoundError('No module named colab_cli')\n", encoding="utf-8")

    monkeypatch.setenv("PYTHONPATH", str(stub_missing))
    colab._colab_python_cache = sys.executable
    monkeypatch.setattr(colab, "_resolve_colab_python", lambda _cfg=None: asyncio.sleep(0, result=sys.executable))

    usage_calls = {"n": 0}

    async def fake_usage(_cfg, args, **_kw):
        usage_calls["n"] += 1
        assert args == ["usage"]
        return 0, "Current balance: 10.00 compute units\nUsage rate: 2.00/hr\nActive assignments: 1\n"

    monkeypatch.setattr(colab, "_run_simple", fake_usage)
    raw = asyncio.run(colab._fetch_raw_ccu_info(cfg))
    assert raw["_source"] == "colab_usage_cli"
    assert usage_calls["n"] == 1
    assert colab._colab_python_cache is None

    # Case B: spawn FileNotFoundError -> clears cache & falls back to `colab usage`
    colab._colab_python_cache = str(tmp_path / "missing_python.exe")
    monkeypatch.setattr(
        colab,
        "_resolve_colab_python",
        lambda _cfg=None: asyncio.sleep(0, result=str(tmp_path / "missing_python.exe")),
    )
    raw2 = asyncio.run(colab._fetch_raw_ccu_info(cfg))
    assert raw2["_source"] == "colab_usage_cli"
    assert usage_calls["n"] == 2
    assert colab._colab_python_cache is None

    # Case C: genuine `not_logged_in` must NOT fall back to `colab usage`
    stub_logged_out = tmp_path / "stub_logged_out_site"
    (stub_logged_out / "colab_cli").mkdir(parents=True)
    (stub_logged_out / "google" / "auth" / "transport").mkdir(parents=True)
    (stub_logged_out / "google" / "oauth2").mkdir(parents=True)
    (stub_logged_out / "colab_cli" / "__init__.py").write_text("", encoding="utf-8")
    (stub_logged_out / "colab_cli" / "auth.py").write_text(
        "LEGACY_TOKEN_PATH = '/nonexistent_missing'\n"
        "def _get_token_from_keyring():\n    return None\n",
        encoding="utf-8",
    )
    (stub_logged_out / "colab_cli" / "client.py").write_text("TUN_ENDPOINT='/tun/m'\nclass Prod:\n    domain='https://x'\n", encoding="utf-8")
    (stub_logged_out / "google" / "__init__.py").write_text("", encoding="utf-8")
    (stub_logged_out / "google" / "auth" / "__init__.py").write_text("", encoding="utf-8")
    (stub_logged_out / "google" / "auth" / "transport" / "__init__.py").write_text("", encoding="utf-8")
    (stub_logged_out / "google" / "auth" / "transport" / "requests.py").write_text("class AuthorizedSession: pass\nclass Request: pass\n", encoding="utf-8")
    (stub_logged_out / "google" / "oauth2" / "__init__.py").write_text("", encoding="utf-8")
    (stub_logged_out / "google" / "oauth2" / "credentials.py").write_text("class Credentials: pass\n", encoding="utf-8")

    monkeypatch.setenv("PYTHONPATH", str(stub_logged_out))
    monkeypatch.setattr(colab, "_resolve_colab_python", lambda _cfg=None: asyncio.sleep(0, result=sys.executable))
    q_logged_out = asyncio.run(colab.get_quota_info(cfg, force=True))
    assert q_logged_out["available"] is False
    assert q_logged_out["reason"] == "not_logged_in"
    assert usage_calls["n"] == 2


def test_resolve_active_gpu_hardware_gates_block_stale_synthetic_and_orphan(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]
    cfg = cfg_mod.load_config()
    monkeypatch.setattr(colab, "is_installed", lambda: True)

    async def gpu_sample(_cfg):
        return {
            "currentBalance": 0,
            "consumptionRateHourly": 1.6,
            "assignmentsCount": 1,
            "eligibleGpus": ["T4"],
            "freeCcuQuotaInfo": {"remainingTokens": "4000"},
        }

    monkeypatch.setattr(colab, "_fetch_raw_ccu_info", gpu_sample)

    # Stale snapshot (> 60s old)
    colab.gpu_active = True
    colab.orphan_endpoints = []
    colab._status_cache_is_synthetic = False
    colab._status_cache = (time.time() - 65.0, {"logged_in": True, "session_active": True, "session_hardware": "T4"})
    asyncio.run(colab.get_quota_info(cfg, force=True))
    assert "T4" not in colab._observed_gpu_rates

    # Synthetic snapshot
    colab._status_cache = (time.time(), {"logged_in": True, "session_active": True, "session_hardware": "T4"})
    colab._status_cache_is_synthetic = True
    asyncio.run(colab.get_quota_info(cfg, force=True))
    assert "T4" not in colab._observed_gpu_rates

    # Orphans present
    colab._status_cache_is_synthetic = False
    colab.orphan_endpoints = [{"endpoint": "m-s-orphan", "hardware": "L4"}]
    asyncio.run(colab.get_quota_info(cfg, force=True))
    assert "T4" not in colab._observed_gpu_rates

    # gpu_active is False
    colab.orphan_endpoints = []
    colab.gpu_active = False
    asyncio.run(colab.get_quota_info(cfg, force=True))
    assert "T4" not in colab._observed_gpu_rates
    assert "observed_gpu_rates" not in reaper_mod.read_gpu_state()


def test_queued_lock_waiter_with_old_config_rejected_after_invalidation(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]
    old_cfg = cfg_mod.load_config().model_copy(update={"proxy_url": "http://127.0.0.1:7001"})
    monkeypatch.setattr(colab, "is_installed", lambda: True)

    first_entered = asyncio.Event()
    first_release = asyncio.Event()
    probed_proxies: list[str] = []

    async def gated_fetch(cfg: AppConfig):
        probed_proxies.append(cfg.proxy_url)
        if len(probed_proxies) == 1:
            first_entered.set()
            await first_release.wait()
        return {
            "currentBalance": 0,
            "consumptionRateHourly": 0,
            "assignmentsCount": 0,
            "eligibleGpus": ["T4"],
            "freeCcuQuotaInfo": {"remainingTokens": "4000"},
        }

    monkeypatch.setattr(colab, "_fetch_raw_ccu_info", gated_fetch)

    async def run_waiter_race() -> None:
        t1 = asyncio.create_task(colab.get_quota_info(old_cfg, force=True))
        await asyncio.wait_for(first_entered.wait(), timeout=2.0)

        # Waiter captures epoch BEFORE waiting on _quota_probe_lock
        t2 = asyncio.create_task(colab.get_quota_info(old_cfg, force=True))
        await asyncio.sleep(0.05)

        # Config changes (invalidate_quota_cache bumps _quota_epoch)
        colab.invalidate_quota_cache()
        first_release.set()

        r1, r2 = await asyncio.gather(t1, t2)
        assert r1["available"] is False and r1["reason"] == "stale"
        assert r2["available"] is False and r2["reason"] == "stale"
        # Waiter must reject immediately on acquiring lock without probing with old_cfg
        assert len(probed_proxies) == 1
        assert colab._quota_cache is None

    asyncio.run(run_waiter_race())


def test_running_t4_with_ineligible_target_gpu_a100_keeps_running_estimate(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]
    cfg_a100 = cfg_mod.load_config().model_copy(update={"gpu_type": "A100"})
    monkeypatch.setattr(colab, "is_installed", lambda: True)
    colab.gpu_active = True
    colab.orphan_endpoints = []
    colab._status_cache_is_synthetic = False
    colab._status_cache = (
        time.time(),
        {"logged_in": True, "session_active": True, "session_hardware": "T4"},
    )

    # Case A: live consumption rate > 0
    async def running_live(_cfg):
        return {
            "currentBalance": 0,
            "consumptionRateHourly": 1.5,
            "assignmentsCount": 1,
            "eligibleGpus": ["T4"],
            "ineligibleGpus": ["L4", "A100", "H100"],
            "freeCcuQuotaInfo": {"remainingTokens": "4500"},
        }

    monkeypatch.setattr(colab, "_fetch_raw_ccu_info", running_live)
    q_live = asyncio.run(colab.get_quota_info(cfg_a100, force=True))
    assert q_live["tier"] == "free"
    assert q_live["target_gpu"] == "A100"
    assert q_live["target_gpu_eligible"] is False
    assert q_live["estimate_mode"] == "live"
    assert q_live["estimated_hours"] == pytest.approx(3.0)

    # Case B: consumption rate still 0 right after startup, falls back to running T4 rate (1.5 observed above)
    async def running_zero_rate(_cfg):
        return {
            "currentBalance": 0,
            "consumptionRateHourly": 0,
            "assignmentsCount": 1,
            "eligibleGpus": ["T4"],
            "ineligibleGpus": ["L4", "A100", "H100"],
            "freeCcuQuotaInfo": {"remainingTokens": "4500"},
        }

    monkeypatch.setattr(colab, "_fetch_raw_ccu_info", running_zero_rate)
    q_startup = asyncio.run(colab.get_quota_info(cfg_a100, force=True))
    assert q_startup["tier"] == "free"
    assert q_startup["target_gpu"] == "A100"
    assert q_startup["target_gpu_eligible"] is False
    assert q_startup["estimate_mode"] == "observed_rate"
    assert q_startup["estimate_rate_used"] == pytest.approx(1.5)
    assert q_startup["estimated_hours"] == pytest.approx(3.0)


def test_stop_all_orphan_timeout_clears_caches_emits_refresh_and_returns_504(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]
    hub: LogHub = isolated_env["hub"]
    monkeypatch.setattr(colab, "is_installed", lambda: True)
    monkeypatch.setattr(colab, "_resolve_colab_bin", lambda: "colab")

    colab.drive_mounted = True
    colab.orphan_endpoints = [
        {"endpoint": "m-s-orphan-1", "hardware": "T4"},
        {"endpoint": "m-s-orphan-2", "hardware": "L4"},
    ]
    colab._status_cache = (time.time(), {"logged_in": True, "session_active": True, "session_hardware": "T4"})
    colab._quota_cache = (time.time(), {"available": True, "tier": "free", "target_gpu": "T4"})

    events: list[str] = []
    orig_emit = hub.emit_event
    monkeypatch.setattr(hub, "emit_event", lambda name, data: (events.append(name), orig_emit(name, data)))

    stopped_eps: list[str] = []

    async def fake_stop_run(_cfg, args, **_kw):
        if args == ["stop", "--all"]:
            return 0, "Stopped managed sessions"
        if args == ["sessions"]:
            return 0, "[?] m-s-orphan-1 | Hardware: T4\n[?] m-s-orphan-2 | Hardware: L4"
        if args[:2] == ["stop", "-s"]:
            ep = args[2]
            stopped_eps.append(ep)
            if ep == "m-s-orphan-1":
                raise TimeoutError("orphan stop timed out")
            return 0, f"Stopped {ep}"
        return 0, ""

    monkeypatch.setattr(colab, "_run_simple", fake_stop_run)

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        r = client.post("/api/session/stop?stop_all=true", headers=HDRS)
        assert r.status_code == 504
        assert stopped_eps == ["m-s-orphan-1", "m-s-orphan-2"]
        assert colab._quota_cache is None
        assert colab._status_cache is None
        assert colab.drive_mounted is False
        assert colab.orphan_detected is True
        assert [x["endpoint"] for x in colab.orphan_endpoints] == ["m-s-orphan-1"]
        assert "status_refresh" in events


def test_running_unverified_gpu_never_borrows_target_gpu_rate(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]
    cfg_a100 = cfg_mod.load_config().model_copy(update={"gpu_type": "A100"})
    monkeypatch.setattr(colab, "is_installed", lambda: True)

    async def running_zero_rate_a100_eligible(_cfg):
        return {
            "currentBalance": 0,
            "consumptionRateHourly": 0,
            "assignmentsCount": 1,
            "eligibleGpus": ["T4", "A100"],
            "ineligibleGpus": [],
            "freeCcuQuotaInfo": {"remainingTokens": "11800"},
        }

    monkeypatch.setattr(colab, "_fetch_raw_ccu_info", running_zero_rate_a100_eligible)

    # Synthetic / drive-mount running state (active_hw is unverified) + target_gpu=A100 (eligible)
    colab.gpu_active = True
    colab.orphan_endpoints = []
    colab._status_cache_is_synthetic = True
    colab._status_cache = (
        time.time(),
        {"logged_in": True, "session_active": True, "session_hardware": "T4"},
    )
    q_running = asyncio.run(colab.get_quota_info(cfg_a100, force=True))
    assert q_running["available"] is True
    assert q_running["tier"] == "free"
    assert q_running["target_gpu_eligible"] is True
    assert q_running["estimate_mode"] == "none"
    assert q_running["estimated_hours"] is None

    # Standby (not running) still uses target_gpu default/observed rate
    colab.gpu_active = False
    colab._status_cache_is_synthetic = False
    colab._status_cache = (time.time(), {"logged_in": True, "session_active": False, "session_hardware": ""})

    async def standby_a100_eligible(_cfg):
        return {
            "currentBalance": 0,
            "consumptionRateHourly": 0,
            "assignmentsCount": 0,
            "eligibleGpus": ["T4", "A100"],
            "ineligibleGpus": [],
            "freeCcuQuotaInfo": {"remainingTokens": "11800"},
        }

    monkeypatch.setattr(colab, "_fetch_raw_ccu_info", standby_a100_eligible)
    q_standby = asyncio.run(colab.get_quota_info(cfg_a100, force=True))
    assert q_standby["estimate_mode"] == "default_rate"
    assert q_standby["estimate_rate_used"] == pytest.approx(11.8)
    assert q_standby["estimated_hours"] == pytest.approx(1.0)


def test_quota_respects_ttl_while_status_probe_lock_held(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]
    cfg = cfg_mod.load_config()
    monkeypatch.setattr(colab, "is_installed", lambda: True)

    class _TimeoutLock:
        def locked(self) -> bool:
            return True

        async def acquire(self) -> bool:
            raise asyncio.TimeoutError()

        def release(self) -> None:
            pass

    monkeypatch.setattr(colab, "_status_probe_lock", _TimeoutLock())

    fetch_calls = {"n": 0}

    async def never_called(_cfg):
        fetch_calls["n"] += 1
        return {}

    monkeypatch.setattr(colab, "_fetch_raw_ccu_info", never_called)

    # Expired cache (> 60s) must NOT be served while _status_probe_lock is held; timeout yields retryable busy
    colab._quota_cache = (
        time.time() - 120.0,
        {"available": True, "tier": "free", "target_gpu": "T4", "effective_cu": 4.0},
    )
    colab._last_failed_quota = None
    q_expired = asyncio.run(colab.get_quota_info(cfg, force=False))
    assert q_expired["available"] is False
    assert q_expired["reason"] == "busy"
    assert colab._last_failed_quota is None
    assert fetch_calls["n"] == 0

    # Fresh cache (< 60s) hits immediately without acquiring _status_probe_lock
    colab._quota_cache = (
        time.time() - 5.0,
        {"available": True, "tier": "free", "target_gpu": "T4", "effective_cu": 4.0},
    )
    q_fresh = asyncio.run(colab.get_quota_info(cfg, force=False))
    assert q_fresh["available"] is True
    assert q_fresh["effective_cu"] == 4.0
    assert fetch_calls["n"] == 0


def test_forced_not_logged_in_retires_stale_success_quota_cache(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]
    monkeypatch.setattr(colab, "is_installed", lambda: True)

    async def signed_in_probe(_cfg):
        return {
            "currentBalance": 12.0,
            "consumptionRateHourly": 0.0,
            "assignmentsCount": 0,
            "eligibleGpus": ["T4"],
        }

    monkeypatch.setattr(colab, "_fetch_raw_ccu_info", signed_in_probe)
    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        r1 = client.get("/api/colab/quota?force=true")
        assert r1.status_code == 200 and r1.json()["available"] is True

        async def logged_out_probe(_cfg):
            raise cm_mod._ColabNotLoggedInError("尚未登录 Colab 账号")

        monkeypatch.setattr(colab, "_fetch_raw_ccu_info", logged_out_probe)
        r2 = client.get("/api/colab/quota?force=true")
        assert r2.status_code == 200
        assert r2.json()["available"] is False
        assert r2.json()["reason"] == "not_logged_in"
        assert colab._quota_cache is None

        # Immediate non-force GET must return not_logged_in, NOT old cached success
        r3 = client.get("/api/colab/quota")
        assert r3.status_code == 200
        assert r3.json()["available"] is False
        assert r3.json()["reason"] == "not_logged_in"


def test_parse_nonneg_float_overflow_and_build_payload_failure_cached_without_rate_pollution(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    assert cm_mod._parse_nonneg_float(10**310, default=0.0) == 0.0
    assert cm_mod._parse_nonneg_float("1e500", default=1.5) == 1.5

    colab: ColabManager = isolated_env["colab"]
    cfg = cfg_mod.load_config()
    monkeypatch.setattr(colab, "is_installed", lambda: True)
    colab.gpu_active = True
    colab.orphan_endpoints = []
    colab._status_cache_is_synthetic = False
    colab._status_cache = (
        time.time(),
        {"logged_in": True, "session_active": True, "session_hardware": "T4"},
    )

    async def sample_raw(_cfg):
        return {
            "currentBalance": 10**310,
            "consumptionRateHourly": 1.6,
            "assignmentsCount": 1,
            "eligibleGpus": ["T4"],
            "freeCcuQuotaInfo": {"remainingTokens": "4000"},
        }

    monkeypatch.setattr(colab, "_fetch_raw_ccu_info", sample_raw)

    # First ensure malformed currentBalance 10**310 normalizes cleanly without OverflowError
    q_ok = asyncio.run(colab.get_quota_info(cfg, force=True))
    assert q_ok["available"] is True
    assert q_ok["balance_cu"] == 0.0

    # Now verify _build_quota_payload exception enters _last_failed_quota and keeps _quota_cache None & rates clean
    colab.invalidate_quota_cache()
    colab._observed_gpu_rates.clear()

    def broken_build(_raw, _cfg):
        raise ValueError("malformed quota payload Bearer secret_tok")

    monkeypatch.setattr(colab, "_build_quota_payload", broken_build)
    q_err = asyncio.run(colab.get_quota_info(cfg, force=True))
    assert q_err["available"] is False
    assert q_err["reason"] == "probe_failed"
    assert "secret_tok" not in str(q_err.get("error") or "")
    assert colab._quota_cache is None
    assert colab._last_failed_quota is not None
    assert "T4" not in colab._observed_gpu_rates


def test_account_status_sync_invalidates_quota_on_switch_or_external_logout(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]
    cfg = cfg_mod.load_config()
    monkeypatch.setattr(colab, "is_installed", lambda: True)

    state = {"email": "UserA@Example.com", "logged_in": True}

    async def fake_run(_cfg, args, **_kw):
        if args == ["whoami"]:
            if state["logged_in"]:
                return 0, f"Email: {state['email']}\nExpires in: 1 hour\n"
            return 1, "Please login at https://accounts.google.com"
        if args == ["sessions"]:
            return 0, ""
        return 0, ""

    monkeypatch.setattr(colab, "_run_simple", fake_run)

    # Account A signed in + quota cached
    asyncio.run(colab.get_account_status(cfg, force=True, fast=False))
    colab._quota_cache = (time.time(), {"available": True, "tier": "free", "target_gpu": "T4"})
    epoch_a = colab._quota_epoch

    # Same account refresh (including case difference) keeps quota cache & epoch intact
    state["email"] = "usera@example.com"
    asyncio.run(colab.get_account_status(cfg, force=True, fast=False))
    assert colab._quota_cache is not None
    assert colab._quota_epoch == epoch_a

    # Switch to Account B -> invalidates quota cache and bumps epoch
    state["email"] = "userb@example.com"
    asyncio.run(colab.get_account_status(cfg, force=True, fast=False))
    assert colab._quota_cache is None
    assert colab._quota_epoch > epoch_a

    # Populate quota under Account B, then external logout -> invalidates quota cache & clears email
    colab._quota_cache = (time.time(), {"available": True, "tier": "free", "target_gpu": "T4"})
    epoch_b = colab._quota_epoch
    state["logged_in"] = False
    asyncio.run(colab.get_account_status(cfg, force=True, fast=False))
    assert colab._quota_cache is None
    assert colab._quota_epoch > epoch_b
    assert colab._quota_account_email == ""


def test_stop_all_orphan_spawn_error_and_timeout_clean_up_all_remaining(
    isolated_env, monkeypatch: pytest.MonkeyPatch
):
    colab: ColabManager = isolated_env["colab"]
    hub: LogHub = isolated_env["hub"]
    monkeypatch.setattr(colab, "is_installed", lambda: True)
    monkeypatch.setattr(colab, "_resolve_colab_bin", lambda: "colab")

    colab.drive_mounted = True
    colab.orphan_endpoints = [
        {"endpoint": "m-s-orphan-1", "hardware": "T4"},
        {"endpoint": "m-s-orphan-2", "hardware": "L4"},
        {"endpoint": "m-s-orphan-3", "hardware": "T4"},
    ]
    colab._status_cache = (time.time(), {"logged_in": True, "session_active": True, "session_hardware": "T4"})
    colab._quota_cache = (time.time(), {"available": True, "tier": "free", "target_gpu": "T4"})

    events: list[str] = []
    orig_emit = hub.emit_event
    monkeypatch.setattr(hub, "emit_event", lambda name, data: (events.append(name), orig_emit(name, data)))

    stopped_eps: list[str] = []

    async def fake_stop_run(_cfg, args, **_kw):
        if args == ["stop", "--all"]:
            return 0, "Stopped managed sessions"
        if args == ["sessions"]:
            return 0, (
                "[?] m-s-orphan-1 | Hardware: T4\n"
                "[?] m-s-orphan-2 | Hardware: L4\n"
                "[?] m-s-orphan-3 | Hardware: T4"
            )
        if args[:2] == ["stop", "-s"]:
            ep = args[2]
            stopped_eps.append(ep)
            if ep == "m-s-orphan-1":
                raise TimeoutError("orphan-1 stop timed out")
            if ep == "m-s-orphan-2":
                raise FileNotFoundError("colab executable missing")
            return 0, f"Stopped {ep}"
        return 0, ""

    monkeypatch.setattr(colab, "_run_simple", fake_stop_run)

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        r = client.post("/api/session/stop?stop_all=true", headers=HDRS)
        assert r.status_code == 504
        assert stopped_eps == ["m-s-orphan-1", "m-s-orphan-2", "m-s-orphan-3"]
        assert colab._quota_cache is None
        assert colab._status_cache is None
        assert colab.drive_mounted is False
        assert colab.orphan_detected is True
        assert [x["endpoint"] for x in colab.orphan_endpoints] == ["m-s-orphan-1", "m-s-orphan-2"]
        assert "status_refresh" in events

