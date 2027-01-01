from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend import colab_manager as cm_mod
from backend import config as cfg_mod
from backend import drive_manager as dm_mod
from backend import gpu_reaper as reaper_mod
from backend.jobs import LogHub
import launcher


def test_frozen_resource_and_data_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    meipass = tmp_path / "meipass"
    meipass.mkdir()
    exe_dir = tmp_path / "portable_dir"
    exe_dir.mkdir()

    monkeypatch.delenv("AI_COVER_DATA_DIR", raising=False)
    monkeypatch.setattr(cfg_mod.sys, "frozen", True, raising=False)
    monkeypatch.setattr(cfg_mod.sys, "_MEIPASS", str(meipass), raising=False)
    monkeypatch.setattr(cfg_mod.sys, "executable", str(exe_dir / "ai-cover-workflow.exe"))

    assert cfg_mod.is_frozen() is True
    assert cfg_mod._resolve_resource_root() == meipass.resolve()

    if cfg_mod.os.name == "nt":
        monkeypatch.setattr(cfg_mod.sys, "platform", "win32")
        assert cfg_mod._resolve_data_root() == exe_dir.resolve()

        monkeypatch.setattr(cfg_mod, "_is_dir_writable", lambda _p: False)
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "localapp"))
        assert cfg_mod._resolve_data_root() == (tmp_path / "localapp" / "AICoverWorkflow").resolve()
    else:
        monkeypatch.setattr(cfg_mod.sys, "platform", "linux")
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
        assert cfg_mod._resolve_data_root() == (tmp_path / "xdg" / "ai-cover-workflow").resolve()

    monkeypatch.setattr(cfg_mod.sys, "platform", "darwin")
    assert cfg_mod._resolve_data_root() == (
        Path.home() / "Library" / "Application Support" / "AICoverWorkflow"
    ).resolve()

    monkeypatch.setenv("AI_COVER_DATA_DIR", str(tmp_path / "custom_data"))
    assert cfg_mod._resolve_data_root() == (tmp_path / "custom_data").resolve()


def test_bundled_colab_cli_and_rclone_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    hub = LogHub()
    colab = cm_mod.ColabManager(hub)
    gdrive = dm_mod.DriveManager(hub)

    monkeypatch.setattr(cm_mod.sys, "frozen", True, raising=False)
    monkeypatch.setattr(cm_mod.sys, "executable", str(tmp_path / "ai-cover-workflow.exe"))
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name == "colab_cli" else None)

    assert cm_mod.has_bundled_colab_cli() is True
    assert colab.is_installed() is True
    assert colab._resolve_colab_cmd() == [str(tmp_path / "ai-cover-workflow.exe"), "--colab-cli"]

    # Monkeypatching _resolve_colab_bin must still override bundled CLI
    monkeypatch.setattr(colab, "_resolve_colab_bin", lambda: "custom-colab")
    assert colab._resolve_colab_cmd() == ["custom-colab"]

    # Bundled rclone fallback in drive_manager
    bundled_bin_dir = tmp_path / "bundled_bin"
    bundled_bin_dir.mkdir()
    bin_name = "rclone.exe" if dm_mod.platform.system() == "Windows" else "rclone"
    bundled_rclone = bundled_bin_dir / bin_name
    bundled_rclone.write_text("stub", encoding="utf-8")

    monkeypatch.setattr(cfg_mod, "BUNDLED_BIN_DIR", bundled_bin_dir)
    monkeypatch.setattr(dm_mod, "RCLONE_BIN", tmp_path / "missing_bin" / bin_name)
    monkeypatch.setattr(dm_mod.shutil, "which", lambda _cmd: None)

    assert gdrive.is_installed() is True
    assert gdrive._resolve_rclone() == str(bundled_rclone)


def test_spawn_detached_gpu_reaper_uses_frozen_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(cfg_mod, "GPU_STATE_PATH", tmp_path / ".gpu_state.json")
    monkeypatch.setattr(cfg_mod, "GPU_REAPER_LOG_PATH", tmp_path / ".gpu_reaper.log")
    monkeypatch.setattr(cfg_mod, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(cfg_mod.sys, "frozen", True, raising=False)
    monkeypatch.setattr(cfg_mod.sys, "executable", str(tmp_path / "ai-cover-workflow.exe"))

    captured: dict[str, object] = {}

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return SimpleNamespace(pid=12345)

    monkeypatch.setattr(reaper_mod.subprocess, "Popen", fake_popen)
    proc = reaper_mod.spawn_detached_gpu_reaper("sess-1")
    assert proc is not None
    assert captured["cmd"] == [
        str(tmp_path / "ai-cover-workflow.exe"),
        "--gpu-reaper",
        "--session",
        "sess-1",
    ]


def test_launcher_dispatch_flags(monkeypatch: pytest.MonkeyPatch):
    called: list[object] = []

    monkeypatch.setattr(
        "backend.gpu_reaper.main",
        lambda args=None: called.append(("reaper", args)) or 0,
    )
    assert launcher.main(["--gpu-reaper", "--session", "demo"]) == 0
    assert called[-1] == ("reaper", ["--session", "demo"])

    monkeypatch.setattr(launcher, "_run_pick_folder", lambda init_dir: called.append(("pick", init_dir)) or 0)
    assert launcher.main(["--pick-folder", "G:/out"]) == 0
    assert called[-1] == ("pick", "G:/out")

    monkeypatch.setattr(launcher, "_run_colab_cli", lambda args: called.append(("colab", args)) or 0)
    assert launcher.main(["--colab-cli", "usage"]) == 0
    assert called[-1] == ("colab", ["usage"])

    monkeypatch.setattr(launcher, "_run_ccu_probe", lambda: called.append(("ccu",)) or 0)
    assert launcher.main(["--ccu-probe"]) == 0
    assert called[-1] == ("ccu",)
