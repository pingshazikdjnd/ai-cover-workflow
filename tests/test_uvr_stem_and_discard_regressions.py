from __future__ import annotations

import asyncio
import json
import re
import shutil
import subprocess
import sys
import types
import weakref
from pathlib import Path
from typing import Any, Optional

import pytest
from fastapi.testclient import TestClient

from backend import config as cfg_mod
from backend import drive_manager as dm_mod
from backend import server as srv_mod
from backend.config import AppConfig, UVRModelsConfig, normalize_uvr_stem_tag, validate_uvr_stem_tag
from backend.drive_manager import DriveManager
from backend.jobs import LogHub
from colab_scripts import run_uvr_pipeline as uvr_mod

ROOT = Path(__file__).resolve().parent.parent
CSRF_HEADERS = {"X-Requested-With": "ai-cover-console"}


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg_file = tmp_path / "config.json"
    dl_dir = tmp_path / "downloads"
    dl_dir.mkdir(parents=True, exist_ok=True)
    orig_cfg = AppConfig(download_dir=str(dl_dir))
    cfg_file.write_text(json.dumps(orig_cfg.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")

    monkeypatch.setattr(cfg_mod, "CONFIG_PATH", cfg_file)
    rclone_conf = tmp_path / "rclone.conf"
    monkeypatch.setattr(cfg_mod, "RCLONE_CONF", rclone_conf)
    monkeypatch.setattr(dm_mod, "RCLONE_CONF", rclone_conf)
    monkeypatch.setattr(cfg_mod, "GPU_STATE_PATH", tmp_path / ".gpu_state.json")
    monkeypatch.setattr(cfg_mod, "GPU_REAPER_LOG_PATH", tmp_path / ".gpu_reaper.log")
    monkeypatch.setattr(cfg_mod, "DOWNLOADS_DIR", dl_dir)
    monkeypatch.setattr(srv_mod, "DOWNLOADS_DIR", dl_dir)
    monkeypatch.setattr(cfg_mod, "UPLOAD_TMP_DIR", tmp_path / ".tmp_uploads")
    monkeypatch.setattr(srv_mod, "UPLOAD_TMP_DIR", tmp_path / ".tmp_uploads")
    monkeypatch.setattr(srv_mod, "_shutdown_triggered", False)
    monkeypatch.setattr(srv_mod, "spawn_detached_gpu_reaper", lambda *_a, **_kw: None)

    fresh_hub = LogHub()
    fresh_colab = srv_mod.ColabManager(fresh_hub)
    fresh_gdrive = DriveManager(fresh_hub)
    monkeypatch.setattr(srv_mod, "hub", fresh_hub)
    monkeypatch.setattr(srv_mod, "colab", fresh_colab)
    monkeypatch.setattr(srv_mod, "gdrive", fresh_gdrive)

    yield {
        "tmp_path": tmp_path,
        "cfg_file": cfg_file,
        "dl_dir": dl_dir,
        "hub": fresh_hub,
        "colab": fresh_colab,
        "gdrive": fresh_gdrive,
    }


def _load_worker_ns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    separator_cls: type,
    job_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    torch_stub = types.ModuleType("torch")
    torch_stub.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: False,
        get_device_name=lambda _idx: "CPU",
        empty_cache=lambda: None,
    )

    sep_mod = types.ModuleType("audio_separator.separator")
    sep_mod.Separator = separator_cls  # type: ignore[attr-defined]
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
    job_cfg_path = tmp_path / "_uvr_job_config.json"
    if job_cfg is not None:
        job_cfg_path.write_text(json.dumps(job_cfg, ensure_ascii=False), encoding="utf-8")

    patched = (
        uvr_mod.WORKER_SOURCE
        .replace('Path("/tmp/uvr_models")', f"Path({str(model_dir)!r})")
        .replace('Path("/tmp/uvr_stage_in")', f"Path({str(tmp_in)!r})")
        .replace('Path("/tmp/uvr_stage_out")', f"Path({str(tmp_out)!r})")
        .replace('Path("/tmp/_uvr_job_config.json")', f"Path({str(job_cfg_path)!r})")
    )
    ns: dict[str, Any] = {}
    exec(compile(patched, "worker_uvr_stem_discard_test.py", "exec"), ns)
    ns["_TEST_JOB_CFG_PATH"] = job_cfg_path
    ns["_TEST_TMP_OUT"] = tmp_out
    return ns


def _make_base_job_cfg(drive_root: Path, batch: str = "b1", uvr_overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    uvr = {
        "stage1_vocal_model": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        "stage2_karaoke_model": "bs_roformer_karaoke_anvuew.ckpt",
        "stage3_dereverb_model": "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt",
        "output_format": "WAV",
        "stage1_discard_filtered": False,
        "stage2_discard_filtered": False,
        "stage3_discard_filtered": False,
        "stage1_stem_tag": "",
        "stage2_stem_tag": "",
        "stage3_stem_tag": "",
    }
    if uvr_overrides:
        uvr.update(uvr_overrides)
    return {
        "folders": {
            "drive_root": str(drive_root),
            "music_dir": "music",
            "vocal_sep_dir": "Vocal and Instrumental Separation",
            "deharmony_dir": "De-harmony",
            "dereverb_dir": "De-reverb",
            "output_dir": "推理后音频",
            "applio_backup_dir": "ApplioBackup",
        },
        "uvr": uvr,
        "batch_name": batch,
        "overwrite": False,
        "stages": [1, 2, 3],
    }


def _run_main_json(ns: dict[str, Any], capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    capsys.readouterr()
    ns["_run_main"]()
    out = capsys.readouterr().out
    start = out.index("___JSON_START___") + len("___JSON_START___")
    end = out.index("___JSON_END___")
    return json.loads(out[start:end].strip())


# ==============================================================================
# 1. 配置兼容性、归一化与服务端校验
# ==============================================================================


def test_config_compat_normalization_and_validation(isolated_env):
    cfg_file: Path = isolated_env["cfg_file"]
    legacy_payload = {
        "proxy_url": "",
        "rclone_remote": "gdrive",
        "session_name": "ai-cover",
        "uvr": {
            "stage1_vocal_model": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
            "stage2_karaoke_model": "bs_roformer_karaoke_anvuew.ckpt",
            "stage3_dereverb_model": "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt",
            "output_format": "WAV",
        },
    }
    cfg_file.write_text(json.dumps(legacy_payload, ensure_ascii=False), encoding="utf-8")

    loaded = cfg_mod.load_config()
    assert cfg_mod.consume_config_warning() is None
    assert not cfg_file.with_name("config.json.bak").exists()
    assert loaded.uvr.stage1_discard_filtered is False
    assert loaded.uvr.stage2_discard_filtered is False
    assert loaded.uvr.stage3_discard_filtered is False
    assert loaded.uvr.stage1_stem_tag == ""
    assert loaded.uvr.stage2_stem_tag == ""
    assert loaded.uvr.stage3_stem_tag == ""

    # Even legacy config with weird slash/parens in stem tag won't trigger .bak on load_config
    legacy_payload["uvr"]["stage1_stem_tag"] = " (Vocals) "
    legacy_payload["uvr"]["stage3_stem_tag"] = "（noreverb）"
    cfg_file.write_text(json.dumps(legacy_payload, ensure_ascii=False), encoding="utf-8")
    loaded2 = cfg_mod.load_config()
    assert cfg_mod.consume_config_warning() is None
    assert loaded2.uvr.stage1_stem_tag == "Vocals"
    assert loaded2.uvr.stage3_stem_tag == "noreverb"

    # Helper unit checks
    assert normalize_uvr_stem_tag("  (Vocals)  ") == "Vocals"
    assert normalize_uvr_stem_tag("（noreverb）") == "noreverb"
    assert validate_uvr_stem_tag("  ", "阶段 1") == ""
    assert validate_uvr_stem_tag("（No Reverb）", "阶段 3") == "No Reverb"

    # config.example.json includes all 6 new fields with safe defaults
    example_data = json.loads((ROOT / "config.example.json").read_text(encoding="utf-8"))
    for k, expected in (
        ("stage1_discard_filtered", False),
        ("stage2_discard_filtered", False),
        ("stage3_discard_filtered", False),
        ("stage1_stem_tag", ""),
        ("stage2_stem_tag", ""),
        ("stage3_stem_tag", ""),
    ):
        assert example_data["uvr"][k] == expected

    # PUT /api/config normalization + 400 validation errors
    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        base_cfg = client.get("/api/config").json()["config"]
        base_cfg["uvr"]["stage1_stem_tag"] = "(Vocals)"
        base_cfg["uvr"]["stage3_stem_tag"] = "（noreverb）"
        base_cfg["uvr"]["stage2_discard_filtered"] = True
        r_ok = client.put("/api/config", json=base_cfg, headers=CSRF_HEADERS)
        assert r_ok.status_code == 200
        saved_uvr = r_ok.json()["config"]["uvr"]
        assert saved_uvr["stage1_stem_tag"] == "Vocals"
        assert saved_uvr["stage3_stem_tag"] == "noreverb"
        assert saved_uvr["stage2_discard_filtered"] is True

        for bad_tag in (
            "voc\nals",
            "vocals\n",
            "\n",
            "voc/als",
            "voc\\als",
            "../vocals",
            "(a)(b)",
            "a" * 65,
        ):
            bad_cfg = json.loads(json.dumps(base_cfg))
            bad_cfg["uvr"]["stage1_stem_tag"] = bad_tag
            r_bad = client.put("/api/config", json=bad_cfg, headers=CSRF_HEADERS)
            assert r_bad.status_code == 400, f"expected 400 for {bad_tag!r}, got {r_bad.status_code}: {r_bad.text}"
            detail = r_bad.json()["detail"]
            assert isinstance(detail, str) and "阶段 1" in detail


# ==============================================================================
# 2. 单轨模式：3 阶段全开 + 多轨 MDXC 忽略 output_single_stem 兜底硬丢弃
# ==============================================================================


def test_single_stem_discard_filtered_all_stages_and_multistem_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    drive_root = tmp_path / "MyDrive"
    music_dir = drive_root / "music" / "b1"
    music_dir.mkdir(parents=True, exist_ok=True)
    (music_dir / "song1.wav").write_bytes(b"RIFF" + b"\x01" * 4096)

    init_kwargs_log: list[dict[str, Any]] = []
    assigned_single_stems: list[tuple[str, Any]] = []

    class SingleStemAwareSeparator:
        def __init__(
            self,
            model_file_dir: str,
            output_dir: str,
            output_format: str,
            output_single_stem: Optional[str] = None,
        ) -> None:
            self.output_dir = Path(output_dir)
            self.output_format = output_format.lower()
            self.output_single_stem = output_single_stem
            self.model_filename = ""
            self.model_instance: Any = None
            init_kwargs_log.append({"output_single_stem": output_single_stem})

        def load_model(self, model_filename: str) -> None:
            self.model_filename = model_filename
            if "karaoke" in model_filename:
                self.model_instance = types.SimpleNamespace(
                    primary_stem_name="Vocals",
                    secondary_stem_name="Backing",
                    output_single_stem=self.output_single_stem,
                    model_data={"training": {"instruments": ["Vocals", "Backing"]}},
                )
            elif "dereverb" in model_filename:
                self.model_instance = types.SimpleNamespace(
                    primary_stem_name="noreverb",
                    secondary_stem_name="reverb",
                    output_single_stem=self.output_single_stem,
                    model_data={"training": {"instruments": ["noreverb", "reverb"]}},
                )
            else:
                self.model_instance = types.SimpleNamespace(
                    primary_stem_name="Vocals",
                    secondary_stem_name="Instrumental",
                    output_single_stem=self.output_single_stem,
                    model_data={"training": {"instruments": ["Vocals", "Instrumental"]}},
                )

        def separate(self, input_audio_path: str) -> list[str]:
            stem = Path(input_audio_path).stem
            model_tag = Path(self.model_filename).stem
            assigned_single_stems.append((self.model_filename, self.output_single_stem))
            assert self.output_single_stem is not None
            out_f = self.output_dir / f"{stem}_({self.output_single_stem})_{model_tag}.{self.output_format}"
            out_f.write_bytes(b"RIFF" + b"\x02" * 4096)
            return [str(out_f)]

    job_cfg = _make_base_job_cfg(
        drive_root,
        uvr_overrides={
            "stage1_discard_filtered": True,
            "stage2_discard_filtered": True,
            "stage3_discard_filtered": True,
            "stage1_stem_tag": "Vocals",
            "stage2_stem_tag": "",
            "stage3_stem_tag": "",
        },
    )
    ns = _load_worker_ns(tmp_path, monkeypatch, SingleStemAwareSeparator, job_cfg)
    ns["_run_main"]()

    # Stage 1 had explicit stem_tag -> passed to __init__; Stages 2/3 empty -> aligned post-load_model
    assert init_kwargs_log == [
        {"output_single_stem": "Vocals"},
        {"output_single_stem": None},
        {"output_single_stem": None},
    ]
    assert assigned_single_stems == [
        ("model_bs_roformer_ep_317_sdr_12.9755.ckpt", "Vocals"),
        ("bs_roformer_karaoke_anvuew.ckpt", "Vocals"),
        ("dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt", "noreverb"),
    ]

    for outer_name in ("Vocal and Instrumental Separation", "De-harmony", "De-reverb"):
        outer_dir = drive_root / outer_name
        assert [p for p in outer_dir.iterdir() if p.is_file()] == []
        assert len([p for p in (outer_dir / "b1").iterdir() if p.is_file()]) == 1

    # Part B: 4-stem MDXC model ignores output_single_stem and emits 4 files -> second layer discards 3 stems
    tmp_path2 = tmp_path / "mdxc4"
    drive_root2 = tmp_path2 / "MyDrive"
    music_dir2 = drive_root2 / "music" / "b1"
    music_dir2.mkdir(parents=True, exist_ok=True)
    (music_dir2 / "song_m.wav").write_bytes(b"RIFF" + b"\x03" * 4096)

    class MultiStemIgnoringSeparator:
        def __init__(
            self,
            model_file_dir: str,
            output_dir: str,
            output_format: str,
            output_single_stem: Optional[str] = None,
        ) -> None:
            self.output_dir = Path(output_dir)
            self.output_format = output_format.lower()
            self.output_single_stem = output_single_stem
            self.model_filename = ""
            self.model_instance: Any = None

        def load_model(self, model_filename: str) -> None:
            self.model_filename = model_filename
            self.model_instance = types.SimpleNamespace(
                primary_stem_name="Vocals",
                secondary_stem_name="Other",
                output_single_stem=self.output_single_stem,
                model_data={"training": {"instruments": ["Vocals", "Bass", "Drums", "Other"]}},
            )

        def separate(self, input_audio_path: str) -> list[str]:
            stem = Path(input_audio_path).stem
            model_tag = Path(self.model_filename).stem
            out_paths = []
            for sname in ("Vocals", "Bass", "Drums", "Other"):
                f = self.output_dir / f"{stem}_({sname})_{model_tag}.{self.output_format}"
                f.write_bytes(b"RIFF" + b"\x04" * 4096)
                out_paths.append(str(f))
            return out_paths

    ns2 = _load_worker_ns(tmp_path2, monkeypatch, MultiStemIgnoringSeparator)
    s1_res = ns2["run_stage"](
        stage_idx=1,
        stage_title="MDXC 4-stem",
        model_filename="htdemucs_ft.ckpt",
        drive_root=drive_root2,
        input_dir=music_dir2,
        outer_output_dir=drive_root2 / "Vocal and Instrumental Separation",
        batch_output_dir=drive_root2 / "Vocal and Instrumental Separation" / "b1",
        primary_tokens=("(vocals)", "(vocal)"),
        output_format="WAV",
        overwrite=False,
        discard_filtered=True,
        stem_tag="Vocals",
    )
    assert s1_res["outer_written_files"] == []
    assert len(s1_res["written_files"]) == 1
    assert "(Vocals)" in s1_res["written_files"][0]["rel_path"]
    assert [p for p in (drive_root2 / "Vocal and Instrumental Separation").iterdir() if p.is_file()] == []
    assert [p for p in (ns2["_TEST_TMP_OUT"] / "stage_1").iterdir()] == []


# ==============================================================================
# 3. 混合模式（仅阶段 1 保留外层，阶段 2/3 丢弃）与 MD5 核验列表验证
# ==============================================================================


def test_mixed_discard_mode_and_server_md5_verify_only_written_files(
    isolated_env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    drive_root = tmp_path / "MyDrive"
    music_dir = drive_root / "music" / "b1"
    music_dir.mkdir(parents=True, exist_ok=True)
    (music_dir / "track.wav").write_bytes(b"RIFF" + b"\x05" * 4096)

    class TwoStemAlwaysEmitSeparator:
        def __init__(self, model_file_dir: str, output_dir: str, output_format: str) -> None:
            self.output_dir = Path(output_dir)
            self.output_format = output_format.lower()
            self.model_filename = ""
            self.model_instance: Any = None

        def load_model(self, model_filename: str) -> None:
            self.model_filename = model_filename
            if "karaoke" in model_filename:
                self.model_instance = types.SimpleNamespace(primary_stem_name="Vocals", secondary_stem_name="Backing")
            elif "dereverb" in model_filename:
                self.model_instance = types.SimpleNamespace(primary_stem_name="No Reverb", secondary_stem_name="Reverb")
            else:
                self.model_instance = types.SimpleNamespace(primary_stem_name="Vocals", secondary_stem_name="Instrumental")

        def separate(self, input_audio_path: str) -> list[str]:
            stem = Path(input_audio_path).stem
            model_tag = Path(self.model_filename).stem
            if "karaoke" in self.model_filename:
                names = [f"{stem}_(Vocals)_{model_tag}.{self.output_format}", f"{stem}_(Backing)_{model_tag}.{self.output_format}"]
            elif "dereverb" in self.model_filename:
                names = [f"{stem}_(No Reverb)_{model_tag}.{self.output_format}", f"{stem}_(Reverb)_{model_tag}.{self.output_format}"]
            else:
                names = [f"{stem}_(Vocals)_{model_tag}.{self.output_format}", f"{stem}_(Instrumental)_{model_tag}.{self.output_format}"]
            out = []
            for n in names:
                f = self.output_dir / n
                f.write_bytes(b"RIFF" + b"\x06" * 4096)
                out.append(str(f))
            return out

    job_cfg = _make_base_job_cfg(
        drive_root,
        uvr_overrides={
            "stage1_discard_filtered": False,
            "stage2_discard_filtered": True,
            "stage3_discard_filtered": True,
        },
    )
    ns = _load_worker_ns(tmp_path, monkeypatch, TwoStemAlwaysEmitSeparator, job_cfg)
    captured: list[str] = []
    monkeypatch.setattr(
        "builtins.print",
        lambda *args, **kwargs: captured.append(" ".join(str(a) for a in args)),
    )
    ns["_run_main"]()

    joined = "\n".join(captured)
    s_idx = captured.index("___JSON_START___")
    e_idx = captured.index("___JSON_END___")
    payload = json.loads("\n".join(captured[s_idx + 1 : e_idx]))
    assert payload["ok"] is True, joined
    assert len(payload["written_files"]) == 3
    assert len(payload["outer_written_files"]) == 1
    assert payload["outer_written_files"][0]["rel_path"].startswith("Vocal and Instrumental Separation/")
    assert [p for p in (drive_root / "Vocal and Instrumental Separation").iterdir() if p.is_file()]
    assert [p for p in (drive_root / "De-harmony").iterdir() if p.is_file()] == []
    assert [p for p in (drive_root / "De-reverb").iterdir() if p.is_file()] == []

    # Verify POST /api/uvr/run passes cfg.uvr and verifies ONLY written_files + outer_written_files
    colab = isolated_env["colab"]
    gdrive = isolated_env["gdrive"]
    hub = isolated_env["hub"]
    monkeypatch.setattr(srv_mod, "save_config", cfg_mod.save_config)
    monkeypatch.setattr(gdrive, "is_installed", lambda: True)
    monkeypatch.setattr(gdrive, "_has_remote", lambda _r: True)

    cfg = cfg_mod.load_config()
    cfg.uvr.stage1_discard_filtered = False
    cfg.uvr.stage2_discard_filtered = True
    cfg.uvr.stage3_discard_filtered = True
    cfg.auto_stop_after_uvr = True
    cfg_mod.save_config(cfg)

    exec_payloads: list[dict[str, Any]] = []
    verified_calls: list[tuple[str, list[dict[str, Any]]]] = []
    stop_calls: list[str] = []

    async def fake_ensure_ready(*_a, **_kw):
        return None

    async def fake_exec_json(_cfg, _script, job_payload, **_kw):
        exec_payloads.append(job_payload)
        return payload

    async def fake_wait_for_remote(_cfg, remote_dir, expected_files, **_kw):
        verified_calls.append((remote_dir, expected_files))
        return True

    async def fake_stop_session(c, **_kw):
        stop_calls.append(c.session_name)
        return "stopped"

    monkeypatch.setattr(colab, "ensure_ready", fake_ensure_ready)
    monkeypatch.setattr(colab, "exec_json_script", fake_exec_json)
    monkeypatch.setattr(gdrive, "wait_for_remote_files", fake_wait_for_remote)
    monkeypatch.setattr(colab, "stop_session", fake_stop_session)

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        r = client.post("/api/uvr/run", json={"batch_name": "b1", "stages": [1, 2, 3]}, headers=CSRF_HEADERS)
        assert r.status_code == 200
        job_id = r.json()["job"]["id"]
        for _ in range(200):
            if hub.jobs[job_id].status != "running":
                break
            import time
            time.sleep(0.01)
        assert hub.jobs[job_id].status == "succeeded"

    assert len(exec_payloads) == 1
    assert exec_payloads[0]["uvr"]["stage1_discard_filtered"] is False
    assert exec_payloads[0]["uvr"]["stage2_discard_filtered"] is True
    assert exec_payloads[0]["uvr"]["stage3_discard_filtered"] is True
    assert len(verified_calls) == 1
    assert verified_calls[0][1] == payload["written_files"] + payload["outer_written_files"]
    assert len(verified_calls[0][1]) == 4
    assert len(stop_calls) == 1


# ==============================================================================
# 4. 伴奏优先模型留空防误判
# ==============================================================================


def test_instrumental_primary_model_empty_tag_selects_vocals_not_instrumental(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    drive_root = tmp_path / "MyDrive"
    music_dir = drive_root / "music" / "b1"
    music_dir.mkdir(parents=True, exist_ok=True)
    (music_dir / "duet.wav").write_bytes(b"RIFF" + b"\x07" * 4096)

    seen_single_stem_after_load: list[Any] = []

    class InstFirstSeparator:
        def __init__(self, model_file_dir: str, output_dir: str, output_format: str) -> None:
            self.output_dir = Path(output_dir)
            self.output_format = output_format.lower()
            self.output_single_stem: Optional[str] = None
            self.model_filename = ""
            self.model_instance: Any = None

        def load_model(self, model_filename: str) -> None:
            self.model_filename = model_filename
            self.model_instance = types.SimpleNamespace(
                primary_stem_name="Instrumental",
                secondary_stem_name="Vocals",
                output_single_stem=None,
                model_data={"training": {"instruments": ["Instrumental", "Vocals"]}},
            )

        def separate(self, input_audio_path: str) -> list[str]:
            seen_single_stem_after_load.append(
                (self.output_single_stem, self.model_instance.output_single_stem)
            )
            stem = Path(input_audio_path).stem
            model_tag = Path(self.model_filename).stem
            inst_f = self.output_dir / f"{stem}_(Instrumental)_{model_tag}.{self.output_format}"
            voc_f = self.output_dir / f"{stem}_(Vocals)_{model_tag}.{self.output_format}"
            inst_f.write_bytes(b"RIFF" + b"\x08" * 4096)
            voc_f.write_bytes(b"RIFF" + b"\x09" * 4096)
            return [str(inst_f), str(voc_f)]

    ns = _load_worker_ns(tmp_path, monkeypatch, InstFirstSeparator)
    res = ns["run_stage"](
        stage_idx=1,
        stage_title="Inst-first",
        model_filename="inst_first_model.ckpt",
        drive_root=drive_root,
        input_dir=music_dir,
        outer_output_dir=drive_root / "Vocal and Instrumental Separation",
        batch_output_dir=drive_root / "Vocal and Instrumental Separation" / "b1",
        primary_tokens=("(vocals)", "(vocal)"),
        output_format="WAV",
        overwrite=False,
        discard_filtered=True,
        stem_tag="",
    )

    assert seen_single_stem_after_load == [("Vocals", "Vocals")]
    assert len(res["written_files"]) == 1
    assert "(Vocals)" in res["written_files"][0]["rel_path"]
    assert res["outer_written_files"] == []
    assert [p for p in (drive_root / "Vocal and Instrumental Separation").iterdir() if p.is_file()] == []


# ==============================================================================
# 5. 自定义标签、原生对齐、断点续跑、超长名、含括号模型名与 Fail-Fast 防误判
# ==============================================================================


def test_native_alignment_resume_without_load_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    drive_root = tmp_path / "MyDrive"
    deharm_batch = drive_root / "De-harmony" / "b1"
    deharm_batch.mkdir(parents=True, exist_ok=True)
    (deharm_batch / "song_(Vocals)_m2.wav").write_bytes(b"RIFF" + b"\x0a" * 4096)

    load_calls: list[str] = []
    used_single_stems: list[Any] = []

    class NoreverbSeparator:
        def __init__(
            self,
            model_file_dir: str,
            output_dir: str,
            output_format: str,
            output_single_stem: Optional[str] = None,
        ) -> None:
            self.output_dir = Path(output_dir)
            self.output_format = output_format.lower()
            self.output_single_stem = output_single_stem
            self.model_filename = ""
            self.model_instance: Any = None

        def load_model(self, model_filename: str) -> None:
            load_calls.append(model_filename)
            self.model_filename = model_filename
            self.model_instance = types.SimpleNamespace(
                primary_stem_name="noreverb",
                secondary_stem_name="reverb",
                output_single_stem=self.output_single_stem,
                model_data={"training": {"instruments": ["noreverb", "reverb"]}},
            )

        def separate(self, input_audio_path: str) -> list[str]:
            used_single_stems.append((self.output_single_stem, self.model_instance.output_single_stem))
            stem = Path(input_audio_path).stem
            model_tag = Path(self.model_filename).stem
            out_f = self.output_dir / f"{stem}_({self.output_single_stem})_{model_tag}.{self.output_format}"
            out_f.write_bytes(b"RIFF" + b"\x0b" * 4096)
            return [str(out_f)]

    job_cfg = _make_base_job_cfg(
        drive_root,
        uvr_overrides={
            "stage3_discard_filtered": True,
            "stage3_stem_tag": "No Reverb",
        },
    )
    job_cfg["stages"] = [3]
    ns = _load_worker_ns(tmp_path, monkeypatch, NoreverbSeparator, job_cfg)
    ns["_run_main"]()
    assert load_calls == ["dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt"]
    assert used_single_stems == [("noreverb", "noreverb")]
    assert [p.name for p in (drive_root / "De-reverb" / "b1").iterdir()] == [
        "song_(Vocals)_m2_(noreverb)_dereverb_mel_band_roformer_anvuew_sdr_19.1729.wav"
    ]

    # Second run must hit resume BEFORE load_model is called!
    def fail_if_loaded(self, model_filename: str) -> None:
        raise AssertionError(f"load_model should not be called on resume: {model_filename}")

    NoreverbSeparator.load_model = fail_if_loaded  # type: ignore[method-assign]
    logs2: list[str] = []
    monkeypatch.setattr("builtins.print", lambda *a, **kw: logs2.append(" ".join(str(x) for x in a)))
    ns["_run_main"]()
    assert any("[跳过/断点续跑]" in line for line in logs2)


def test_dry_vs_no_dry_and_paren_model_filename_disambiguation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    drive_root = tmp_path / "MyDrive"
    deharm_batch = drive_root / "De-harmony" / "b1"
    deharm_batch.mkdir(parents=True, exist_ok=True)
    (deharm_batch / "s.wav").write_bytes(b"RIFF" + b"\x0c" * 4096)

    class DryNoDrySeparator:
        def __init__(self, model_file_dir: str, output_dir: str, output_format: str) -> None:
            self.output_dir = Path(output_dir)
            self.output_format = output_format.lower()
            self.model_filename = ""
            self.model_instance = types.SimpleNamespace(
                primary_stem_name="dry",
                secondary_stem_name="no dry",
            )

        def load_model(self, model_filename: str) -> None:
            self.model_filename = model_filename

        def separate(self, input_audio_path: str) -> list[str]:
            stem = Path(input_audio_path).stem
            model_tag = Path(self.model_filename).stem
            f_dry = self.output_dir / f"{stem}_(dry)_{model_tag}.{self.output_format}"
            f_nodry = self.output_dir / f"{stem}_(no dry)_{model_tag}.{self.output_format}"
            f_dry.write_bytes(b"RIFF" + b"\x0d" * 4096)
            f_nodry.write_bytes(b"RIFF" + b"\x0e" * 4096)
            return [str(f_nodry), str(f_dry)]

    ns = _load_worker_ns(tmp_path, monkeypatch, DryNoDrySeparator)
    # Unit assertion: dry must not match no dry; _(Instrumental)_roformer_(vocals)_v2.wav must not match vocals
    assert ns["is_primary_target"]("in_s3_1_(no dry)_m.wav", "in_s3_1", ("(dry)",)) is False
    assert ns["is_primary_target"]("in_s3_1_(dry)_m.wav", "in_s3_1", ("(dry)",)) is True
    assert ns["is_primary_target"]("in_s1_1_(Instrumental)_roformer_(vocals)_v2.wav", "in_s1_1", ("(vocals)", "(vocal)")) is False
    assert ns["is_primary_target"]("in_s1_1_(Vocals)_roformer_(vocals)_v2.wav", "in_s1_1", ("(vocals)", "(vocal)")) is True

    res = ns["run_stage"](
        stage_idx=3,
        stage_title="dry test",
        model_filename="roformer_(vocals)_v2.ckpt",
        drive_root=drive_root,
        input_dir=deharm_batch,
        outer_output_dir=drive_root / "De-reverb",
        batch_output_dir=drive_root / "De-reverb" / "b1",
        primary_tokens=("(noreverb)", "(no reverb)", "(dry)"),
        output_format="WAV",
        overwrite=False,
        stem_tag="dry",
    )
    assert len(res["written_files"]) == 1
    assert "_(dry)_" in res["written_files"][0]["rel_path"]
    assert len(res["outer_written_files"]) == 1
    assert "_(no dry)_" in res["outer_written_files"][0]["rel_path"]


def test_custom_tag_80_hanzi_compaction_live_preservation_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    drive_root = tmp_path / "MyDrive"
    music_dir = drive_root / "music" / "b1"
    music_dir.mkdir(parents=True, exist_ok=True)
    song_stem = ("歌" * 78) + " (Live)"
    (music_dir / f"{song_stem}.wav").write_bytes(b"RIFF" + b"\x10" * 4096)

    class CustomLeadVocalsSeparator:
        def __init__(
            self,
            model_file_dir: str,
            output_dir: str,
            output_format: str,
            output_single_stem: Optional[str] = None,
        ) -> None:
            self.output_dir = Path(output_dir)
            self.output_format = output_format.lower()
            self.output_single_stem = output_single_stem
            self.model_filename = ""
            self.model_instance = None

        def load_model(self, model_filename: str) -> None:
            self.model_filename = model_filename

        def separate(self, input_audio_path: str) -> list[str]:
            stem = Path(input_audio_path).stem
            model_tag = Path(self.model_filename).stem
            if "karaoke" in self.model_filename:
                names = [f"{stem}_(Vocals)_{model_tag}.{self.output_format}"]
            elif "dereverb" in self.model_filename:
                names = [f"{stem}_(noreverb)_{model_tag}.{self.output_format}"]
            else:
                names = [f"{stem}_(Lead_Vocals)_{model_tag}.{self.output_format}", f"{stem}_(Instrumental)_{model_tag}.{self.output_format}"]
            out = []
            for n in names:
                f = self.output_dir / n
                f.write_bytes(b"RIFF" + b"\x11" * 4096)
                out.append(str(f))
            return out

    job_cfg = _make_base_job_cfg(
        drive_root,
        uvr_overrides={
            "stage1_stem_tag": "lead_vocals",
            "stage1_discard_filtered": True,
        },
    )
    ns = _load_worker_ns(tmp_path, monkeypatch, CustomLeadVocalsSeparator, job_cfg)

    # Song title with (Live) is preserved while custom _(Lead_Vocals)_model tag is stripped
    extracted = ns["_extract_song_base"](
        "晴天 (Live)_(Lead_Vocals)_custom_model",
        extra_prior_tags=("lead_vocals",),
    )
    assert extracted == "晴天 (Live)"

    ns["_run_main"]()

    for d in (
        drive_root / "Vocal and Instrumental Separation" / "b1",
        drive_root / "De-harmony" / "b1",
        drive_root / "De-reverb" / "b1",
    ):
        files = list(d.glob("*.wav"))
        assert len(files) == 1
        assert len(files[0].name.encode("utf-8")) <= 165
        assert len(files[0].name) <= 145

    # Second run skips all 3 stages without invoking load_model
    def fail_load(self, model_filename: str) -> None:
        raise AssertionError(f"unexpected load_model: {model_filename}")

    CustomLeadVocalsSeparator.load_model = fail_load  # type: ignore[method-assign]
    logs: list[str] = []
    monkeypatch.setattr("builtins.print", lambda *a, **kw: logs.append(" ".join(str(x) for x in a)))
    ns["_run_main"]()
    assert sum(1 for line in logs if "[跳过/断点续跑]" in line) == 3


def test_fail_fast_misspelled_tag_and_unknown_model_runtime_tag_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Case A: 2-stem known model with misspelled tag -> fails BEFORE separate() with available stems listed
    drive_root = tmp_path / "MyDrive"
    music_dir = drive_root / "music" / "b1"
    music_dir.mkdir(parents=True, exist_ok=True)
    (music_dir / "s1.wav").write_bytes(b"RIFF" + b"\x12" * 4096)

    separate_called: list[str] = []

    class KnownTwoStemFailFastSep:
        def __init__(self, model_file_dir: str, output_dir: str, output_format: str) -> None:
            self.output_dir = Path(output_dir)
            self.output_format = output_format.lower()
            self.model_instance: Any = None

        def load_model(self, model_filename: str) -> None:
            self.model_instance = types.SimpleNamespace(
                primary_stem_name="Vocals",
                secondary_stem_name="Instrumental",
                model_data={"training": {"instruments": ["Vocals", "Instrumental"]}},
            )

        def separate(self, input_audio_path: str) -> list[str]:
            separate_called.append(input_audio_path)
            return []

    ns = _load_worker_ns(tmp_path, monkeypatch, KnownTwoStemFailFastSep)
    with pytest.raises(RuntimeError, match=r"Vocals.*Instrumental"):
        ns["run_stage"](
            stage_idx=1,
            stage_title="fail-fast",
            model_filename="m1.ckpt",
            drive_root=drive_root,
            input_dir=music_dir,
            outer_output_dir=drive_root / "Vocal and Instrumental Separation",
            batch_output_dir=drive_root / "Vocal and Instrumental Separation" / "b1",
            primary_tokens=("(vocals)", "(vocal)"),
            output_format="WAV",
            overwrite=False,
            discard_filtered=False,
            stem_tag="voclas",
        )
    assert separate_called == []

    # Case B: Unknown model (model_instance=None) proceeds to inference, then reports actual produced tags
    tmp_path_b = tmp_path / "unknown_model"
    drive_b = tmp_path_b / "MyDrive"
    music_b = drive_b / "music" / "b1"
    music_b.mkdir(parents=True, exist_ok=True)
    (music_b / "s1.wav").write_bytes(b"RIFF" + b"\x13" * 4096)

    class UnknownModelSep:
        def __init__(self, model_file_dir: str, output_dir: str, output_format: str) -> None:
            self.output_dir = Path(output_dir)
            self.output_format = output_format.lower()
            self.model_instance = None

        def load_model(self, model_filename: str) -> None:
            pass

        def separate(self, input_audio_path: str) -> list[str]:
            stem = Path(input_audio_path).stem
            f1 = self.output_dir / f"{stem}_(LeadVox)_future_model.wav"
            f2 = self.output_dir / f"{stem}_(Accompaniment)_future_model.wav"
            f1.write_bytes(b"RIFF" + b"\x14" * 4096)
            f2.write_bytes(b"RIFF" + b"\x15" * 4096)
            return [str(f1), str(f2)]

    ns_b = _load_worker_ns(tmp_path_b, monkeypatch, UnknownModelSep)
    logs_b: list[str] = []
    monkeypatch.setattr("builtins.print", lambda *a, **kw: logs_b.append(" ".join(str(x) for x in a)))
    with pytest.raises(RuntimeError, match=r"全部 1 首处理失败"):
        ns_b["run_stage"](
            stage_idx=1,
            stage_title="unknown-model",
            model_filename="future.ckpt",
            drive_root=drive_b,
            input_dir=music_b,
            outer_output_dir=drive_b / "Vocal and Instrumental Separation",
            batch_output_dir=drive_b / "Vocal and Instrumental Separation" / "b1",
            primary_tokens=("(vocals)", "(vocal)"),
            output_format="WAV",
            overwrite=False,
            discard_filtered=False,
            stem_tag="voclas",
        )
    joined_b = "\n".join(logs_b)
    assert "LeadVox" in joined_b
    assert "Accompaniment" in joined_b


def test_model_instance_released_before_empty_cache_on_success_and_tag_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    for scenario in ("success", "tag_rejection"):
        sub_root = tmp_path / scenario
        drive_root = sub_root / "MyDrive"
        music_dir = drive_root / "music" / "b1"
        music_dir.mkdir(parents=True, exist_ok=True)
        (music_dir / "s1.wav").write_bytes(b"RIFF" + b"\x16" * 4096)

        model_refs: list[weakref.ref] = []
        cache_clear_released: list[bool] = []

        class WeakModelObj:
            def __init__(self) -> None:
                self.primary_stem_name = "Vocals"
                self.secondary_stem_name = "Instrumental"
                self.model_data = {"training": {"instruments": ["Vocals", "Instrumental"]}}
                self.output_single_stem = None

        class TrackedSeparator:
            def __init__(self, model_file_dir: str, output_dir: str, output_format: str, output_single_stem: Optional[str] = None) -> None:
                self.output_dir = Path(output_dir)
                self.output_format = output_format.lower()
                self.output_single_stem = output_single_stem
                self.model_instance: Any = None

            def load_model(self, model_filename: str) -> None:
                obj = WeakModelObj()
                model_refs.append(weakref.ref(obj))
                self.model_instance = obj

            def separate(self, input_audio_path: str) -> list[str]:
                stem = Path(input_audio_path).stem
                f1 = self.output_dir / f"{stem}_(Vocals)_m1.{self.output_format}"
                f1.write_bytes(b"RIFF" + b"\x17" * 4096)
                return [str(f1)]

        ns = _load_worker_ns(sub_root, monkeypatch, TrackedSeparator)
        fake_cuda = types.SimpleNamespace(
            is_available=lambda: True,
            get_device_name=lambda _idx: "MockGPU",
            empty_cache=lambda: cache_clear_released.append(model_refs[-1]() is None),
        )
        monkeypatch.setattr(ns["torch"], "cuda", fake_cuda)

        if scenario == "success":
            res = ns["run_stage"](
                stage_idx=1,
                stage_title="S1",
                model_filename="m1.ckpt",
                drive_root=drive_root,
                input_dir=music_dir,
                outer_output_dir=drive_root / "Vocal and Instrumental Separation",
                batch_output_dir=drive_root / "Vocal and Instrumental Separation" / "b1",
                primary_tokens=("(vocals)", "(vocal)"),
                output_format="WAV",
                overwrite=False,
                discard_filtered=True,
                stem_tag="Vocals",
            )
            assert res["processed"] == 1
        else:
            with pytest.raises(RuntimeError, match=r"可用标签为 \['Vocals', 'Instrumental'\]"):
                ns["run_stage"](
                    stage_idx=1,
                    stage_title="S1",
                    model_filename="m1.ckpt",
                    drive_root=drive_root,
                    input_dir=music_dir,
                    outer_output_dir=drive_root / "Vocal and Instrumental Separation",
                    batch_output_dir=drive_root / "Vocal and Instrumental Separation" / "b1",
                    primary_tokens=("(vocals)", "(vocal)"),
                    output_format="WAV",
                    overwrite=False,
                    discard_filtered=True,
                    stem_tag="voclas",
                )

        assert cache_clear_released == [True], f"{scenario}: model_instance was still alive during torch.cuda.empty_cache()"


def test_vocal_alias_aligns_to_vocals_and_sets_output_single_stem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    drive_root = tmp_path / "MyDrive"
    music_dir = drive_root / "music" / "b1"
    music_dir.mkdir(parents=True, exist_ok=True)
    (music_dir / "s1.wav").write_bytes(b"RIFF" + b"\x18" * 4096)

    seen_single_stems: list[tuple[Any, Any]] = []

    class VocalsAliasSeparator:
        def __init__(self, model_file_dir: str, output_dir: str, output_format: str, output_single_stem: Optional[str] = None) -> None:
            self.output_dir = Path(output_dir)
            self.output_format = output_format.lower()
            self.output_single_stem = output_single_stem
            self.model_instance: Any = None

        def load_model(self, model_filename: str) -> None:
            self.model_instance = types.SimpleNamespace(
                primary_stem_name="Vocals",
                secondary_stem_name="Instrumental",
                model_data={"training": {"instruments": ["Vocals", "Instrumental"]}},
                output_single_stem=self.output_single_stem,
            )

        def separate(self, input_audio_path: str) -> list[str]:
            seen_single_stems.append((self.output_single_stem, self.model_instance.output_single_stem))
            stem = Path(input_audio_path).stem
            f1 = self.output_dir / f"{stem}_(Vocals)_m1.{self.output_format}"
            f1.write_bytes(b"RIFF" + b"\x19" * 4096)
            return [str(f1)]

    job_cfg = _make_base_job_cfg(
        drive_root,
        uvr_overrides={"stage1_stem_tag": "Vocal", "stage1_discard_filtered": True},
    )
    job_cfg["stages"] = [1]
    ns = _load_worker_ns(tmp_path, monkeypatch, VocalsAliasSeparator, job_cfg)
    ns["_run_main"]()
    assert seen_single_stems == [("Vocals", "Vocals")]
    assert len(list((drive_root / "Vocal and Instrumental Separation" / "b1").glob("*.wav"))) == 1

    # Misspelled "Voclas" is still rejected fast before separate()
    with pytest.raises(RuntimeError, match=r"Voclas.*Vocals.*Instrumental"):
        ns["run_stage"](
            stage_idx=1,
            stage_title="S1",
            model_filename="m1.ckpt",
            drive_root=drive_root,
            input_dir=music_dir,
            outer_output_dir=drive_root / "Vocal and Instrumental Separation",
            batch_output_dir=drive_root / "Vocal and Instrumental Separation" / "b1",
            primary_tokens=("(vocals)", "(vocal)"),
            output_format="WAV",
            overwrite=False,
            discard_filtered=True,
            stem_tag="Voclas",
        )


def test_overwrite_stem_tag_change_replaces_old_primary_and_preserves_grouping_and_siblings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    drive_root = tmp_path / "MyDrive"
    music_dir = drive_root / "music" / "b1"
    vocal_outer = drive_root / "Vocal and Instrumental Separation"
    vocal_batch = vocal_outer / "b1"
    deharm_outer = drive_root / "De-harmony"
    deharm_batch = deharm_outer / "b1"
    derev_outer = drive_root / "De-reverb"
    derev_batch = derev_outer / "b1"
    music_dir.mkdir(parents=True, exist_ok=True)
    (music_dir / "Song.wav").write_bytes(b"RIFF" + b"\x20" * 4096)

    stage2_inputs_seen: list[str] = []

    class DualStemSep:
        fail_on_live = False

        def __init__(self, model_file_dir: str, output_dir: str, output_format: str, output_single_stem: Optional[str] = None) -> None:
            self.output_dir = Path(output_dir)
            self.output_format = output_format.lower()
            self.output_single_stem = output_single_stem
            self.model_filename = ""
            self.model_instance: Any = None

        def load_model(self, model_filename: str) -> None:
            self.model_filename = model_filename
            if "dereverb" in model_filename:
                pair = ["dry", "reverb"] if "dry" in model_filename else ["noreverb", "reverb"]
                self.model_instance = types.SimpleNamespace(
                    primary_stem_name=pair[0],
                    secondary_stem_name=pair[1],
                    model_data={"training": {"instruments": pair}},
                )
            else:
                self.model_instance = types.SimpleNamespace(
                    primary_stem_name="Vocals",
                    secondary_stem_name="Instrumental",
                    model_data={"training": {"instruments": ["Vocals", "Instrumental"]}},
                )

        def separate(self, input_audio_path: str) -> list[str]:
            stem = Path(input_audio_path).stem
            if "karaoke" in self.model_filename:
                stage2_inputs_seen.append(input_audio_path)
                stems = ["Vocals", "Instrumental"]
            elif "dereverb" in self.model_filename:
                stems = ["dry", "reverb"] if "dry" in self.model_filename else ["noreverb", "reverb"]
            else:
                stems = ["Vocals", "Instrumental"]
            out = []
            for st in stems:
                f = self.output_dir / f"{stem}_({st})_m.{self.output_format}"
                f.write_bytes(b"RIFF" + b"\x21" * 4096)
                out.append(str(f))
            return out

    # Part A: Stage 1 Vocals -> change stage1_stem_tag="Instrumental" with overwrite=True
    job_cfg = _make_base_job_cfg(drive_root, uvr_overrides={"stage1_discard_filtered": True})
    job_cfg["stages"] = [1]
    ns = _load_worker_ns(tmp_path, monkeypatch, DualStemSep, job_cfg)
    ns["_run_main"]()
    assert [p.name for p in vocal_batch.glob("*.wav")] == ["Song_(Vocals)_m.wav"]

    job_cfg2 = _make_base_job_cfg(
        drive_root,
        uvr_overrides={"stage1_stem_tag": "Instrumental", "stage1_discard_filtered": True, "stage2_discard_filtered": True},
    )
    job_cfg2["overwrite"] = True
    job_cfg2["stages"] = [1, 2]
    ns["_TEST_JOB_CFG_PATH"].write_text(json.dumps(job_cfg2, ensure_ascii=False), encoding="utf-8")
    ns["_run_main"]()
    assert [p.name for p in vocal_batch.glob("*.wav")] == ["Song_(Instrumental)_m.wav"]
    assert len(stage2_inputs_seen) == 1
    assert [p.name for p in deharm_batch.glob("*.wav")] == ["Song_(Instrumental)_m_(Vocals)_m.wav"]

    # Part B: Stage 3 file moved to 女声/ -> change stage3_stem_tag="dry" with overwrite=True keeps 女声/ & replaces old file
    female_dir = derev_batch / "女声"
    female_dir.mkdir(parents=True, exist_ok=True)
    old_female = female_dir / "Song_(Instrumental)_m_(Vocals)_m_(noreverb)_m.wav"
    old_female.write_bytes(b"RIFF" + b"\x22" * 4096)

    ns["run_stage"](
        stage_idx=3,
        stage_title="S3",
        model_filename="dereverb_dry_model.ckpt",
        drive_root=drive_root,
        input_dir=deharm_batch,
        outer_output_dir=derev_outer,
        batch_output_dir=derev_batch,
        primary_tokens=("(noreverb)", "(no reverb)", "(dry)"),
        output_format="WAV",
        overwrite=True,
        extra_skip_dirs=[derev_batch / "男声", female_dir],
        discard_filtered=True,
        stem_tag="dry",
        extra_prior_tags=("Instrumental",),
    )
    assert [p.name for p in female_dir.glob("*.wav")] == ["Song_(Instrumental)_m_(Vocals)_m_(dry)_m.wav"]
    assert not old_female.exists()
    assert list(derev_batch.glob("*.wav")) == []

    # Part C: Sibling guard with Song.wav and Song_(Live).wav in same batch
    sub_c = tmp_path / "sibling_guard"
    drive_c = sub_c / "MyDrive"
    music_c = drive_c / "music" / "b1"
    vocal_outer_c = drive_c / "Vocal and Instrumental Separation"
    vocal_batch_c = vocal_outer_c / "b1"
    music_c.mkdir(parents=True, exist_ok=True)
    vocal_batch_c.mkdir(parents=True, exist_ok=True)
    (music_c / "Song.wav").write_bytes(b"RIFF" + b"\x23" * 4096)
    (music_c / "Song_(Live).wav").write_bytes(b"RIFF" + b"\x24" * 4096)
    (vocal_batch_c / "Song_(Vocals)_m.wav").write_bytes(b"RIFF" + b"\x25" * 4096)
    (vocal_batch_c / "Song_(Live)_(Vocals)_m.wav").write_bytes(b"RIFF" + b"\x26" * 4096)

    call_idx = {"n": 0}

    class SiblingSep(DualStemSep):
        def separate(self, input_audio_path: str) -> list[str]:
            call_idx["n"] += 1
            if call_idx["n"] == 2:
                raise RuntimeError("simulated error on second song")
            return super().separate(input_audio_path)

    ns_c = _load_worker_ns(sub_c, monkeypatch, SiblingSep)
    res_c = ns_c["run_stage"](
        stage_idx=1,
        stage_title="S1",
        model_filename="m1.ckpt",
        drive_root=drive_c,
        input_dir=music_c,
        outer_output_dir=vocal_outer_c,
        batch_output_dir=vocal_batch_c,
        primary_tokens=("(vocals)", "(vocal)"),
        output_format="WAV",
        overwrite=True,
        discard_filtered=True,
        stem_tag="Instrumental",
    )
    assert res_c["processed"] == 1
    assert res_c["failed"] == 1
    names_c = sorted(p.name for p in vocal_batch_c.glob("*.wav"))
    assert names_c == ["Song_(Instrumental)_m.wav", "Song_(Live)_(Vocals)_m.wav"]


def test_isolated_prior_tags_and_unique_compact_names_with_140A_songs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    drive_root = tmp_path / "MyDrive"
    music_dir = drive_root / "music" / "b1"
    vocal_outer = drive_root / "Vocal and Instrumental Separation"
    vocal_batch = vocal_outer / "b1"
    music_dir.mkdir(parents=True, exist_ok=True)

    stem_plain = "A" * 140
    stem_lead = ("A" * 140) + "_(Lead)"
    (music_dir / f"{stem_plain}.wav").write_bytes(b"RIFF" + b"\x27" * 4096)
    (music_dir / f"{stem_lead}.wav").write_bytes(b"RIFF" + b"\x28" * 4096)

    class LongModelSep:
        def __init__(self, model_file_dir: str, output_dir: str, output_format: str) -> None:
            self.output_dir = Path(output_dir)
            self.output_format = output_format.lower()
            self.model_filename = ""
            self.model_instance = None

        def load_model(self, model_filename: str) -> None:
            self.model_filename = model_filename

        def separate(self, input_audio_path: str) -> list[str]:
            stem = Path(input_audio_path).stem
            f1 = self.output_dir / f"{stem}_(Vocals)_{Path(self.model_filename).stem}.{self.output_format}"
            f1.write_bytes(b"RIFF" + b"\x29" * 4096)
            return [str(f1)]

    job_cfg = _make_base_job_cfg(
        drive_root,
        uvr_overrides={
            "stage1_vocal_model": "very_long_roformer_separation_model_name_v2_final.ckpt",
            "stage2_stem_tag": "Lead",
            "stage1_discard_filtered": True,
        },
    )
    job_cfg["stages"] = [1]
    ns = _load_worker_ns(tmp_path, monkeypatch, LongModelSep, job_cfg)
    ns["_run_main"]()

    s1_files = sorted(p.name for p in vocal_batch.glob("*.wav"))
    assert len(s1_files) == 2
    assert s1_files[0] != s1_files[1]

    # Remove the _(Lead) song's compacted output and rerun with overwrite=False:
    # must skip only the existing song (1 skipped, 1 processed), NOT misidentify both as complete!
    lead_out_name = ns["safe_target_filename"](
        f"{stem_lead}_(Vocals)_very_long_roformer_separation_model_name_v2_final.wav",
        stem_lead,
        1,
        ("(vocals)", "(vocal)"),
        True,
        extra_prior_tags=(),
    )
    (vocal_batch / lead_out_name).unlink()
    ns["_run_main"]()
    summary = ns["run_stage"](
        stage_idx=1,
        stage_title="S1",
        model_filename="very_long_roformer_separation_model_name_v2_final.ckpt",
        drive_root=drive_root,
        input_dir=music_dir,
        outer_output_dir=vocal_outer,
        batch_output_dir=vocal_batch,
        primary_tokens=("(vocals)", "(vocal)"),
        output_format="WAV",
        overwrite=False,
        discard_filtered=True,
        extra_prior_tags=(),
    )
    assert summary["skipped"] == 2 and summary["processed"] == 0

    (vocal_batch / lead_out_name).unlink()
    partial_summary = ns["run_stage"](
        stage_idx=1,
        stage_title="S1",
        model_filename="very_long_roformer_separation_model_name_v2_final.ckpt",
        drive_root=drive_root,
        input_dir=music_dir,
        outer_output_dir=vocal_outer,
        batch_output_dir=vocal_batch,
        primary_tokens=("(vocals)", "(vocal)"),
        output_format="WAV",
        overwrite=False,
        discard_filtered=True,
        extra_prior_tags=(),
    )
    assert partial_summary["skipped"] == 1
    assert partial_summary["processed"] == 1


def test_run_main_calls_os_sync_when_stage2_fails_after_stage1_processed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    drive_root = tmp_path / "MyDrive"
    music_dir = drive_root / "music" / "b1"
    music_dir.mkdir(parents=True, exist_ok=True)
    (music_dir / "s1.wav").write_bytes(b"RIFF" + b"\x30" * 4096)

    class S1PassS2FailSep:
        def __init__(self, model_file_dir: str, output_dir: str, output_format: str) -> None:
            self.output_dir = Path(output_dir)
            self.output_format = output_format.lower()
            self.model_instance: Any = None

        def load_model(self, model_filename: str) -> None:
            self.model_instance = types.SimpleNamespace(
                primary_stem_name="Vocals",
                secondary_stem_name="Instrumental",
                model_data={"training": {"instruments": ["Vocals", "Instrumental"]}},
            )

        def separate(self, input_audio_path: str) -> list[str]:
            stem = Path(input_audio_path).stem
            f1 = self.output_dir / f"{stem}_(Vocals)_m1.{self.output_format}"
            f1.write_bytes(b"RIFF" + b"\x31" * 4096)
            return [str(f1)]

    job_cfg = _make_base_job_cfg(drive_root, uvr_overrides={"stage2_stem_tag": "voclas"})
    job_cfg["stages"] = [1, 2]
    ns = _load_worker_ns(tmp_path, monkeypatch, S1PassS2FailSep, job_cfg)
    sync_calls: list[int] = []
    monkeypatch.setattr(ns["os"], "sync", lambda: sync_calls.append(1), raising=False)

    with pytest.raises(RuntimeError, match=r"voclas"):
        ns["_run_main"]()

    assert sync_calls == [1]


# ==============================================================================
# 5b. fda23b3 审查修复：存量旧压缩兼容、any_stem_tag 防误删、同批次续跑隔离
# ==============================================================================


def test_legacy_stage3_unhashed_compact_resume_preserves_grouped_female_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    drive_root = tmp_path / "MyDrive"
    deh_batch = drive_root / "De-harmony" / "b1"
    der_batch = drive_root / "De-reverb" / "b1"
    der_female = der_batch / "女声"
    deh_batch.mkdir(parents=True, exist_ok=True)
    der_female.mkdir(parents=True, exist_ok=True)

    (deh_batch / "周杰伦 - 晴天_(Vocals)_m1_(Vocals)_m2.wav").write_bytes(b"RIFF" + b"\x10" * 4096)
    legacy_out = der_female / "周杰伦 - 晴天_(noreverb)_s3.wav"
    legacy_out.write_bytes(b"RIFF" + b"\x20" * 4096)

    separate_calls: list[str] = []

    class ShouldNotRunSep:
        def __init__(self, model_file_dir: str, output_dir: str, output_format: str) -> None:
            pass

        def load_model(self, model_filename: str) -> None:
            raise AssertionError("should not load model when legacy compacted output exists")

        def separate(self, input_audio_path: str) -> list[str]:
            separate_calls.append(input_audio_path)
            return []

    job_cfg = _make_base_job_cfg(drive_root)
    job_cfg["stages"] = [3]
    job_cfg["overwrite"] = False
    ns = _load_worker_ns(tmp_path, monkeypatch, ShouldNotRunSep, job_cfg)
    summary = ns["run_stage"](
        stage_idx=3,
        stage_title="S3",
        model_filename="dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt",
        drive_root=drive_root,
        input_dir=deh_batch,
        outer_output_dir=drive_root / "De-reverb",
        batch_output_dir=der_batch,
        primary_tokens=("(noreverb)", "(no reverb)", "(dry)"),
        output_format="WAV",
        overwrite=False,
        extra_skip_dirs=[der_batch / "男声", der_female],
    )

    assert summary["skipped"] == 1
    assert summary["processed"] == 0
    assert separate_calls == []
    assert legacy_out.exists()
    assert list(der_batch.glob("*.wav")) == []


def test_legacy_stage3_unhashed_compact_overwrite_preserves_grouping_and_replaces_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    drive_root = tmp_path / "MyDrive"
    deh_batch = drive_root / "De-harmony" / "b1"
    der_batch = drive_root / "De-reverb" / "b1"
    der_female = der_batch / "女声"
    deh_batch.mkdir(parents=True, exist_ok=True)
    der_female.mkdir(parents=True, exist_ok=True)

    (deh_batch / "周杰伦 - 晴天_(Vocals)_m1_(Vocals)_m2.wav").write_bytes(b"RIFF" + b"\x10" * 4096)
    legacy_old = der_female / "周杰伦 - 晴天_(noreverb)_s3.wav"
    legacy_old.write_bytes(b"RIFF" + b"\x20" * 4096)

    class DrySep:
        def __init__(self, model_file_dir: str, output_dir: str, output_format: str) -> None:
            self.output_dir = Path(output_dir)
            self.output_format = output_format.lower()
            self.model_instance: Any = None

        def load_model(self, model_filename: str) -> None:
            self.model_instance = types.SimpleNamespace(
                primary_stem_name="dry",
                secondary_stem_name="reverb",
                model_data={"training": {"instruments": ["dry", "reverb"]}},
            )

        def separate(self, input_audio_path: str) -> list[str]:
            stem = Path(input_audio_path).stem
            f_dry = self.output_dir / f"{stem}_(dry)_m_dry.{self.output_format}"
            f_rev = self.output_dir / f"{stem}_(reverb)_m_dry.{self.output_format}"
            f_dry.write_bytes(b"RIFF" + b"\x31" * 4096)
            f_rev.write_bytes(b"RIFF" + b"\x32" * 4096)
            return [str(f_dry), str(f_rev)]

    job_cfg = _make_base_job_cfg(
        drive_root,
        uvr_overrides={"stage3_stem_tag": "dry", "stage3_discard_filtered": False},
    )
    job_cfg["stages"] = [3]
    job_cfg["overwrite"] = True
    ns = _load_worker_ns(tmp_path, monkeypatch, DrySep, job_cfg)
    result = _run_main_json(ns, capsys)

    assert result["summary"]["stage3"]["processed"] == 1
    assert not legacy_old.exists()
    female_files = sorted(p.name for p in der_female.glob("*.wav"))
    assert len(female_files) == 1
    assert "(dry)" in female_files[0]
    assert list(der_batch.glob("*.wav")) == []


def test_legacy_compact_prefix_sibling_collision_guard_in_stage2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    drive_root = tmp_path / "MyDrive"
    vocal_batch = drive_root / "Vocal and Instrumental Separation" / "b1"
    deh_batch = drive_root / "De-harmony" / "b1"
    vocal_batch.mkdir(parents=True, exist_ok=True)
    deh_batch.mkdir(parents=True, exist_ok=True)

    (vocal_batch / "Song_(Lead)_m1.wav").write_bytes(b"RIFF" + b"\x11" * 4096)
    (vocal_batch / "Song_(Lead)_(Lead)_m1.wav").write_bytes(b"RIFF" + b"\x12" * 4096)
    (deh_batch / "Song_(Vocals)_s2.wav").write_bytes(b"RIFF" + b"\x13" * 4096)

    processed_names: list[str] = []

    class Stage2Sep:
        def __init__(self, model_file_dir: str, output_dir: str, output_format: str) -> None:
            self.output_dir = Path(output_dir)
            self.output_format = output_format.lower()
            self.model_instance: Any = None

        def load_model(self, model_filename: str) -> None:
            self.model_instance = types.SimpleNamespace(
                primary_stem_name="Vocals",
                secondary_stem_name="Backing",
                model_data={"training": {"instruments": ["Vocals", "Backing"]}},
            )

        def separate(self, input_audio_path: str) -> list[str]:
            stem = Path(input_audio_path).stem
            processed_names.append(stem)
            out_f = self.output_dir / f"{stem}_(Vocals)_m2.{self.output_format}"
            out_f.write_bytes(b"RIFF" + b"\x14" * 4096)
            return [str(out_f)]

    job_cfg = _make_base_job_cfg(
        drive_root,
        uvr_overrides={"stage1_stem_tag": "Lead", "stage2_discard_filtered": True},
    )
    job_cfg["stages"] = [2]
    job_cfg["overwrite"] = False
    ns = _load_worker_ns(tmp_path, monkeypatch, Stage2Sep, job_cfg)
    result = _run_main_json(ns, capsys)

    assert result["summary"]["stage2"]["skipped"] == 0
    assert result["summary"]["stage2"]["processed"] == 2
    assert len(processed_names) == 2


def test_off_batch_sibling_song_not_deleted_or_misgrouped_on_stage3_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    drive_root = tmp_path / "MyDrive"
    deh_batch = drive_root / "De-harmony" / "b1"
    der_batch = drive_root / "De-reverb" / "b1"
    der_female = der_batch / "女声"
    deh_batch.mkdir(parents=True, exist_ok=True)
    der_female.mkdir(parents=True, exist_ok=True)

    (deh_batch / "Song.wav").write_bytes(b"RIFF" + b"\x11" * 4096)
    off_batch_sibling = der_female / "Song_(Live)_(noreverb)_m.wav"
    off_batch_sibling.write_bytes(b"RIFF" + b"\x22" * 4096)

    class DereverbSep:
        def __init__(self, model_file_dir: str, output_dir: str, output_format: str) -> None:
            self.output_dir = Path(output_dir)
            self.output_format = output_format.lower()
            self.model_instance: Any = None

        def load_model(self, model_filename: str) -> None:
            self.model_instance = types.SimpleNamespace(
                primary_stem_name="noreverb",
                secondary_stem_name="reverb",
                model_data={"training": {"instruments": ["noreverb", "reverb"]}},
            )

        def separate(self, input_audio_path: str) -> list[str]:
            stem = Path(input_audio_path).stem
            out_f = self.output_dir / f"{stem}_(noreverb)_m3.{self.output_format}"
            out_f.write_bytes(b"RIFF" + b"\x33" * 4096)
            return [str(out_f)]

    job_cfg = _make_base_job_cfg(drive_root, uvr_overrides={"stage3_discard_filtered": True})
    job_cfg["stages"] = [3]
    job_cfg["overwrite"] = True
    ns = _load_worker_ns(tmp_path, monkeypatch, DereverbSep, job_cfg)
    result = _run_main_json(ns, capsys)

    assert result["summary"]["stage3"]["processed"] == 1
    assert off_batch_sibling.exists()
    assert [p.name for p in der_female.glob("*.wav")] == ["Song_(Live)_(noreverb)_m.wav"]
    assert [p.name for p in der_batch.glob("*.wav")] == ["Song_(noreverb)_m3.wav"]


def test_bare_manual_filename_not_deleted_on_stage1_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    drive_root = tmp_path / "MyDrive"
    music_dir = drive_root / "music" / "b1"
    vocal_batch = drive_root / "Vocal and Instrumental Separation" / "b1"
    music_dir.mkdir(parents=True, exist_ok=True)
    vocal_batch.mkdir(parents=True, exist_ok=True)

    (music_dir / "Song.wav").write_bytes(b"RIFF" + b"\x11" * 4096)
    manual_bare = vocal_batch / "Song_(Live).wav"
    manual_bare.write_bytes(b"RIFF" + b"\x22" * 4096)

    class VocalSep:
        def __init__(self, model_file_dir: str, output_dir: str, output_format: str) -> None:
            self.output_dir = Path(output_dir)
            self.output_format = output_format.lower()
            self.model_instance: Any = None

        def load_model(self, model_filename: str) -> None:
            self.model_instance = types.SimpleNamespace(
                primary_stem_name="Vocals",
                secondary_stem_name="Instrumental",
                model_data={"training": {"instruments": ["Vocals", "Instrumental"]}},
            )

        def separate(self, input_audio_path: str) -> list[str]:
            stem = Path(input_audio_path).stem
            out_f = self.output_dir / f"{stem}_(Vocals)_m1.{self.output_format}"
            out_f.write_bytes(b"RIFF" + b"\x33" * 4096)
            return [str(out_f)]

    job_cfg = _make_base_job_cfg(drive_root, uvr_overrides={"stage1_discard_filtered": True})
    job_cfg["stages"] = [1]
    job_cfg["overwrite"] = True
    ns = _load_worker_ns(tmp_path, monkeypatch, VocalSep, job_cfg)
    result = _run_main_json(ns, capsys)

    assert result["summary"]["stage1"]["processed"] == 1
    assert manual_bare.exists()
    assert sorted(p.name for p in vocal_batch.glob("*.wav")) == ["Song_(Live).wav", "Song_(Vocals)_m1.wav"]


def test_in_batch_sibling_song_and_song_vocals_resume_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    drive_root = tmp_path / "MyDrive"
    music_dir = drive_root / "music" / "b1"
    vocal_batch = drive_root / "Vocal and Instrumental Separation" / "b1"
    music_dir.mkdir(parents=True, exist_ok=True)
    vocal_batch.mkdir(parents=True, exist_ok=True)

    (music_dir / "Song.wav").write_bytes(b"RIFF" + b"\x11" * 4096)
    (music_dir / "Song_(Vocals).wav").write_bytes(b"RIFF" + b"\x12" * 4096)
    (vocal_batch / "Song_(Vocals)_(Vocals)_m1.wav").write_bytes(b"RIFF" + b"\x13" * 4096)

    sep_calls = 0

    class VocalSep:
        def __init__(self, model_file_dir: str, output_dir: str, output_format: str) -> None:
            self.output_dir = Path(output_dir)
            self.output_format = output_format.lower()
            self.model_instance: Any = None

        def load_model(self, model_filename: str) -> None:
            self.model_instance = types.SimpleNamespace(
                primary_stem_name="Vocals",
                secondary_stem_name="Instrumental",
                model_data={"training": {"instruments": ["Vocals", "Instrumental"]}},
            )

        def separate(self, input_audio_path: str) -> list[str]:
            nonlocal sep_calls
            sep_calls += 1
            stem = Path(input_audio_path).stem
            out_f = self.output_dir / f"{stem}_(Vocals)_m1.{self.output_format}"
            out_f.write_bytes(b"RIFF" + b"\x14" * 4096)
            return [str(out_f)]

    job_cfg = _make_base_job_cfg(drive_root, uvr_overrides={"stage1_discard_filtered": True})
    job_cfg["stages"] = [1]
    job_cfg["overwrite"] = False
    ns = _load_worker_ns(tmp_path, monkeypatch, VocalSep, job_cfg)
    result = _run_main_json(ns, capsys)

    assert result["summary"]["stage1"]["skipped"] == 1
    assert result["summary"]["stage1"]["processed"] == 1
    assert sep_calls == 1
    assert sorted(p.name for p in vocal_batch.glob("*.wav")) == [
        "Song_(Vocals)_(Vocals)_m1.wav",
        "Song_(Vocals)_m1.wav",
    ]


def test_off_batch_sibling_residue_not_skipped_on_resume(tmp_path: Path, monkeypatch, capsys):
    """[P2-1] Song_(Vocals)_(Vocals)_m1.wav left by a removed sibling must not skip Song.wav on overwrite=False."""
    drive_root = tmp_path / "drive"
    raw_batch = drive_root / "music" / "b1"
    vocal_batch = drive_root / "Vocal and Instrumental Separation" / "b1"
    raw_batch.mkdir(parents=True, exist_ok=True)
    vocal_batch.mkdir(parents=True, exist_ok=True)

    (raw_batch / "Song.wav").write_bytes(b"RIFF" + b"\x11" * 2048)
    residue = vocal_batch / "Song_(Vocals)_(Vocals)_m1.wav"
    residue.write_bytes(b"RIFF" + b"\x12" * 4096)

    class VocalSep:
        def __init__(self, model_file_dir: str, output_dir: str, output_format: str) -> None:
            self.output_dir = Path(output_dir)
            self.output_format = output_format.lower()
            self.model_instance: Any = None

        def load_model(self, model_filename: str) -> None:
            self.model_instance = types.SimpleNamespace(
                primary_stem_name="Vocals",
                secondary_stem_name="Instrumental",
                model_data={"training": {"instruments": ["Vocals", "Instrumental"]}},
            )

        def separate(self, input_audio_path: str) -> list[str]:
            stem = Path(input_audio_path).stem
            out_f = self.output_dir / f"{stem}_(Vocals)_m1.{self.output_format}"
            out_f.write_bytes(b"RIFF" + b"\x15" * 4096)
            return [str(out_f)]

    job_cfg = _make_base_job_cfg(drive_root, uvr_overrides={"stage1_discard_filtered": True})
    job_cfg["stages"] = [1]
    job_cfg["overwrite"] = False
    ns = _load_worker_ns(tmp_path, monkeypatch, VocalSep, job_cfg)
    result = _run_main_json(ns, capsys)

    assert result["summary"]["stage1"]["skipped"] == 0
    assert result["summary"]["stage1"]["processed"] == 1
    assert residue.exists()
    assert (vocal_batch / "Song_(Vocals)_m1.wav").exists()


def test_manual_bare_stem_filename_still_resumes_on_overwrite_false(tmp_path: Path, monkeypatch, capsys):
    """[P2-1] Manually named Song_(Vocals).wav without model suffix must still resume on overwrite=False."""
    drive_root = tmp_path / "drive"
    raw_batch = drive_root / "music" / "b1"
    vocal_batch = drive_root / "Vocal and Instrumental Separation" / "b1"
    raw_batch.mkdir(parents=True, exist_ok=True)
    vocal_batch.mkdir(parents=True, exist_ok=True)

    (raw_batch / "Song.wav").write_bytes(b"RIFF" + b"\x11" * 2048)
    (vocal_batch / "Song_(Vocals).wav").write_bytes(b"RIFF" + b"\x12" * 4096)

    sep_calls = 0

    class NeverSep:
        def __init__(self, model_file_dir: str, output_dir: str, output_format: str) -> None:
            self.output_dir = Path(output_dir)
            self.output_format = output_format.lower()

        def load_model(self, model_filename: str) -> None:
            raise AssertionError("Should skip on existing Song_(Vocals).wav without loading model")

        def separate(self, input_audio_path: str) -> list[str]:
            nonlocal sep_calls
            sep_calls += 1
            return []

    job_cfg = _make_base_job_cfg(drive_root, uvr_overrides={"stage1_discard_filtered": True})
    job_cfg["stages"] = [1]
    job_cfg["overwrite"] = False
    ns = _load_worker_ns(tmp_path, monkeypatch, NeverSep, job_cfg)
    result = _run_main_json(ns, capsys)

    assert result["summary"]["stage1"]["skipped"] == 1
    assert result["summary"]["stage1"]["processed"] == 0
    assert sep_calls == 0


def test_legacy_long_song_md5_base_compact_stage3_resumes(tmp_path: Path, monkeypatch, capsys):
    """[P2-1] Legacy ultra-long Stage 3 compact filename hashed with md5(base)[:6] resumes cleanly."""
    drive_root = tmp_path / "drive"
    harm_batch = drive_root / "De-harmony" / "b1"
    derev_batch = drive_root / "De-reverb" / "b1"
    harm_batch.mkdir(parents=True, exist_ok=True)
    derev_batch.mkdir(parents=True, exist_ok=True)

    long_song = "超长测试曲目名称" * 7
    s2_input = harm_batch / f"{long_song}_(Vocals)_model1_(Vocals)_model2.wav"
    assert len(s2_input.name.encode("utf-8")) <= 255
    s2_input.write_bytes(b"RIFF" + b"\x11" * 2048)

    # Probe _legacy_compact_base_prefix so we materialize the exact md5(base)[:6] legacy filename
    class NeverSep:
        def __init__(self, model_file_dir: str, output_dir: str, output_format: str) -> None:
            self.output_dir = Path(output_dir)
            self.output_format = output_format.lower()

        def load_model(self, model_filename: str) -> None:
            raise AssertionError("Legacy md5(base)[:6] compact Stage 3 output should trigger resume skip")

        def separate(self, input_audio_path: str) -> list[str]:
            return []

    job_cfg = _make_base_job_cfg(drive_root, uvr_overrides={"stage3_discard_filtered": True})
    job_cfg["stages"] = [3]
    job_cfg["overwrite"] = False
    ns = _load_worker_ns(tmp_path, monkeypatch, NeverSep, job_cfg)

    tail = "_(noreverb)_s3.wav"
    legacy_prefix = ns["_legacy_compact_base_prefix"](s2_input.stem, 3, tail)
    assert re.search(r"_[0-9a-f]{6}$", legacy_prefix), f"Expected hashed legacy prefix, got {legacy_prefix}"
    legacy_out = derev_batch / f"{legacy_prefix}{tail}"
    legacy_out.write_bytes(b"RIFF" + b"\x16" * 4096)

    result = _run_main_json(ns, capsys)
    assert result["summary"]["stage3"]["skipped"] == 1
    assert result["summary"]["stage3"]["processed"] == 0
    assert sorted(p.name for p in derev_batch.glob("*.wav")) == [legacy_out.name]


def test_model_filename_with_later_parens_replaced_on_overwrite(tmp_path: Path, monkeypatch, capsys):
    """[P2-1] Old output Song_(Vocals)_roformer_(v2).wav is recognized and replaced on overwrite=True tag switch."""
    drive_root = tmp_path / "drive"
    raw_batch = drive_root / "music" / "b1"
    vocal_batch = drive_root / "Vocal and Instrumental Separation" / "b1"
    raw_batch.mkdir(parents=True, exist_ok=True)
    vocal_batch.mkdir(parents=True, exist_ok=True)

    (raw_batch / "Song.wav").write_bytes(b"RIFF" + b"\x11" * 2048)
    old_file = vocal_batch / "Song_(Vocals)_roformer_(v2).wav"
    old_file.write_bytes(b"RIFF" + b"\x12" * 4096)

    class InstSep:
        def __init__(
            self,
            model_file_dir: str,
            output_dir: str,
            output_format: str,
            output_single_stem: str | None = None,
        ) -> None:
            self.output_dir = Path(output_dir)
            self.output_format = output_format.lower()
            self.output_single_stem = output_single_stem
            self.model_instance: Any = None

        def load_model(self, model_filename: str) -> None:
            self.model_instance = types.SimpleNamespace(
                primary_stem_name="Vocals",
                secondary_stem_name="Instrumental",
                model_data={"training": {"instruments": ["Vocals", "Instrumental"]}},
            )

        def separate(self, input_audio_path: str) -> list[str]:
            stem = Path(input_audio_path).stem
            p1 = self.output_dir / f"{stem}_(Vocals)_roformer_(v2).{self.output_format}"
            p2 = self.output_dir / f"{stem}_(Instrumental)_roformer_(v2).{self.output_format}"
            p1.write_bytes(b"RIFF" + b"\x21" * 4096)
            p2.write_bytes(b"RIFF" + b"\x22" * 4096)
            return [str(p1), str(p2)]

    job_cfg = _make_base_job_cfg(
        drive_root,
        uvr_overrides={
            "stage1_discard_filtered": True,
            "stage1_stem_tag": "Instrumental",
        },
    )
    job_cfg["stages"] = [1]
    job_cfg["overwrite"] = True
    ns = _load_worker_ns(tmp_path, monkeypatch, InstSep, job_cfg)
    result = _run_main_json(ns, capsys)

    assert result["summary"]["stage1"]["processed"] == 1
    assert not old_file.exists()
    assert sorted(p.name for p in vocal_batch.glob("*.wav")) == [
        "Song_(Instrumental)_roformer_(v2).wav",
    ]


# ==============================================================================
# 6. 前端 HTML/CSS/JS 与 README 回归检查
# ==============================================================================


def test_frontend_uvr_stem_tag_and_discard_filtered_integration(tmp_path: Path):
    html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    css = (ROOT / "frontend" / "styles.css").read_text(encoding="utf-8")
    js_path = ROOT / "frontend" / "app.js"
    js = js_path.read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    for dom_id in (
        "inpStage1StemTag",
        "inpStage2StemTag",
        "inpStage3StemTag",
        "chkStage1DiscardFiltered",
        "chkStage2DiscardFiltered",
        "chkStage3DiscardFiltered",
        "uvrStemTagHints",
    ):
        assert f'id="{dom_id}"' in html

    assert "不保留滤项" in readme
    assert ".uvr-stem-input" in css and "@media (max-width: 960px)" in css
    assert "applyUvrInputsToConfig" in js

    node_bin = shutil.which("node")
    if not node_bin:
        return

    chk = subprocess.run([node_bin, "--check", str(js_path)], capture_output=True, text=True, check=False)
    assert chk.returncode == 0, f"node --check failed: {chk.stderr}"

    harness = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const src = fs.readFileSync(process.argv[2], "utf8");
const els = new Map();
function makeEl(id = "") {
  const classes = new Set();
  const listeners = {};
  const el = {
    id,
    innerHTML: "",
    textContent: "",
    value: "",
    disabled: false,
    checked: false,
    children: [],
    className: "",
    onclick: null,
    dataset: {},
    style: { setProperty() {} },
    classList: {
      add(...cs) { cs.forEach((c) => classes.add(c)); },
      remove(...cs) { cs.forEach((c) => classes.delete(c)); },
      toggle(c, force) { if (force === undefined) { if (classes.has(c)) classes.delete(c); else classes.add(c); } else if (force) classes.add(c); else classes.delete(c); },
      contains(c) { return classes.has(c); },
    },
    appendChild(child) { el.children.push(child); if (child && child.selected) el.value = child.value; },
    remove() {},
    focus() {},
    addEventListener(ev, fn) { (listeners[ev] = listeners[ev] || []).push(fn); },
    dispatch(ev) { for (const fn of listeners[ev] || []) fn({ target: el, preventDefault() {} }); },
    getBoundingClientRect() { return { height: 50 }; },
  };
  return el;
}
const getEl = (id) => {
  if (!els.has(id)) els.set(id, makeEl(id));
  return els.get(id);
};

let nextPutMode = "ok";
let deferredPutGate = null;
const putBodies = [];
const uvrRunBodies = [];
const toasts = [];
const ctx = {
  console, setTimeout, clearTimeout, setInterval, clearInterval, URL, Headers,
  structuredClone: (x) => JSON.parse(JSON.stringify(x)),
  EventSource: function () { return { close() {} }; },
  document: {
    documentElement: makeEl("html"),
    getElementById: getEl,
    querySelectorAll: () => [],
    createElement: () => makeEl(),
    addEventListener() {},
  },
  window: { addEventListener() {}, confirm: () => true },
  confirm: () => true,
  localStorage: { getItem: () => null, setItem() {} },
  fetch: async (url, opts = {}) => {
    const body = opts.body ? JSON.parse(opts.body) : null;
    if (url === "/api/config" && opts.method === "PUT") {
      putBodies.push(body);
      if (nextPutMode === "400") {
        return { ok: false, status: 400, json: async () => ({ detail: "阶段 1 保留标签非法" }) };
      }
      if (nextPutMode === "422") {
        return { ok: false, status: 422, json: async () => ({ detail: [{ loc: ["body", "uvr", "stage1_stem_tag"], msg: "invalid value" }] }) };
      }
      const norm = JSON.parse(JSON.stringify(body));
      norm.uvr.stage1_stem_tag = norm.uvr.stage1_stem_tag.replace(/^\((.*)\)$/, "$1");
      if (deferredPutGate) {
        const gate = deferredPutGate;
        deferredPutGate = null;
        await gate.promise;
      }
      return { ok: true, status: 200, json: async () => ({ config: norm, has_rclone_client_secret: false, reauth_required: false }) };
    }
    if (url === "/api/uvr/run" && opts.method === "POST") {
      uvrRunBodies.push(body);
      return { ok: true, status: 200, json: async () => ({ ok: true }) };
    }
    return { ok: true, status: 200, json: async () => ({ ok: true }) };
  },
};
vm.createContext(ctx);
vm.runInContext(src.replace(/init\(\);\s*$/, "\nthis.__state = state;"), ctx);

(async () => {
  ctx.__state.uvrChoices = {
    stage1: [{ id: "m1", label: "M1" }, { id: "m1-alt", label: "M1 Alt" }],
    stage2: [{ id: "m2", label: "M2" }],
    stage3: [{ id: "m3", label: "M3" }],
  };
  ctx.__state.config = {
    proxy_url: "",
    gpu_type: "T4",
    download_dir: "",
    auto_stop_after_uvr: false,
    auto_stop_after_applio: true,
    rclone_client_id: "",
    hf_model_repo: "",
    hf_model_repos: [],
    folders: { music_dir: "music", vocal_sep_dir: "v", deharmony_dir: "h", dereverb_dir: "d", output_dir: "o", applio_backup_dir: "a" },
    uvr: {
      stage1_vocal_model: "m1",
      stage2_karaoke_model: "m2",
      stage3_dereverb_model: "m3",
      output_format: "WAV",
      stage1_discard_filtered: false,
      stage2_discard_filtered: false,
      stage3_discard_filtered: false,
      stage1_stem_tag: "",
      stage2_stem_tag: "",
      stage3_stem_tag: "",
    },
  };
  ctx.syncConfigToUI(true);
  ctx.bindEvents();

  // Normal choices add NO extra fallback options
  assert.strictEqual(getEl("selStage1Model").children.length, 2);
  assert(!getEl("selStage1Model").children.some((o) => o.textContent.includes("当前配置")));

  // Failure on PUT /api/config must NOT mutate in-memory state.config
  getEl("inpStage1StemTag").value = "bad/tag";
  getEl("chkStage2DiscardFiltered").checked = true;
  nextPutMode = "400";
  await assert.rejects(() => ctx.saveUvrConfig(), /阶段 1 保留标签非法/);
  assert.strictEqual(ctx.__state.config.uvr.stage1_stem_tag, "");
  assert.strictEqual(ctx.__state.config.uvr.stage2_discard_filtered, false);

  // Array detail (422) formats cleanly without [object Object]
  nextPutMode = "422";
  await assert.rejects(() => ctx.saveUvrConfig(), (err) => {
    assert(!err.message.includes("[object Object]"));
    assert(err.message.includes("uvr.stage1_stem_tag"));
    return true;
  });

  // Success preserves unrelated downloadDirInput draft & normalizes unchanged tag
  nextPutMode = "ok";
  getEl("downloadDirInput").value = "D:\\Unsaved\\DownloadDraft";
  getEl("inpStage1StemTag").value = " (Vocals) ";
  getEl("chkStage3DiscardFiltered").checked = true;
  await ctx.saveUvrConfig();
  assert.strictEqual(ctx.__state.config.uvr.stage1_stem_tag, "Vocals");
  assert.strictEqual(getEl("inpStage1StemTag").value, "Vocals");
  assert.strictEqual(ctx.__state.config.uvr.stage3_discard_filtered, true);
  assert.strictEqual(getEl("chkStage3DiscardFiltered").checked, true);
  assert.strictEqual(getEl("downloadDirInput").value, "D:\\Unsaved\\DownloadDraft");

  // In-flight edits made during pending PUT /api/config are preserved while unchanged controls get normalized
  let releaseDeferred;
  deferredPutGate = { promise: new Promise((resolve) => { releaseDeferred = resolve; }) };
  getEl("inpStage1StemTag").value = " (Vocals) ";
  getEl("inpStage2StemTag").value = "Lead";
  getEl("chkStage2DiscardFiltered").checked = false;
  getEl("selStage1Model").value = "m1";
  const savePromise = ctx.saveUvrConfig();
  // Wait one microtask so saveUvrConfig enters fetch await
  await Promise.resolve();
  getEl("inpStage2StemTag").value = "Backing";
  getEl("chkStage2DiscardFiltered").checked = true;
  getEl("selStage1Model").value = "m1-alt";
  releaseDeferred();
  await savePromise;
  assert.strictEqual(getEl("inpStage1StemTag").value, "Vocals");
  assert.strictEqual(getEl("inpStage2StemTag").value, "Backing");
  assert.strictEqual(getEl("chkStage2DiscardFiltered").checked, true);
  assert.strictEqual(getEl("selStage1Model").value, "m1-alt");

  // btnSaveSettings preserves pending UVR inputs AND retains off-list custom model IDs in config.json
  getEl("inpStage2StemTag").value = "Lead";
  getEl("chkStage1DiscardFiltered").checked = true;
  await getEl("btnSaveSettings").onclick();
  const lastPut = putBodies[putBodies.length - 1];
  assert.strictEqual(lastPut.uvr.stage2_stem_tag, "Lead");
  assert.strictEqual(lastPut.uvr.stage1_discard_filtered, true);

  ctx.__state.config.uvr.stage1_vocal_model = "custom_s1_experimental.ckpt";
  ctx.__state.config.uvr.stage2_karaoke_model = "custom_s2_experimental.ckpt";
  ctx.__state.config.uvr.stage3_dereverb_model = "custom_s3_experimental.ckpt";
  ctx.syncConfigToUI(true);
  assert.strictEqual(getEl("selStage1Model").value, "custom_s1_experimental.ckpt");
  assert.strictEqual(getEl("selStage2Model").value, "custom_s2_experimental.ckpt");
  assert.strictEqual(getEl("selStage3Model").value, "custom_s3_experimental.ckpt");
  assert(getEl("selStage1Model").children.some((o) => o.value === "custom_s1_experimental.ckpt" && o.textContent.includes("当前配置")));
  getEl("cfgProxy").value = "http://127.0.0.1:7890";
  await getEl("btnSaveSettings").onclick();
  const customPut = putBodies[putBodies.length - 1];
  assert.strictEqual(customPut.proxy_url, "http://127.0.0.1:7890");
  assert.strictEqual(customPut.uvr.stage1_vocal_model, "custom_s1_experimental.ckpt");
  assert.strictEqual(customPut.uvr.stage2_karaoke_model, "custom_s2_experimental.ckpt");
  assert.strictEqual(customPut.uvr.stage3_dereverb_model, "custom_s3_experimental.ckpt");

  // [P2-1] captureUvrControlSnapshot normalizes undefined/null select values so server config still syncs
  ctx.syncConfigToUI(true);
  ctx.__state.config.uvr.stage1_vocal_model = "m1";
  ctx.__state.config.uvr.output_format = "WAV";
  getEl("selStage1Model").value = undefined;
  getEl("selUvrFormat").value = null;
  await ctx.saveUvrConfig();
  assert.strictEqual(getEl("selStage1Model").value, "m1");
  assert.strictEqual(getEl("selUvrFormat").value, "WAV");

  // [P2-2] runUvr sends auto_stop matching the persisted saveUvrConfig payload even if user toggles chkUvrAutoStop mid-PUT
  ctx.__state.activeBatch = "b1";
  getEl("chkStage1").checked = true;
  getEl("chkStage2").checked = false;
  getEl("chkStage3").checked = false;
  getEl("chkUvrOverwrite").checked = false;
  getEl("chkUvrAutoStop").checked = false;
  let releaseUvrPut;
  deferredPutGate = { promise: new Promise((resolve) => { releaseUvrPut = resolve; }) };
  const runPromise1 = ctx.runUvr();
  await Promise.resolve();
  getEl("chkUvrAutoStop").checked = true;
  releaseUvrPut();
  await runPromise1;
  assert.strictEqual(uvrRunBodies[0].auto_stop, false);

  getEl("chkUvrAutoStop").checked = true;
  let releaseUvrPut2;
  deferredPutGate = { promise: new Promise((resolve) => { releaseUvrPut2 = resolve; }) };
  const runPromise2 = ctx.runUvr();
  await Promise.resolve();
  getEl("chkUvrAutoStop").checked = false;
  releaseUvrPut2();
  await runPromise2;
  assert.strictEqual(uvrRunBodies[1].auto_stop, true);

  console.log("JS_UVR_UI_OK");
})().catch((e) => { console.error(e); process.exit(1); });
"""
    script_file = tmp_path / "uvr_ui_test.js"
    script_file.write_text(harness, encoding="utf-8")
    run = subprocess.run([node_bin, str(script_file), str(js_path)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"Node UI test failed:\n{run.stdout}\n{run.stderr}"
    assert "JS_UVR_UI_OK" in run.stdout
