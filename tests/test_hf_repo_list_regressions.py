from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend import config as cfg_mod
from backend import drive_manager as dm_mod
from backend import server as srv_mod
from backend.config import AppConfig, HFModelRepoItem, MAX_HF_MODEL_REPOS
from backend.drive_manager import DriveManager
from backend.hf_manager import normalize_hf_repo_identity
from backend.jobs import LogHub

HDRS = {"X-Requested-With": "ai-cover-console"}


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolates config, drive, colab state, and server globals from the repo workspace."""
    cfg_file = tmp_path / "config.json"
    dl_dir = tmp_path / "downloads"
    dl_dir.mkdir(parents=True, exist_ok=True)
    rclone_conf = tmp_path / "rclone.conf"

    orig_cfg = AppConfig(download_dir=str(dl_dir))
    cfg_file.write_text(json.dumps(orig_cfg.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")

    monkeypatch.setattr(cfg_mod, "CONFIG_PATH", cfg_file)
    monkeypatch.setattr(cfg_mod, "GPU_STATE_PATH", tmp_path / ".gpu_state.json")
    monkeypatch.setattr(cfg_mod, "GPU_REAPER_LOG_PATH", tmp_path / ".gpu_reaper.log")
    monkeypatch.setattr(cfg_mod, "DOWNLOADS_DIR", dl_dir)
    monkeypatch.setattr(cfg_mod, "UPLOAD_TMP_DIR", tmp_path / ".tmp_uploads")
    monkeypatch.setattr(cfg_mod, "RCLONE_CONF", rclone_conf)
    monkeypatch.setattr(dm_mod, "RCLONE_CONF", rclone_conf)
    monkeypatch.setattr(srv_mod, "DOWNLOADS_DIR", dl_dir)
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
        "rclone_conf": rclone_conf,
        "hub": fresh_hub,
        "colab": fresh_colab,
        "gdrive": fresh_gdrive,
    }


def _wait_for_job(hub: LogHub, job_id: str) -> Any:
    job = hub.jobs[job_id]
    deadline = time.monotonic() + 5.0
    while job.status == "running" and time.monotonic() < deadline:
        time.sleep(0.01)
    assert job.status == "succeeded", f"Job {job_id} status={job.status}, error={job.error}"
    return job


def test_normalize_hf_repo_identity_semantics() -> None:
    expected = "owner/repo"
    variants = [
        "https://huggingface.co/owner/repo",
        "https://huggingface.co/owner/repo/",
        "https://www.huggingface.co/models/owner/repo/tree/main",
        "https://hf-mirror.com/owner/repo/tree/master/?tab=readme#top",
        "OWNER/REPO",
        "owner/repo/tree/main",
    ]
    for url in variants:
        assert normalize_hf_repo_identity(url) == expected

    sub_a = normalize_hf_repo_identity("https://huggingface.co/owner/repo/tree/main/singerA/")
    sub_a_enc = normalize_hf_repo_identity("https://huggingface.co/owner/repo/tree/main/singer%41")
    sub_a_upper = normalize_hf_repo_identity("https://huggingface.co/owner/repo/tree/main/SingerA")
    sub_a_lower = normalize_hf_repo_identity("https://huggingface.co/owner/repo/tree/main/singera")
    sub_cn_enc = normalize_hf_repo_identity("https://huggingface.co/owner/repo/tree/main/%E6%AD%8C%E6%89%8BA")
    sub_cn_raw = normalize_hf_repo_identity("https://hf-mirror.com/owner/repo/tree/main/歌手A")
    sub_b = normalize_hf_repo_identity("https://hf-mirror.com/owner/repo/tree/main/singerB")
    sub_v2 = normalize_hf_repo_identity("https://huggingface.co/owner/repo/tree/Release-V2/singerA")
    root_cap_main = normalize_hf_repo_identity("https://huggingface.co/owner/repo/tree/Main")
    assert sub_a == "owner/repo/tree/main/singerA"
    assert sub_a_enc == "owner/repo/tree/main/singerA"
    assert sub_a_upper == "owner/repo/tree/main/SingerA"
    assert sub_a_lower == "owner/repo/tree/main/singera"
    assert sub_a_upper != sub_a_lower
    assert sub_cn_enc == "owner/repo/tree/main/歌手A"
    assert sub_cn_enc == sub_cn_raw
    assert sub_b == "owner/repo/tree/main/singerB"
    assert sub_v2 == "owner/repo/tree/Release-V2/singerA"
    assert root_cap_main == "owner/repo/tree/Main"
    assert len({expected, sub_a, sub_a_upper, sub_a_lower, sub_cn_raw, sub_b, sub_v2, root_cap_main}) == 8


def test_legacy_config_migration_and_explicit_empty_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_file = tmp_path / "config.json"
    monkeypatch.setattr(cfg_mod, "CONFIG_PATH", cfg_file)

    # 1. Legacy config with non-empty hf_model_repo and no hf_model_repos -> migrates to 1 item
    cfg_file.write_text(
        json.dumps({"hf_model_repo": "https://huggingface.co/legacy/voice/tree/main"}),
        encoding="utf-8",
    )
    migrated = cfg_mod.load_config()
    assert migrated.hf_model_repo == "https://huggingface.co/legacy/voice/tree/main"
    assert [it.model_dump() for it in migrated.hf_model_repos] == [
        {"name": "", "url": "https://huggingface.co/legacy/voice/tree/main"}
    ]

    # 2. Legacy config with empty hf_model_repo and no hf_model_repos -> migrates to []
    cfg_file.write_text(json.dumps({"hf_model_repo": ""}), encoding="utf-8")
    empty_legacy = cfg_mod.load_config()
    assert empty_legacy.hf_model_repo == ""
    assert empty_legacy.hf_model_repos == []

    # 3. Explicit hf_model_repos: [] MUST stay empty and force hf_model_repo = ""
    cfg_file.write_text(
        json.dumps(
            {
                "hf_model_repo": "https://huggingface.co/stale/repo",
                "hf_model_repos": [],
            }
        ),
        encoding="utf-8",
    )
    explicit_empty = cfg_mod.load_config()
    assert explicit_empty.hf_model_repos == []
    assert explicit_empty.hf_model_repo == ""

    # 4. Deleted/invalid default falls back to first item in list
    cfg_file.write_text(
        json.dumps(
            {
                "hf_model_repo": "https://huggingface.co/deleted/repo",
                "hf_model_repos": [
                    {"name": "歌手1", "url": "https://huggingface.co/singer1/repo"},
                    {"name": "歌手2", "url": "https://huggingface.co/singer2/repo"},
                ],
            }
        ),
        encoding="utf-8",
    )
    fallback_cfg = cfg_mod.load_config()
    assert fallback_cfg.hf_model_repo == "https://huggingface.co/singer1/repo"

    # 5. Tolerant load ignores corrupt hand-edited entry instead of nuking whole config.json
    cfg_file.write_text(
        json.dumps(
            {
                "proxy_url": "http://127.0.0.1:7897",
                "hf_model_repos": [
                    "not-a-dict",
                    {"name": "bad\nline", "url": "https://huggingface.co/a/b"},
                    {"name": "合法歌手", "url": "https://huggingface.co/good/repo"},
                ],
            }
        ),
        encoding="utf-8",
    )
    tolerant = cfg_mod.load_config()
    assert tolerant.proxy_url == "http://127.0.0.1:7897"
    assert [it.model_dump() for it in tolerant.hf_model_repos] == [
        {"name": "合法歌手", "url": "https://huggingface.co/good/repo"}
    ]
    assert tolerant.hf_model_repo == "https://huggingface.co/good/repo"

    # 6. Legacy config with overlong or newline hf_model_repo drops only that repo, preserving other config fields
    for bad_legacy_url in (
        "https://huggingface.co/owner/repo/" + ("x" * 520),
        "https://huggingface.co/owner/repo?note=a\nb",
    ):
        cfg_file.write_text(
            json.dumps(
                {
                    "proxy_url": "http://127.0.0.1:7897",
                    "rclone_client_id": "keep-cid",
                    "folders": {
                        "drive_root": "/content/drive/MyDrive",
                        "music_dir": "custom_music",
                        "vocal_sep_dir": "v",
                        "deharmony_dir": "h",
                        "dereverb_dir": "d",
                        "output_dir": "o",
                        "applio_backup_dir": "b",
                    },
                    "hf_model_repo": bad_legacy_url,
                }
            ),
            encoding="utf-8",
        )
        degraded = cfg_mod.load_config()
        assert degraded.hf_model_repo == ""
        assert degraded.hf_model_repos == []
        assert degraded.proxy_url == "http://127.0.0.1:7897"
        assert degraded.rclone_client_id == "keep-cid"
        assert degraded.folders.music_dir == "custom_music"


def test_put_config_hf_repo_list_validation_and_no_cache_side_effects(
    isolated_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    colab = isolated_env["colab"]
    gdrive = isolated_env["gdrive"]

    seeded = AppConfig(
        download_dir=str(isolated_env["dl_dir"]),
        rclone_client_id="cid-123",
        rclone_client_secret="secret-xyz",
        hf_model_repo="https://huggingface.co/owner/repo/tree/main/singerA",
        hf_model_repos=[
            HFModelRepoItem(name="A", url="https://huggingface.co/owner/repo/tree/main/singerA"),
            HFModelRepoItem(name="B", url="https://huggingface.co/owner/repo/tree/main/singerB"),
        ],
    )
    cfg_mod.save_config(seeded)

    gdrive_invalidations = []
    colab_invalidations = []
    monkeypatch.setattr(gdrive, "_has_remote", lambda *_a, **_kw: True)
    monkeypatch.setattr(gdrive, "invalidate_cache", lambda: gdrive_invalidations.append(1))
    monkeypatch.setattr(colab, "invalidate_status_cache", lambda: colab_invalidations.append(1))

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        base_cfg = client.get("/api/config").json()["config"]

        # Same repo with different subpaths is valid AND updates without cache invalidation / reauth
        ok_subpaths = dict(base_cfg)
        ok_subpaths["hf_model_repo"] = "https://huggingface.co/owner/repo/tree/main/singerB"
        ok_subpaths["hf_model_repos"] = [
            {"name": "A", "url": "https://huggingface.co/owner/repo/tree/main/singerA"},
            {"name": "B", "url": "https://huggingface.co/owner/repo/tree/main/singerB"},
        ]
        r_ok = client.put("/api/config", json=ok_subpaths, headers=HDRS)
        assert r_ok.status_code == 200, r_ok.text
        body_ok = r_ok.json()
        assert body_ok["reauth_required"] is False
        assert body_ok["has_rclone_client_secret"] is True
        assert body_ok["config"]["rclone_client_secret"] == ""
        assert cfg_mod.load_config().rclone_client_secret == "secret-xyz"
        assert gdrive_invalidations == []
        assert colab_invalidations == []

        # Removing active default repo falls back to first item
        removed_default = dict(ok_subpaths)
        removed_default["hf_model_repos"] = [
            {"name": "A", "url": "https://huggingface.co/owner/repo/tree/main/singerA"},
        ]
        r_fb = client.put("/api/config", json=removed_default, headers=HDRS)
        assert r_fb.status_code == 200
        assert r_fb.json()["config"]["hf_model_repo"] == "https://huggingface.co/owner/repo/tree/main/singerA"

        # Invalid HF URL -> 400
        bad_url = dict(ok_subpaths)
        bad_url["hf_model_repos"] = [{"name": "bad", "url": "https://huggingface.co/datasets/x/y"}]
        assert client.put("/api/config", json=bad_url, headers=HDRS).status_code == 400

        bad_empty = dict(ok_subpaths)
        bad_empty["hf_model_repos"] = [{"name": "empty", "url": "   "}]
        assert client.put("/api/config", json=bad_empty, headers=HDRS).status_code == 400

        # Duplicate normalized repos (hf-mirror vs huggingface.co) -> 400
        dup_cfg = dict(ok_subpaths)
        dup_cfg["hf_model_repos"] = [
            {"name": "1", "url": "https://huggingface.co/demo/models/tree/main"},
            {"name": "2", "url": "https://hf-mirror.com/demo/models/"},
        ]
        r_dup = client.put("/api/config", json=dup_cfg, headers=HDRS)
        assert r_dup.status_code == 400
        assert "重复" in r_dup.json()["detail"]

        # Exceeding MAX_HF_MODEL_REPOS -> 400
        too_many = dict(ok_subpaths)
        too_many["hf_model_repos"] = [
            {"name": f"r{i}", "url": f"https://huggingface.co/owner/repo{i}"}
            for i in range(MAX_HF_MODEL_REPOS + 1)
        ]
        assert client.put("/api/config", json=too_many, headers=HDRS).status_code == 400


def test_import_hf_save_to_repos_respects_default_and_deduplicates(
    isolated_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    colab = isolated_env["colab"]
    gdrive = isolated_env["gdrive"]
    hub = isolated_env["hub"]

    default_url = "https://huggingface.co/singerA/model/tree/main"
    seeded = AppConfig(
        download_dir=str(isolated_env["dl_dir"]),
        hf_model_repo=default_url,
        hf_model_repos=[HFModelRepoItem(name="A", url=default_url)],
    )
    cfg_mod.save_config(seeded)

    async def fake_ready(*_a, **_kw):
        return None

    async def fake_exec(_cfg, _script, payload, **_kw):
        return {
            "saved_files": [Path(f).name for f in payload["files"]],
            "written_files": [{"rel_path": Path(f).name, "size": 64} for f in payload["files"]],
        }

    async def fake_verify(*_a, **_kw):
        return True

    monkeypatch.setattr(colab, "ensure_ready", fake_ready)
    monkeypatch.setattr(colab, "exec_json_script", fake_exec)
    monkeypatch.setattr(gdrive, "wait_for_remote_files", fake_verify)

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        # 1. save_to_repos=False does not touch config
        r1 = client.post(
            "/api/applio/import-hf",
            json={
                "repo_url": "https://huggingface.co/singerB/model/tree/main",
                "folder_name": "b_dir",
                "files": ["voiceB.pth"],
                "save_to_repos": False,
            },
            headers=HDRS,
        )
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["repo_saved"] is False
        assert d1["hf_model_repo"] == default_url
        assert len(d1["hf_model_repos"]) == 1
        _wait_for_job(hub, d1["job"]["id"])

        # 2. save_to_repos=True appends new repo WITHOUT overwriting existing default hf_model_repo
        url_b = "https://huggingface.co/singerB/model/tree/main"
        r2 = client.post(
            "/api/applio/import-hf",
            json={
                "repo_url": url_b,
                "folder_name": "b_dir",
                "files": ["voiceB.pth"],
                "save_to_repos": True,
            },
            headers=HDRS,
        )
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["repo_saved"] is True
        assert d2["hf_model_repo"] == default_url
        assert [it["url"] for it in d2["hf_model_repos"]] == [default_url, url_b]
        _wait_for_job(hub, d2["job"]["id"])

        # 3. Re-importing mirror shorthand of url_b deduplicates cleanly
        r3 = client.post(
            "/api/applio/import-hf",
            json={
                "repo_url": "https://hf-mirror.com/singerB/model/",
                "folder_name": "b_dir",
                "files": ["voiceB.pth"],
                "save_to_repos": True,
            },
            headers=HDRS,
        )
        assert r3.status_code == 200
        d3 = r3.json()
        assert d3["repo_saved"] is False
        assert len(d3["hf_model_repos"]) == 2
        _wait_for_job(hub, d3["job"]["id"])

        # 4. When config starts empty, save_to_repos=True sets hf_model_repo to first saved repo
        cfg_mod.save_config(
            AppConfig(download_dir=str(isolated_env["dl_dir"]), hf_model_repo="", hf_model_repos=[])
        )
        url_c = "https://huggingface.co/singerC/model/tree/main"
        r4 = client.post(
            "/api/applio/import-hf",
            json={
                "repo_url": url_c,
                "folder_name": "c_dir",
                "files": ["voiceC.pth"],
                "save_to_repos": True,
            },
            headers=HDRS,
        )
        assert r4.status_code == 200
        d4 = r4.json()
        assert d4["repo_saved"] is True
        assert d4["hf_model_repo"] == url_c
        assert d4["hf_model_repos"] == [{"name": "", "url": url_c}]
        _wait_for_job(hub, d4["job"]["id"])

        # 5. Newline inside query with save_to_repos=True returns HTTP 400 cleanly without launching job
        jobs_before_bad = len(hub.jobs)
        r5 = client.post(
            "/api/applio/import-hf",
            json={
                "repo_url": "https://huggingface.co/owner/repo?note=a\nb",
                "folder_name": "bad_dir",
                "files": ["voice.pth"],
                "save_to_repos": True,
            },
            headers=HDRS,
        )
        assert r5.status_code == 400
        assert len(hub.jobs) == jobs_before_bad
        assert [it.url for it in cfg_mod.load_config().hf_model_repos] == [url_c]
