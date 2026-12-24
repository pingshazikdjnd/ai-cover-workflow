from __future__ import annotations

import json
import shutil
import subprocess
import time
import urllib.error
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend import config as cfg_mod
from backend import drive_manager as dm_mod
from backend import hf_manager as hf_mod
from backend import server as srv_mod
from backend.config import (
    AppConfig,
    DEFAULT_HF_MODEL_REPO,
    DEFAULT_HF_MODEL_REPOS,
    HFModelRepoItem,
    MAX_HF_MODEL_REPOS,
)
from backend.drive_manager import DriveManager
from backend.hf_manager import extract_hf_repo_semantics, normalize_hf_repo_identity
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


def test_default_hf_model_repos_include_three_presets_and_example_matches() -> None:
    fresh = AppConfig()
    assert fresh.hf_model_repo == DEFAULT_HF_MODEL_REPO
    assert [it.model_dump() for it in fresh.hf_model_repos] == [dict(x) for x in DEFAULT_HF_MODEL_REPOS]
    assert [it.name for it in fresh.hf_model_repos] == [
        "明前奶绿",
        "恬豆发芽了-营业",
        "恬豆发芽了-豆姐 v2",
    ]
    assert [it.url for it in fresh.hf_model_repos] == [
        "https://huggingface.co/nigeiwoguolai/mingqiannailv/tree/main",
        "https://huggingface.co/nigeiwoguolai/tian_dou_fa_ya_le_ying_ye/tree/main",
        "https://huggingface.co/nigeiwoguolai/tiandoufayaledoujie_v2/tree/main",
    ]

    example_path = Path(__file__).resolve().parent.parent / "config.example.json"
    example_raw = json.loads(example_path.read_text(encoding="utf-8"))
    example_cfg = AppConfig.model_validate(example_raw)
    assert [it.model_dump() for it in example_cfg.hf_model_repos] == [dict(x) for x in DEFAULT_HF_MODEL_REPOS]
    assert example_cfg.hf_model_repo == DEFAULT_HF_MODEL_REPO


def test_extract_hf_repo_semantics_chinese_english_tags_and_empty_fallbacks() -> None:
    # 1. Real-world Chinese Model Card (mingqiannailv style)
    zh_readme = (
        "---\n"
        "license: cc-by-nc-4.0\n"
        "language:\n"
        "- zh\n"
        "pipeline_tag: audio-to-audio\n"
        "tags:\n"
        "- 明前奶绿\n"
        "---\n"
        "# 明前奶绿音色模型（RVC v2）\n\n"
        "基于[明前奶绿歌声数据集 v2](https://huggingface.co/datasets/x/y)训练的 RVC v2 声音转换模型。\n"
    )
    sem_zh = extract_hf_repo_semantics(zh_readme, None, "nigeiwoguolai/mingqiannailv")
    assert sem_zh["suggested_repo_name"] == "明前奶绿音色模型（RVC v2）"
    assert sem_zh["name_source"] == "heading"
    assert "明前奶绿歌声数据集 v2" in sem_zh["repo_description"]

    # 2. English Model Card with badge image and markdown link in H1
    en_readme = (
        "![banner](https://example.com/banner.png)\n"
        "# [Hatsune Miku](https://example.com) **RVC v2 (40k)** ![badge](https://img.shields.io/a)\n\n"
        "Trained on 45 minutes of clean Japanese vocal stems using RMVPE.\n"
    )
    sem_en = extract_hf_repo_semantics(en_readme, None, "demo/miku_rvc")
    assert sem_en["suggested_repo_name"] == "Hatsune Miku RVC v2 (40k)"
    assert sem_en["name_source"] == "heading"
    assert "Trained on 45 minutes" in sem_en["repo_description"]

    # 3. Generic H1 (including bare Chinese "模型") + custom tags -> skips generic heading and system tags
    tags_readme = (
        "---\n"
        "license: mit\n"
        "tags:\n"
        "  - rvc\n"
        "  - audio-to-audio\n"
        "  - zh\n"
        "  - license:mit\n"
        "  - 周杰伦\n"
        "  - 男声\n"
        "---\n"
        "# Model Card\n"
    )
    sem_tags = extract_hf_repo_semantics(tags_readme, None, "demo/jay_model")
    assert sem_tags["suggested_repo_name"] == "周杰伦 · 男声"
    assert sem_tags["name_source"] == "tags"

    for bare_generic in ("模型", "音色模型", "声音模型"):
        sem_bare = extract_hf_repo_semantics(f"# {bare_generic}\n", None, "demo/plain")
        assert sem_bare["suggested_repo_name"] == ""
        assert sem_bare["name_source"] == ""

    # 4. Frontmatter explicit title wins over heading
    fm_readme = "---\ntitle: \"Ado Japanese Voice (RVC v2)\"\n---\n# Some Heading\n"
    sem_fm = extract_hf_repo_semantics(fm_readme, None, "demo/ado")
    assert sem_fm["suggested_repo_name"] == "Ado Japanese Voice (RVC v2)"
    assert sem_fm["name_source"] == "frontmatter"

    # 5. Prose-only README falls back to concise summary clause
    prose_readme = "这是一个清澈女声日系流行翻唱音色模型，推荐索引率 0.4。\n"
    sem_prose = extract_hf_repo_semantics(prose_readme, None, "demo/singer_x")
    assert sem_prose["suggested_repo_name"] == "这是一个清澈女声日系流行翻唱音色模型"
    assert sem_prose["name_source"] == "summary"

    # 6. License-only empty README returns blank (does not pollute with redundant slug)
    empty_readme = "---\nlicense: cc-by-nc-4.0\n---\n"
    sem_empty = extract_hf_repo_semantics(
        empty_readme,
        {"cardData": {"license": "cc-by-nc-4.0"}, "tags": ["license:cc-by-nc-4.0", "region:us"]},
        "nigeiwoguolai/tian_dou_fa_ya_le_ying_ye",
    )
    assert sem_empty["suggested_repo_name"] == ""
    assert sem_empty["name_source"] == ""

    # 7. Subpath combines with root README title (reserving space even for 64-char titles) unless from_subpath_readme=True
    sem_sub = extract_hf_repo_semantics(
        "# 二次元声库合集\n",
        None,
        "demo/collection",
        subpath="初音未来",
        from_subpath_readme=False,
    )
    assert sem_sub["suggested_repo_name"] == "二次元声库合集 - 初音未来"
    sem_sub_own = extract_hf_repo_semantics(
        "# 初音未来专属声库\n",
        None,
        "demo/collection",
        subpath="初音未来",
        from_subpath_readme=True,
    )
    assert sem_sub_own["suggested_repo_name"] == "初音未来专属声库"

    long_root = f"# {'声' * 64}\n"
    sem_sub_a = extract_hf_repo_semantics(long_root, None, "demo/collection", subpath="singerA", from_subpath_readme=False)
    sem_sub_b = extract_hf_repo_semantics(long_root, None, "demo/collection", subpath="singerB", from_subpath_readme=False)
    assert len(sem_sub_a["suggested_repo_name"]) <= 64
    assert len(sem_sub_b["suggested_repo_name"]) <= 64
    assert sem_sub_a["suggested_repo_name"].endswith(" - singerA")
    assert sem_sub_b["suggested_repo_name"].endswith(" - singerB")
    assert sem_sub_a["suggested_repo_name"] != sem_sub_b["suggested_repo_name"]

    # Containment check must compare against full leaf, not truncated leaf_clean prefix
    prefixed_root = "# VocalCollectionPrefixOne\n"
    sem_pref = extract_hf_repo_semantics(
        prefixed_root,
        None,
        "demo/collection",
        subpath="VocalCollectionPrefixOne_ExtraSuffix",
        from_subpath_readme=False,
    )
    assert " - " in sem_pref["suggested_repo_name"]

    # 8. Overlong heading is cleanly bounded <= 64 chars with no newlines
    long_readme = f"# {'超长歌手音色模型介绍名称' * 10}\n"
    sem_long = extract_hf_repo_semantics(long_readme, None, "demo/long")
    assert 0 < len(sem_long["suggested_repo_name"]) <= 64
    assert "\n" not in sem_long["suggested_repo_name"]


def test_inspect_auto_fills_blank_name_preserves_manual_and_suggest_name_endpoint(
    isolated_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    url_blank = "https://huggingface.co/singer/blank_repo/tree/main"
    url_manual = "https://huggingface.co/singer/manual_repo/tree/main"
    url_meta_only = "https://huggingface.co/singer/meta_only/tree/main"

    cfg_mod.save_config(
        AppConfig(
            download_dir=str(isolated_env["dl_dir"]),
            hf_model_repo=url_blank,
            hf_model_repos=[
                HFModelRepoItem(name="", url=url_blank),
                HFModelRepoItem(name="我的手动备注", url=url_manual),
            ],
        )
    )

    def fake_tree(_cfg, repo_id, _rev, _tree_path="", _api_host="huggingface.co"):
        return [
            {"type": "file", "path": "README.md", "size": 256},
            {"type": "file", "path": "voice_200e.pth", "size": 50 * 1024 * 1024},
            {"type": "file", "path": "voice.index", "size": 5 * 1024 * 1024},
        ]

    def fake_readme(_cfg, repo_id, _rev, _readme_path="README.md", _api_host="huggingface.co"):
        if repo_id == "singer/blank_repo":
            return "# 洛天依清唱音色（RVC v2）\n高质量干音训练。\n"
        if repo_id == "singer/manual_repo":
            return "# 另一个标题\n"
        raise urllib.error.HTTPError("https://huggingface.co", 404, "Not Found", {}, None)

    def fake_meta(_cfg, repo_id, _api_host="huggingface.co"):
        if repo_id == "singer/meta_only":
            return {"tags": ["audio-to-audio", "region:us", "花谱 KAF"], "cardData": {}}
        return {}

    monkeypatch.setattr(hf_mod, "_fetch_tree_sync", fake_tree)
    monkeypatch.setattr(hf_mod, "_fetch_readme_sync", fake_readme)
    monkeypatch.setattr(hf_mod, "_fetch_model_meta_sync", fake_meta)

    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        # 1. Inspecting blank-named saved repo auto-fills and persists its remark name
        r1 = client.post("/api/hf/inspect", json={"repo_url": url_blank}, headers=HDRS)
        assert r1.status_code == 200, r1.text
        d1 = r1.json()
        assert d1["suggested_repo_name"] == "洛天依清唱音色（RVC v2）"
        assert d1["auto_filled_repo_name"] is True
        assert d1["hf_model_repos"][0]["name"] == "洛天依清唱音色（RVC v2）"
        assert cfg_mod.load_config().hf_model_repos[0].name == "洛天依清唱音色（RVC v2）"

        # 2. Inspecting manually-named saved repo NEVER overwrites manual name
        r2 = client.post("/api/hf/inspect", json={"repo_url": url_manual}, headers=HDRS)
        assert r2.status_code == 200, r2.text
        d2 = r2.json()
        assert d2["suggested_repo_name"] == "另一个标题"
        assert d2["auto_filled_repo_name"] is False
        assert cfg_mod.load_config().hf_model_repos[1].name == "我的手动备注"

        # 3. /api/hf/suggest-name falls back to model metadata tags when README is 404, without mutating config
        before_repos = [it.model_dump() for it in cfg_mod.load_config().hf_model_repos]
        r3 = client.post("/api/hf/suggest-name", json={"repo_url": url_meta_only}, headers=HDRS)
        assert r3.status_code == 200, r3.text
        d3 = r3.json()
        assert d3["suggested_repo_name"] == "花谱 KAF"
        assert d3["name_source"] == "tags"
        assert [it.model_dump() for it in cfg_mod.load_config().hf_model_repos] == before_repos


def test_inspect_subdirectory_url_falls_back_to_root_readme(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    fetched_readmes: list[str] = []

    def fake_tree(_cfg, _repo_id, _rev, tree_path="", _api_host="huggingface.co"):
        assert tree_path == "初音未来"
        # Subtree listing does NOT contain repo-root README.md
        return [
            {"type": "file", "path": "初音未来/miku_200e.pth", "size": 50 * 1024 * 1024},
            {"type": "file", "path": "初音未来/miku.index", "size": 5 * 1024 * 1024},
        ]

    def fake_readme(_cfg, _repo_id, _rev, readme_path="README.md", _api_host="huggingface.co"):
        fetched_readmes.append(readme_path)
        if readme_path == "README.md":
            return "# 二次元声库合集\n包含多个日系虚拟歌手 RVC 模型。\n"
        raise urllib.error.HTTPError("https://huggingface.co", 404, "Not Found", {}, None)

    monkeypatch.setattr(hf_mod, "_fetch_tree_sync", fake_tree)
    monkeypatch.setattr(hf_mod, "_fetch_readme_sync", fake_readme)

    res = asyncio.run(
        hf_mod.inspect_hf_repo(AppConfig(), "https://huggingface.co/demo/collection/tree/main/初音未来")
    )
    assert fetched_readmes == ["README.md"]
    assert res["suggested_repo_name"] == "二次元声库合集 - 初音未来"
    assert res["name_source"] == "heading"


def test_inspect_empty_subpath_readme_falls_back_to_root_and_metadata_tags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    # 1. Empty subpath README falls back to root README and appends subpath leaf
    calls_1: list[str] = []

    def fake_tree_1(_cfg, _repo_id, _rev, tree_path="", _api_host="huggingface.co"):
        return [
            {"type": "file", "path": "初音未来/README.md", "size": 0},
            {"type": "file", "path": "初音未来/miku.pth", "size": 50 * 1024 * 1024},
        ]

    def fake_readme_1(_cfg, _repo_id, _rev, readme_path="README.md", _api_host="huggingface.co"):
        calls_1.append(readme_path)
        if readme_path == "初音未来/README.md":
            return "   \n"
        if readme_path == "README.md":
            return "# 根合集名称\n"
        return ""

    monkeypatch.setattr(hf_mod, "_fetch_tree_sync", fake_tree_1)
    monkeypatch.setattr(hf_mod, "_fetch_readme_sync", fake_readme_1)
    res1 = asyncio.run(
        hf_mod.inspect_hf_repo(AppConfig(), "https://huggingface.co/demo/collection/tree/main/初音未来")
    )
    assert calls_1 == ["初音未来/README.md", "README.md"]
    assert res1["suggested_repo_name"] == "根合集名称 - 初音未来"

    # 2. README without semantic title falls back to model metadata tags in inspect_hf_repo
    def fake_tree_2(_cfg, _repo_id, _rev, tree_path="", _api_host="huggingface.co"):
        return [
            {"type": "file", "path": "README.md", "size": 32},
            {"type": "file", "path": "ai.pth", "size": 50 * 1024 * 1024},
        ]

    def fake_readme_2(_cfg, _repo_id, _rev, readme_path="README.md", _api_host="huggingface.co"):
        return "---\nlicense: mit\n---\n"

    def fake_meta_2(_cfg, _repo_id, _api_host="huggingface.co"):
        return {"tags": ["license:mit", "region:us", "星野爱 Ai"], "cardData": {}}

    monkeypatch.setattr(hf_mod, "_fetch_tree_sync", fake_tree_2)
    monkeypatch.setattr(hf_mod, "_fetch_readme_sync", fake_readme_2)
    monkeypatch.setattr(hf_mod, "_fetch_model_meta_sync", fake_meta_2)
    res2 = asyncio.run(hf_mod.inspect_hf_repo(AppConfig(), "https://huggingface.co/demo/tag_only/tree/main"))
    assert res2["suggested_repo_name"] == "星野爱 Ai"
    assert res2["name_source"] == "tags"

    # 3. Repo with NO README entry at all still queries model metadata tags in inspect_hf_repo
    monkeypatch.setattr(
        hf_mod,
        "_fetch_tree_sync",
        lambda *_a, **_kw: [{"type": "file", "path": "solo.pth", "size": 50 * 1024 * 1024}],
    )
    monkeypatch.setattr(
        hf_mod,
        "_fetch_model_meta_sync",
        lambda *_a, **_kw: {"tags": ["license:mit", "无说明标签歌手"], "cardData": {}},
    )
    res3 = asyncio.run(hf_mod.inspect_hf_repo(AppConfig(), "https://huggingface.co/demo/no_readme/tree/main"))
    assert res3["suggested_repo_name"] == "无说明标签歌手"
    assert res3["name_source"] == "tags"


def test_inspect_survives_auto_fill_persistence_error_and_pick_folder_preserves_new_name(
    isolated_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    url_blank = "https://huggingface.co/singer/ro_repo/tree/main"
    cfg_mod.save_config(
        AppConfig(
            download_dir=str(isolated_env["dl_dir"]),
            hf_model_repo=url_blank,
            hf_model_repos=[HFModelRepoItem(name="", url=url_blank)],
        )
    )

    monkeypatch.setattr(
        hf_mod,
        "_fetch_tree_sync",
        lambda *_a, **_kw: [
            {"type": "file", "path": "README.md", "size": 64},
            {"type": "file", "path": "v.pth", "size": 1024},
        ],
    )
    monkeypatch.setattr(hf_mod, "_fetch_readme_sync", lambda *_a, **_kw: "# 只读目录测试模型\n")

    # 1. Auto-fill write failure must NOT fail /api/hf/inspect with HTTP 500
    def boom_auto_fill(*_a, **_kw):
        raise PermissionError("read-only config dir")

    monkeypatch.setattr(srv_mod, "auto_fill_hf_repo_name", boom_auto_fill)
    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        r_ro = client.post("/api/hf/inspect", json={"repo_url": url_blank}, headers=HDRS)
        assert r_ro.status_code == 200, r_ro.text
        body = r_ro.json()
        assert body["ok"] is True
        assert body["suggested_repo_name"] == "只读目录测试模型"
        assert body["auto_filled_repo_name"] is False
        assert "read-only" in body.get("auto_fill_error", "")
        assert len(body["files"]) == 1

    # 2. Folder picker saving download_dir after await must NOT overwrite a repo name written meanwhile
    monkeypatch.setattr(srv_mod, "auto_fill_hf_repo_name", cfg_mod.auto_fill_hf_repo_name)
    new_dl = isolated_env["tmp_path"] / "picked_downloads"
    new_dl.mkdir(parents=True, exist_ok=True)

    class FakePickerProc:
        returncode = 0

        async def communicate(self):
            # Simulate concurrent auto-fill occurring while native folder dialog is open
            changed, _ = cfg_mod.auto_fill_hf_repo_name(url_blank, "并发写入的新备注")
            assert changed is True
            return json.dumps({"path": str(new_dl)}).encode("utf-8"), b""

    async def fake_create_subproc(*_a, **_kw):
        return FakePickerProc()

    monkeypatch.setattr(srv_mod.asyncio, "create_subprocess_exec", fake_create_subproc)
    with TestClient(srv_mod.app, base_url="http://127.0.0.1:8765") as client:
        r_pick = client.post(
            "/api/local/pick-folder",
            json={"initial_dir": str(isolated_env["dl_dir"]), "save_as_default": True},
            headers=HDRS,
        )
        assert r_pick.status_code == 200, r_pick.text
        assert r_pick.json()["path"] == str(new_dl.resolve())

    final_cfg = cfg_mod.load_config()
    assert final_cfg.download_dir == str(new_dl.resolve())
    assert final_cfg.hf_model_repos[0].name == "并发写入的新备注"


def test_import_hf_saves_and_backfills_semantic_repo_name_without_overwriting_manual(
    isolated_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    colab = isolated_env["colab"]
    gdrive = isolated_env["gdrive"]
    hub = isolated_env["hub"]

    url_manual = "https://huggingface.co/singer/keep_manual/tree/main"
    url_blank = "https://huggingface.co/singer/fill_blank/tree/main"
    url_new = "https://huggingface.co/singer/brand_new/tree/main"
    cfg_mod.save_config(
        AppConfig(
            download_dir=str(isolated_env["dl_dir"]),
            hf_model_repo=url_manual,
            hf_model_repos=[
                HFModelRepoItem(name="保留手动名", url=url_manual),
                HFModelRepoItem(name="", url=url_blank),
            ],
        )
    )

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
        # 1. New repo saved with suggested repo_name
        r1 = client.post(
            "/api/applio/import-hf",
            json={
                "repo_url": url_new,
                "folder_name": "new_dir",
                "files": ["voice.pth"],
                "save_to_repos": True,
                "repo_name": "星尘 Minus（RVC v2）",
            },
            headers=HDRS,
        )
        assert r1.status_code == 200, r1.text
        d1 = r1.json()
        assert d1["repo_saved"] is True
        assert d1["repo_name_updated"] is False
        _wait_for_job(hub, d1["job"]["id"])
        saved_new = next(it for it in cfg_mod.load_config().hf_model_repos if it.url == url_new)
        assert saved_new.name == "星尘 Minus（RVC v2）"

        # 2. Existing blank-named repo gets backfilled and reports repo_name_updated=True
        r2 = client.post(
            "/api/applio/import-hf",
            json={
                "repo_url": url_blank,
                "folder_name": "blank_dir",
                "files": ["voice.pth"],
                "save_to_repos": True,
                "repo_name": "自动补填名",
            },
            headers=HDRS,
        )
        assert r2.status_code == 200, r2.text
        d2 = r2.json()
        assert d2["repo_saved"] is False
        assert d2["repo_name_updated"] is True
        _wait_for_job(hub, d2["job"]["id"])
        saved_blank = next(it for it in cfg_mod.load_config().hf_model_repos if it.url == url_blank)
        assert saved_blank.name == "自动补填名"

        # 3. Existing manually-named repo is never overwritten and repo_name_updated=False
        r3 = client.post(
            "/api/applio/import-hf",
            json={
                "repo_url": url_manual,
                "folder_name": "manual_dir",
                "files": ["voice.pth"],
                "save_to_repos": True,
                "repo_name": "试图覆盖名",
            },
            headers=HDRS,
        )
        assert r3.status_code == 200, r3.text
        d3 = r3.json()
        assert d3["repo_saved"] is False
        assert d3["repo_name_updated"] is False
        _wait_for_job(hub, d3["job"]["id"])
        saved_manual = next(it for it in cfg_mod.load_config().hf_model_repos if it.url == url_manual)
        assert saved_manual.name == "保留手动名"


def test_frontend_hf_repo_auto_detect_and_auto_fill_integration() -> None:
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node not available in PATH")

    app_js_path = Path(__file__).resolve().parent.parent / "frontend" / "app.js"
    harness = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const appJs = fs.readFileSync(process.argv[1], "utf8");

const elMap = new Map();
function makeEl(id, tag = "div") {
  let _id = id;
  const classes = new Set();
  const children = [];
  const listeners = {};
  const el = {
    get id() { return _id; },
    set id(v) { _id = v; if (v) elMap.set(v, el); },
    tagName: tag.toUpperCase(),
    type: "",
    value: "",
    checked: false,
    disabled: false,
    hidden: false,
    open: false,
    textContent: "",
    title: "",
    placeholder: "",
    maxLength: 0,
    dataset: {},
    style: {},
    children,
    options: [],
    className: "",
    classList: {
      add: (...c) => c.forEach((x) => classes.add(x)),
      remove: (...c) => c.forEach((x) => classes.delete(x)),
      toggle: (c, force) => (force === undefined ? (classes.has(c) ? classes.delete(c) : classes.add(c)) : (force ? classes.add(c) : classes.delete(c))),
      contains: (c) => classes.has(c),
    },
    addEventListener: (ev, fn) => {
      (listeners[ev] = listeners[ev] || []).push(fn);
    },
    dispatchEvent: (ev) => {
      (listeners[ev.type] || []).forEach((fn) => fn(ev));
    },
    appendChild: (ch) => {
      children.push(ch);
      if (ch.tagName === "OPTION") {
        // track options on select
      }
      return ch;
    },
    set innerHTML(_v) {
      children.length = 0;
    },
    get innerHTML() {
      return "";
    },
    querySelectorAll: () => [],
    querySelector: () => null,
    focus: () => {},
    scrollIntoView: () => {},
    remove: () => {},
  };
  if (_id) elMap.set(_id, el);
  return el;
}

function getEl(id) {
  if (!elMap.has(id)) elMap.set(id, makeEl(id));
  return elMap.get(id);
}

const fetches = [];
const toasts = [];
let deferSuggest = false;
let resolveSuggest = null;
const sandbox = {
  console,
  setTimeout,
  clearTimeout,
  setInterval: () => 1,
  clearInterval: () => {},
  structuredClone,
  Headers,
  URL,
  URLSearchParams,
  EventSource: function () {
    return { addEventListener() {}, close() {} };
  },
  localStorage: { getItem: () => null, setItem: () => {} },
  navigator: { clipboard: { writeText: async () => {} } },
  window: {
    location: { origin: "http://127.0.0.1:8765", hostname: "127.0.0.1" },
    addEventListener: () => {},
    matchMedia: () => ({ matches: false, addEventListener: () => {} }),
  },
  document: {
    documentElement: { getAttribute: () => "light", setAttribute: () => {} },
    getElementById: (id) => getEl(id),
    createElement: (tag) => makeEl("", tag),
    querySelectorAll: () => [],
    querySelector: () => null,
    addEventListener: () => {},
    body: makeEl("body", "body"),
  },
  fetch: async (url, opts = {}) => {
    const body = opts.body ? JSON.parse(opts.body) : null;
    fetches.push({ url, method: opts.method || "GET", body });
    if (url === "/api/config") {
      return {
        ok: true,
        status: 200,
        json: async () => ({
          ok: true,
          config: {
            hf_model_repo: "https://huggingface.co/singer/blank_repo/tree/main",
            hf_model_repos: [
              { name: "", url: "https://huggingface.co/singer/blank_repo/tree/main" },
              { name: "手动备注", url: "https://huggingface.co/singer/manual_repo/tree/main" },
            ],
            folders: {},
            uvr: {},
          },
        }),
      };
    }
    if (url === "/api/hf/inspect") {
      return {
        ok: true,
        status: 200,
        json: async () => ({
          ok: true,
          input_url: body.repo_url,
          repo_id: "singer/blank_repo",
          revision: "main",
          canonical_url: "https://huggingface.co/singer/blank_repo/tree/main",
          suggested_folder_name: "blank_repo",
          suggested_repo_name: "明前奶绿音色模型（RVC v2）",
          repo_description: "基于明前奶绿数据集训练",
          name_source: "heading",
          auto_filled_repo_name: true,
          hf_model_repos: [
            { name: "明前奶绿音色模型（RVC v2）", url: "https://huggingface.co/singer/blank_repo/tree/main" },
            { name: "手动备注", url: "https://huggingface.co/singer/manual_repo/tree/main" },
          ],
          folders: [],
          files: [{ path: "m.pth", name: "m.pth", folder: "", ext: ".pth", size: 1024, size_mb: 0.1, is_training_weight: false }],
          recommended_pth: "m.pth",
          recommended_index: "",
          recommended_files: ["m.pth"],
        }),
      };
    }
    if (url === "/api/hf/suggest-name") {
      if (deferSuggest) {
        return new Promise((resolve) => {
          resolveSuggest = () =>
            resolve({
              ok: true,
              status: 200,
              json: async () => ({
                ok: true,
                repo_id: "singer/demo",
                suggested_repo_name: "延迟识别名称",
                repo_description: "Vocal model",
                name_source: "heading",
              }),
            });
        });
      }
      return {
        ok: true,
        status: 200,
        json: async () => ({
          ok: true,
          repo_id: "singer/demo",
          suggested_repo_name: "Hatsune Miku RVC v2",
          repo_description: "Vocal model",
          name_source: "heading",
        }),
      };
    }
    if (url === "/api/applio/import-hf") {
      if (body.repo_url === "https://huggingface.co/singer/backfill_open/tree/main") {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            ok: true,
            job: { id: "job-2" },
            hf_model_repo: "https://huggingface.co/singer/backfill_open/tree/main",
            hf_model_repos: [
              { name: "导入回填新备注", url: "https://huggingface.co/singer/backfill_open/tree/main" },
              { name: "手动备注", url: "https://huggingface.co/singer/manual_repo/tree/main" },
            ],
            repo_saved: false,
            repo_name_updated: true,
          }),
        };
      }
      return {
        ok: true,
        status: 200,
        json: async () => ({
          ok: true,
          job: { id: "job-1" },
          hf_model_repo: "https://huggingface.co/singer/blank_repo/tree/main",
          hf_model_repos: [
            { name: "明前奶绿音色模型（RVC v2）", url: "https://huggingface.co/singer/blank_repo/tree/main" },
          ],
          repo_saved: true,
          repo_name_updated: false,
        }),
      };
    }
    return { ok: true, status: 200, json: async () => ({ ok: true }) };
  },
};
sandbox.globalThis = sandbox;
const ctx = vm.createContext(sandbox);
const testableSrc = appJs.replace(
  /init\(\);\s*$/,
  "\nglobalThis.__test = { state, bindEvents, inspectHfRepo, importHfModels, initSettingsHfReposDraft, renderSettingsHfReposList, renderSettingsHfReposListPreservingEdit, detectHfRepoName };"
);
vm.runInContext(testableSrc, ctx);

const T = ctx.__test;
T.bindEvents();
T.state.status = { logged_in: true };
T.state.config = {
  hf_model_repo: "https://huggingface.co/singer/blank_repo/tree/main",
  hf_model_repos: [
    { name: "", url: "https://huggingface.co/singer/blank_repo/tree/main" },
    { name: "手动备注", url: "https://huggingface.co/singer/manual_repo/tree/main" },
  ],
};
getEl("settingsModal").classList.add("hidden");

(async () => {
  // 1. Inspecting blank-named repo syncs auto-filled remark name into state.config, summary & quick select
  await T.inspectHfRepo("https://huggingface.co/singer/blank_repo/tree/main", "quick", true, false);
  assert.strictEqual(T.state.config.hf_model_repos[0].name, "明前奶绿音色模型（RVC v2）");
  assert.ok(getEl("hfInspectSummary").textContent.includes("识别备注：明前奶绿音色模型（RVC v2）"));
  assert.strictEqual(getEl("hfInspectSummary").title, "基于明前奶绿数据集训练");
  const quickOptLabels = getEl("hfQuickRepoSelect").children.map((o) => o.textContent);
  assert.ok(quickOptLabels[0].startsWith("明前奶绿音色模型（RVC v2） · "));

  // 2. importHfModels passes suggested_repo_name as repo_name when save_to_repos=true
  getEl("chkHfSaveRepo").checked = true;
  await T.importHfModels(false);
  const importCall = fetches.find((f) => f.url === "/api/applio/import-hf");
  assert.ok(importCall);
  assert.strictEqual(importCall.body.save_to_repos, true);
  assert.strictEqual(importCall.body.repo_name, "明前奶绿音色模型（RVC v2）");

  // 3. Settings modal per-row auto-detect button appears only on blank-named row and fills draft name
  T.state.config.hf_model_repos = [
    { name: "", url: "https://huggingface.co/singer/demo/tree/main" },
    { name: "已有手工名", url: "https://huggingface.co/singer/manual_repo/tree/main" },
  ];
  T.initSettingsHfReposDraft();
  const rows = getEl("cfgHfRepoList").children;
  assert.strictEqual(rows.length, 2);
  const row0Buttons = rows[0].children[1].children;
  const row1Buttons = rows[1].children[1].children;
  const autoBtn0 = row0Buttons.find((b) => b.textContent === "自动识别");
  const autoBtn1 = row1Buttons.find((b) => b.textContent === "自动识别");
  assert.ok(autoBtn0, "Blank-named row should expose 自动识别 button");
  assert.strictEqual(autoBtn1, undefined, "Manually-named row should not show row-level 自动识别 button");
  await autoBtn0.onclick();
  assert.strictEqual(T.state.settingsHfReposDraft[0].name, "Hatsune Miku RVC v2");
  assert.strictEqual(T.state.settingsHfReposDraft[1].name, "已有手工名");

  // 4. Clicking Settings top-row 自动识别 button calls /api/hf/suggest-name and populates cfgHfRepoNewName
  getEl("cfgHfRepoNewUrl").value = "https://huggingface.co/singer/demo/tree/main";
  getEl("cfgHfRepoNewName").value = "";
  await getEl("btnAutoDetectCfgHfRepoName").onclick();
  assert.strictEqual(getEl("cfgHfRepoNewName").value, "Hatsune Miku RVC v2");

  // 5. Open settings modal with active inline edit on row 1: inspect auto-fill on row 0 preserves row 1 edit text
  getEl("settingsModal").classList.remove("hidden");
  T.state.config.hf_model_repos = [
    { name: "", url: "https://huggingface.co/singer/blank_repo/tree/main" },
    { name: "手动备注", url: "https://huggingface.co/singer/manual_repo/tree/main" },
  ];
  T.initSettingsHfReposDraft();
  T.state.settingsHfEditIdx = 1;
  T.renderSettingsHfReposList();
  getEl("cfgHfEditName_1").value = "正在编辑未保存的新备注";
  getEl("cfgHfEditUrl_1").value = "https://huggingface.co/singer/manual_repo/tree/v2";
  await T.inspectHfRepo("https://huggingface.co/singer/blank_repo/tree/main", "quick", true, false);
  assert.strictEqual(T.state.settingsHfReposDraft[0].name, "明前奶绿音色模型（RVC v2）");
  assert.strictEqual(T.state.settingsHfEditIdx, 1);
  assert.strictEqual(getEl("cfgHfEditName_1").value, "正在编辑未保存的新备注");
  assert.strictEqual(getEl("cfgHfEditUrl_1").value, "https://huggingface.co/singer/manual_repo/tree/v2");

  // 6. Open settings modal with active inline edit on row 1: importHfModels backfill (repo_name_updated=true) syncs row 0 draft without erasing row 1 edit
  T.state.config.hf_model_repos = [
    { name: "", url: "https://huggingface.co/singer/backfill_open/tree/main" },
    { name: "手动备注", url: "https://huggingface.co/singer/manual_repo/tree/main" },
  ];
  T.initSettingsHfReposDraft();
  T.state.settingsHfEditIdx = 1;
  T.renderSettingsHfReposList();
  getEl("cfgHfEditName_1").value = "另一行编辑草稿";
  T.state.hfInspect = {
    input_url: "https://huggingface.co/singer/backfill_open/tree/main",
    canonical_url: "https://huggingface.co/singer/backfill_open/tree/main",
    revision: "main",
    suggested_repo_name: "导入回填新备注",
  };
  T.state.hfSelectedFiles = new Set(["m.pth"]);
  getEl("hfTargetFolder").value = "backfill_open";
  getEl("chkHfSaveRepo").checked = true;
  await T.importHfModels(false);
  assert.strictEqual(T.state.settingsHfReposDraft[0].name, "导入回填新备注");
  assert.strictEqual(T.state.settingsHfEditIdx, 1);
  assert.strictEqual(getEl("cfgHfEditName_1").value, "另一行编辑草稿");

  // 7. Open modal editing row 0 itself with blank name: inspect auto-fill fills BOTH draft & live input (and skips if user typed manually)
  T.state.config.hf_model_repos = [
    { name: "", url: "https://huggingface.co/singer/blank_repo/tree/main" },
  ];
  T.initSettingsHfReposDraft();
  T.state.settingsHfEditIdx = 0;
  T.renderSettingsHfReposList();
  assert.strictEqual(getEl("cfgHfEditName_0").value, "");
  await T.inspectHfRepo("https://huggingface.co/singer/blank_repo/tree/main", "quick", true, false);
  assert.strictEqual(T.state.settingsHfReposDraft[0].name, "明前奶绿音色模型（RVC v2）");
  assert.strictEqual(getEl("cfgHfEditName_0").value, "明前奶绿音色模型（RVC v2）");

  T.state.config.hf_model_repos = [
    { name: "", url: "https://huggingface.co/singer/blank_repo/tree/main" },
  ];
  T.initSettingsHfReposDraft();
  T.state.settingsHfEditIdx = 0;
  T.renderSettingsHfReposList();
  getEl("cfgHfEditName_0").value = "用户已手打";
  await T.inspectHfRepo("https://huggingface.co/singer/blank_repo/tree/main", "quick", true, false);
  assert.strictEqual(getEl("cfgHfEditName_0").value, "用户已手打");

  // 8. Inline btnAutoEdit resolves NEW live input after a background rerender & preserves manual typing during pending detect
  T.state.config.hf_model_repos = [
    { name: "", url: "https://huggingface.co/singer/demo/tree/main" },
  ];
  T.initSettingsHfReposDraft();
  T.state.settingsHfEditIdx = 0;
  T.renderSettingsHfReposList();
  const editRowActs = getEl("cfgHfRepoList").children[0].children[0].children[1].children;
  const btnAutoEdit = editRowActs.find((b) => b.textContent === "自动识别");
  assert.ok(btnAutoEdit);
  deferSuggest = true;
  const pInline = btnAutoEdit.onclick();
  // Trigger background rerender replacing cfgHfEditName_0 with a fresh DOM node
  const oldInput = getEl("cfgHfEditName_0");
  T.renderSettingsHfReposListPreservingEdit();
  const newInput = getEl("cfgHfEditName_0");
  assert.notStrictEqual(oldInput, newInput);
  resolveSuggest();
  await pInline;
  assert.strictEqual(newInput.value, "延迟识别名称");
  assert.strictEqual(oldInput.value, "");

  // 9. Typing a manual name while top-row 自动识别 is pending prevents overwrite
  getEl("cfgHfRepoNewUrl").value = "https://huggingface.co/singer/demo/tree/main";
  getEl("cfgHfRepoNewName").value = "";
  const pTop = getEl("btnAutoDetectCfgHfRepoName").onclick();
  getEl("cfgHfRepoNewName").value = "中途手动输入";
  resolveSuggest();
  await pTop;
  assert.strictEqual(getEl("cfgHfRepoNewName").value, "中途手动输入");
  deferSuggest = false;

  console.log("FRONTEND_HF_AUTO_NAME_OK");
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    proc = subprocess.run(
        [node_bin, "-e", harness, str(app_js_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"Node harness failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "FRONTEND_HF_AUTO_NAME_OK" in proc.stdout
