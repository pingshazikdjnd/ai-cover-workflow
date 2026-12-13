from __future__ import annotations

import asyncio
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from backend.config import AppConfig

MODEL_EXTS = {".pth", ".index", ".zip"}
HF_URL_RE = re.compile(
    r"^(?:https?://(?:www\.)?(?:huggingface\.co|hf-mirror\.com)/)?"
    r"([A-Za-z0-9._-]+/[A-Za-z0-9._-]+)"
    r"(?:/(tree|blob|resolve)/([^/]+)(?:/(.*))?)?$"
)
EPOCH_RE = re.compile(r"(?:^|[_-])(\d+)e(?:_(\d+)s)?(?=[_.-]|$)", re.IGNORECASE)
TRAINING_PREFIXES = ("D_", "f0D", "G_", "f0G")


@dataclass(frozen=True)
class ParsedHFRef:
    repo_id: str
    revision: str
    kind: str  # "" | "tree" | "blob" | "resolve"
    subpath: str
    explicit_revision: bool
    api_host: str = "huggingface.co"


def normalize_hf_repo_identity(raw_url: str) -> str:
    """Normalizes an HF model repo URL/shorthand into a deduplication key.

    Strips query/hash/trailing slashes, host prefixes (huggingface.co / hf-mirror.com),
    optional `/models/` prefix, and lowercase default-branch suffixes (`/tree/main` or
    `/tree/master`) when no subpath is present. Owner/repo and ref kind (`tree`/`blob`/
    `resolve`) are lowercased; revision and subpath are percent-decoded while preserving
    their original case.
    """
    cleaned = re.split(r"[?#]", str(raw_url or "").strip(), maxsplit=1)[0].strip().rstrip("/")
    if not cleaned:
        return ""
    cleaned = re.sub(
        r"^https?://(?:www\.)?(?:huggingface\.co|hf-mirror\.com)/(?:models/)?",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip("/")
    m = re.match(
        r"^([A-Za-z0-9._-]+/[A-Za-z0-9._-]+)(?:/(tree|blob|resolve)/([^/]+)(?:/(.*))?)?$",
        cleaned,
        flags=re.IGNORECASE,
    )
    if not m:
        return cleaned.lower()
    repo_id = m.group(1).lower()
    kind = (m.group(2) or "").lower()
    if not kind:
        return repo_id
    revision = urllib.parse.unquote(m.group(3) or "")
    subpath = urllib.parse.unquote((m.group(4) or "").strip("/")).strip("/")
    if kind == "tree" and not subpath and revision in ("main", "master"):
        return repo_id
    if subpath:
        return f"{repo_id}/{kind}/{revision}/{subpath}"
    return f"{repo_id}/{kind}/{revision}"


def parse_hf_url(raw_url: str) -> ParsedHFRef:
    """Parses Hugging Face repo/tree/blob/resolve URLs or `owner/repo` shorthand."""
    cleaned = (raw_url or "").strip().split("?", 1)[0].split("#", 1)[0].strip().rstrip("/")
    if not cleaned:
        raise ValueError("请输入 Hugging Face 模型仓库地址或链接。")

    api_host = "hf-mirror.com" if re.match(r"^https?://(?:www\.)?hf-mirror\.com/", cleaned, re.IGNORECASE) else "huggingface.co"
    # Normalize `/models/owner/repo` if present
    cleaned = re.sub(
        r"^(https?://(?:www\.)?(?:huggingface\.co|hf-mirror\.com))/models/",
        r"\1/",
        cleaned,
    )
    m = HF_URL_RE.match(cleaned)
    if not m:
        raise ValueError(
            "无法识别的 Hugging Face 地址格式，请粘贴类似 "
            "https://huggingface.co/用户名/仓库名 或 用户名/仓库名 的链接。"
        )
    repo_id = m.group(1)
    owner, _repo = repo_id.split("/", 1)
    if owner in {"datasets", "spaces", "docs", "models"}:
        raise ValueError("当前仅支持 Hugging Face 模型仓库（非 datasets / spaces）。")

    kind = m.group(2) or ""
    explicit_rev = bool(m.group(3))
    revision = urllib.parse.unquote(m.group(3)) if explicit_rev else "main"
    subpath = urllib.parse.unquote((m.group(4) or "").strip("/"))
    return ParsedHFRef(
        repo_id=repo_id,
        revision=revision,
        kind=kind,
        subpath=subpath,
        explicit_revision=explicit_rev,
        api_host=api_host,
    )


def _strip_epoch_suffix(stem: str) -> str:
    return EPOCH_RE.sub("", stem).strip("_- ") or stem


def _epoch_sort_key(filename: str) -> tuple[int, int, str]:
    m = EPOCH_RE.search(Path(filename).stem)
    if m:
        return (int(m.group(1)), int(m.group(2) or 0), filename.lower())
    return (-1, -1, filename.lower())


def _is_training_weight(filename: str) -> bool:
    return filename.startswith(TRAINING_PREFIXES)


def _safe_folder_suggestion(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name).strip(" .")
    return cleaned or "hf_model"


def _build_proxy_opener(cfg: AppConfig) -> urllib.request.OpenerDirector:
    proxy = (cfg.proxy_url or "").strip()
    if proxy:
        if not proxy.lower().startswith(("http://", "https://")):
            raise RuntimeError(
                "解析 Hugging Face 需要 HTTP/HTTPS 代理（如 http://127.0.0.1:7897），"
                "请在右上角 ⚙ 设置中检查代理格式。"
            )
        return urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _fetch_tree_sync(
    cfg: AppConfig,
    repo_id: str,
    revision: str,
    tree_path: str = "",
    api_host: str = "huggingface.co",
) -> list[dict[str, Any]]:
    opener = _build_proxy_opener(cfg)
    rev_q = urllib.parse.quote(revision, safe="")
    base = f"https://{api_host}/api/models/{repo_id}/tree/{rev_q}"
    if tree_path:
        base = f"{base}/{urllib.parse.quote(tree_path, safe='/')}"
    url = f"{base}?recursive=true"
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "ai-cover-workflow/0.1",
        },
    )
    with opener.open(req, timeout=25) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    data = json.loads(raw)
    if not isinstance(data, list):
        raise RuntimeError("Hugging Face API 返回格式异常。")
    return data


def _pick_best_index(pth_path: str, indexes: list[dict[str, Any]]) -> str:
    if not indexes:
        return ""
    pth_obj = Path(pth_path)
    pth_folder = "" if str(pth_obj.parent) == "." else pth_obj.parent.as_posix()
    same_dir = [x for x in indexes if x["folder"] == pth_folder]
    pool = same_dir if same_dir else indexes

    stem_low = pth_obj.stem.lower()
    base_low = _strip_epoch_suffix(pth_obj.stem).lower()

    for x in pool:
        idx_name_low = x["name"].lower()
        idx_stem_low = Path(x["name"]).stem.lower()
        if stem_low in idx_name_low or idx_stem_low in stem_low:
            return x["path"]
    if base_low:
        for x in pool:
            idx_name_low = x["name"].lower()
            idx_stem_low = Path(x["name"]).stem.lower()
            if base_low in idx_name_low or idx_stem_low in base_low:
                return x["path"]

    if same_dir:
        added = next((x for x in same_dir if x["name"].startswith("added_")), None)
        return (added or same_dir[0])["path"]
    if len(indexes) == 1:
        return indexes[0]["path"]
    return ""


async def inspect_hf_repo(cfg: AppConfig, raw_url: str) -> dict[str, Any]:
    """Queries Hugging Face repo tree and returns selectable .pth / .index / .zip model files."""
    ref = parse_hf_url(raw_url)
    tree_path = ref.subpath if ref.kind == "tree" and ref.subpath else ""
    if ref.kind in ("blob", "resolve") and "/" in ref.subpath:
        tree_path = ref.subpath.rsplit("/", 1)[0]

    def _query() -> tuple[str, list[dict[str, Any]]]:
        try:
            return ref.revision, _fetch_tree_sync(cfg, ref.repo_id, ref.revision, tree_path, ref.api_host)
        except urllib.error.HTTPError as exc:
            if exc.code == 404 and not ref.explicit_revision and ref.revision == "main":
                return "master", _fetch_tree_sync(cfg, ref.repo_id, "master", tree_path, ref.api_host)
            if exc.code in (401, 403):
                raise RuntimeError("该 Hugging Face 仓库为私有或受限访问，暂无法直接读取。")
            if exc.code == 404:
                raise RuntimeError(f"未找到仓库或分支路径：{ref.repo_id} ({ref.revision})")
            raise RuntimeError(f"请求 Hugging Face 失败 (HTTP {exc.code})")
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"无法连接 Hugging Face（{exc.reason}）。若国内网络受限，请在右上角 ⚙ 设置填写本地 HTTP 代理。"
            )

    actual_rev, entries = await asyncio.to_thread(_query)

    files: list[dict[str, Any]] = []
    for item in entries:
        if item.get("type") != "file":
            continue
        rel_path = str(item.get("path") or "").strip("/")
        if not rel_path:
            continue
        ext = Path(rel_path).suffix.lower()
        if ext not in MODEL_EXTS:
            continue
        name = Path(rel_path).name
        if name.startswith("."):
            continue
        parent = Path(rel_path).parent.as_posix()
        folder = "" if parent == "." else parent
        size_bytes = int(item.get("size") or 0)
        files.append(
            {
                "path": rel_path,
                "name": name,
                "folder": folder,
                "ext": ext,
                "size": size_bytes,
                "size_mb": round(size_bytes / (1024 * 1024), 1),
                "is_training_weight": ext == ".pth" and _is_training_weight(name),
            }
        )

    if not files:
        raise RuntimeError(f"仓库 {ref.repo_id} 中未找到 .pth、.index 或 .zip 模型文件。")

    pths = [f for f in files if f["ext"] == ".pth"]
    indexes = sorted([f for f in files if f["ext"] == ".index"], key=lambda x: x["path"].lower())
    zips = sorted([f for f in files if f["ext"] == ".zip"], key=lambda x: x["path"].lower())

    non_train_pths = [f for f in pths if not f["is_training_weight"]]
    pth_pool = sorted(
        non_train_pths or pths,
        key=lambda x: (not x["name"].startswith(("D_", "f0D")), _epoch_sort_key(x["name"])),
        reverse=True,
    )
    train_pths = sorted(
        [f for f in pths if f["is_training_weight"]],
        key=lambda x: x["path"].lower(),
    )
    ordered_files = (
        (pth_pool + train_pths + indexes + zips)
        if non_train_pths
        else (pth_pool + indexes + zips)
    )

    recommended_pth = ""
    recommended_index = ""
    target_is_file = ref.kind in ("blob", "resolve") and Path(ref.subpath).suffix.lower() in MODEL_EXTS

    if target_is_file:
        matched = next((f for f in files if f["path"] == ref.subpath), None)
        if matched:
            if matched["ext"] in (".pth", ".zip"):
                recommended_pth = matched["path"]
                if matched["ext"] == ".pth":
                    recommended_index = _pick_best_index(recommended_pth, indexes)
            else:
                recommended_index = matched["path"]
                same_dir_pths = [f for f in pth_pool if f["folder"] == matched["folder"]]
                if same_dir_pths:
                    recommended_pth = same_dir_pths[0]["path"]

    if not recommended_pth:
        if pth_pool:
            recommended_pth = pth_pool[0]["path"]
            recommended_index = _pick_best_index(recommended_pth, indexes)
        elif zips:
            recommended_pth = zips[0]["path"]
        elif indexes:
            recommended_index = indexes[0]["path"]

    recommended_files = [p for p in (recommended_pth, recommended_index) if p]

    repo_short = ref.repo_id.split("/", 1)[1]
    if ref.kind == "tree" and ref.subpath:
        raw_folder = ref.subpath.rsplit("/", 1)[-1]
    elif recommended_pth and "/" in recommended_pth:
        raw_folder = Path(recommended_pth).parent.name
    else:
        raw_folder = repo_short

    folders = sorted({f["folder"] for f in ordered_files if f["folder"]}, key=str.lower)

    return {
        "ok": True,
        "input_url": raw_url.strip(),
        "repo_id": ref.repo_id,
        "revision": actual_rev,
        "canonical_url": f"https://huggingface.co/{ref.repo_id}/tree/{actual_rev}",
        "suggested_folder_name": _safe_folder_suggestion(raw_folder),
        "folders": folders,
        "files": ordered_files,
        "recommended_pth": recommended_pth,
        "recommended_index": recommended_index,
        "recommended_files": recommended_files,
    }
