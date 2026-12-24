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
HF_README_MAX_BYTES = 32768
HF_URL_RE = re.compile(
    r"^(?:https?://(?:www\.)?(?:huggingface\.co|hf-mirror\.com)/)?"
    r"([A-Za-z0-9._-]+/[A-Za-z0-9._-]+)"
    r"(?:/(tree|blob|resolve)/([^/]+)(?:/(.*))?)?$"
)
EPOCH_RE = re.compile(r"(?:^|[_-])(\d+)e(?:_(\d+)s)?(?=[_.-]|$)", re.IGNORECASE)
TRAINING_PREFIXES = ("D_", "f0D", "G_", "f0G")

_GENERIC_HEADINGS = {
    "readme",
    "model card",
    "model",
    "models",
    "overview",
    "introduction",
    "about",
    "description",
    "usage",
    "how to use",
    "installation",
    "files",
    "file list",
    "download",
    "downloads",
    "license",
    "credits",
    "acknowledgments",
    "acknowledgements",
    "references",
    "changelog",
    "notes",
    "rvc",
    "rvc v2",
    "rvc model",
    "rvc models",
    "voice model",
    "voice models",
    "audio model",
    "applio",
    "说明",
    "简介",
    "介绍",
    "模型",
    "音色模型",
    "声音模型",
    "模型说明",
    "模型简介",
    "模型介绍",
    "使用说明",
    "使用方法",
    "文件说明",
    "下载说明",
    "免责声明",
    "许可证",
    "更新日志",
}
_SYSTEM_TAG_PREFIXES = (
    "license:",
    "dataset:",
    "region:",
    "base_model:",
    "arxiv:",
    "doi:",
    "library:",
    "pipeline:",
    "eval:",
    "co2_",
)
_GENERIC_TAGS = {
    "audio-to-audio",
    "text-to-speech",
    "text-to-audio",
    "automatic-speech-recognition",
    "voice-conversion",
    "voice-cloning",
    "audio",
    "speech",
    "singing",
    "music",
    "rvc",
    "rvc-v2",
    "rvcv2",
    "rvc2",
    "applio",
    "sovits",
    "so-vits-svc",
    "gpt-sovits",
    "vc",
    "svc",
    "tts",
    "pytorch",
    "safetensors",
    "onnx",
    "transformers",
    "diffusers",
    "endpoints_compatible",
    "autotrain_compatible",
    "custom_code",
    "fp16",
    "bf16",
    "48k",
    "40k",
    "32k",
    "rmvpe",
    "crepe",
    "harvest",
    "hifi-gan",
    "hifigan",
    "titan",
    "v1",
    "v2",
    "multilingual",
    "chinese",
    "english",
    "japanese",
    "korean",
    "model",
    "models",
    "voice",
    "vocal",
    "vocals",
}
_LANG_CODE_RE = re.compile(r"^[a-z]{2}(?:-[a-z]{2,4})?$")
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MD_REF_IMAGE_RE = re.compile(r"!\[[^\]]*\]\[[^\]]*\]")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_MD_REF_LINK_RE = re.compile(r"\[([^\]]+)\]\[[^\]]*\]")
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_BARE_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_LICENSE_ONLY_RE = re.compile(
    r"^(?:this\s+(?:model|repository|repo)\s+is\s+licensed|licensed\s+under|license\s*[:：]|cc-by|mit\s+license|apache\s+2)",
    re.IGNORECASE,
)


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


def _fetch_readme_sync(
    cfg: AppConfig,
    repo_id: str,
    revision: str,
    readme_path: str = "README.md",
    api_host: str = "huggingface.co",
) -> str:
    opener = _build_proxy_opener(cfg)
    rev_q = urllib.parse.quote(revision, safe="")
    path_q = urllib.parse.quote(readme_path.strip("/"), safe="/")
    url = f"https://{api_host}/{repo_id}/raw/{rev_q}/{path_q}"
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "text/plain, text/markdown;q=0.9, */*;q=0.5",
            "User-Agent": "ai-cover-workflow/0.1",
        },
    )
    with opener.open(req, timeout=10) as resp:
        return resp.read(HF_README_MAX_BYTES).decode("utf-8", errors="replace")


def _fetch_model_meta_sync(
    cfg: AppConfig,
    repo_id: str,
    api_host: str = "huggingface.co",
) -> dict[str, Any]:
    opener = _build_proxy_opener(cfg)
    url = f"https://{api_host}/api/models/{repo_id}"
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "ai-cover-workflow/0.1",
        },
    )
    with opener.open(req, timeout=10) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    data = json.loads(raw)
    return data if isinstance(data, dict) else {}


def _strip_yaml_quotes(val: str) -> str:
    s = val.strip()
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        return s[1:-1].strip()
    return s


def _parse_readme_frontmatter(readme_text: str) -> tuple[dict[str, Any], str]:
    """Parses basic YAML frontmatter (scalars & string lists) from an HF Model Card README."""
    text = (readme_text or "").lstrip("\ufeff")
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text

    end_idx = -1
    for idx in range(1, len(lines)):
        if lines[idx].strip() in ("---", "..."):
            end_idx = idx
            break
    if end_idx == -1:
        return {}, text

    fm: dict[str, Any] = {}
    current_list_key: Optional[str] = None
    for raw_line in lines[1:end_idx]:
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if current_list_key is not None and re.match(r"^\s*-\s+", raw_line):
            item_val = _strip_yaml_quotes(re.sub(r"^\s*-\s+", "", raw_line))
            if item_val:
                fm.setdefault(current_list_key, []).append(item_val)
            continue
        m = re.match(r"^([A-Za-z0-9_.-]+)\s*:\s*(.*)$", raw_line)
        if not m:
            current_list_key = None
            continue
        key = m.group(1).strip().lower()
        val_raw = m.group(2).strip()
        if not val_raw:
            fm[key] = []
            current_list_key = key
        elif val_raw.startswith("[") and val_raw.endswith("]"):
            inner = val_raw[1:-1].strip()
            fm[key] = [_strip_yaml_quotes(part) for part in inner.split(",") if _strip_yaml_quotes(part)] if inner else []
            current_list_key = None
        else:
            fm[key] = _strip_yaml_quotes(val_raw)
            current_list_key = None

    body = "\n".join(lines[end_idx + 1 :])
    return fm, body


def _clean_markdown_inline(text: str) -> str:
    s = _HTML_COMMENT_RE.sub(" ", text or "")
    s = _MD_IMAGE_RE.sub(" ", s)
    s = _MD_REF_IMAGE_RE.sub(" ", s)
    s = _MD_LINK_RE.sub(r"\1", s)
    s = _MD_REF_LINK_RE.sub(r"\1", s)
    s = _HTML_TAG_RE.sub(" ", s)
    s = _BARE_URL_RE.sub(" ", s)
    s = s.replace("**", "").replace("__", "").replace("~~", "").replace("`", "")
    s = re.sub(r"[\x00-\x1f\x7f]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _truncate_clean(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    cut = text[:max_len]
    # Prefer cutting at natural word/clause separator when reasonable
    for sep in (" ", "·", "，", ",", "、", "-", "—", "/"):
        pos = cut.rfind(sep)
        if pos >= max(8, int(max_len * 0.6)):
            cut = cut[:pos]
            break
    cut = cut.rstrip(" -–—|:：·•,，、;；([（【")
    # Balance dangling unclosed parentheses at the end
    for open_ch, close_ch in (("(", ")"), ("（", "）"), ("[", "]"), ("【", "】")):
        if cut.count(open_ch) > cut.count(close_ch):
            last_open = cut.rfind(open_ch)
            if last_open >= 2:
                cut = cut[:last_open].rstrip(" -–—|:：·•,，、")
    return cut.strip()


def _sanitize_suggested_repo_name(raw: str, max_len: int = 64) -> str:
    cleaned = _clean_markdown_inline(raw)
    cleaned = cleaned.strip(" -–—|:：·•/\\#*~>\"'“”‘’")
    if not cleaned:
        return ""
    return _truncate_clean(cleaned, max_len)


def _is_generic_or_redundant_name(candidate: str, repo_id: str) -> bool:
    s = (candidate or "").strip()
    if not s:
        return True
    if not _CJK_RE.search(s) and len(re.sub(r"[^A-Za-z0-9]+", "", s)) < 2:
        return True
    low = s.lower()
    if low in _GENERIC_HEADINGS:
        return True
    repo_low = (repo_id or "").lower()
    repo_short_low = repo_low.split("/", 1)[-1]
    if low in (repo_low, repo_short_low):
        return True
    if _LICENSE_ONLY_RE.match(s):
        return True
    return False


def _is_semantic_tag(tag: str, repo_id: str) -> bool:
    s = _sanitize_suggested_repo_name(tag, max_len=48)
    if not s:
        return False
    low = s.lower()
    if any(low.startswith(prefix) for prefix in _SYSTEM_TAG_PREFIXES):
        return False
    if low in _GENERIC_TAGS or _LANG_CODE_RE.fullmatch(low):
        return False
    if _is_generic_or_redundant_name(s, repo_id):
        return False
    return True


def _extract_markdown_headings_and_prose(body: str) -> tuple[list[tuple[int, str]], list[str]]:
    headings: list[tuple[int, str]] = []
    prose_lines: list[str] = []
    in_code_fence = False
    clean_body = _HTML_COMMENT_RE.sub("", body or "")
    for raw_line in clean_body.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_code_fence = not in_code_fence
            continue
        if in_code_fence or not stripped:
            continue
        if re.fullmatch(r"[-*_]{3,}", stripped):
            continue
        hm = re.match(r"^(#{1,3})\s+(.+?)\s*#*\s*$", stripped)
        if hm:
            level = len(hm.group(1))
            text = _sanitize_suggested_repo_name(hm.group(2), max_len=64)
            if text:
                headings.append((level, text))
            continue
        if stripped.startswith("|") or stripped.startswith(">") or re.match(r"^[-*+]\s+", stripped) or re.match(r"^\d+\.\s+", stripped):
            continue
        cleaned = _clean_markdown_inline(stripped)
        if not cleaned:
            continue
        if _LICENSE_ONLY_RE.match(cleaned):
            continue
        prose_lines.append(cleaned)
    return headings, prose_lines


def extract_hf_repo_semantics(
    readme_text: str,
    model_meta: Optional[dict[str, Any]],
    repo_id: str,
    subpath: str = "",
    from_subpath_readme: bool = False,
) -> dict[str, str]:
    """Extracts a concise human-readable remark name and 1-line summary from HF README & metadata."""
    fm, body = _parse_readme_frontmatter(readme_text)
    card_data = model_meta.get("cardData") if isinstance(model_meta, dict) and isinstance(model_meta.get("cardData"), dict) else {}

    headings, prose_lines = _extract_markdown_headings_and_prose(body)
    repo_description = _truncate_clean(prose_lines[0], 120) if prose_lines else ""

    suggested_name = ""
    name_source = ""

    # 1. Explicit title/name fields in frontmatter / cardData
    for source_dict in (fm, card_data):
        for key in ("title", "model_name", "pretty_name", "name"):
            val = source_dict.get(key)
            if isinstance(val, str):
                cand = _sanitize_suggested_repo_name(val, max_len=64)
                if cand and not _is_generic_or_redundant_name(cand, repo_id):
                    suggested_name = cand
                    name_source = "frontmatter"
                    break
        if suggested_name:
            break

    # 2. Markdown H1 heading, falling back to first non-generic H2
    if not suggested_name:
        for level in (1, 2):
            for h_level, h_text in headings:
                if h_level != level:
                    continue
                if not _is_generic_or_redundant_name(h_text, repo_id):
                    suggested_name = h_text
                    name_source = "heading"
                    break
            if suggested_name:
                break

    # 3. Custom semantic tags from frontmatter / cardData / model metadata
    if not suggested_name:
        raw_tags: list[str] = []
        for tag_src in (
            fm.get("tags"),
            card_data.get("tags"),
            model_meta.get("tags") if isinstance(model_meta, dict) else None,
        ):
            if isinstance(tag_src, list):
                for t in tag_src:
                    if isinstance(t, str) and t.strip():
                        raw_tags.append(t.strip())
            elif isinstance(tag_src, str) and tag_src.strip():
                raw_tags.append(tag_src.strip())
        seen_low: set[str] = set()
        semantic_tags: list[str] = []
        for t in raw_tags:
            cleaned = _sanitize_suggested_repo_name(t, max_len=48)
            if not cleaned or cleaned.lower() in seen_low:
                continue
            if _is_semantic_tag(cleaned, repo_id):
                seen_low.add(cleaned.lower())
                semantic_tags.append(cleaned)
        if semantic_tags:
            joined = semantic_tags[0]
            for extra in semantic_tags[1:3]:
                cand = f"{joined} · {extra}"
                if len(cand) <= 64:
                    joined = cand
            suggested_name = _sanitize_suggested_repo_name(joined, max_len=64)
            if suggested_name:
                name_source = "tags"

    # 4. First meaningful prose clause from README body
    if not suggested_name and prose_lines:
        first_line = prose_lines[0]
        first_sentence = re.split(r"[。！？!?;；]|(?:\.\s+)", first_line, maxsplit=1)[0].strip()
        first_clause = re.split(r"[，]|(?:,\s+)", first_sentence, maxsplit=1)[0].strip()
        chosen = first_clause if len(first_clause) >= 4 else first_sentence
        cand = _sanitize_suggested_repo_name(chosen or first_line, max_len=48)
        if cand and not _is_generic_or_redundant_name(cand, repo_id):
            suggested_name = cand
            name_source = "summary"

    # Combine subpath leaf when using root README for a subdirectory URL
    clean_subpath = (subpath or "").strip("/")
    if suggested_name and clean_subpath and not from_subpath_readme:
        leaf = clean_subpath.rsplit("/", 1)[-1].strip()
        leaf_clean = _sanitize_suggested_repo_name(leaf, max_len=24)
        if leaf_clean and leaf_clean.lower() not in suggested_name.lower():
            sep = " - "
            title_budget = max(1, 64 - len(sep) - len(leaf_clean))
            prefix = (
                _truncate_clean(suggested_name, title_budget) or suggested_name[:title_budget]
                if len(suggested_name) > title_budget
                else suggested_name
            )
            combined = _sanitize_suggested_repo_name(f"{prefix}{sep}{leaf_clean}", max_len=64)
            if combined:
                suggested_name = combined

    return {
        "suggested_repo_name": suggested_name,
        "repo_description": repo_description,
        "name_source": name_source,
    }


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

    # Best-effort semantic name & summary extraction from README (only fetches when README exists in tree or subpath is queried)
    subpath_readme_path = ""
    root_readme_path = ""
    if tree_path:
        sub_target = f"{tree_path.strip('/')}/readme.md".lower()
        for item in entries:
            if item.get("type") == "file" and str(item.get("path") or "").strip("/").lower() == sub_target:
                subpath_readme_path = str(item.get("path") or "").strip("/")
                break
    for item in entries:
        if item.get("type") == "file" and str(item.get("path") or "").strip("/").lower() == "readme.md":
            root_readme_path = str(item.get("path") or "").strip("/")
            break
    if not root_readme_path and tree_path:
        root_readme_path = "README.md"

    readme_text = ""
    from_subpath_readme = False
    if subpath_readme_path or root_readme_path:
        def _query_readme() -> tuple[str, bool]:
            if subpath_readme_path:
                try:
                    sub_text = _fetch_readme_sync(cfg, ref.repo_id, actual_rev, subpath_readme_path, ref.api_host)
                except Exception:
                    sub_text = ""
                if sub_text.strip():
                    return sub_text, True
            if root_readme_path:
                try:
                    root_text = _fetch_readme_sync(cfg, ref.repo_id, actual_rev, root_readme_path, ref.api_host)
                except Exception:
                    root_text = ""
                if root_text.strip():
                    return root_text, False
            return "", False

        readme_text, from_subpath_readme = await asyncio.to_thread(_query_readme)

    semantics = extract_hf_repo_semantics(
        readme_text,
        None,
        ref.repo_id,
        subpath=ref.subpath if ref.kind == "tree" else "",
        from_subpath_readme=from_subpath_readme,
    )

    if not semantics["suggested_repo_name"] and (subpath_readme_path or root_readme_path):
        def _query_meta() -> Optional[dict[str, Any]]:
            try:
                return _fetch_model_meta_sync(cfg, ref.repo_id, ref.api_host)
            except Exception:
                return None

        model_meta = await asyncio.to_thread(_query_meta)
        if model_meta:
            semantics = extract_hf_repo_semantics(
                readme_text,
                model_meta,
                ref.repo_id,
                subpath=ref.subpath if ref.kind == "tree" else "",
                from_subpath_readme=from_subpath_readme,
            )

    return {
        "ok": True,
        "input_url": raw_url.strip(),
        "repo_id": ref.repo_id,
        "revision": actual_rev,
        "canonical_url": f"https://huggingface.co/{ref.repo_id}/tree/{actual_rev}",
        "suggested_folder_name": _safe_folder_suggestion(raw_folder),
        "suggested_repo_name": semantics["suggested_repo_name"],
        "repo_description": semantics["repo_description"],
        "name_source": semantics["name_source"],
        "folders": folders,
        "files": ordered_files,
        "recommended_pth": recommended_pth,
        "recommended_index": recommended_index,
        "recommended_files": recommended_files,
    }


async def suggest_hf_repo_name(cfg: AppConfig, raw_url: str) -> dict[str, Any]:
    """Fetches HF Model Card README and model metadata to suggest a semantic remark name."""
    ref = parse_hf_url(raw_url)
    subpath = ref.subpath if ref.kind == "tree" and ref.subpath else ""

    def _query() -> tuple[str, Optional[dict[str, Any]], bool]:
        readme_text = ""
        from_subpath_readme = False
        model_meta: Optional[dict[str, Any]] = None
        last_err: Optional[Exception] = None

        revs_to_try = [ref.revision]
        if not ref.explicit_revision and ref.revision == "main":
            revs_to_try.append("master")

        if subpath:
            for rev in revs_to_try:
                try:
                    readme_text = _fetch_readme_sync(cfg, ref.repo_id, rev, f"{subpath}/README.md", ref.api_host)
                    if readme_text:
                        from_subpath_readme = True
                        break
                except urllib.error.HTTPError as exc:
                    if exc.code in (401, 403):
                        raise RuntimeError("该 Hugging Face 仓库为私有或受限访问，暂无法直接读取。")
                    last_err = exc
                    if exc.code != 404:
                        break
                except urllib.error.URLError as exc:
                    raise RuntimeError(
                        f"无法连接 Hugging Face（{exc.reason}）。若国内网络受限，请在右上角 ⚙ 设置填写本地 HTTP 代理。"
                    )

        if not readme_text:
            for rev in revs_to_try:
                try:
                    readme_text = _fetch_readme_sync(cfg, ref.repo_id, rev, "README.md", ref.api_host)
                    break
                except urllib.error.HTTPError as exc:
                    if exc.code in (401, 403):
                        raise RuntimeError("该 Hugging Face 仓库为私有或受限访问，暂无法直接读取。")
                    last_err = exc
                    if exc.code != 404:
                        break
                except urllib.error.URLError as exc:
                    raise RuntimeError(
                        f"无法连接 Hugging Face（{exc.reason}）。若国内网络受限，请在右上角 ⚙ 设置填写本地 HTTP 代理。"
                    )

        try:
            model_meta = _fetch_model_meta_sync(cfg, ref.repo_id, ref.api_host)
        except urllib.error.HTTPError as exc:
            if not readme_text:
                if exc.code in (401, 403):
                    raise RuntimeError("该 Hugging Face 仓库为私有或受限访问，暂无法直接读取。")
                if exc.code == 404:
                    raise RuntimeError(f"未找到仓库：{ref.repo_id}")
                raise RuntimeError(f"请求 Hugging Face 失败 (HTTP {exc.code})")
        except urllib.error.URLError as exc:
            if not readme_text:
                raise RuntimeError(
                    f"无法连接 Hugging Face（{exc.reason}）。若国内网络受限，请在右上角 ⚙ 设置填写本地 HTTP 代理。"
                )
        except Exception:
            if not readme_text and last_err is not None:
                raise RuntimeError(f"读取 Hugging Face 仓库信息失败：{last_err}")

        return readme_text, model_meta, from_subpath_readme

    readme_text, model_meta, from_subpath_readme = await asyncio.to_thread(_query)
    semantics = extract_hf_repo_semantics(
        readme_text,
        model_meta,
        ref.repo_id,
        subpath=subpath,
        from_subpath_readme=from_subpath_readme,
    )
    return {
        "ok": True,
        "input_url": raw_url.strip(),
        "repo_id": ref.repo_id,
        "suggested_repo_name": semantics["suggested_repo_name"],
        "repo_description": semantics["repo_description"],
        "name_source": semantics["name_source"],
    }
