"""Colab-side 3-stage UVR separation pipeline using isolated Python 3.12 uv venv.

Replicates the exact Eddycrack864/UVR5-UI backend (audio-separator[gpu]==0.47.0,
onnxruntime-gpu<1.27, librosa<1.0) and routes stems into the user's exact 4-folder
Google Drive structure:
  1. music/<batch>/ -> Vocal and Instrumental Separation/ (Instr outer, Vocals -> /<batch>/)
  2. Vocal and Instrumental Separation/<batch>/ -> De-harmony/ (Backing outer, Vocals -> /<batch>/)
  3. De-harmony/<batch>/ -> De-reverb/ (Reverb outer, NoReverb dry -> /<batch>/)
"""

from __future__ import annotations

import base64
import ctypes
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

UVR_VENV = Path("/content/uvr_venv")
UVR_PYTHON = UVR_VENV / "bin" / "python"
UVR_READY = UVR_VENV / ".ready_v1"
WORKER_PATH = Path("/tmp/_uvr_pipeline_worker.py")
WORKER_PID_FILE = Path("/tmp/_uvr_worker.pid")
_UNSET = object()

WORKER_SOURCE = r'''
from __future__ import annotations

import gc
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import torch
from audio_separator.separator import Separator

AUDIO_EXTS = {
    ".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac", ".opus", ".wma", ".mp4", ".mkv", ".webm",
}
MODEL_DIR = Path("/tmp/uvr_models")
TMP_IN_BASE = Path("/tmp/uvr_stage_in")
TMP_OUT_BASE = Path("/tmp/uvr_stage_out")
MAX_OUT_UTF8_BYTES = 165
MAX_OUT_CHARS = 145
BUILTIN_PRIOR_TAG_PATTERNS = (
    r"vocals?",
    r"instrumental",
    r"backing",
    r"other",
    r"noreverb",
    r"no[\s_-]+reverb",
    r"reverb",
    r"dry",
)
PRIOR_TAG_RE = re.compile(
    r"_\((?:vocals?|instrumental|backing|other|noreverb|no reverb|reverb|dry)\)(?:_.*)?$",
    re.IGNORECASE,
)


def _clean_stem_tag(tag: str) -> str:
    s = str(tag or "").strip()
    if len(s) >= 2 and (
        (s.startswith("(") and s.endswith(")"))
        or (s.startswith("（") and s.endswith("）"))
    ):
        s = s[1:-1].strip()
    return s


def _norm_stem_key(tag: str) -> str:
    return re.sub(r"[\s_-]+", "", _clean_stem_tag(tag)).lower()


def _build_stage_primary_tokens(
    stage_idx: int,
    stem_tag: str,
    default_tokens: tuple[str, ...],
) -> tuple[str, ...]:
    cleaned = _clean_stem_tag(stem_tag)
    if not cleaned:
        return default_tokens
    low = cleaned.lower()
    nk = _norm_stem_key(cleaned)
    if nk in ("vocals", "vocal"):
        return tuple(dict.fromkeys([f"({low})", "(vocals)", "(vocal)"]))
    if nk == "noreverb":
        return tuple(dict.fromkeys([f"({low})", "(noreverb)", "(no reverb)"]))
    return (f"({low})",)


def _extract_leading_stem_tag(suffix_part: str) -> str | None:
    m = re.match(r"^_\(([^)]+)\)", suffix_part)
    return m.group(1) if m else None


def _stem_matches_tokens(raw_tag: str, primary_tokens: tuple[str, ...]) -> bool:
    raw_key = _norm_stem_key(raw_tag)
    if not raw_key:
        return False
    for tok in primary_tokens:
        inner = tok[1:-1] if (tok.startswith("(") and tok.endswith(")")) else tok
        if _norm_stem_key(inner) == raw_key:
            return True
    return False


def _build_prior_tag_re(extra_prior_tags: tuple[str, ...] = ()) -> re.Pattern[str]:
    parts = list(BUILTIN_PRIOR_TAG_PATTERNS)
    for raw in extra_prior_tags:
        cleaned = _clean_stem_tag(raw)
        if not cleaned:
            continue
        chunks = [re.escape(c) for c in re.split(r"[\s_-]+", cleaned) if c]
        if chunks:
            parts.append(r"[\s_-]+".join(chunks))
    joined = "|".join(dict.fromkeys(parts))
    return re.compile(rf"_\((?:{joined})\)(?:_.*)?$", re.IGNORECASE)


def _inspect_model_stems(separator) -> tuple[list[str], bool]:
    mi = getattr(separator, "model_instance", None)
    if mi is None:
        return [], False
    stems: list[str] = []
    seen_keys: set[str] = set()

    def _add(val) -> None:
        if isinstance(val, str):
            s = val.strip()
            nk = _norm_stem_key(s)
            if s and nk and nk not in seen_keys:
                seen_keys.add(nk)
                stems.append(s)

    prim = getattr(mi, "primary_stem_name", None)
    sec = getattr(mi, "secondary_stem_name", None)
    _add(prim)
    _add(sec)

    raw_instruments = None
    model_data = getattr(mi, "model_data", None)
    if isinstance(model_data, dict):
        training = model_data.get("training")
        if isinstance(training, dict):
            raw_instruments = training.get("instruments")
            if isinstance(raw_instruments, (list, tuple)):
                for inst in raw_instruments:
                    _add(inst)

    raw_sources = getattr(mi, "sources", None)
    is_demucs = "demucs" in type(mi).__name__.lower()
    is_multistem = (
        (isinstance(raw_instruments, (list, tuple)) and len(raw_instruments) > 2)
        or (isinstance(raw_sources, (list, tuple)) and len(raw_sources) > 2)
        or len(stems) > 2
    )
    has_both_stems = (
        isinstance(prim, str)
        and bool(prim.strip())
        and isinstance(sec, str)
        and bool(sec.strip())
        and _norm_stem_key(prim) != _norm_stem_key(sec)
    )
    is_complete_known = bool(has_both_stems and not is_demucs and not is_multistem)
    return stems, is_complete_known


def copy_to_drive(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_name(f".{dst.name}.part")
    try:
        shutil.copyfile(src, tmp_dst)
        tmp_dst.replace(dst)
    except Exception:
        tmp_dst.unlink(missing_ok=True)
        raise


def _file_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fp:
        while chunk := fp.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def log(msg: str) -> None:
    print(msg, flush=True)


def list_audio_files(folder: Path) -> list[Path]:
    if not folder.exists() or not folder.is_dir():
        return []
    return sorted(
        [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS],
        key=lambda x: x.name.lower(),
    )


def _extract_song_base(stem: str, extra_prior_tags: tuple[str, ...] = ()) -> str:
    pat = _build_prior_tag_re(extra_prior_tags) if extra_prior_tags else PRIOR_TAG_RE
    cleaned = pat.sub("", stem).strip()
    return cleaned or stem


def _truncate_utf8(text: str, max_bytes: int, max_chars: int) -> str:
    s = text[:max_chars]
    while len(s.encode("utf-8")) > max_bytes and s:
        s = s[:-1]
    return s.rstrip(" _-.")


def _compact_base_prefix(
    input_stem: str,
    stage_idx: int,
    suffix_tail: str,
    extra_prior_tags: tuple[str, ...] = (),
) -> str:
    base = (
        input_stem
        if stage_idx == 1
        else _extract_song_base(input_stem, extra_prior_tags=extra_prior_tags)
    )
    tail_bytes = len(suffix_tail.encode("utf-8"))
    tail_chars = len(suffix_tail)
    avail_bytes = MAX_OUT_UTF8_BYTES - tail_bytes
    avail_chars = MAX_OUT_CHARS - tail_chars
    if (
        stage_idx == 1
        and base == input_stem
        and len(base.encode("utf-8")) <= avail_bytes
        and len(base) <= avail_chars
    ):
        return base
    h6 = hashlib.md5(input_stem.encode("utf-8")).hexdigest()[:6]
    display_base = re.sub(r"_[0-9a-f]{6}$", "", base) if stage_idx > 1 else base
    if not display_base:
        display_base = base
    short = _truncate_utf8(display_base, max(24, avail_bytes - 7), max(12, avail_chars - 7))
    return f"{short}_{h6}" if short else h6


def _legacy_compact_base_prefix(
    input_stem: str,
    stage_idx: int,
    suffix_tail: str,
    extra_prior_tags: tuple[str, ...] = (),
) -> str:
    base = _extract_song_base(input_stem, extra_prior_tags=extra_prior_tags)
    tail_bytes = len(suffix_tail.encode("utf-8"))
    tail_chars = len(suffix_tail)
    avail_bytes = MAX_OUT_UTF8_BYTES - tail_bytes
    avail_chars = MAX_OUT_CHARS - tail_chars
    if len(base.encode("utf-8")) <= avail_bytes and len(base) <= avail_chars:
        return base
    h6 = hashlib.md5(base.encode("utf-8")).hexdigest()[:6]
    short = _truncate_utf8(base, max(24, avail_bytes - 7), max(12, avail_chars - 7))
    return f"{short}_{h6}" if short else h6


def _has_legacy_prefix_collision(
    legacy_prefix: str,
    input_stem: str,
    stage_idx: int,
    tail: str,
    sibling_stems: set[str] | None,
    extra_prior_tags: tuple[str, ...],
) -> bool:
    if not sibling_stems:
        return False
    return any(
        other != input_stem
        and _legacy_compact_base_prefix(
            other, stage_idx, tail, extra_prior_tags=extra_prior_tags
        ).lower()
        == legacy_prefix
        for other in sibling_stems
    )


def safe_target_filename(
    out_name: str,
    input_stem: str,
    stage_idx: int,
    primary_tokens: tuple[str, ...],
    is_primary: bool,
    extra_prior_tags: tuple[str, ...] = (),
) -> str:
    """Keeps native audio-separator filename when safe; compacts intermediate model tags only when approaching OS limits."""
    if len(out_name.encode("utf-8")) <= MAX_OUT_UTF8_BYTES and len(out_name) <= MAX_OUT_CHARS:
        return out_name

    p = Path(out_name)
    ext = p.suffix
    new_part = p.stem[len(input_stem):] if p.stem.startswith(input_stem) else p.stem
    m_tag = re.search(r"_\(([^)]+)\)", new_part)
    if m_tag:
        tag = f"_({m_tag.group(1)})"
    elif is_primary:
        tag = f"_{primary_tokens[0]}"
    else:
        tag = "_(Other)"
    tail = f"{tag}_s{stage_idx}{ext}"
    prefix = _compact_base_prefix(
        input_stem, stage_idx, tail, extra_prior_tags=extra_prior_tags
    )
    return f"{prefix}{tail}"


def _matches_stage_output(
    filename: str,
    input_stem: str,
    primary_tokens: tuple[str, ...],
    stage_idx: int,
    expected_ext: str | None = None,
    extra_prior_tags: tuple[str, ...] = (),
    any_stem_tag: bool = False,
    sibling_stems: set[str] | None = None,
) -> bool:
    p = Path(filename)
    if expected_ext is not None and p.suffix.lower() != expected_ext.lower():
        return False
    if sibling_stems:
        for sib in sibling_stems:
            if len(sib) > len(input_stem) and filename.startswith(f"{sib}_("):
                return False
    if filename.startswith(input_stem):
        rest = filename[len(input_stem):]
        leading_tag = _extract_leading_stem_tag(rest)
        if any_stem_tag:
            rest_stem = p.stem[len(input_stem):] if p.stem.startswith(input_stem) else ""
            if (
                leading_tag is not None
                and leading_tag.strip()
                and re.match(r"^_\([^)]+\)_(?!\().+$", rest_stem)
            ):
                return True
        else:
            rest_stem = p.stem[len(input_stem):] if p.stem.startswith(input_stem) else ""
            if not re.match(r"^_\([^)]+\)_\(", rest_stem):
                if leading_tag is not None:
                    if _stem_matches_tokens(leading_tag, primary_tokens):
                        return True
                else:
                    rest_low = rest.lower()
                    if rest_low.startswith("_(") and any(rest_low.startswith(f"_{tok}") for tok in primary_tokens):
                        return True
    stem_low = p.stem.lower()
    m_compact = re.search(rf"_\(([^)]+)\)_s{stage_idx}$", p.stem, re.IGNORECASE)
    if m_compact:
        raw_tag = m_compact.group(1)
        tag_ok = bool(raw_tag.strip()) if any_stem_tag else _stem_matches_tokens(raw_tag, primary_tokens)
        if tag_ok:
            tail = f"_({raw_tag})_s{stage_idx}{p.suffix}"
            compact_prefix = _compact_base_prefix(
                input_stem, stage_idx, tail, extra_prior_tags=extra_prior_tags
            ).lower()
            tag_tail_low = f"_({raw_tag.lower()})_s{stage_idx}"
            if stem_low == f"{compact_prefix}{tag_tail_low}":
                return True
            if stage_idx > 1:
                legacy_prefix = _legacy_compact_base_prefix(
                    input_stem, stage_idx, tail, extra_prior_tags=extra_prior_tags
                ).lower()
                if stem_low == f"{legacy_prefix}{tag_tail_low}" and not _has_legacy_prefix_collision(
                    legacy_prefix, input_stem, stage_idx, tail, sibling_stems, extra_prior_tags
                ):
                    return True
    if any_stem_tag:
        return False
    for tok in primary_tokens:
        tail = f"_{tok}_s{stage_idx}{p.suffix}"
        compact_prefix = _compact_base_prefix(
            input_stem, stage_idx, tail, extra_prior_tags=extra_prior_tags
        ).lower()
        if stem_low == f"{compact_prefix}_{tok}_s{stage_idx}":
            return True
        if stage_idx > 1:
            legacy_prefix = _legacy_compact_base_prefix(
                input_stem, stage_idx, tail, extra_prior_tags=extra_prior_tags
            ).lower()
            if stem_low == f"{legacy_prefix}_{tok}_s{stage_idx}" and not _has_legacy_prefix_collision(
                legacy_prefix, input_stem, stage_idx, tail, sibling_stems, extra_prior_tags
            ):
                return True
    return False


def find_existing_outputs(
    input_stem: str,
    check_dirs: list[Path],
    primary_tokens: tuple[str, ...],
    stage_idx: int,
    expected_ext: str | None = None,
    extra_prior_tags: tuple[str, ...] = (),
    any_stem_tag: bool = False,
    sibling_stems: set[str] | None = None,
) -> list[Path]:
    found: list[Path] = []
    for d in check_dirs:
        if not d.exists():
            continue
        for f in d.iterdir():
            if (
                f.is_file()
                and f.stat().st_size > 1024
                and _matches_stage_output(
                    f.name,
                    input_stem,
                    primary_tokens,
                    stage_idx,
                    expected_ext=expected_ext,
                    extra_prior_tags=extra_prior_tags,
                    any_stem_tag=any_stem_tag,
                    sibling_stems=sibling_stems,
                )
            ):
                found.append(f)
    return found


def is_primary_target(filename: str, input_stem: str, primary_tokens: tuple[str, ...]) -> bool:
    """Match stem tags ONLY against the new suffix added by the current separation stage."""
    suffix_part = filename[len(input_stem):] if filename.startswith(input_stem) else filename
    leading_tag = _extract_leading_stem_tag(suffix_part)
    if leading_tag is not None:
        return _stem_matches_tokens(leading_tag, primary_tokens)
    low = suffix_part.lower()
    return any(tok in low for tok in primary_tokens)


def run_stage(
    *,
    stage_idx: int,
    stage_title: str,
    model_filename: str,
    drive_root: Path,
    input_dir: Path,
    outer_output_dir: Path,
    batch_output_dir: Path,
    primary_tokens: tuple[str, ...],
    output_format: str,
    overwrite: bool,
    extra_skip_dirs: list[Path] | None = None,
    discard_filtered: bool = False,
    stem_tag: str = "",
    extra_prior_tags: tuple[str, ...] = (),
) -> dict:
    cleaned_stem_tag = _clean_stem_tag(stem_tag)
    if cleaned_stem_tag:
        primary_tokens = _build_stage_primary_tokens(stage_idx, cleaned_stem_tag, primary_tokens)
    mode_desc = "仅保留单轨（不保留滤项）" if discard_filtered else "保留两轨（滤项写入外层目录）"
    tag_desc = cleaned_stem_tag if cleaned_stem_tag else f"自动默认 {', '.join(primary_tokens)}"

    log(f"\n========== [阶段 {stage_idx}/3] {stage_title} ==========")
    log(f"模型: {model_filename}")
    log(f"输出模式: {mode_desc} | 保留标签: {tag_desc}")
    log(f"输入目录: {input_dir}")
    log(f"外层目录: {outer_output_dir}")
    log(f"批次目标: {batch_output_dir}")

    inputs = list_audio_files(input_dir)
    if not inputs:
        raise RuntimeError(f"阶段 {stage_idx} 输入目录为空或不存在: {input_dir}")

    outer_output_dir.mkdir(parents=True, exist_ok=True)
    batch_output_dir.mkdir(parents=True, exist_ok=True)
    extra_dirs = extra_skip_dirs or []
    check_dirs = [batch_output_dir] + extra_dirs
    expected_ext = f".{output_format.lower().lstrip('.')}"

    todo: list[Path] = []
    skipped = 0
    for f in inputs:
        resume_siblings = {p.stem for p in inputs if p.stem != f.stem}
        if not overwrite and find_existing_outputs(
            f.stem,
            check_dirs,
            primary_tokens,
            stage_idx,
            expected_ext=expected_ext,
            extra_prior_tags=extra_prior_tags,
            sibling_stems=resume_siblings,
        ):
            log(f"  [跳过/断点续跑] 已存在目标人声: {f.name}")
            skipped += 1
        else:
            todo.append(f)

    if not todo:
        log(f"[阶段 {stage_idx}] 全部 {len(inputs)} 首已完成，直接进入下一阶段。")
        return {
            "processed": 0,
            "skipped": skipped,
            "failed": 0,
            "failed_files": [],
            "total": len(inputs),
            "written_files": [],
            "outer_written_files": [],
        }

    tmp_stage_dir = TMP_OUT_BASE / f"stage_{stage_idx}"
    if tmp_stage_dir.exists():
        shutil.rmtree(tmp_stage_dir, ignore_errors=True)
    tmp_stage_dir.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    log(f"正在加载模型 {model_filename} 到 GPU ...")
    t0 = time.time()
    sep_kwargs: dict = {
        "model_file_dir": str(MODEL_DIR),
        "output_dir": str(tmp_stage_dir),
        "output_format": output_format,
    }
    if discard_filtered and cleaned_stem_tag:
        sep_kwargs["output_single_stem"] = cleaned_stem_tag
    separator = Separator(**sep_kwargs)

    processed = 0
    failed_files: list[str] = []
    written_files: list[dict] = []
    outer_written_files: list[dict] = []
    mi = None
    try:
        separator.load_model(model_filename=model_filename)
        model_stems, is_complete_known = _inspect_model_stems(separator)
        mi = getattr(separator, "model_instance", None)

        if cleaned_stem_tag:
            matched_native = next(
                (s for s in model_stems if _norm_stem_key(s) == _norm_stem_key(cleaned_stem_tag)),
                None,
            )
            if matched_native is None:
                matched_native = next(
                    (s for s in model_stems if _stem_matches_tokens(s, primary_tokens)),
                    None,
                )
            if matched_native is not None:
                if matched_native != cleaned_stem_tag:
                    log(f"[保留标签] 已自动对齐模型原生标签: {cleaned_stem_tag} -> {matched_native}")
                if discard_filtered:
                    if hasattr(separator, "output_single_stem"):
                        separator.output_single_stem = matched_native
                    if mi is not None and hasattr(mi, "output_single_stem"):
                        mi.output_single_stem = matched_native
            elif is_complete_known:
                raise RuntimeError(
                    f"当前模型不支持保留标签「{cleaned_stem_tag}」，可用标签为 {model_stems}，请检查「保留标签」设置"
                )
            else:
                log(
                    f"[保留标签] 警告：未能在模型已知标签 {model_stems or ['未知']} 中匹配「{cleaned_stem_tag}」，"
                    f"将继续推理并在输出阶段校验。"
                )
        elif discard_filtered:
            matched_default = next(
                (s for s in model_stems if _stem_matches_tokens(s, primary_tokens)),
                None,
            )
            if matched_default is not None:
                log(f"[单轨加速] 已匹配模型原生标签: {matched_default}")
                if hasattr(separator, "output_single_stem"):
                    separator.output_single_stem = matched_default
                if mi is not None and hasattr(mi, "output_single_stem"):
                    mi.output_single_stem = matched_default

        mi = None
        log(f"模型加载完成 ({time.time() - t0:.1f}s)，待处理 {len(todo)}/{len(inputs)} 首。")

        for idx, audio_path in enumerate(todo, start=1):
            st = time.time()
            log(f"  [{idx}/{len(todo)}] 正在处理: {audio_path.name}")
            # Clean staging folder before each file to avoid stale stems
            for old in tmp_stage_dir.iterdir():
                if old.is_file():
                    old.unlink()

            work_input: Path | None = None
            try:
                sibling_stems = {p.stem for p in inputs if p.stem != audio_path.stem} if overwrite else None
                existing_before = (
                    find_existing_outputs(
                        audio_path.stem,
                        check_dirs,
                        primary_tokens,
                        stage_idx,
                        expected_ext=None,
                        extra_prior_tags=extra_prior_tags,
                        any_stem_tag=True,
                        sibling_stems=sibling_stems,
                    )
                    if overwrite
                    else []
                )
                grouped_hit = next((p for p in existing_before if p.parent in extra_dirs), None)
                TMP_IN_BASE.mkdir(parents=True, exist_ok=True)
                work_input = TMP_IN_BASE / f"in_s{stage_idx}_{idx}{audio_path.suffix}"
                work_input.unlink(missing_ok=True)
                work_input.symlink_to(audio_path.resolve())
                sep_input = work_input

                sep_stem = work_input.stem
                san_sep_stem = re.sub(r"_+", "_", sep_stem).strip("_. ") or sep_stem
                produced = separator.separate(str(sep_input))
                moved_primary = 0
                moved_primary_paths: list[Path] = []
                song_written_primary: list[dict] = []
                song_written_outer: list[dict] = []
                actual_tags: list[str] = []
                for raw_out in produced:
                    out_path = Path(raw_out)
                    if not out_path.is_absolute():
                        out_path = tmp_stage_dir / out_path.name
                    if not out_path.exists() or out_path.stat().st_size == 0:
                        continue
                    matched_prefix = (
                        sep_stem
                        if out_path.name.startswith(sep_stem)
                        else (
                            san_sep_stem
                            if out_path.name.startswith(san_sep_stem)
                            else ""
                        )
                    )
                    suffix_for_tag = out_path.name[len(matched_prefix):] if matched_prefix else out_path.name
                    extracted_tag = _extract_leading_stem_tag(suffix_for_tag)
                    if not extracted_tag:
                        m_any_tag = re.search(r"_\(([^)]+)\)", suffix_for_tag)
                        extracted_tag = m_any_tag.group(1) if m_any_tag else None
                    if extracted_tag and extracted_tag not in actual_tags:
                        actual_tags.append(extracted_tag)

                    is_prim = is_primary_target(out_path.name, matched_prefix or sep_stem, primary_tokens)
                    if matched_prefix:
                        logical_name = f"{audio_path.stem}{out_path.name[len(matched_prefix):]}"
                    else:
                        logical_name = out_path.name
                    target_name = safe_target_filename(
                        logical_name,
                        audio_path.stem,
                        stage_idx,
                        primary_tokens,
                        is_prim,
                        extra_prior_tags=extra_prior_tags,
                    )
                    if target_name != logical_name:
                        log(f"    [防超长] 自动精简输出文件名 -> {target_name}")
                    if is_prim:
                        target_dir = grouped_hit.parent if (overwrite and grouped_hit is not None) else batch_output_dir
                        dst = target_dir / target_name
                        file_size = int(out_path.stat().st_size)
                        file_md5 = _file_md5(out_path)
                        copy_to_drive(out_path, dst)
                        out_path.unlink(missing_ok=True)
                        moved_primary += 1
                        moved_primary_paths.append(dst.resolve())
                        song_written_primary.append(
                            {
                                "rel_path": dst.relative_to(drive_root).as_posix(),
                                "size": file_size,
                                "md5": file_md5,
                            }
                        )
                        tag_label = "覆盖更新已分组干音" if target_dir in extra_dirs else "批次人声/干音"
                        log(f"    -> [{tag_label}] {dst.parent.name}/{dst.name}")
                    elif not discard_filtered:
                        dst = outer_output_dir / target_name
                        file_size = int(out_path.stat().st_size)
                        file_md5 = _file_md5(out_path)
                        copy_to_drive(out_path, dst)
                        out_path.unlink(missing_ok=True)
                        song_written_outer.append(
                            {
                                "rel_path": dst.relative_to(drive_root).as_posix(),
                                "size": file_size,
                                "md5": file_md5,
                            }
                        )
                        log(f"    -> [外层保留] {dst.parent.name}/{dst.name}")
                    else:
                        out_path.unlink(missing_ok=True)
                        log(f"    -> [已丢弃滤项] {out_path.name}")

                if moved_primary == 0:
                    raise RuntimeError(
                        f"未识别到主目标干声标签 {primary_tokens}；"
                        f"本次模型实际输出标签: {actual_tags or ['无']}，"
                        f"检测到模型可用标签: {model_stems or ['未知']}。"
                        f"请在高级选项「保留标签」中填入对应目标标签后重试。"
                    )
                written_files.extend(song_written_primary)
                outer_written_files.extend(song_written_outer)
                if overwrite and existing_before:
                    for old_file in existing_before:
                        if old_file.exists() and old_file.resolve() not in moved_primary_paths:
                            old_file.unlink(missing_ok=True)
                log(f"  完成 [{idx}/{len(todo)}] ({time.time() - st:.1f}s)")
                processed += 1
            except Exception as exc:
                failed_files.append(audio_path.name)
                log(f"  [失败] {audio_path.name}: {type(exc).__name__}: {exc}")
            finally:
                if work_input is not None:
                    work_input.unlink(missing_ok=True)
    finally:
        mi = None
        del separator
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if processed == 0 and skipped == 0 and failed_files:
        raise RuntimeError(f"阶段 {stage_idx} 全部 {len(failed_files)} 首处理失败：{', '.join(failed_files[:3])}")

    return {
        "processed": processed,
        "skipped": skipped,
        "failed": len(failed_files),
        "failed_files": failed_files,
        "total": len(inputs),
        "written_files": written_files,
        "outer_written_files": outer_written_files,
    }


def _run_main() -> None:
    cfg = json.loads(Path("/tmp/_uvr_job_config.json").read_text(encoding="utf-8"))
    folders = cfg["folders"]
    uvr = cfg["uvr"]
    batch_name = cfg["batch_name"].strip("/")
    overwrite = bool(cfg.get("overwrite", False))
    stages = set(cfg.get("stages") or [1, 2, 3])

    s1_discard = bool(uvr.get("stage1_discard_filtered", False))
    s2_discard = bool(uvr.get("stage2_discard_filtered", False))
    s3_discard = bool(uvr.get("stage3_discard_filtered", False))
    s1_stem_tag = _clean_stem_tag(str(uvr.get("stage1_stem_tag") or ""))
    s2_stem_tag = _clean_stem_tag(str(uvr.get("stage2_stem_tag") or ""))
    s3_stem_tag = _clean_stem_tag(str(uvr.get("stage3_stem_tag") or ""))
    s1_prior_tags: tuple[str, ...] = ()
    s2_prior_tags = tuple(t for t in (s1_stem_tag,) if t)
    s3_prior_tags = tuple(dict.fromkeys(t for t in (s1_stem_tag, s2_stem_tag) if t))

    s1_tokens = _build_stage_primary_tokens(1, s1_stem_tag, ("(vocals)", "(vocal)"))
    s2_tokens = _build_stage_primary_tokens(2, s2_stem_tag, ("(vocals)", "(vocal)"))
    s3_tokens = _build_stage_primary_tokens(3, s3_stem_tag, ("(noreverb)", "(no reverb)", "(dry)"))

    root = Path(folders["drive_root"])
    if not root.exists():
        raise RuntimeError(f"Google Drive 未挂载: {root}")

    log(f"CUDA 可用: {torch.cuda.is_available()} | 设备: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    log(f"批次名称: {batch_name} | 导出格式: {uvr['output_format']} | 覆盖重跑: {overwrite}")

    music_batch = root / folders["music_dir"].strip("/") / batch_name
    vocal_outer = root / folders["vocal_sep_dir"].strip("/")
    vocal_batch = vocal_outer / batch_name
    deharm_outer = root / folders["deharmony_dir"].strip("/")
    deharm_batch = deharm_outer / batch_name
    derev_outer = root / folders["dereverb_dir"].strip("/")
    derev_batch = derev_outer / batch_name

    summary: dict[str, dict] = {}
    synced = False
    try:
        if 1 in stages:
            summary["stage1"] = run_stage(
                stage_idx=1,
                stage_title="人声 / 伴奏分离 (BS-Roformer-Viperx-1297)",
                model_filename=uvr["stage1_vocal_model"],
                drive_root=root,
                input_dir=music_batch,
                outer_output_dir=vocal_outer,
                batch_output_dir=vocal_batch,
                primary_tokens=s1_tokens,
                output_format=uvr["output_format"],
                overwrite=overwrite,
                discard_filtered=s1_discard,
                stem_tag=s1_stem_tag,
                extra_prior_tags=s1_prior_tags,
            )

        if 2 in stages:
            summary["stage2"] = run_stage(
                stage_idx=2,
                stage_title="去和声 (BS Roformer Karaoke by Anvuew)",
                model_filename=uvr["stage2_karaoke_model"],
                drive_root=root,
                input_dir=vocal_batch,
                outer_output_dir=deharm_outer,
                batch_output_dir=deharm_batch,
                primary_tokens=s2_tokens,
                output_format=uvr["output_format"],
                overwrite=overwrite,
                discard_filtered=s2_discard,
                stem_tag=s2_stem_tag,
                extra_prior_tags=s2_prior_tags,
            )

        if 3 in stages:
            summary["stage3"] = run_stage(
                stage_idx=3,
                stage_title="去混响 (MelBand Roformer De-Reverb by Anvuew)",
                model_filename=uvr["stage3_dereverb_model"],
                drive_root=root,
                input_dir=deharm_batch,
                outer_output_dir=derev_outer,
                batch_output_dir=derev_batch,
                primary_tokens=s3_tokens,
                output_format=uvr["output_format"],
                overwrite=overwrite,
                extra_skip_dirs=[derev_batch / "男声", derev_batch / "女声"],
                discard_filtered=s3_discard,
                stem_tag=s3_stem_tag,
                extra_prior_tags=s3_prior_tags,
            )

        all_failed_files: list[str] = []
        all_written_files: list[dict] = []
        all_outer_written_files: list[dict] = []
        any_processed = False
        for st_res in summary.values():
            all_failed_files.extend(st_res.get("failed_files") or [])
            all_written_files.extend(st_res.get("written_files") or [])
            all_outer_written_files.extend(st_res.get("outer_written_files") or [])
            if st_res.get("processed", 0) > 0:
                any_processed = True

        if any_processed:
            if hasattr(os, "sync"):
                os.sync()
            synced = True
            time.sleep(1.5)

        print("___JSON_START___", flush=True)
        print(
            json.dumps(
                {
                    "ok": True,
                    "batch_name": batch_name,
                    "summary": summary,
                    "written_files": all_written_files,
                    "outer_written_files": all_outer_written_files,
                    "partial_failure": bool(all_failed_files),
                    "failed_count": len(all_failed_files),
                    "failed_files": all_failed_files,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        print("___JSON_END___", flush=True)
    finally:
        if not synced and any(st_res.get("processed", 0) > 0 for st_res in summary.values()):
            if hasattr(os, "sync"):
                os.sync()


def main() -> None:
    try:
        _run_main()
    except Exception as exc:
        print("___JSON_START___", flush=True)
        print(
            json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False),
            flush=True,
        )
        print("___JSON_END___", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
'''


def _set_pdeathsig() -> None:
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").prctl(1, signal.SIGKILL)
        except Exception:
            pass


def _cleanup_stale_pid(pid_file: Path) -> None:
    if not pid_file.exists():
        return
    try:
        old_pid = int(pid_file.read_text(encoding="utf-8").strip())
    except Exception:
        old_pid = 0
    if old_pid > 0 and old_pid != os.getpid():
        try:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(old_pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=3,
                )
            else:
                os.kill(old_pid, signal.SIGKILL)
                try:
                    os.waitpid(old_pid, os.WNOHANG)
                except ChildProcessError:
                    pass
                time.sleep(0.2)
        except (ProcessLookupError, PermissionError, OSError, subprocess.SubprocessError):
            pass
    try:
        pid_file.unlink(missing_ok=True)
    except Exception:
        pass


def run_cmd(cmd: list[str], *, check: bool = True, pid_file: Any = _UNSET) -> int:
    target_pid_file: Path | None = WORKER_PID_FILE if pid_file is _UNSET else pid_file
    if target_pid_file is not None:
        _cleanup_stale_pid(target_pid_file)
    popen_kwargs: dict[str, Any] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "text": True,
        "bufsize": 1,
    }
    if sys.platform.startswith("linux"):
        popen_kwargs["preexec_fn"] = _set_pdeathsig
    proc = subprocess.Popen(cmd, **popen_kwargs)
    if target_pid_file is not None:
        try:
            target_pid_file.parent.mkdir(parents=True, exist_ok=True)
            target_pid_file.write_text(str(proc.pid), encoding="utf-8")
        except Exception:
            pass
    saw_json_block = False
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            if line.strip() == "___JSON_START___":
                saw_json_block = True
            print(line, end="", flush=True)
        rc = proc.wait()
    except BaseException:
        try:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=3)
        except Exception:
            pass
        raise
    finally:
        if target_pid_file is not None:
            try:
                target_pid_file.unlink(missing_ok=True)
            except Exception:
                pass
    if check and rc != 0:
        if saw_json_block:
            sys.exit(rc)
        raise RuntimeError(f"命令失败 (exit={rc}): {' '.join(cmd)}")
    return rc


def ensure_uv() -> str:
    found = shutil.which("uv")
    if found:
        return found
    local_uv = Path.home() / ".local" / "bin" / "uv"
    if local_uv.exists():
        return str(local_uv)
    print("正在 Colab 上安装 uv 包管理器...", flush=True)
    run_cmd(["bash", "-lc", "curl -LsSf https://astral.sh/uv/install.sh | sh"])
    return str(local_uv)


def ensure_uvr_env() -> None:
    if UVR_READY.exists() and UVR_PYTHON.exists():
        print("检测到已就绪的 UVR 独立环境 (/content/uvr_venv)，跳过安装。", flush=True)
        return
    uv_bin = ensure_uv()
    print("首次运行：正在创建 UVR 独立 Python 3.12 环境并安装 audio-separator[gpu]==0.47.0 ...", flush=True)
    run_cmd([uv_bin, "venv", "--clear", str(UVR_VENV), "--python", "3.12", "--seed"])
    run_cmd(
        [
            uv_bin,
            "pip",
            "install",
            "--python",
            str(UVR_PYTHON),
            "audio-separator[gpu]==0.47.0",
            "onnxruntime-gpu[cuda]==1.26.0",
            "librosa<1.0",
        ]
    )
    UVR_READY.write_text("ok", encoding="utf-8")
    print("UVR 独立环境安装完成！", flush=True)


def main() -> None:
    try:
        print("已连上 Colab GPU，开始准备 UVR 三段分离环境...", flush=True)
        raw = os.environ.get("JOB_CONFIG_B64", "")
        if not raw:
            raise ValueError("Missing JOB_CONFIG_B64")
        cfg = json.loads(base64.b64decode(raw).decode("utf-8"))
        Path("/tmp/_uvr_job_config.json").write_text(
            json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        ensure_uvr_env()
        WORKER_PATH.write_text(WORKER_SOURCE, encoding="utf-8")
        run_cmd([str(UVR_PYTHON), "-u", str(WORKER_PATH)], pid_file=WORKER_PID_FILE)
    except Exception as exc:
        print("___JSON_START___", flush=True)
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False), flush=True)
        print("___JSON_END___", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
