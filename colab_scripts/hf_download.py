"""Colab-side Hugging Face model downloader directly into Google Drive ApplioBackup.

Executed via `colab exec -s <session> -f hf_download.py --env JOB_CONFIG_B64=...`
"""

from __future__ import annotations

import base64
from collections import Counter
import hashlib
import json
import os
import re
import shutil
import sys
import time
import urllib.parse
import urllib.request
import uuid
import zipfile
from pathlib import Path

TMP_DL_DIR = Path("/tmp/_hf_model_dl")
ALLOWED_EXTS = {".pth", ".index", ".zip"}
SKIP_TRAIN_PREFIXES = ("D_", "f0D")


def emit_json(data: dict) -> None:
    print("___JSON_START___", flush=True)
    print(json.dumps(data, ensure_ascii=False), flush=True)
    print("___JSON_END___", flush=True)


def load_payload() -> dict:
    raw = os.environ.get("JOB_CONFIG_B64", "")
    if not raw:
        raise ValueError("Missing JOB_CONFIG_B64 environment variable")
    return json.loads(base64.b64decode(raw).decode("utf-8"))


def emit_progress(percent: int, detail: str) -> None:
    pct = max(0, min(100, int(percent)))
    print(f"HF_PROGRESS|{pct}|{detail}", flush=True)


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


def download_hf_file(
    repo_id: str,
    revision: str,
    rel_path: str,
    local_part: Path,
    *,
    idx: int,
    total_files: int,
) -> None:
    rev_q = urllib.parse.quote(revision, safe="")
    path_q = urllib.parse.quote(rel_path.strip("/"), safe="/")
    url = f"https://huggingface.co/{repo_id}/resolve/{rev_q}/{path_q}"
    req = urllib.request.Request(url, headers={"User-Agent": "ai-cover-workflow/0.1"})

    filename = Path(rel_path).name
    lo = int(((idx - 1) / max(1, total_files)) * 100)
    hi = int((idx / max(1, total_files)) * 100)

    local_part.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    last_emit = 0.0
    done = 0

    try:
        with urllib.request.urlopen(req, timeout=60) as resp, local_part.open("wb") as out_fp:
            try:
                total = int(resp.headers.get("Content-Length") or 0)
            except (TypeError, ValueError):
                total = 0
            while True:
                chunk = resp.read(524288)
                if not chunk:
                    break
                out_fp.write(chunk)
                done += len(chunk)
                now = time.monotonic()
                if now - last_emit >= 0.4 or (total and done >= total):
                    last_emit = now
                    elapsed = max(0.05, now - t0)
                    speed_mb = (done / (1024 * 1024)) / elapsed
                    mb_done = done / (1024 * 1024)
                    if total > 0:
                        ratio = min(1.0, done / total)
                        pct = int(lo + (hi - lo) * ratio)
                        mb_tot = total / (1024 * 1024)
                        emit_progress(
                            pct,
                            f"[{idx}/{total_files}] 下载 {filename} · {mb_done:.1f}/{mb_tot:.1f} MB ({int(ratio * 100)}%) · {speed_mb:.1f} MB/s",
                        )
                    else:
                        emit_progress(lo, f"[{idx}/{total_files}] 下载 {filename} · {mb_done:.1f} MB · {speed_mb:.1f} MB/s")
        if total > 0 and done != total:
            raise RuntimeError(f"下载不完整 ({done}/{total} bytes): {rel_path}")
    except Exception:
        local_part.unlink(missing_ok=True)
        raise


def _sanitize_prefix_part(part: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", part).strip(" .")
    return cleaned or "dir"


def _build_parent_prefix(parent_parts: list[str]) -> str:
    if not parent_parts:
        return ""
    return "_".join(_sanitize_prefix_part(p) for p in parent_parts)


def _allocate_unique_name(
    base_name: str,
    parent_parts: list[str],
    force_prefix: bool,
    used_names: set[str],
    fallback_prefix: str = "",
) -> str:
    parent_prefix = _build_parent_prefix(parent_parts)
    fallback = _sanitize_prefix_part(fallback_prefix) if fallback_prefix else ""
    prefix = parent_prefix or fallback
    candidate = f"{prefix}__{base_name}" if (force_prefix and prefix) else base_name
    if candidate.lower() in used_names and prefix and not (force_prefix and prefix):
        candidate = f"{prefix}__{base_name}"
    if candidate.lower() in used_names:
        p = Path(candidate)
        idx = 2
        while True:
            numbered = f"{p.stem}_{idx}{p.suffix}"
            if numbered.lower() not in used_names:
                candidate = numbered
                break
            idx += 1
    used_names.add(candidate.lower())
    return candidate


def extract_zip_models(
    zip_path: Path,
    target_dir: Path,
    overwrite: bool,
    tmp_dir: Path = TMP_DL_DIR,
    used_names: set[str] | None = None,
    source_prefix: str = "",
    written_out: list[dict] | None = None,
) -> tuple[list[str], list[str]]:
    saved: list[str] = []
    skipped: list[str] = []
    names_seen = used_names if used_names is not None else set()
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        candidates: list[tuple[zipfile.ZipInfo, list[str], str, str]] = []
        for info in zf.infolist():
            if info.is_dir():
                continue
            member_path = info.filename.replace("\\", "/")
            parts = [p for p in member_path.split("/") if p and p != "."]
            if not parts or any(p == ".." or p.startswith((".", "__MACOSX")) for p in parts):
                continue
            name = Path(parts[-1]).name
            ext = Path(name).suffix.lower()
            if ext in (".pth", ".index"):
                candidates.append((info, parts[:-1], name, ext))

        non_d_pths = [c for c in candidates if c[3] == ".pth" and not c[2].startswith(SKIP_TRAIN_PREFIXES)]
        kept = [
            c for c in candidates
            if not (c[3] == ".pth" and non_d_pths and c[2].startswith(SKIP_TRAIN_PREFIXES))
        ]
        counts = Counter(c[2].lower() for c in kept)
        colliding_names = {name for name, cnt in counts.items() if cnt > 1}
        colliding_dirs = {
            tuple(c[1]) for c in kept if c[1] and c[2].lower() in colliding_names
        }

        for info, parent_parts, name, _ext in kept:
            force_prefix = name.lower() in colliding_names or tuple(parent_parts) in colliding_dirs
            target_name = _allocate_unique_name(
                name,
                parent_parts,
                force_prefix,
                names_seen,
                fallback_prefix=source_prefix,
            )
            dst = target_dir / target_name
            if not overwrite and dst.exists() and dst.stat().st_size > 1024:
                skipped.append(target_name)
                print(f"  [跳过] 云盘已存在: {target_name}", flush=True)
                continue
            tmp_extract = tmp_dir / f"_ext_{uuid.uuid4().hex}_{target_name}"
            try:
                with zf.open(info) as src_fp, tmp_extract.open("wb") as out_fp:
                    shutil.copyfileobj(src_fp, out_fp)
                file_size = int(tmp_extract.stat().st_size)
                file_md5 = _file_md5(tmp_extract)
                copy_to_drive(tmp_extract, dst)
            finally:
                tmp_extract.unlink(missing_ok=True)
            saved.append(target_name)
            if written_out is not None:
                written_out.append({"rel_path": target_name, "size": file_size, "md5": file_md5})
            mb = round(file_size / (1024 * 1024), 1)
            print(f"  -> [解压写入云盘] {dst.name} ({mb} MB)", flush=True)
    return saved, skipped


def main() -> None:
    try:
        payload = load_payload()
        repo_id = str(payload["repo_id"]).strip("/")
        revision = str(payload.get("revision") or "main").strip()
        folder_name = str(payload["folder_name"]).strip("/")
        raw_files = [str(f) for f in payload.get("files") or [] if str(f).strip()]
        folders = payload["folders"]
        extract_zips = bool(payload.get("extract_zips", True))
        overwrite = bool(payload.get("overwrite", False))

        if not raw_files:
            raise ValueError("请至少选择一个需要下载的模型文件。")
        if "/" in folder_name or "\\" in folder_name or ".." in folder_name:
            raise ValueError(f"非法目标文件夹名: {folder_name}")
        files: list[str] = []
        for rel_path in raw_files:
            if (
                rel_path.startswith("/")
                or rel_path.endswith("/")
                or "\\" in rel_path
                or any(part in ("..", ".") or not part for part in rel_path.split("/"))
            ):
                raise ValueError(f"非法仓库文件路径: {rel_path}")
            files.append(rel_path)

        drive_root = Path(folders["drive_root"])
        if not drive_root.exists():
            raise RuntimeError(f"Google Drive 未挂载: {drive_root}")

        backup_root = drive_root / folders["applio_backup_dir"].strip("/")
        target_dir = backup_root / folder_name
        target_dir.mkdir(parents=True, exist_ok=True)

        if TMP_DL_DIR.exists():
            shutil.rmtree(TMP_DL_DIR, ignore_errors=True)
        TMP_DL_DIR.mkdir(parents=True, exist_ok=True)

        print(f"已连接 Colab，准备从 Hugging Face ({repo_id}@{revision}) 拉取 {len(files)} 个文件...", flush=True)
        print(f"目标云盘目录: {target_dir}", flush=True)

        saved_files: list[str] = []
        skipped_files: list[str] = []
        written_files: list[dict] = []
        used_names: set[str] = set()
        total = len(files)

        non_zip_items: list[tuple[list[str], str]] = []
        for rel_path in files:
            parts = [p for p in rel_path.replace("\\", "/").split("/") if p and p != "."]
            filename = Path(parts[-1]).name if parts else Path(rel_path).name
            if Path(filename).suffix.lower() != ".zip" or not extract_zips:
                non_zip_items.append((parts[:-1], filename))
        non_zip_counts = Counter(name.lower() for _parents, name in non_zip_items)
        colliding_names = {name for name, cnt in non_zip_counts.items() if cnt > 1}
        colliding_dirs = {
            tuple(parents) for parents, name in non_zip_items if parents and name.lower() in colliding_names
        }

        try:
            for idx, rel_path in enumerate(files, start=1):
                parts = [p for p in rel_path.replace("\\", "/").split("/") if p and p != "."]
                parent_parts = parts[:-1]
                filename = Path(parts[-1]).name if parts else Path(rel_path).name
                ext = Path(filename).suffix.lower()
                if ext not in ALLOWED_EXTS:
                    raise ValueError(f"不支持的文件类型: {filename}")

                is_zip_extract = ext == ".zip" and extract_zips
                target_name = filename
                if not is_zip_extract:
                    force_prefix = (
                        filename.lower() in colliding_names
                        or tuple(parent_parts) in colliding_dirs
                    )
                    target_name = _allocate_unique_name(
                        filename,
                        parent_parts,
                        force_prefix,
                        used_names,
                    )

                dst = target_dir / target_name
                if not is_zip_extract and not overwrite and dst.exists() and dst.stat().st_size > 1024:
                    skipped_files.append(target_name)
                    print(f"[{idx}/{total}] [跳过] 云盘已存在: {target_name}", flush=True)
                    emit_progress(int((idx / total) * 100), f"[{idx}/{total}] 已存在跳过：{target_name}")
                    continue

                print(f"[{idx}/{total}] 正在从 Hugging Face 下载: {rel_path}", flush=True)
                local_file = TMP_DL_DIR / f"{idx}_{filename}"
                local_part = TMP_DL_DIR / f"{idx}_{filename}.part"
                download_hf_file(
                    repo_id,
                    revision,
                    rel_path,
                    local_part,
                    idx=idx,
                    total_files=total,
                )
                if not local_part.exists() or local_part.stat().st_size == 0:
                    raise RuntimeError(f"下载失败，文件为空: {rel_path}")
                local_part.replace(local_file)

                if is_zip_extract:
                    print(f"[{idx}/{total}] 正在解压模型包并写入云盘...", flush=True)
                    zip_prefix = _build_parent_prefix(parent_parts) or Path(filename).stem
                    ext_saved, ext_skipped = extract_zip_models(
                        local_file,
                        target_dir,
                        overwrite,
                        used_names=used_names,
                        source_prefix=zip_prefix,
                        written_out=written_files,
                    )
                    saved_files.extend(ext_saved)
                    skipped_files.extend(ext_skipped)
                else:
                    print(f"[{idx}/{total}] 正在写入 Google Drive: {dst.name} ...", flush=True)
                    file_size = int(local_file.stat().st_size)
                    file_md5 = _file_md5(local_file)
                    copy_to_drive(local_file, dst)
                    saved_files.append(dst.name)
                    written_files.append({"rel_path": dst.name, "size": file_size, "md5": file_md5})
                    mb = round(file_size / (1024 * 1024), 1)
                    print(f"[{idx}/{total}] 已写入云盘: {dst.name} ({mb} MB)", flush=True)
                local_file.unlink(missing_ok=True)
        finally:
            shutil.rmtree(TMP_DL_DIR, ignore_errors=True)

        if hasattr(os, "sync"):
            os.sync()

        if not saved_files and not skipped_files:
            raise RuntimeError("未成功写入任何 .pth 或 .index 模型文件。")

        emit_progress(100, f"已同步到云盘 ApplioBackup/{folder_name}/")
        emit_json(
            {
                "ok": True,
                "repo_id": repo_id,
                "folder_name": folder_name,
                "target_dir": str(target_dir),
                "saved_files": saved_files,
                "skipped_files": skipped_files,
                "written_files": written_files,
            }
        )
    except Exception as exc:
        emit_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        sys.exit(1)


if __name__ == "__main__":
    main()
