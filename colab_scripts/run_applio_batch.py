"""Colab-side Applio batch inference runner using isolated /content/Applio/.venv.

Mirrors the official IAHispano/Applio Colab setup (uv + Python 3.12 + CUDA 12.8 PyTorch +
`core.py prerequisites --models`), links `ApplioBackup` from Google Drive, and runs
each human-confirmed group (female / male) into `MyDrive/推理后音频/<batch_name>/`.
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

APPLIO_DIR = Path("/content/Applio")
APPLIO_VENV = APPLIO_DIR / ".venv"
APPLIO_PYTHON = APPLIO_VENV / "bin" / "python"
APPLIO_READY = APPLIO_VENV / ".ready_v1"
WORKER_PATH = Path("/tmp/_applio_batch_worker.py")
WORKER_PID_FILE = Path("/tmp/_applio_worker.pid")
_UNSET = object()

WORKER_SOURCE = r'''
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

os.chdir("/content/Applio")
sys.path.insert(0, "/content/Applio")

from core import run_infer_script  # noqa: E402

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac", ".opus"}
TMP_OUT_BASE = Path("/tmp/_applio_stage_out")
MAX_OUT_UTF8_BYTES = 210
MAX_OUT_CHARS = 175
PRIOR_TAG_RE = re.compile(
    r"_\((?:vocals?|instrumental|backing|other|noreverb|no reverb|reverb|dry)\)(?:_.*)?$",
    re.IGNORECASE,
)


def log(msg: str) -> None:
    print(msg, flush=True)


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


def list_audio(folder: Path) -> list[Path]:
    if not folder.exists() or not folder.is_dir():
        return []
    return sorted(
        [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS],
        key=lambda x: x.name.lower(),
    )


def safe_applio_wav_name(audio_stem: str, model_tag: str, append_model_name: bool) -> str:
    safe_tag = model_tag[:48] if len(model_tag) > 48 else model_tag
    suffix = f"_{safe_tag}_output.wav" if append_model_name else "_output.wav"
    native = f"{audio_stem}{suffix}"
    if len(native.encode("utf-8")) <= MAX_OUT_UTF8_BYTES and len(native) <= MAX_OUT_CHARS:
        return native
    clean_base = PRIOR_TAG_RE.sub("", audio_stem).strip() or audio_stem
    compact = f"{clean_base}{suffix}"
    if len(compact.encode("utf-8")) <= MAX_OUT_UTF8_BYTES and len(compact) <= MAX_OUT_CHARS:
        return compact
    h6 = hashlib.md5(audio_stem.encode("utf-8")).hexdigest()[:6]
    tail = f"_{h6}{suffix}"
    avail_bytes = max(24, MAX_OUT_UTF8_BYTES - len(tail.encode("utf-8")))
    avail_chars = max(12, MAX_OUT_CHARS - len(tail))
    s = clean_base[:avail_chars]
    while len(s.encode("utf-8")) > avail_bytes and s:
        s = s[:-1]
    return f"{s.rstrip(' _-.')}{tail}"


def _resolve_unique_output_name(
    audio_stem: str,
    model_tag: str,
    append_model_name: bool,
    export_format: str,
    sub_name: str,
    used_out_names: set[str],
) -> tuple[str, str]:
    wav_name = safe_applio_wav_name(audio_stem, model_tag, append_model_name)
    ext_lower = export_format.lower()
    actual_name = str(Path(wav_name).with_suffix(f".{ext_lower}"))
    if actual_name.lower() in used_out_names:
        base_stem = Path(wav_name).stem
        if base_stem.lower().endswith("_output"):
            stem_head = base_stem[:-7]
            tail_tag = "_output"
        else:
            stem_head = base_stem
            tail_tag = ""

        def _fit_cand_stem(extra: str) -> str:
            tail = f"{extra}{tail_tag}"
            cand_full = f"{stem_head}{tail}.{ext_lower}"
            if len(cand_full.encode("utf-8")) <= MAX_OUT_UTF8_BYTES and len(cand_full) <= MAX_OUT_CHARS:
                return f"{stem_head}{tail}"
            tail_with_ext = f"{tail}.{ext_lower}"
            avail_b = max(16, MAX_OUT_UTF8_BYTES - len(tail_with_ext.encode("utf-8")))
            avail_c = max(8, MAX_OUT_CHARS - len(tail_with_ext))
            s = stem_head[:avail_c]
            while len(s.encode("utf-8")) > avail_b and s:
                s = s[:-1]
            return f"{s.rstrip(' _-.')}{tail}"

        cand_stem = _fit_cand_stem(f"_{sub_name}")
        cand_name = f"{cand_stem}.{ext_lower}"
        if cand_name.lower() in used_out_names:
            seq_idx = 2
            while True:
                numbered_stem = _fit_cand_stem(f"_{sub_name}_{seq_idx}")
                numbered_name = f"{numbered_stem}.{ext_lower}"
                if numbered_name.lower() not in used_out_names:
                    cand_stem = numbered_stem
                    cand_name = numbered_name
                    break
                seq_idx += 1
        wav_name = f"{cand_stem}.wav"
        actual_name = cand_name
    used_out_names.add(actual_name.lower())
    return wav_name, actual_name


def _run_main() -> None:
    cfg = json.loads(Path("/tmp/_applio_job_config.json").read_text(encoding="utf-8"))
    folders = cfg["folders"]
    batch_name = cfg["batch_name"].strip("/")
    groups = cfg.get("groups", [])
    overwrite = bool(cfg.get("overwrite", False))
    append_model_name = bool(cfg.get("append_model_name", False))

    root = Path(folders["drive_root"])
    if not root.exists():
        raise RuntimeError(f"Google Drive 未挂载: {root}")
    derev_batch = root / folders["dereverb_dir"].strip("/") / batch_name
    out_batch = root / folders["output_dir"].strip("/") / batch_name
    out_batch.mkdir(parents=True, exist_ok=True)
    if TMP_OUT_BASE.exists():
        shutil.rmtree(TMP_OUT_BASE, ignore_errors=True)
    TMP_OUT_BASE.mkdir(parents=True, exist_ok=True)

    results = []
    written_files: list[dict] = []
    used_out_names: set[str] = set()
    total_inputs = 0
    total_done = 0
    total_skipped = 0
    total_failed = 0
    failed_files: list[str] = []

    by_group = {g["group"]: g for g in groups}
    enabled_keys = {g["group"] for g in groups if g.get("enabled", True)}
    if "male" in enabled_keys and "female" not in enabled_keys:
        female_grp = by_group.get("female") or {}
        female_pth = str(female_grp.get("pth_path") or "")
        if (not append_model_name) or female_pth:
            female_tag = Path(female_pth).stem if female_pth else ""
            female_fmt = str(
                female_grp.get("export_format")
                or next((g.get("export_format") for g in groups if g.get("enabled", True) and g.get("export_format")), None)
                or "WAV"
            ).upper()
            for f_audio in list_audio(derev_batch / "女声"):
                _resolve_unique_output_name(
                    f_audio.stem,
                    female_tag,
                    append_model_name,
                    female_fmt,
                    "女声",
                    used_out_names,
                )

    for grp in groups:
        if not grp.get("enabled", True):
            continue
        group_key = grp["group"]  # "female" | "male"
        sub_name = "女声" if group_key == "female" else "男声"
        in_dir = derev_batch / sub_name
        audio_files = list_audio(in_dir)
        if not audio_files:
            log(f"\n[{sub_name}批] 目录 {in_dir} 中没有干音文件，跳过。")
            continue
        total_inputs += len(audio_files)

        pth_path = grp["pth_path"]
        index_path = grp.get("index_path") or ""
        if not pth_path or not Path(pth_path).exists():
            raise FileNotFoundError(f"[{sub_name}批] AI 模型文件不存在: {pth_path}")

        pitch = int(grp.get("pitch", 0))
        index_rate = float(grp.get("index_rate", 0.75))
        volume_envelope = float(grp.get("rms_mix_rate", 0.25))
        protect = float(grp.get("protect", 0.33))
        f0_method = str(grp.get("f0_method") or "rmvpe")
        export_format = str(grp.get("export_format") or "WAV").upper()
        embedder_model = str(grp.get("embedder_model", "contentvec"))
        formant_shifting = bool(grp.get("formant_shifting", False))
        formant_qfrency = float(grp.get("formant_qfrency", 1.0))
        formant_timbre = float(grp.get("formant_timbre", 1.0))
        f0_autotune = bool(grp.get("f0_autotune", False))
        f0_autotune_strength = float(grp.get("f0_autotune_strength", 1.0))
        proposed_pitch = bool(grp.get("proposed_pitch", False))
        proposed_pitch_threshold = float(grp.get("proposed_pitch_threshold", 155.0))

        model_tag = Path(pth_path).stem
        log(f"\n========== 开始推理 [{sub_name}批] ({len(audio_files)} 首) ==========")
        log(f"AI 模型: {Path(pth_path).name} | Index: {Path(index_path).name if index_path else '无'}")
        log(
            f"参数: pitch={pitch}, index_rate={index_rate}, rms_mix_rate={volume_envelope}, "
            f"protect={protect}, f0={f0_method}, formant_shifting={formant_shifting} "
            f"(qfrency={formant_qfrency}, timbre={formant_timbre}), format={export_format}"
        )

        done_count = 0
        skip_count = 0
        fail_count = 0
        for idx, audio_path in enumerate(audio_files, start=1):
            wav_name, actual_name = _resolve_unique_output_name(
                audio_path.stem,
                model_tag,
                append_model_name,
                export_format,
                sub_name,
                used_out_names,
            )
            out_wav_arg = out_batch / wav_name
            actual_ext_file = out_batch / actual_name
            if not overwrite and actual_ext_file.exists() and actual_ext_file.stat().st_size > 1024:
                log(f"  [{idx}/{len(audio_files)}] [跳过] 已存在: {actual_ext_file.name}")
                skip_count += 1
                continue

            stage_wav_arg = TMP_OUT_BASE / wav_name
            stage_ext_file = stage_wav_arg.with_suffix(f".{export_format.lower()}")
            for old in TMP_OUT_BASE.iterdir():
                if old.is_file():
                    old.unlink(missing_ok=True)

            t0 = time.time()
            log(f"  [{idx}/{len(audio_files)}] 正在推理: {audio_path.name} -> {actual_ext_file.name}")
            try:
                run_infer_script(
                    pitch=pitch,
                    index_rate=index_rate,
                    volume_envelope=volume_envelope,
                    protect=protect,
                    f0_method=f0_method,
                    input_path=str(audio_path),
                    output_path=str(stage_wav_arg),
                    pth_path=pth_path,
                    index_path=index_path,
                    f0_autotune=f0_autotune,
                    f0_autotune_strength=f0_autotune_strength,
                    proposed_pitch=proposed_pitch,
                    proposed_pitch_threshold=proposed_pitch_threshold,
                    export_format=export_format,
                    embedder_model=embedder_model,
                    embedder_model_custom=None,
                    formant_shifting=formant_shifting,
                    formant_qfrency=formant_qfrency,
                    formant_timbre=formant_timbre,
                    sid=0,
                )
                if not stage_ext_file.exists() or stage_ext_file.stat().st_size <= 1024:
                    raise RuntimeError(f"推理完成但未检测到有效成品文件: {actual_ext_file.name}")
                written_size = int(stage_ext_file.stat().st_size)
                written_md5 = _file_md5(stage_ext_file)
                copy_to_drive(stage_ext_file, actual_ext_file)
                stage_ext_file.unlink(missing_ok=True)
                if not actual_ext_file.exists() or actual_ext_file.stat().st_size <= 1024:
                    raise RuntimeError(f"写入 Google Drive 失败或文件为空: {actual_ext_file.name}")
                written_files.append(
                    {"rel_path": actual_ext_file.name, "size": written_size, "md5": written_md5}
                )
                done_count += 1
                log(f"  完成 [{idx}/{len(audio_files)}] ({time.time() - t0:.1f}s)")
            except Exception as exc:
                fail_count += 1
                failed_files.append(audio_path.name)
                log(f"  [失败] {audio_path.name}: {type(exc).__name__}: {exc}")

        total_done += done_count
        total_skipped += skip_count
        total_failed += fail_count
        results.append(
            {
                "group": group_key,
                "label": sub_name,
                "done": done_count,
                "skipped": skip_count,
                "failed": fail_count,
                "total": len(audio_files),
            }
        )

    shutil.rmtree(TMP_OUT_BASE, ignore_errors=True)
    if total_inputs == 0:
        raise RuntimeError("所选性别分组目录中没有任何干音文件，请先在第 3 步勾选男/女声并点击【保存分组】。")
    if total_failed > 0 and total_done == 0 and total_skipped == 0:
        raise RuntimeError(f"全部 {total_failed} 首翻唱推理失败：{', '.join(failed_files[:3])}")
    if total_done > 0:
        if hasattr(os, "sync"):
            os.sync()
        time.sleep(1.5)

    print("___JSON_START___", flush=True)
    print(
        json.dumps(
            {
                "ok": True,
                "batch_name": batch_name,
                "output_dir": str(out_batch),
                "results": results,
                "written_files": written_files,
                "partial_failure": total_failed > 0,
                "failed_count": total_failed,
                "failed_files": failed_files,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    print("___JSON_END___", flush=True)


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


def run_cmd(cmd: list[str], *, cwd: str | None = None, check: bool = True, pid_file: Any = _UNSET) -> int:
    target_pid_file: Path | None = WORKER_PID_FILE if pid_file is _UNSET else pid_file
    if target_pid_file is not None:
        _cleanup_stale_pid(target_pid_file)
    popen_kwargs: dict[str, Any] = {
        "cwd": cwd,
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


def ensure_applio_env(backup_dir: Path) -> None:
    if APPLIO_READY.exists() and APPLIO_PYTHON.exists():
        print("检测到已就绪的 Applio 环境 (/content/Applio/.venv)，跳过安装。", flush=True)
    else:
        uv_bin = ensure_uv()
        if APPLIO_DIR.exists() and not (APPLIO_DIR / "requirements.txt").exists():
            print("检测到不完整的 Applio 目录，正在清理后重新克隆...", flush=True)
            shutil.rmtree(APPLIO_DIR, ignore_errors=True)
        if not APPLIO_DIR.exists():
            print("正在克隆官方 IAHispano/Applio 仓库...", flush=True)
            run_cmd(["git", "clone", "--depth", "1", "https://github.com/IAHispano/Applio.git", str(APPLIO_DIR)])
        print("正在安装系统音频依赖 (portaudio19-dev)...", flush=True)
        run_cmd(["bash", "-lc", "apt-get update -qq && apt-get install -y -qq portaudio19-dev"], check=False)
        print("正在创建 Applio Python 3.12 独立环境并安装依赖（约 1~2 分钟）...", flush=True)
        run_cmd([uv_bin, "venv", "--clear", str(APPLIO_VENV), "--python", "3.12", "--seed"])
        run_cmd(
            [
                uv_bin,
                "pip",
                "install",
                "-r",
                str(APPLIO_DIR / "requirements.txt"),
                "--extra-index-url",
                "https://download.pytorch.org/whl/cu128",
                "--index-strategy",
                "unsafe-best-match",
                "--python",
                str(APPLIO_PYTHON),
            ]
        )
        print("正在下载 Applio 推理基础模型 (RMVPE + ContentVec)...", flush=True)
        run_cmd([str(APPLIO_PYTHON), "core.py", "prerequisites", "--models"], cwd=str(APPLIO_DIR))
        APPLIO_READY.write_text("ok", encoding="utf-8")
        print("Applio 环境安装完成！", flush=True)

    # Link /content/Applio/logs -> MyDrive/ApplioBackup if available
    logs_path = APPLIO_DIR / "logs"
    if backup_dir.exists():
        if logs_path.is_symlink():
            if logs_path.resolve() != backup_dir.resolve():
                logs_path.unlink()
                logs_path.symlink_to(backup_dir)
        elif logs_path.exists():
            shutil.rmtree(logs_path, ignore_errors=True)
            logs_path.symlink_to(backup_dir)
        else:
            logs_path.symlink_to(backup_dir)


def main() -> None:
    try:
        print("已连上 Colab GPU，开始准备 Applio 推理环境...", flush=True)
        raw = os.environ.get("JOB_CONFIG_B64", "")
        if not raw:
            raise ValueError("Missing JOB_CONFIG_B64")
        cfg = json.loads(base64.b64decode(raw).decode("utf-8"))
        Path("/tmp/_applio_job_config.json").write_text(
            json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        folders = cfg["folders"]
        backup_dir = Path(folders["drive_root"]) / folders["applio_backup_dir"].strip("/")
        ensure_applio_env(backup_dir)
        WORKER_PATH.write_text(WORKER_SOURCE, encoding="utf-8")
        run_cmd([str(APPLIO_PYTHON), "-u", str(WORKER_PATH)], cwd=str(APPLIO_DIR), pid_file=WORKER_PID_FILE)
    except Exception as exc:
        print("___JSON_START___", flush=True)
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False), flush=True)
        print("___JSON_END___", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
