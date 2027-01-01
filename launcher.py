"""Cross-platform launcher and PyInstaller entrypoint for AI Cover Workflow."""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path


def _run_pick_folder(init_dir: str) -> int:
    if sys.platform == "darwin":
        applescript = (
            'on run argv\n'
            '  set initDir to POSIX file (item 1 of argv)\n'
            '  try\n'
            '    set chosenFolder to choose folder with prompt "选择翻唱成品保存目录" default location initDir\n'
            '    return POSIX path of chosenFolder\n'
            '  on error number -128\n'
            '    return ""\n'
            '  end try\n'
            'end run'
        )
        res = subprocess.run(
            ["osascript", "-e", applescript, init_dir or str(Path.home())],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if res.returncode != 0:
            sys.stderr.write(res.stderr or "")
            return res.returncode or 1
        print(json.dumps({"path": (res.stdout or "").strip()}, ensure_ascii=True))
        return 0

    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    root.update()
    chosen = filedialog.askdirectory(title="选择翻唱成品保存目录", initialdir=init_dir or str(Path.home()))
    root.destroy()
    print(json.dumps({"path": chosen or ""}, ensure_ascii=True))
    return 0


def _run_colab_cli(args: list[str]) -> int:
    from colab_cli.cli import main as colab_main

    sys.argv = ["colab", *args]
    res = colab_main()
    return int(res) if isinstance(res, int) else 0


def _run_ccu_probe() -> int:
    from backend.colab_manager import run_ccu_probe_sync

    print(run_ccu_probe_sync())
    return 0


def _is_port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.4)
        return sock.connect_ex((host, port)) == 0


def _run_server(host: str, port: int, open_browser: bool) -> int:
    import uvicorn
    from backend.config import DATA_ROOT
    from backend.gpu_reaper import read_gpu_state, run_reaper
    from backend.server import app

    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"

    if _is_port_in_use(host, port):
        url = f"http://{host}:{port}"
        print(f"[AI Cover Workflow] 端口 {port} 已有服务在运行，正在打开浏览器: {url}")
        if open_browser:
            try:
                if os.name == "nt":
                    os.startfile(url)
                else:
                    import webbrowser

                    webbrowser.open(url)
            except Exception:
                pass
        return 0

    url = f"http://{host}:{port}"
    if open_browser:
        os.environ["AI_COVER_OPEN_BROWSER"] = "1"
        os.environ["AI_COVER_URL"] = url
    else:
        os.environ.pop("AI_COVER_OPEN_BROWSER", None)

    print("=" * 64)
    print(f"  AI Cover Workflow 本地控制台: {url}")
    print(f"  数据与配置目录: {DATA_ROOT}")
    print("  按 Ctrl + C 可安全停止服务并检查释放 Colab GPU")
    print("=" * 64)

    exit_code = 0
    try:
        uvicorn.run(
            app,
            host=host,
            port=port,
            log_level="info",
            use_colors=False,
            timeout_graceful_shutdown=3,
        )
    except SystemExit as exc:
        exit_code = int(exc.code) if isinstance(exc.code, int) else 0
    finally:
        try:
            gpu_state = read_gpu_state()
            if gpu_state.get("gpu_active") is True:
                reaper_ts = float(gpu_state.get("reaper_started_ts") or 0.0)
                if reaper_ts <= 0.0 or (time.time() - reaper_ts) > 35.0:
                    print("[AI Cover Workflow] 检测到 Colab GPU 仍可能在线，正在执行兜底释放...")
                    run_reaper()
        except Exception:
            pass
    return exit_code


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    if raw_argv and raw_argv[0] == "--gpu-reaper":
        from backend.gpu_reaper import main as reaper_main

        return reaper_main(raw_argv[1:])

    if raw_argv and raw_argv[0] == "--pick-folder":
        init_dir = raw_argv[1] if len(raw_argv) > 1 else str(Path.home())
        return _run_pick_folder(init_dir)

    if raw_argv and raw_argv[0] == "--colab-cli":
        return _run_colab_cli(raw_argv[1:])

    if raw_argv and raw_argv[0] == "--ccu-probe":
        return _run_ccu_probe()

    parser = argparse.ArgumentParser(description="AI Cover Workflow Launcher")
    parser.add_argument("--host", default=os.environ.get("AI_COVER_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("AI_COVER_PORT", "8765")))
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(raw_argv)
    return _run_server(args.host, args.port, open_browser=not args.no_browser)


if __name__ == "__main__":
    raise SystemExit(main())
