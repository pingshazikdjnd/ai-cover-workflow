"""Colab-side Google Drive mount verification helper.

Executed via `colab exec -s <session> -f drive_ops.py --env JOB_CONFIG_B64=...`
"""

from __future__ import annotations

import base64
import json
import os
import sys
from pathlib import Path


def emit_json(data: dict) -> None:
    print("___JSON_START___", flush=True)
    print(json.dumps(data, ensure_ascii=False), flush=True)
    print("___JSON_END___", flush=True)


def load_payload() -> dict:
    raw = os.environ.get("JOB_CONFIG_B64", "")
    if not raw:
        raise ValueError("Missing JOB_CONFIG_B64 environment variable")
    return json.loads(base64.b64decode(raw).decode("utf-8"))


def handle_check_mount(folders: dict) -> dict:
    root = Path(folders["drive_root"])
    mounted = root.exists() and root.is_dir()
    return {"ok": True, "mounted": mounted, "drive_root": str(root)}


def main() -> None:
    try:
        payload = load_payload()
        action = payload.get("action")
        folders = payload.get("folders", {})
        if action == "check_mount":
            res = handle_check_mount(folders)
        else:
            raise ValueError(f"未知操作: {action}")
        emit_json(res)
    except Exception as exc:
        emit_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        sys.exit(1)


if __name__ == "__main__":
    main()
