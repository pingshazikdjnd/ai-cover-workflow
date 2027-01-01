#!/usr/bin/env python3
"""Apply human-readable display labels to GitHub Release assets for ai-cover-workflow."""

from __future__ import annotations

import os
import sys
from typing import Optional, Tuple


def classify_asset(name: str, _version: str) -> Optional[Tuple[Optional[str], str]]:
    lower = name.lower()

    if lower.endswith("-setup.exe"):
        if "-full-" in lower:
            return None, f"Windows 64位安装包 EXE（完整版 · 内置 colab & rclone） - {name}"
        if "-lite-" in lower:
            return None, f"Windows 64位安装包 EXE（精简版 · 外置依赖） - {name}"
        return None, f"Windows 64位安装包 EXE - {name}"

    if lower.endswith("-windows-x64-portable.zip"):
        if "-full-" in lower:
            return None, f"Windows 64位绿色便携版 ZIP（完整版 · 内置 colab & rclone） - {name}"
        if "-lite-" in lower:
            return None, f"Windows 64位绿色便携版 ZIP（精简版 · 外置依赖） - {name}"
        return None, f"Windows 64位绿色便携版 ZIP - {name}"

    if lower.endswith(".dmg"):
        edition = "完整版 · 内置 colab & rclone" if "-full-" in lower else (
            "精简版 · 外置依赖" if "-lite-" in lower else ""
        )
        arch = "Apple Silicon (M 系列)" if "arm64" in lower else (
            "Intel (x86_64)" if ("x64" in lower or "x86_64" in lower) else "macOS"
        )
        extra = f" · {edition}" if edition else ""
        return None, f"macOS 磁盘镜像 DMG（{arch}{extra}） - {name}"

    return None


def prepare_assets(target_dir: str, tag: str) -> int:
    if not os.path.isdir(target_dir):
        print(f"Asset directory not found: {target_dir}", file=sys.stderr)
        return 1

    version = tag[1:] if tag.startswith("v") else tag
    for name in sorted(os.listdir(target_dir)):
        src = os.path.join(target_dir, name)
        if not os.path.isfile(src):
            continue
        result = classify_asset(name, version)
        if not result:
            print(src)
            continue
        _new_name, label = result
        print(f"{src}#{label}")
    return 0


def main() -> int:
    if len(sys.argv) == 4 and sys.argv[1] == "prepare":
        return prepare_assets(sys.argv[2], sys.argv[3])
    print("Usage: label_release_assets.py prepare <dir> <tag>", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
