# -*- mode: python ; coding: utf-8 -*-
import os
import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, copy_metadata

SPEC_DIR = Path(SPECPATH).resolve()
REPO_ROOT = SPEC_DIR.parent
VARIANT = os.environ.get("AI_COVER_BUNDLE_VARIANT", "lite").strip().lower()
APP_VERSION = os.environ.get("AI_COVER_APP_VERSION", "0.1.0").strip()

if VARIANT not in ("lite", "full"):
    raise ValueError(f"Unsupported AI_COVER_BUNDLE_VARIANT: {VARIANT!r}")

datas = [
    (str(REPO_ROOT / "frontend"), "frontend"),
    (str(REPO_ROOT / "colab_scripts"), "colab_scripts"),
]
binaries = []
hiddenimports = [
    "uvicorn",
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "backend",
    "backend.server",
    "backend.config",
    "backend.colab_manager",
    "backend.drive_manager",
    "backend.hf_manager",
    "backend.gpu_reaper",
    "backend.jobs",
    "backend.proc_utils",
    "multipart",
    "python_multipart",
]
excludes = []

if VARIANT == "full":
    for pkg in (
        "colab_cli",
        "jupyter_kernel_client",
        "jupyter_client",
        "jupyter_core",
        "keyring",
        "google_auth_oauthlib",
        "typer",
    ):
        tmp = collect_all(pkg)
        datas += tmp[0]
        binaries += tmp[1]
        hiddenimports += tmp[2]
    datas += copy_metadata("google-colab-cli")
    staged_rclone = SPEC_DIR / "_staged_bin" / ("rclone.exe" if os.name == "nt" else "rclone")
    if staged_rclone.is_file():
        binaries.append((str(staged_rclone), "bin"))
else:
    excludes.extend(["colab_cli", "jupyter_kernel_client", "jupyter_client"])

a = Analysis(
    [str(REPO_ROOT / "launcher.py")],
    pathex=[str(REPO_ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ai-cover-workflow",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name=f"ai-cover-workflow-{VARIANT}",
)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="AI Cover Workflow.app",
        icon=None,
        bundle_identifier="com.pingshazikdjnd.aicoverworkflow",
        info_plist={
            "CFBundleName": "AI Cover Workflow",
            "CFBundleDisplayName": "AI Cover Workflow",
            "CFBundleShortVersionString": APP_VERSION,
            "CFBundleVersion": APP_VERSION,
            "NSHighResolutionCapable": True,
        },
    )
