# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller one-file build for the headless v5 Python sidecar."""

from pathlib import Path
from PyInstaller.utils.hooks import collect_submodules

ROOT = Path(SPECPATH)
hiddenimports = ["backend", "backend.app", "backend.jobs", "backend.preview", "backend.session", "backend.settings"]
hiddenimports += collect_submodules("rosbags")

a = Analysis(
    [str(ROOT / "backend_main.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=[],
    hiddenimports=hiddenimports,
    hookspath=[], hooksconfig={}, runtime_hooks=[],
    excludes=["tkinter", "PyQt5", "matplotlib", "matplotlib.backends",
              "data_visualizer", "octree_visualizer"], noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, a.binaries, a.datas, [],
    name="ros-data-tools-backend", debug=False,
    bootloader_ignore_signals=False, strip=False, upx=True,
    console=True,
)
