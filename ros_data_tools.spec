# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller one-file build for ROS Data Tools."""

from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules


ROOT = Path(SPECPATH)
hiddenimports = [
    "rosbags",
    "rosbags.highlevel",
    "rosbags.rosbag1",
    "rosbags.typesys",
    "rosbags.typesys.stores",
]
hiddenimports += collect_submodules("rosbags")

a = Analysis(
    [str(ROOT / "main.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=[
        (str(ROOT / "assets" / "app_logo.png"), "assets"),
        (str(ROOT / "assets" / "app_logo.ico"), "assets"),
    ],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="ROSDataTools",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    icon=str(ROOT / "assets" / "app_logo.ico"),
)
