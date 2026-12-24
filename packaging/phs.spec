# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for PHS Studio.

Build:   python scripts/package_release.py
Linux/Win: dist/PHS-Studio[.exe]          (one-file, double-clickable)
macOS:     dist/PHS Studio.app            (drag-to-Applications bundle)

DL edition: PHS_DL=1 python -m PyInstaller ... packaging/phs.spec
Windows:   dist/PHS-Studio/PHS-Studio.exe (one-dir, PyTorch bundled)
"""
import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

ROOT = Path(SPECPATH).resolve().parent          # noqa: F821 — injected by PyInstaller
ICON_DIR = ROOT / "packaging"
IS_WIN = sys.platform.startswith("win")
IS_MAC = sys.platform == "darwin"
# 标准版刻意不带 PyTorch（+2 GB）；DL 版把它一起打进去，装完即可训练。
DL = os.environ.get("PHS_DL") == "1"

# numcodecs resolves codecs through a lazy registry; zarr v2 needs them all.
hiddenimports = collect_submodules("numcodecs")
hiddenimports += collect_submodules("zarr")
# scipy lazily imports parts of its private array-API shim at runtime; without
# these the frozen app dies on `import scipy.signal` (seen in 1.0.0 builds).
hiddenimports += collect_submodules("scipy._external")
hiddenimports += collect_submodules("scipy.special")
hiddenimports += [
    "scipy.special._cdflib",
    "sklearn.utils._typedefs",
    "sklearn.utils._heap",
    "sklearn.utils._sorting",
    "sklearn.utils._vector_sentinel",
    "matplotlib.backends.backend_agg",
    # The HSI viewer embeds a Qt canvas; without this the frozen build cannot
    # open any image (the module was previously excluded by mistake).
    "matplotlib.backends.backend_qtagg",
    "matplotlib.backends.qt_compat",
]

datas = collect_data_files("matplotlib")       # mpl-data: fonts + style sheets
datas += collect_data_files("sklearn")

excludes = [
    "torch", "torchvision", "torchaudio",
    "PyQt5", "PyQt6", "PySide2",
    "IPython", "jupyter", "notebook", "pytest", "tkinter",
    "matplotlib.backends.backend_qt5agg",
]

if DL:
    # DL 版：torch 全量收进来，只剔除测试与编译期依赖。
    excludes = [e for e in excludes if not e.startswith("torch")]
    excludes += ["torch.test", "torch.utils.tensorboard", "torchgen"]
    hiddenimports += collect_submodules("torch")
    hiddenimports += ["torch.utils.data", "torch.nn", "torch.optim"]
    datas += collect_data_files("torch")
    binaries = collect_dynamic_libs("torch")
else:
    binaries = []

icon = None
if IS_WIN:
    icon = str(ICON_DIR / "icon.ico")
elif IS_MAC:
    icns = ICON_DIR / "icon.icns"
    icon = str(icns) if icns.exists() else None

a = Analysis(
    [str(ROOT / "packaging" / "entry.py")],
    pathex=[str(ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)

if IS_MAC:
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name="PHS-Studio",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
        disable_windowed_traceback=False,
        argv_emulation=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
        icon=icon,
    )
    coll = COLLECT(
        exe,
        a.binaries,
        a.datas,
        strip=False,
        upx=False,
        name="PHS Studio",
    )
    app = BUNDLE(
        coll,
        name="PHS Studio.app",
        icon=icon,
        bundle_identifier="org.phs.studio",
        info_plist={
            "CFBundleName": "PHS Studio",
            "CFBundleDisplayName": "PHS Studio",
            "CFBundleShortVersionString": "1.0.20",
            "CFBundleVersion": "1.0.20",
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "11.0",
        },
    )
else:
    # DL 版用 one-dir：torch 有上万个文件，one-file 每次启动都要解压约 2 GB。
    onedir = DL
    exe = EXE(
        pyz,
        a.scripts,
        [] if onedir else a.binaries,
        [] if onedir else a.datas,
        [],
        name="PHS-Studio",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=not IS_WIN,
        disable_windowed_traceback=False,
        argv_emulation=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
        icon=icon,
        exclude_binaries=onedir,
    )
    if onedir:
        coll = COLLECT(
            exe,
            a.binaries,
            a.datas,
            strip=False,
            upx=False,
            name="PHS-Studio",
        )

