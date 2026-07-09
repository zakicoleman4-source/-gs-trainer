# PyInstaller spec — freeze GS Studio into a native "unzip and run" onedir.
# Build (in CI, after the gsplat wheel + torch-cu124 are installed):
#     pyinstaller packaging/gsstudio.spec
# Produces dist/GS Studio/GS Studio.exe. Client needs only an NVIDIA driver.
#
# Heavy packages (streamlit, torch, gsplat) ship data files + dynamic submodules
# that PyInstaller won't find by static analysis, so collect_all() grabs their
# binaries/datas/hiddenimports wholesale. The torch CUDA runtime DLLs it vendors
# are bundled too — nothing to install on the client.
import os
import sys

from PyInstaller.utils.hooks import collect_all, collect_submodules

# Ensure gs_pipeline is importable while this spec executes so collect_all /
# collect_submodules can walk it even without an editable install.
sys.path.insert(0, os.path.abspath(os.path.join(SPECPATH, "..")))

datas, binaries, hiddenimports = [], [], []
for pkg in ("streamlit", "gsplat", "torch", "gs_pipeline", "plyfile", "scipy"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

# Force EVERY gs_pipeline submodule into the bundle — collect_all alone missed
# gs_pipeline.trainer.pipeline in the frozen exe (ModuleNotFoundError at runtime).
hiddenimports += collect_submodules("gs_pipeline")

# Explicit app/config/timeline assets (belt-and-suspenders over collect_all).
datas += [
    ("../gs_pipeline/trainer/config.yaml", "gs_pipeline/trainer"),
    ("../gs_pipeline/ui/app.py", "gs_pipeline/ui"),
    ("../gs_pipeline/timeline/demo/timeline_compare.html", "gs_pipeline/timeline/demo"),
]

# Streamlit imports the user script by path at runtime; make sure the UI's own
# deps are present even if not statically referenced from the entrypoint.
hiddenimports += [
    "gs_pipeline.ui.app",
    "gs_pipeline.trainer.pipeline",
    "gs_pipeline.trainer.train_mcmc",
    "gs_pipeline.trainer.large_scene",
    "streamlit.runtime.scriptrunner.magic_funcs",
]

a = Analysis(
    ["../launcher/gsstudio_native.py"],
    pathex=[".."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=["tkinter"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="GS Studio",
    console=True,          # keep a console for the prototype; flip to False for release
    disable_windowed_traceback=False,
)
coll = COLLECT(
    exe, a.binaries, a.datas,
    strip=False, upx=False,
    name="GS Studio",
)
