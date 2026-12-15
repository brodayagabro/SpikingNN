"""PyInstaller configuration shared by the Windows and Bash build scripts."""
import dis
import sys
from importlib.util import find_spec
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files


if sys.version_info[:3] == (3, 10, 0):
    # CPython 3.10.0 carries EXTENDED_ARG across argumentless instructions
    # (bpo-45757). Apply the corrected decoder only in the build process.
    def unpack_opargs(code):
        extended_arg = 0
        for offset in range(0, len(code), 2):
            op = code[offset]
            arg = (extended_arg | code[offset + 1]) if op >= dis.HAVE_ARGUMENT else None
            extended_arg = (arg << 8) if op == dis.EXTENDED_ARG else 0
            yield offset, op, arg

    dis._unpack_opargs = unpack_opargs

app_dir = Path(SPECPATH)
repo_dir = app_dir.parents[1]
name = "SpikingNN_Simulator"
datas = [(str(app_dir / "assets"), "assets")]
datas += collect_data_files("imageio_ffmpeg")
if find_spec("rfc3987_syntax"):
    datas += collect_data_files("rfc3987_syntax")

a = Analysis(
    [str(app_dir / "qtapp.py")],
    pathex=[str(repo_dir), str(repo_dir / "src")],
    datas=datas,
    hiddenimports=["PyQt6.QtOpenGLWidgets"],
    excludes=["PySide6", "PyQt5", "PySide2", "pytest"],
    hooksconfig={"matplotlib": {"backends": ["Agg"]}},
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [], exclude_binaries=True, name=name, console=False,
    icon=str(app_dir / "artificial-intelligence.ico") if sys.platform == "win32" else None,
)
dist = COLLECT(exe, a.binaries, a.datas, name=name)
if sys.platform == "darwin":
    app = BUNDLE(dist, name=name + ".app")
