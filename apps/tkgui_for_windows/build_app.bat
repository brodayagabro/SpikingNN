@echo off
setlocal
pushd "%~dp0"
"..\..\.venv\Scripts\python.exe" -m PyInstaller --noconfirm --windowed ^
    --name "SpikingNN_Simulator" ^
    --paths "..\.." ^
    --icon=artificial-intelligence.ico ^
    --add-data "assets;assets" ^
    --collect-all imageio_ffmpeg ^
    --hidden-import PyQt6.QtOpenGLWidgets ^
    --exclude-module PySide6 --exclude-module PyQt5 --exclude-module PySide2 ^
    qtapp.py
set "build_status=%errorlevel%"
popd
exit /b %build_status%
