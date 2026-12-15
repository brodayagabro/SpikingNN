@echo off
setlocal
pushd "%~dp0"
"..\..\.venv\Scripts\python.exe" -m PyInstaller --noconfirm desktop.spec
set "build_status=%errorlevel%"
popd
exit /b %build_status%
