@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.11 -m venv .venv
    if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
if not exist "frontend\out\index.html" (
    pushd frontend
    call npm.cmd ci
    if errorlevel 1 goto popfailed
    call npm.cmd run build
    if errorlevel 1 goto popfailed
    popd
)
echo.
echo TaskMint: http://127.0.0.1:8740/
echo Studio:   http://127.0.0.1:8740/studio/
echo Stop with Ctrl+C.
".venv\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8740
if errorlevel 1 goto failed
exit /b 0
:popfailed
popd
:failed
echo TaskMint could not start. Review the error above and README.md.
pause
exit /b 1
