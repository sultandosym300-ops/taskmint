@echo off
setlocal
cd /d "%~dp0"
echo TaskMint local CPU installation. Requires Python 3.11 with its launcher.
echo Select full installation for CNN, Transformer and the optional local language planner.
choice /C BF /N /M "[B] Base + physics, [F] Full CPU ML: "
if errorlevel 2 (
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\install.ps1" -Deep
) else (
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\install.ps1"
)
if errorlevel 1 (
  echo Installation failed. Read the error above and docs\LOCAL_INSTALLATION.md.
  pause
  exit /b 1
)
echo Ready. Open Start TaskMint.cmd to run the local engine and Studio.
pause
