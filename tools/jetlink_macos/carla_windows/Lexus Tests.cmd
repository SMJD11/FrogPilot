@echo off
cd /d "%~dp0"
if not exist "runtime\python.exe" (
  echo Extract this update into your existing FrogPilot CARLA folder.
  pause
  exit /b 1
)
"runtime\python.exe" -B -u -m bench lexus
pause
