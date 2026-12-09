@echo off
REM Rebuild the snapshot, then serve the local dashboard with PicksNow controls.
cd /d "%~dp0"
python scripts\build_dashboard.py
if errorlevel 1 (
  echo.
  echo Dashboard build failed. See the message above.
  pause
  exit /b 1
)
python scripts\dashboard_server.py
if errorlevel 1 pause
