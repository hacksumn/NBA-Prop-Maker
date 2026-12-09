@echo off
cd /d "%~dp0"
if not exist logs mkdir logs
echo [%date% %time%] Starting morning NBA prop run... >> logs\morning_task.log

powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\project_operator.ps1 -Action DailySafe >> logs\morning_task.log 2>&1

set "NBA_RUN_RESULT=%ERRORLEVEL%"
echo [%date% %time%] Morning run complete (exit %NBA_RUN_RESULT%). >> logs\morning_task.log
exit /b %NBA_RUN_RESULT%
