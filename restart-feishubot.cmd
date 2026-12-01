@echo off
setlocal
cd /d "%~dp0"

rem One-click restart of FeishuBot (readonly bot + gateway) via the seamless
rem handover flow in scripts\update-feishubot.ps1, with pytest skipped.
rem - starts a new readonly events process, waits for handoff takeover
rem - restarts the 8000 gateway
rem - old readonly process drains in-flight work and exits by itself
rem - dev bot (INFO/.env.dev) is left alone; watchdog_bot.py keeps healing it
rem For a restart that also runs pytest, use update-feishubot.cmd instead.

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\update-feishubot.ps1" -SkipTests
set "CODE=%ERRORLEVEL%"
echo.
if "%CODE%"=="0" (
    echo [DONE] FeishuBot restart complete.
) else (
    echo [FAIL] Exit code %CODE%. The previous version is still serving; nothing was interrupted.
)
pause
exit /b %CODE%
