@echo off
setlocal
chcp 65001 >nul
if "%~1"=="" (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0build_portable.ps1" -Interactive
) else (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0build_portable.ps1" %*
)
if errorlevel 1 (
    echo.
    pause
    exit /b 1
)
endlocal
