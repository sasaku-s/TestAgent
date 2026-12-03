@echo off
setlocal
chcp 65001 >nul
set "PKG_ROOT=%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONNOUSERSITE=1"
"%PKG_ROOT%runtime\python.exe" "%PKG_ROOT%app\launcher.py" cli %*
if errorlevel 1 (
    echo.
    pause
    exit /b 1
)
endlocal
