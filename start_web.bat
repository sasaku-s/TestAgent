@echo off
setlocal
chcp 65001 >nul
set "PROJECT_ROOT=%~dp0"
cd /d "%PROJECT_ROOT%"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

set "PYTHON_EXE="
if exist "%PROJECT_ROOT%.venv\Scripts\python.exe" (
    set "PYTHON_EXE=%PROJECT_ROOT%.venv\Scripts\python.exe"
) else if exist "%PROJECT_ROOT%venv\Scripts\python.exe" (
    set "PYTHON_EXE=%PROJECT_ROOT%venv\Scripts\python.exe"
) else if exist "%PROJECT_ROOT%runtime\python.exe" (
    set "PYTHON_EXE=%PROJECT_ROOT%runtime\python.exe"
) else (
    where python >nul 2>&1
    if not errorlevel 1 set "PYTHON_EXE=python"
)

if "%PYTHON_EXE%"=="" (
    echo [ERROR] Python executable not found. Checked .venv, venv, runtime, and PATH.
    pause
    exit /b 1
)

"%PYTHON_EXE%" "%PROJECT_ROOT%launcher.py" web %*
if errorlevel 1 (
    echo.
    pause
    exit /b 1
)
endlocal
