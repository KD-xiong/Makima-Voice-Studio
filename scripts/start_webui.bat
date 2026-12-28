@echo off
chcp 65001 >nul
setlocal
set NO_PROXY=127.0.0.1,localhost
set PYTHONUNBUFFERED=1

set "ROOT_DIR=%~dp0.."

if "%PYTHON_EXE%"=="" (
    if exist "%ROOT_DIR%\GPT-SoVITS\.venv\Scripts\python.exe" (
        set "PYTHON_EXE=%ROOT_DIR%\GPT-SoVITS\.venv\Scripts\python.exe"
    ) else if exist "%ROOT_DIR%\..\05_gpt_sovits\.venv\Scripts\python.exe" (
        set "PYTHON_EXE=%ROOT_DIR%\..\05_gpt_sovits\.venv\Scripts\python.exe"
    ) else (
        set "PYTHON_EXE=python"
    )
)

echo [Makima Voice Studio] Starting server with: %PYTHON_EXE%
echo [Makima Voice Studio] Open http://127.0.0.1:7866 once loaded.
"%PYTHON_EXE%" "%ROOT_DIR%\app.py" %*
pause
