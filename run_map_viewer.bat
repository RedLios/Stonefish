@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" -m src.legacy_qt.map_viewer_app %*
    exit /b 0
)

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m src.legacy_qt.map_viewer_app %*
    if errorlevel 1 pause
    exit /b %errorlevel%
)

where pythonw >nul 2>&1
if %errorlevel%==0 (
    start "" pythonw -m src.legacy_qt.map_viewer_app %*
    exit /b 0
)

echo [ERROR] .venv or system Python not found.
pause
exit /b 1
