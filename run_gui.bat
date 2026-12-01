@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" -m src.main gui
    exit /b 0
)

if exist "dist\Stonefish.exe" (
    start "" "dist\Stonefish.exe"
    exit /b 0
)

where pythonw >nul 2>&1
if %errorlevel%==0 (
    start "" pythonw -m src.main gui
    exit /b 0
)

where python >nul 2>&1
if %errorlevel%==0 (
    python -m src.main gui
    if errorlevel 1 pause
    exit /b %errorlevel%
)

echo [오류] .venv, dist\Stonefish.exe, 또는 시스템 Python을 찾을 수 없습니다.
pause
exit /b 1
