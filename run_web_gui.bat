@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0\frontend"

where npm >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Node.js / npm is not installed or not in PATH.
    echo         Install Node.js 20+ from https://nodejs.org/ and retry.
    pause
    exit /b 1
)

if not exist "node_modules" (
    echo [Stonefish] Installing frontend dependencies...
    call npm install
    if errorlevel 1 (
        pause
        exit /b 1
    )
)

if /i "%~1"=="--build" (
    call npm run build
    if errorlevel 1 (
        pause
        exit /b 1
    )
) else if not exist "dist\index.html" (
    echo [Stonefish] Building Web/Electron bundle...
    call npm run build
    if errorlevel 1 (
        pause
        exit /b 1
    )
)

call npm run electron:dev
if errorlevel 1 pause
exit /b %errorlevel%
