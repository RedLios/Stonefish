@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul
cd /d "%~dp0"

set "API_HOST=127.0.0.1"
if "%STONEFISH_API_PORT%"=="" set "STONEFISH_API_PORT=8765"
set "API_PORT=%STONEFISH_API_PORT%"
set "API_RELOAD="
set "OPEN_BROWSER=1"

:parse_args
if "%~1"=="" goto args_done
if /i "%~1"=="--reload" set "API_RELOAD=--reload"
if /i "%~1"=="--no-open" set "OPEN_BROWSER=0"
shift
goto parse_args
:args_done

:: 1. Resolve Python (.venv preferred)
set "PY_EXE="
if exist ".venv\Scripts\python.exe" (
    set "PY_EXE=%~dp0.venv\Scripts\python.exe"
) else (
    where python >nul 2>&1
    if !errorlevel!==0 set "PY_EXE=python"
)
if "%PY_EXE%"=="" (
    echo [오류] .venv 또는 시스템 Python을 찾을 수 없습니다.
    pause
    exit /b 1
)

:: 2. Check Node.js / npm
where npm >nul 2>&1
if errorlevel 1 (
    echo [오류] Node.js / npm이 설치되어 있지 않거나 PATH에 없습니다.
    echo        https://nodejs.org/ 에서 Node.js 20+ 를 설치한 뒤 다시 실행하세요.
    pause
    exit /b 1
)

if not exist "frontend\node_modules" (
    echo [Stonefish] 프론트엔드 패키지 설치 중...
    pushd frontend
    call npm install
    if errorlevel 1 (
        popd
        pause
        exit /b 1
    )
    popd
)

:: 3. Start Local REST API Server in a dedicated console window (skip if already running)
powershell -NoProfile -Command "try { $r = Invoke-WebRequest -UseBasicParsing -TimeoutSec 1 http://%API_HOST%:%API_PORT%/api/health; exit 0 } catch { exit 1 }" >nul 2>&1
if errorlevel 1 (
    echo [Stonefish] API 서버 시작 중... (http://%API_HOST%:%API_PORT% %API_RELOAD%)
    start "Stonefish API Server (%API_HOST%:%API_PORT%)" cmd /k "cd /d ""%~dp0"" && ""%PY_EXE%"" -m src.main api --host %API_HOST% --port %API_PORT% %API_RELOAD%"
) else (
    echo [Stonefish] API 서버가 이미 http://%API_HOST%:%API_PORT% 에서 실행 중입니다.
)

:: 4. Open default web browser once Vite comes up (background helper)
if "%OPEN_BROWSER%"=="1" (
    start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for ($i=0; $i -lt 30; $i++) { try { $r = Invoke-WebRequest -UseBasicParsing -TimeoutSec 1 http://localhost:5173; Start-Process 'http://localhost:5173'; break } catch { Start-Sleep -Milliseconds 500 } }"
)

:: 5. Start Vite Web Frontend Dev Server in current window
title Stonefish Web Frontend (http://localhost:5173)
echo [Stonefish] 웹 프론트엔드 시작 중... (http://localhost:5173)
echo             종료하려면 이 창에서 Ctrl+C 를 누르고, API 서버 창도 함께 닫아주세요.
cd /d "%~dp0frontend"
call npm run dev
if errorlevel 1 pause
exit /b %errorlevel%
