@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

set "PY_EXE="
if exist ".venv\Scripts\python.exe" (
    set "PY_EXE=.venv\Scripts\python.exe"
) else (
    where python >nul 2>&1
    if %errorlevel%==0 set "PY_EXE=python"
)

if "%PY_EXE%"=="" (
    echo [오류] Python 실행 파일을 찾을 수 없습니다.
    pause
    exit /b 1
)

echo [1/2] 데이터 정합성 확인 및 벡터 아티팩트 빌드...
"%PY_EXE%" -m src.main build
if errorlevel 1 (
    echo [오류] 벡터 빌드에 실패했습니다.
    pause
    exit /b 1
)

echo [2/2] dist\Stonefish.exe 패키징 중...
"%PY_EXE%" build_exe.py
if errorlevel 1 (
    echo [오류] 실행 파일 빌드에 실패했습니다.
    pause
    exit /b 1
)

echo.
echo [완료] dist\Stonefish.exe 빌드가 완료되었습니다.
pause
exit /b 0
