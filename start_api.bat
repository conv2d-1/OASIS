@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

rem 优先使用装了 fastapi / uvicorn / torch 的解释器
set "PY=C:\Users\30239\miniconda3\python.exe"
if not exist "%PY%" set "PY=python"

"%PY%" scripts\serve_api.py --host 0.0.0.0 --port 18081 %*
echo.
pause
