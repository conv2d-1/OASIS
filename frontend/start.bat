@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "PY=C:\Users\30239\miniconda3\python.exe"
if not exist "%PY%" set "PY=python"

"%PY%" serve.py --host 0.0.0.0 --port 18080 %*
echo.
pause
