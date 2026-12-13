@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe py -3 -m venv .venv 2>nul
if not exist .venv\Scripts\python.exe python -m venv .venv
if not exist .venv\Scripts\python.exe (
    echo Python 3.12 or newer is required: https://www.python.org/downloads/
    pause
    exit /b 1
)
echo Checking requirements. The first run takes a few minutes...
.venv\Scripts\python -m pip install -q -r requirements.txt || (pause & exit /b 1)
if not exist data\raw\Rightanswers.txt copy docs\Rightanswers.example.txt data\raw\Rightanswers.txt >nul
.venv\Scripts\python -m src.cli %*
pause
