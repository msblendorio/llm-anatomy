@echo off
rem Double-click in Explorer, or run .\start.bat from the terminal.
cd /d "%~dp0"
if exist .venv\Scripts\python.exe goto deps
echo First start: setting up the environment...
py -3 -m venv .venv 2>nul || python -m venv .venv
if exist .venv\Scripts\python.exe goto deps
echo Python 3.10 or later is needed: https://www.python.org/downloads/
pause
exit /b 1
:deps
.venv\Scripts\python.exe -c "import numpy, gguf, regex, psutil" 2>nul || .venv\Scripts\python.exe -m pip install -q -r requirements.txt
.venv\Scripts\python.exe server.py %*
if errorlevel 1 pause
