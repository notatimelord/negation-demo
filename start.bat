@echo off
cd /d "%~dp0"
python --version >nul 2>nul
if errorlevel 1 (
  echo Python is not installed on this computer.
  echo Get it from https://www.python.org/downloads/  ^(tick "Add python.exe to PATH" while installing^)
  echo and then double-click this file again.
  pause
  exit /b
)
echo Getting things ready. The first time this takes a few minutes...
python -m pip install -q --disable-pip-version-check -r requirements.txt
if errorlevel 1 (
  echo Could not install what the demo needs. Check your internet connection and try again.
  pause
  exit /b
)
echo.
echo Starting the demo. It will open in your browser. Keep this window open while you use it.
cd kg_demo
python server.py --open
pause
