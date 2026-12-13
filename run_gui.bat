@echo off
cd /d "%~dp0GA"
python gui.py
if errorlevel 1 (
  echo.
  echo GUI could not start. Install Python 3.10+ and required packages.
  pause
)
