@echo off
cd /d "%~dp0"
.venv\Scripts\python.exe engine\refresh_5paisa_token.py
if errorlevel 1 (
  pause
  exit /b 1
)
call start_windows.bat
