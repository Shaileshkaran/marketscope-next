@echo off
setlocal
cd /d "%~dp0"

echo === MarketScope Desktop Setup (Windows) ===
echo.

where python >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Python 3.10+ not found on PATH. Install from https://www.python.org/downloads/ and check "Add Python to PATH".
  pause
  exit /b 1
)

where node >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Node.js 18+ not found on PATH. Install LTS from https://nodejs.org/
  pause
  exit /b 1
)

echo [1/4] Creating Python virtual environment (.venv)...
python -m venv .venv
if errorlevel 1 (
  echo [ERROR] Failed to create Python virtual environment.
  pause
  exit /b 1
)

echo [2/4] Installing Python packages (numpy, pandas, scikit-learn, scipy, yfinance, py5paisa)...
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r engine\requirements.txt
if errorlevel 1 (
  echo [ERROR] Failed to install Python dependencies.
  pause
  exit /b 1
)

echo [3/4] Installing Node.js packages...
call npm install --no-audit --no-fund
if errorlevel 1 (
  echo [ERROR] Failed to install Node.js dependencies.
  pause
  exit /b 1
)

echo [4/4] Creating .env from .env.example if missing...
if not exist ".env" (
  copy ".env.example" ".env" >nul
  echo Created .env — edit it with your 5paisa credentials if you want live 5paisa data.
)

echo.
echo Setup complete! Double-click start_windows.bat (or run: npm start) to launch MarketScope.
pause
