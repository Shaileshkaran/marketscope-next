@echo off
cd /d "%~dp0"
node scripts\stop_previous.js
if errorlevel 1 (
  pause
  exit /b 1
)
echo Starting MarketScope on http://localhost:3050 ...
start "" http://localhost:3050
call npm start
set "START_EXIT_CODE=%ERRORLEVEL%"
rem A newer start replaced this one: close without waiting.
if exist data\.restart exit /b 0
echo.
echo MarketScope stopped with exit code %START_EXIT_CODE%.
echo Press any key to close this window.
pause >nul
exit /b %START_EXIT_CODE%
