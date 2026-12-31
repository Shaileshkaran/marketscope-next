@echo off
cd /d "%~dp0"
echo Starting MarketScope on http://localhost:3050 ...
start "" http://localhost:3050
call npm start
set "START_EXIT_CODE=%ERRORLEVEL%"
echo.
echo MarketScope stopped with exit code %START_EXIT_CODE%.
echo Press any key to close this window.
pause >nul
exit /b %START_EXIT_CODE%
