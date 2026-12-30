@echo off
cd /d "%~dp0"
echo Starting MarketScope on http://localhost:3050 ...
start "" http://localhost:3050
npm start
pause
