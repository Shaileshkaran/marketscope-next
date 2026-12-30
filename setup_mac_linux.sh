#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

echo "=== MarketScope Desktop Setup (macOS / Linux) ==="
command -v python3 >/dev/null || { echo "[ERROR] python3 not found. Install Python 3.10+ first."; exit 1; }
command -v node >/dev/null || { echo "[ERROR] node not found. Install Node.js 18+ LTS first."; exit 1; }

echo "[1/4] Creating Python virtual environment (.venv)..."
python3 -m venv .venv

echo "[2/4] Installing Python dependencies..."
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r engine/requirements.txt

echo "[3/4] Installing Node.js dependencies..."
npm install --no-audit --no-fund

echo "[4/4] Creating .env from .env.example if missing..."
if [ ! -f .env ]; then
  cp .env.example .env
  echo "Created .env — edit it with your 5paisa credentials if you want live 5paisa data."
fi

echo ""
echo "Setup complete! Run ./start_mac_linux.sh (or npm start) to launch MarketScope."
