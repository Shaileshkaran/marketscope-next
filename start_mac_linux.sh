#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
node scripts/stop_previous.js
echo "Starting MarketScope on http://localhost:3050 ..."
if command -v open >/dev/null; then
  (sleep 1 && open http://localhost:3050) &
elif command -v xdg-open >/dev/null; then
  (sleep 1 && xdg-open http://localhost:3050) &
fi
npm start
