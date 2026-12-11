#!/usr/bin/env bash
# SIGNBRIDGE launcher. Builds the frontend if needed, then serves everything
# from Flask.
#
#   ./run.sh              → http://localhost:5000   (needs AirPlay Receiver off)
#   PORT=5001 ./run.sh    → http://localhost:5001
set -euo pipefail
cd "$(dirname "$0")"

PORT="${PORT:-5000}"

if [ ! -f frontend/dist/index.html ]; then
  echo "→ frontend not built; building…"
  (cd frontend && npm install && npm run build)
fi

if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "!! Port $PORT is already in use."
  if [ "$PORT" = "5000" ]; then
    echo "   On macOS this is usually AirPlay Receiver:"
    echo "   System Settings → General → AirDrop & Handoff → AirPlay Receiver → Off"
    echo "   Or run:  PORT=5001 ./run.sh"
  fi
  exit 1
fi

exec env PORT="$PORT" .venv/bin/python backend/app.py
