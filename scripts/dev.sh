#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export UNIMATE_MODE="${UNIMATE_MODE:-mock}"
export PORT="${PORT:-8000}"

cleanup() {
  if [[ -n "${BACKEND_PID:-}" ]]; then
    kill "$BACKEND_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "Starting UniMate backend (mode=${UNIMATE_MODE}) on http://127.0.0.1:${PORT} ..."
uvicorn backend.main:app --reload --host 127.0.0.1 --port "$PORT" &
BACKEND_PID=$!

echo "Starting Vite frontend dev server ..."
npm run dev --prefix frontend
