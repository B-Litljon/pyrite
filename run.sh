#!/usr/bin/env bash
# ==============================================================================
# Pyrite Single-Command Launcher (`./run.sh`)
# ------------------------------------------------------------------------------
# Plain-English Summary:
#   1. Installs `frontend/node_modules` via npm if missing on a fresh clone.
#   2. Rebuilds the TypeScript + React production bundle (`frontend/dist/`) ONLY
#      when missing or older than files under `frontend/src/`, `frontend/index.html`,
#      or `frontend/package.json`.
#   3. Replaces this shell (`exec`) with the optimized pure-Rust `pyrite-server`
#      binary serving both the React GUI and HTTP/WebSocket/MCP APIs on
#      `http://127.0.0.1:8788` (zero Python runtime processes spawned).
# ==============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

# Step 1: Bootstrap frontend npm packages on first run.
if [ ! -d "frontend/node_modules" ]; then
  echo "[pyrite] Installing frontend dependencies..."
  npm --prefix frontend install
fi

# Step 2: Incrementally rebuild Vite bundle if `frontend/dist/index.html` is missing or stale.
NEED_BUILD=0
if [ ! -f "frontend/dist/index.html" ]; then
  NEED_BUILD=1
elif [ -n "$(find frontend/src frontend/index.html frontend/package.json -newer frontend/dist/index.html 2>/dev/null | head -n 1)" ]; then
  NEED_BUILD=1
fi

if [ "$NEED_BUILD" -eq 1 ]; then
  echo "[pyrite] Building React frontend bundle..."
  npm --prefix frontend run build
fi

# Step 3: Launch pure-Rust Axum server (`exec` hands signal handling cleanly to pyrite-server).
echo "[pyrite] Launching pure-Rust pyrite-server on http://127.0.0.1:8788 ..."
exec cargo run --release -p pyrite-server -- --config pyrite.toml
