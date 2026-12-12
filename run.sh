#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [ ! -d "frontend/node_modules" ]; then
  echo "[pyrite] Installing frontend dependencies..."
  npm --prefix frontend install
fi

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

echo "[pyrite] Launching pure-Rust pyrite-server on http://127.0.0.1:8788 ..."
exec cargo run --release -p pyrite-server -- --config pyrite.toml
