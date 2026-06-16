#!/bin/bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

echo "[setup] Installing dependencies for SmartDoc agent..."

# Use uv if available, otherwise fallback to pip
if command -v uv >/dev/null 2>&1; then
  echo "[setup] Using uv for dependency management"
  if [ -f "pyproject.toml" ]; then
    if [ -n "${PIP_TARGET:-}" ]; then
      echo "[setup] Deploy mode: installing to PIP_TARGET=$PIP_TARGET"
      uv export --frozen --no-hashes --no-dev | uv pip install --no-cache --target "$PIP_TARGET" -r -
    else
      uv sync --frozen || uv sync
    fi
  else
    echo "[setup] Fallback: using pip for requirements.txt"
    pip install -r requirements.txt
  fi
elif [ -f "requirements.txt" ]; then
  echo "[setup] Fallback mode (pip): installing from requirements.txt"
  pip install -r requirements.txt
else
  echo "[setup] Warning: no pyproject.toml or requirements.txt found, skipping install"
fi

echo "[setup] Dependencies installed successfully"
