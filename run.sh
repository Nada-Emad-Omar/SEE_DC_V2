#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -f ".env" ] && [ -f ".env.example" ]; then
  cp ".env.example" ".env"
fi

if command -v uv >/dev/null 2>&1; then
  if [ ! -x ".venv/bin/streamlit" ]; then
    echo "[SEE DC] Setting up portable environment with uv..."
    uv sync
  fi
  echo "[SEE DC] Starting SEE DC Digital Twin on http://127.0.0.1:8501 ..."
  exec ".venv/bin/streamlit" run app.py --server.port 8501 --server.address 127.0.0.1
fi

if [ ! -x ".venv/bin/streamlit" ]; then
  echo "[SEE DC] Setting up portable environment with python3 venv..."
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -r requirements.txt
fi

echo "[SEE DC] Starting SEE DC Digital Twin on http://127.0.0.1:8501 ..."
exec ".venv/bin/streamlit" run app.py --server.port 8501 --server.address 127.0.0.1
