#!/usr/bin/env bash
# ============================================================
# Hybrid RAG -- Ubuntu / Linux setup + launch
# (replaces start.bat, which was Windows-only)
# ============================================================
set -e

cd "$(dirname "$0")"

echo "============================================================"
echo " Hybrid RAG -- Setup"
echo "============================================================"

VENV=".venv"

echo ""
echo "[1/3] Creating virtual environment at ./$VENV ..."
if [ ! -d "$VENV" ]; then
  python3 -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"

echo ""
echo "[2/3] Installing packages (takes a few minutes the first time) ..."
python3 -m pip install --upgrade pip >/dev/null
pip install -r requirements.txt

echo ""
echo "[3/3] Done! Launching web app..."
echo "      Open http://localhost:8000 in your browser."
echo ""
python app.py
