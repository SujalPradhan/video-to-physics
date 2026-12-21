#!/bin/bash
# Video to Physics: set up (first time only) and open the upload page.
# Usage:  bash start.sh            (uses python3)
#         PYTHON=python3.12 bash start.sh
set -e
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"

if ! command -v "$PY" >/dev/null 2>&1; then
  echo "Python 3 was not found. On a Mac: install Homebrew (https://brew.sh), run 'brew install python@3.12', then 'PYTHON=python3.12 bash start.sh'."
  exit 1
fi
if ! "$PY" -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 13) else 1)'; then
  echo "This needs Python 3.10 to 3.13 (found $("$PY" --version 2>&1))."
  echo "On a Mac: 'brew install python@3.12', then run 'PYTHON=python3.12 bash start.sh'."
  exit 1
fi

if [ ! -x .venv/bin/python ]; then
  echo "First run: setting up (takes a few minutes, once)..."
  "$PY" -m venv .venv
fi
STAMP=".venv/.requirements-installed"
if [ ! -f "$STAMP" ] || ! cmp -s requirements.txt "$STAMP"; then
  .venv/bin/python -m pip install --quiet --upgrade pip
  if ! .venv/bin/python -m pip install --quiet -r requirements.txt; then
    echo "Install failed. If the error mentions mediapipe, use Python 3.12: 'PYTHON=python3.12 bash start.sh' (delete the .venv folder first)."
    exit 1
  fi
  cp requirements.txt "$STAMP"
fi

mkdir -p models
if [ ! -f models/pose_landmarker_heavy.task ]; then
  echo "Downloading the MediaPipe pose model (30 MB)..."
  curl -L --fail -o models/pose_landmarker_heavy.task \
    https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task
fi

echo "Opening http://127.0.0.1:7860 (press Ctrl+C here to stop)"
exec .venv/bin/python portal.py
