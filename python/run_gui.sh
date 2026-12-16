#!/bin/bash
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

check_python() {
  "$1" -c "import tkinter, onnxruntime, transformers, numpy, scipy, soundfile, speech_recognition, pyaudio" >/dev/null 2>&1
}

PYTHON=""
for candidate in ".venv/bin/python" "../.venv/bin/python" "${PYTHON_BIN:-}" "python3"; do
  [ -n "$candidate" ] || continue
  if command -v "$candidate" >/dev/null 2>&1 && check_python "$candidate"; then
    PYTHON="$candidate"
    break
  fi
done

if [ -z "$PYTHON" ]; then
  echo "Python GUI dependencies not found. Setting up $DIR/.venv ..."
  if [ ! -x ".venv/bin/python" ]; then
    "${PYTHON_BIN:-python3}" -m venv .venv
  fi
  ".venv/bin/python" -m pip install --upgrade pip >/dev/null
  ".venv/bin/python" -m pip install -r requirements-gui.txt
  PYTHON=".venv/bin/python"
fi

exec "$PYTHON" gui.py "$@"
