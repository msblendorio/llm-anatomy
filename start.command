#!/bin/bash
# Double-click in Finder, or run ./start.command from the terminal.
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  for p in python3.13 python3.12 python3.11 python3.10 python3; do
    command -v "$p" >/dev/null && break
  done
  echo "First start: setting up the environment with $p..."
  "$p" -m venv .venv
fi
.venv/bin/python -c "import numpy, gguf, regex, psutil" 2>/dev/null || .venv/bin/python -m pip install -q -r requirements.txt
exec .venv/bin/python server.py "$@"
