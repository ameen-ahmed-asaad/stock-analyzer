#!/bin/bash
# Double-click this file on macOS to set up (first time) and run the analyzer.
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  echo "First run: creating virtual environment..."
  python3 -m venv .venv || exit 1
  ./.venv/bin/pip install -q --upgrade pip
  ./.venv/bin/pip install -q -r requirements.txt || exit 1
fi
./.venv/bin/python main.py "$@"
echo
read -n 1 -s -r -p "Done. Press any key to close..."
