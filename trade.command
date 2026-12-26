#!/bin/bash
# Double-click: show today's plan and apply it to the PAPER (fake money) account.
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  echo "First run: creating virtual environment..."
  python3 -m venv .venv || exit 1
  ./.venv/bin/pip install -q --upgrade pip
  ./.venv/bin/pip install -q -r requirements.txt || exit 1
fi
./.venv/bin/python trade.py --execute "$@"
echo
read -n 1 -s -r -p "Done. Press any key to close..."
