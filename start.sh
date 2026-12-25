#!/bin/sh
# Sets up on first use, then opens the website.
set -e
cd "$(dirname "$0")"
if [ ! -f .venv/installed.txt ]; then
  python3 -c 'import sys; sys.exit("Python 3.11 or newer is needed." if sys.version_info < (3, 11) else 0)'
  echo "Installing. The first time downloads a few GB and can take a while..."
  [ -x .venv/bin/python ] || python3 -m venv .venv
  .venv/bin/python -m pip install -e ".[speech,web]"
  echo done > .venv/installed.txt
fi
exec .venv/bin/python voice.py web "$@"
