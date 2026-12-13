#!/bin/sh
set -e
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || python3 -m venv .venv
echo "Checking requirements. The first run takes a few minutes..."
.venv/bin/python -m pip install -q -r requirements.txt
[ -f data/raw/Rightanswers.txt ] || cp docs/Rightanswers.example.txt data/raw/Rightanswers.txt
.venv/bin/python -m src.cli "$@"
