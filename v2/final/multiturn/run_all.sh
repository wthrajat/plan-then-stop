#!/bin/sh
# The whole final multi-turn job, one stage at a time (never more than 4 Tinker requests).
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
set -a && . .env.tinker && set +a
$PY run_final.py --kind dialogue --samples 8 --yes
$PY run_final.py --kind agent --samples 6 --yes
$PY label_final.py --kind dialogue --yes
$PY label_final.py --kind agent --yes
