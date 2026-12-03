#!/bin/zsh
# Phase-1 smoke: every arm, one after another, so at most 4 Tinker requests are in flight.
set -e
cd "$(dirname "$0")"
set -a && . .env.tinker && set +a
PY=../../../.venv/bin/python
$PY arms.py smoke --arm base --yes
for arm in continue_always continue_detect eos_ban resample_k4; do
  $PY arms.py smoke --arm $arm --on-base --yes
done
for arm in prompt_soft prompt_rule prompt_rule_example prompt_fewshot dpo_seed0; do
  $PY arms.py smoke --arm $arm --yes
done
