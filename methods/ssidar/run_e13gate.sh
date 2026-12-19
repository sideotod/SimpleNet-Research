#!/bin/bash
# [E13] early-stop gate wrapper, so resume_after_boot.sh can relaunch it (done marker: E13_gate.json)
cd "$(dirname "$0")" && exec "$HOME/miniconda3/envs/simplenet/bin/python" e13_gate.py >> logs/e13_gate.log 2>&1
