#!/bin/bash
# [E15/E16] analyses (no training) once E12 (and its tail) and the E13 pilot have ended; E14 lane 2 waits for E1516_DONE,
# so the server never runs more than 2 GPU jobs (3 exhausted host RAM at 13:09). E16 first (it gates D17), then E15 (pilot, then the rest if it passes).
export PATH="$HOME/miniconda3/envs/simplenet/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
P="$HOME/Projects/SimpleNet_final_20261209"; root=$P/results/MVTecAD_Results/simplenet_mvtec_srs
until test -e "$root/E13_DONE" && test -e "$root/E12_DONE" && test -e "$root/E12_TAIL_DONE"; do sleep 60; done  # max 2 GPU jobs
cd "$P/analysis_e15" || exit 1
python e16_cover.py > e16.log 2>&1; echo "e16 $? $(date -Is)" >> E1516_exit
python e15_fuse.py > e15.log 2>&1; echo "e15 $? $(date -Is)" >> E1516_exit
touch "$root/E1516_DONE"
