#!/bin/bash
export PATH="$HOME/miniconda3/envs/simplenet/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd ~/Projects/simplenet_srs_gd; D=$HOME/datasets/MVTec_ad; B=$HOME/bench
set -x
python evaluate.py --run $B/base224 --data $D --ckpt last --bench
python evaluate.py --run $B/ss224   --data $D --ckpt last --bench
python evaluate.py --run $B/base288 --data $D --ckpt last --bench --resize 329 --imagesize 288
python evaluate.py --run $B/ss288   --data $D --ckpt last --bench --resize 329 --imagesize 288
python evaluate.py --run $B/ss224   --data $D --ckpt last --stage_analysis
echo ALL_DONE
