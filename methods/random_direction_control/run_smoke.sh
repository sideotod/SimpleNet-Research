#!/bin/bash
# [E1] smoke: run_smoke.sh NAME [main.py options]  (2 meta epochs, bottle)
export PATH="$HOME/miniconda3/envs/simplenet/bin:$PATH" PYTHONUNBUFFERED=1
cd ~/Projects/SimpleNet_final_20261209
name=$1; shift
python main.py --gpu 0 --seed 0 --log_group simplenet_mvtec_srs_smoke --log_project MVTecAD_Results \
  --results_path results --run_name "$name" --train_stats "$@" \
  net -b wideresnet50 -le layer2 -le layer3 --pretrain_embed_dimension 1536 --target_embed_dimension 1536 \
  --patchsize 3 --meta_epochs 2 --embedding_size 256 --gan_epochs 4 --noise_std 0.015 --dsc_hidden 1024 \
  --dsc_layers 2 --dsc_margin 0.5 --pre_proj 1 \
  dataset --batch_size 4 --resize 256 --imagesize 224 -d bottle mvtec ~/datasets/MVTec_ad > logs/smoke_$name.log 2>&1
