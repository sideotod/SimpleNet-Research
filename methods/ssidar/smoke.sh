#!/bin/bash
# smoke NAME CLASS [main.py options...]: run_q's GD training command with 2 meta-epochs, into group simplenet_mvtec_smoke (kept out of the result tables)
cd "$HOME/Projects/SimpleNet_final_20261209"
export PATH="$HOME/miniconda3/envs/simplenet/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
name=$1 cls=$2; shift 2
test -e "results/MVTecAD_Results/simplenet_mvtec_smoke/$name" && { echo "$name exists"; exit 99; }
G="--synth_mode srs --srs_iso_frac 0 --dsc_loss graded --graded_target dist"
echo "CMD smoke $name $cls $G $*"
exec python main.py --gpu 0 --seed 0 --log_group simplenet_mvtec_smoke --log_project MVTecAD_Results \
    --results_path results --run_name "$name" --train_stats $G "$@" \
    net -b wideresnet50 -le layer2 -le layer3 --pretrain_embed_dimension 1536 \
    --target_embed_dimension 1536 --patchsize 3 --meta_epochs 2 --embedding_size 256 \
    --gan_epochs 4 --noise_std 0.015 --dsc_hidden 1024 --dsc_layers 2 --dsc_margin 0.5 --pre_proj 1 \
    dataset --batch_size 4 --resize 329 --imagesize 288 -d "$cls" mvtec "$HOME/datasets/MVTec_ad"
