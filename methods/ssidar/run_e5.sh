#!/bin/bash
# [E5] GDS pilot: GD + Sobolev input-gradient term (lambda 0.03, 1/8 of accepted fakes), 224 px, seed 0, 7 classes.
# Pre-registered in R8_PI_synthesis.md section 5. Two lanes (two GPU jobs).
#   tmux new -d -s e5 "bash run_e5.sh"
# Never overwrites: a run directory that already exists aborts that run.
export PATH="$HOME/miniconda3/envs/simplenet/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd "$HOME/Projects/SimpleNet_final_20261209"
group=simplenet_mvtec_srs
root=results/MVTecAD_Results/$group
mkdir -p logs "$root"
codes=$root/E5_exit_codes.txt
touch "$codes"

train() {   # train NAME CLASS SEED [main.py options...]
    local name=$1 cls=$2 seed=$3; shift 3
    if test -e "$root/$name"; then echo "$name 99 exists" >> "$codes"; return; fi
    python main.py --gpu 0 --seed "$seed" --log_group $group --log_project MVTecAD_Results \
        --results_path results --run_name "$name" --train_stats "$@" \
        net -b wideresnet50 -le layer2 -le layer3 --pretrain_embed_dimension 1536 \
        --target_embed_dimension 1536 --patchsize 3 --meta_epochs 40 --embedding_size 256 \
        --gan_epochs 4 --noise_std 0.015 --dsc_hidden 1024 --dsc_layers 2 --dsc_margin 0.5 --pre_proj 1 \
        dataset --batch_size 4 --resize 256 --imagesize 224 -d "$cls" mvtec "$HOME/datasets/MVTec_ad" \
        > "logs/e5_$name.log" 2>&1
    echo "$name $? $(date -Is)" >> "$codes"
}
G="--synth_mode srs --srs_iso_frac 0 --dsc_loss graded --graded_target dist --graded_grad 0.03"
lane_1() { for c in toothbrush capsule leather screw; do train "GDS_$c" "$c" 0 $G; done; }
lane_2() { for c in grid bottle carpet; do train "GDS_$c" "$c" 0 $G; done; }
lane_1 &
lane_2 &
wait
touch "$root/E5_DONE"
