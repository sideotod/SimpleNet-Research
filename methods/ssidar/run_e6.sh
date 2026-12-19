#!/bin/bash
# [E6] Sobolev split: radial-only, tangential-only (lambda .03) and full Sobolev lambda .01; 224 px, seed 0, 4 classes.
# Pre-registered in E5_interpretation.md section D. Three lanes (three GPU jobs).
#   tmux new -d -s e6 "bash run_e6.sh"
# Never overwrites: a run directory that already exists aborts that run.
export PATH="$HOME/miniconda3/envs/simplenet/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd "$HOME/Projects/SimpleNet_final_20261209"
group=simplenet_mvtec_srs
root=results/MVTecAD_Results/$group
mkdir -p logs "$root"
codes=$root/E6_exit_codes.txt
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
        > "logs/e6_$name.log" 2>&1
    echo "$name $? $(date -Is)" >> "$codes"
}
G="--synth_mode srs --srs_iso_frac 0 --dsc_loss graded --graded_target dist"
C="leather screw carpet grid"
lane_1() { for c in $C; do train "GDSr_$c" "$c" 0 $G --graded_grad 0.03 --graded_grad_mode radial; done; }
lane_2() { for c in $C; do train "GDSt_$c" "$c" 0 $G --graded_grad 0.03 --graded_grad_mode tangential; done; }
lane_3() { for c in $C; do train "GDS01_$c" "$c" 0 $G --graded_grad 0.01; done; }
lane_1 &
lane_2 &
lane_3 &
wait
touch "$root/E6_DONE"
