#!/bin/bash
# [E2a] graded-severity loss on pure SRS probes + W0 checks (paper setting, 40 meta epochs, --train_stats). Two lanes.
#   tmux new -d -s e2a 'bash run_e2a.sh'
# Never overwrites: a run directory that already exists aborts that run.
export PATH="$HOME/miniconda3/envs/simplenet/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd "$HOME/Projects/SimpleNet_final_20261209"
group=simplenet_mvtec_srs
root=results/MVTecAD_Results/$group
mkdir -p logs "$root"
codes=$root/E2a_exit_codes.txt
: > "$codes"

train() {   # train NAME CLASS SEED [main.py options...]
    local name=$1 cls=$2 seed=$3; shift 3
    if test -e "$root/$name"; then echo "$name 99 exists" >> "$codes"; return; fi
    python main.py --gpu 0 --seed "$seed" --log_group $group --log_project MVTecAD_Results \
        --results_path results --run_name "$name" --train_stats "$@" \
        net -b wideresnet50 -le layer2 -le layer3 --pretrain_embed_dimension 1536 \
        --target_embed_dimension 1536 --patchsize 3 --meta_epochs 40 --embedding_size 256 \
        --gan_epochs 4 --noise_std 0.015 --dsc_hidden 1024 --dsc_layers 2 --dsc_margin 0.5 --pre_proj 1 \
        dataset --batch_size 4 --resize 256 --imagesize 224 -d "$cls" mvtec "$HOME/datasets/MVTec_ad" \
        > "logs/e2a_$name.log" 2>&1
    echo "$name $? $(date -Is)" >> "$codes"
}
G="--synth_mode srs --srs_iso_frac 0 --dsc_loss graded"
lane_a() {
    train GX_screw    screw 0 $G --graded_target excess
    train GD_screw    screw 0 $G --graded_target dist
    train W0s1_screw  screw 1 --weight_decay 0
}
lane_b() {
    train GX_grid     grid 0 $G --graded_target excess
    train GD_grid     grid 0 $G --graded_target dist
    train W0_grid     grid 0 --weight_decay 0
}
lane_a &
lane_b &
wait
touch "$root/E2a_DONE"
