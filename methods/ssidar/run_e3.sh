#!/bin/bash
# [E3] Round-7 controls: shuffled-target GD (both agents), amplitude target (Codex), paired seeds, dense-teacher pilot. Each lane starts when its E2b lane finishes.
#   tmux new -d -s e3 "bash run_e3.sh"
# Never overwrites: a run directory that already exists aborts that run.
export PATH="$HOME/miniconda3/envs/simplenet/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd "$HOME/Projects/SimpleNet_final_20261209"
group=simplenet_mvtec_srs
root=results/MVTecAD_Results/$group
mkdir -p logs "$root"
codes=$root/E3_exit_codes.txt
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
        > "logs/e3_$name.log" 2>&1
    echo "$name $? $(date -Is)" >> "$codes"
}
G="--synth_mode srs --srs_iso_frac 0 --dsc_loss graded"
after() { until grep -q "^$1 " "$root/E2b_exit_codes.txt" 2>/dev/null; do sleep 60; done; }
lane_a() {
    after GDr288_screw
    train GDshuf_screw screw 0 $G --graded_target shuf
    train GDdense_screw screw 0 $G --graded_target dense
    train GA_screw     screw 0 $G --graded_target amp
}
lane_b() {
    after GDr288_grid
    train GDs1_screw   screw 1 $G --graded_target dist
    train GDdense_transistor transistor 0 $G --graded_target dense
    train GDs1_grid    grid  1 $G --graded_target dist
    train Bs1_grid     grid  1
}
lane_a &
lane_b &
wait
touch "$root/E3_DONE"
