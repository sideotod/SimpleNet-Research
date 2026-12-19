#!/bin/bash
# [E12] Seed-1 replication of the final method GDr288 (GD at 288, resize 329) on all 15 classes. Starts after E11_DONE.
# Two lanes share one class queue (atomic mkdir claims); never more than 3 training jobs with the E10a lane.
#   tmux new -d -s e12 "bash run_e12.sh"
export PATH="$HOME/miniconda3/envs/simplenet/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd "$HOME/Projects/SimpleNet_final_20261209"
group=simplenet_mvtec_srs
root=results/MVTecAD_Results/$group
mkdir -p logs "$root" "$root/E12_claims"
codes=$root/E12_exit_codes.txt
touch "$codes"
train() {   # train NAME CLASS SEED [main.py options...]
    local name=$1 cls=$2 seed=$3; shift 3
    if test -e "$root/$name"; then echo "$name 99 exists" >> "$codes"; return; fi
    python main.py --gpu 0 --seed "$seed" --log_group $group --log_project MVTecAD_Results \
        --results_path results --run_name "$name" --train_stats "$@" \
        net -b wideresnet50 -le layer2 -le layer3 --pretrain_embed_dimension 1536 \
        --target_embed_dimension 1536 --patchsize 3 --meta_epochs 40 --embedding_size 256 \
        --gan_epochs 4 --noise_std 0.015 --dsc_hidden 1024 --dsc_layers 2 --dsc_margin 0.5 --pre_proj 1 \
        dataset --batch_size 4 --resize 329 --imagesize 288 -d "$cls" mvtec "$HOME/datasets/MVTec_ad" \
        > "logs/e12_$name.log" 2>&1
    echo "$name $? $(date -Is)" >> "$codes"
}
G="--synth_mode srs --srs_iso_frac 0 --dsc_loss graded --graded_target dist"
CLASSES="screw grid toothbrush pill capsule bottle cable carpet hazelnut leather metal_nut tile transistor wood zipper"
# Concurrent mkdir is not a reliable lock on this WSL2 ext4 (both racers succeeded, 06:55), so claims are serialized by flock.
claim() { ( flock 9; test -e "$root/E12_claims/$1" && exit 1; mkdir "$root/E12_claims/$1" ) 9>"$root/E12_claims.lock"; }
lane() {
    for c in $CLASSES; do
        claim "$c" || continue
        train "GDr288s1_$c" "$c" 1 $G
    done
}
until test -e "$root/E11_DONE"; do sleep 60; done
lane &
(sleep 30; lane) &
wait
touch "$root/E12_DONE"
