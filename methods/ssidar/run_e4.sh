#!/bin/bash
# [E4] GD at resolution 288 (resize 329) on the 13 remaining MVTec classes; comparator: res288 baseline in ~/Projects/SimpleNet.
# Two lanes share one class queue; lane 1 starts after E3's GA_screw, lane 2 after E3's Bs1_grid (keeps 3 GPU jobs at most).
#   tmux new -d -s e4 "bash run_e4.sh"
# Never overwrites: a run directory that already exists aborts that run.
export PATH="$HOME/miniconda3/envs/simplenet/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd "$HOME/Projects/SimpleNet_final_20261209"
group=simplenet_mvtec_srs
root=results/MVTecAD_Results/$group
mkdir -p logs "$root" "$root/E4_claims"
codes=$root/E4_exit_codes.txt
touch "$codes"
after() { until grep -q "^$1 " "$root/E3_exit_codes.txt"; do sleep 60; done; }

train() {   # train NAME CLASS SEED [main.py options...]
    local name=$1 cls=$2 seed=$3; shift 3
    if test -e "$root/$name"; then echo "$name 99 exists" >> "$codes"; return; fi
    python main.py --gpu 0 --seed "$seed" --log_group $group --log_project MVTecAD_Results \
        --results_path results --run_name "$name" --train_stats "$@" \
        net -b wideresnet50 -le layer2 -le layer3 --pretrain_embed_dimension 1536 \
        --target_embed_dimension 1536 --patchsize 3 --meta_epochs 40 --embedding_size 256 \
        --gan_epochs 4 --noise_std 0.015 --dsc_hidden 1024 --dsc_layers 2 --dsc_margin 0.5 --pre_proj 1 \
        dataset --batch_size 4 --resize 329 --imagesize 288 -d "$cls" mvtec "$HOME/datasets/MVTec_ad" \
        > "logs/e4_$name.log" 2>&1
    echo "$name $? $(date -Is)" >> "$codes"
}
G="--synth_mode srs --srs_iso_frac 0 --dsc_loss graded --graded_target dist"
CLASSES="bottle cable capsule carpet hazelnut leather metal_nut pill tile toothbrush transistor wood zipper"
lane() {   # each class is claimed once by an atomic mkdir
    for c in $CLASSES; do
        mkdir "$root/E4_claims/$c" 2>/dev/null || continue
        train "GDr288_$c" "$c" 0 $G
    done
}
(after GA_screw; lane) &
(after Bs1_grid; lane) &
wait
touch "$root/E4_DONE"
