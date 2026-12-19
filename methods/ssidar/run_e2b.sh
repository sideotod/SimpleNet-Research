#!/bin/bash
# [E2b] source-inclusive yardstick (srs_kmin 1.5, 224) and paired ordinal SRS (224) first, then resolution 288 (resize 329); waits for E2a_DONE. Comparator: baseline res288 in ~/Projects/SimpleNet (paper setting, 40 meta epochs, --train_stats). Two lanes.
#   tmux new -d -s e2b "bash run_e2b.sh"
# Never overwrites: a run directory that already exists aborts that run.
export PATH="$HOME/miniconda3/envs/simplenet/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd "$HOME/Projects/SimpleNet_final_20261209"
group=simplenet_mvtec_srs
root=results/MVTecAD_Results/$group
mkdir -p logs "$root"
codes=$root/E2b_exit_codes.txt
: > "$codes"
RS=329; IS=288
until test -e "$root/E2a_DONE"; do sleep 60; done
rmdir "$root/W0s1_screw" "$root/W0_grid" 2>/dev/null  # empty placeholders that skipped the W0 runs in E2a

train() {   # train NAME CLASS SEED [main.py options...]
    local name=$1 cls=$2 seed=$3; shift 3
    if test -e "$root/$name"; then echo "$name 99 exists" >> "$codes"; return; fi
    python main.py --gpu 0 --seed "$seed" --log_group $group --log_project MVTecAD_Results \
        --results_path results --run_name "$name" --train_stats "$@" \
        net -b wideresnet50 -le layer2 -le layer3 --pretrain_embed_dimension 1536 \
        --target_embed_dimension 1536 --patchsize 3 --meta_epochs 40 --embedding_size 256 \
        --gan_epochs 4 --noise_std 0.015 --dsc_hidden 1024 --dsc_layers 2 --dsc_margin 0.5 --pre_proj 1 \
        dataset --batch_size 4 --resize "$RS" --imagesize "$IS" -d "$cls" mvtec "$HOME/datasets/MVTec_ad" \
        > "logs/e2b_$name.log" 2>&1
    echo "$name $? $(date -Is)" >> "$codes"
}
G="--synth_mode srs --srs_iso_frac 0 --dsc_loss graded"
lane_a() {
    RS=256 IS=224 train S0K_screw screw 0 --synth_mode srs --srs_iso_frac 0 --srs_kmin 1.5
    RS=256 IS=224 train SO_screw  screw 0 --synth_mode srs --srs_iso_frac 0 --dsc_loss ordinal
    train S0r288_screw  screw 0 --synth_mode srs --srs_iso_frac 0
    train GDr288_screw  screw 0 $G --graded_target dist
}
lane_b() {
    RS=256 IS=224 train S0K_grid grid 0 --synth_mode srs --srs_iso_frac 0 --srs_kmin 1.5
    RS=256 IS=224 train SO_grid  grid 0 --synth_mode srs --srs_iso_frac 0 --dsc_loss ordinal
    train S0r288_grid   grid 0 --synth_mode srs --srs_iso_frac 0
    train GDr288_grid   grid 0 $G --graded_target dist
}
lane_a &
lane_b &
wait
touch "$root/E2b_DONE"
