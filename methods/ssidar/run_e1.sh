#!/bin/bash
# [E1] SRS proof runs (seed 0, paper setting, 40 meta epochs, --train_stats). Two lanes run concurrently.
#   tmux new -d -s e1 'bash run_e1.sh'
# Never overwrites: a run directory that already exists aborts that run.
export PATH="$HOME/miniconda3/envs/simplenet/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd "$HOME/Projects/SimpleNet_final_20261209"
group=simplenet_mvtec_srs
root=results/MVTecAD_Results/$group
mkdir -p logs "$root"
codes=$root/E1_exit_codes.txt
: > "$codes"

train() {   # train NAME CLASS [main.py options...]
    local name=$1 cls=$2; shift 2
    if test -e "$root/$name"; then echo "$name 99 exists" >> "$codes"; return; fi
    echo "=== $name start $(date -Is)"
    python main.py --gpu 0 --seed 0 --log_group $group --log_project MVTecAD_Results \
        --results_path results --run_name "$name" --train_stats "$@" \
        net -b wideresnet50 -le layer2 -le layer3 --pretrain_embed_dimension 1536 \
        --target_embed_dimension 1536 --patchsize 3 --meta_epochs 40 --embedding_size 256 \
        --gan_epochs 4 --noise_std 0.015 --dsc_hidden 1024 --dsc_layers 2 --dsc_margin 0.5 --pre_proj 1 \
        dataset --batch_size 4 --resize 256 --imagesize 224 -d "$cls" mvtec "$HOME/datasets/MVTec_ad" \
        > "logs/e1_$name.log" 2>&1
    echo "$name $? $(date -Is)" >> "$codes"
}

lane_a() {
    train S_screw   screw --synth_mode srs
    train S0_screw  screw --synth_mode srs --srs_iso_frac 0
    train ST_screw  screw --synth_mode srs --dsc_loss teacher
    train W0_screw  screw --weight_decay 0
}
lane_b() {
    train S_grid    grid --synth_mode srs
    train S0_grid   grid --synth_mode srs --srs_iso_frac 0
    train ST_grid   grid --synth_mode srs --dsc_loss teacher
}
lane_a &
lane_b &
wait
touch "$root/E1_DONE"
