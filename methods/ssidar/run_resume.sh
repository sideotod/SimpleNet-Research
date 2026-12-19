#!/bin/bash
# [resume 2026-12-10] Restarts the E2c / E3 / E4 queues after the WSL restart at 01:32 KST.
# Interrupted runs were moved to simplenet_mvtec_srs_interrupted_20261210 and rerun from scratch.
# Two lanes (two GPU jobs, one fewer than before the crash); exit codes append to each experiment's own file.
#   tmux new -d -s resume "bash run_resume.sh"
# Never overwrites: a run directory that already exists aborts that run.
export PATH="$HOME/miniconda3/envs/simplenet/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd "$HOME/Projects/SimpleNet_final_20261209"
group=simplenet_mvtec_srs
root=results/MVTecAD_Results/$group
mkdir -p logs "$root/E4_claims"

train() {   # train NAME CLASS SEED [main.py options...]; uses $codes $tag $RS $IS of the calling lane
    local name=$1 cls=$2 seed=$3; shift 3
    if test -e "$root/$name"; then echo "$name 99 exists" >> "$codes"; return; fi
    python main.py --gpu 0 --seed "$seed" --log_group $group --log_project MVTecAD_Results \
        --results_path results --run_name "$name" --train_stats "$@" \
        net -b wideresnet50 -le layer2 -le layer3 --pretrain_embed_dimension 1536 \
        --target_embed_dimension 1536 --patchsize 3 --meta_epochs 40 --embedding_size 256 \
        --gan_epochs 4 --noise_std 0.015 --dsc_hidden 1024 --dsc_layers 2 --dsc_margin 0.5 --pre_proj 1 \
        dataset --batch_size 4 --resize "$RS" --imagesize "$IS" -d "$cls" mvtec "$HOME/datasets/MVTec_ad" \
        > "logs/${tag}_$name.log" 2>&1
    echo "$name $? $(date -Is)" >> "$codes"
}
G="--synth_mode srs --srs_iso_frac 0 --dsc_loss graded"
e4_lane() {   # same queue as run_e4.sh; each class is claimed once by an atomic mkdir
    local codes=$root/E4_exit_codes.txt tag=e4 RS=329 IS=288
    for c in bottle cable capsule carpet hazelnut leather metal_nut pill tile toothbrush transistor wood zipper; do
        mkdir "$root/E4_claims/$c" 2>/dev/null || continue
        train "GDr288_$c" "$c" 0 $G --graded_target dist
    done
}
lane_1() {   # rest of E2c, then E4
    local codes=$root/E2c_exit_codes.txt tag=e2c RS=256 IS=224
    for c in leather metal_nut pill tile toothbrush transistor wood zipper; do train "GD_$c" "$c" 0 $G --graded_target dist; done
    touch "$root/E2c_DONE"
    e4_lane
}
lane_2() {   # rest of E3-A, then E4
    local codes=$root/E3_exit_codes.txt tag=e3 RS=256 IS=224
    train GDdense_screw screw 0 $G --graded_target dense
    train GA_screw      screw 0 $G --graded_target amp
    touch "$root/E3_DONE"
    e4_lane
}
lane_1 &
lane_2 &
wait
touch "$root/E4_DONE"
