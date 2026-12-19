#!/bin/bash
# [E12 tail] Retrain classes whose E12 run was lost after both lanes had passed them (screw, lost to the 07:44 reboot).
# Starts after E12_DONE, so E12 never exceeds 2 training jobs. Same command as run_e12.sh.
export PATH="$HOME/miniconda3/envs/simplenet/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd "$HOME/Projects/SimpleNet_final_20261209"
group=simplenet_mvtec_srs; root=results/MVTecAD_Results/$group; codes=$root/E12_exit_codes.txt
until test -e "$root/E12_DONE"; do sleep 60; done
G="--synth_mode srs --srs_iso_frac 0 --dsc_loss graded --graded_target dist"
for c in ${TAIL_CLASSES:-screw}; do
    name=GDr288s1_$c
    if test -e "$root/$name"; then echo "$name 99 exists" >> "$codes"; continue; fi
    mkdir -p "$root/E12_claims/$c"
    python main.py --gpu 0 --seed 1 --log_group $group --log_project MVTecAD_Results \
        --results_path results --run_name "$name" --train_stats $G \
        net -b wideresnet50 -le layer2 -le layer3 --pretrain_embed_dimension 1536 \
        --target_embed_dimension 1536 --patchsize 3 --meta_epochs 40 --embedding_size 256 \
        --gan_epochs 4 --noise_std 0.015 --dsc_hidden 1024 --dsc_layers 2 --dsc_margin 0.5 --pre_proj 1 \
        dataset --batch_size 4 --resize 329 --imagesize 288 -d "$c" mvtec "$HOME/datasets/MVTec_ad" \
        > "logs/e12_$name.log" 2>&1
    echo "$name $? $(date -Is)" >> "$codes"
done
touch "$root/E12_TAIL_DONE"
