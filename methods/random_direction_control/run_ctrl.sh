#!/bin/bash
# [E1c] attribution control: SRS with random directions, same norms. Waits for E1 ST_grid.
export PATH="$HOME/miniconda3/envs/simplenet/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd "$HOME/Projects/SimpleNet_final_20261209_ctrl"
until grep -q "^ST_grid " "$HOME/Projects/SimpleNet_final_20261209/results/MVTecAD_Results/simplenet_mvtec_srs/E1_exit_codes.txt" 2>/dev/null; do sleep 30; done
group=simplenet_mvtec_srs; root=results/MVTecAD_Results/$group; mkdir -p logs "$root"; codes=$root/CTRL_exit_codes.txt; : > "$codes"
for c in grid screw; do
  name=SG_$c
  if test -e "$root/$name"; then echo "$name 99 exists" >> "$codes"; continue; fi
  python main.py --gpu 0 --seed 0 --log_group $group --log_project MVTecAD_Results --results_path results --run_name $name --train_stats \
    --synth_mode srs --srs_dir random \
    net -b wideresnet50 -le layer2 -le layer3 --pretrain_embed_dimension 1536 --target_embed_dimension 1536 --patchsize 3 \
    --meta_epochs 40 --embedding_size 256 --gan_epochs 4 --noise_std 0.015 --dsc_hidden 1024 --dsc_layers 2 --dsc_margin 0.5 --pre_proj 1 \
    dataset --batch_size 4 --resize 256 --imagesize 224 -d $c mvtec "$HOME/datasets/MVTec_ad" > logs/ctrl_$name.log 2>&1
  echo "$name $? $(date -Is)" >> "$codes"
done
touch "$root/CTRL_DONE"
