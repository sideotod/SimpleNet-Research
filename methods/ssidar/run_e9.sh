#!/bin/bash
# [E9] Ray-flat pilots (R11_PI_synthesis.md §7). The queue file E9_queue.txt is written by hand at launch, after the
# e9_ray.py verdict; one line per job: NAME CLASS SEED [main.py options...]. Never more than 3 training jobs.
#   tmux new -d -s e9r "bash run_e9.sh"
export PATH="$HOME/miniconda3/envs/simplenet/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd "$HOME/Projects/SimpleNet_final_20261209"
group=simplenet_mvtec_srs
root=results/MVTecAD_Results/$group
mkdir -p logs "$root"
codes=$root/E9_exit_codes.txt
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
        > "logs/e9_$name.log" 2>&1
    echo "$name $? $(date -Is)" >> "$codes"
}
G="--synth_mode srs --srs_iso_frac 0 --dsc_loss graded --graded_target dist"
Q=$root/E9_queue.txt
test -e "$Q" || { echo "write $Q first"; exit 1; }
pop() { ( flock 9; head -n1 "$Q"; sed -i 1d "$Q" ) 9>"$Q.lock"; }
lane() { local job; while job=$(pop); test -n "$job"; do set -- $job; local n=$1 c=$2 s=$3; shift 3; train "$n" "$c" "$s" $G "$@"; done; }
lane &
lane &
lane &
wait
touch "$root/E9_DONE"
