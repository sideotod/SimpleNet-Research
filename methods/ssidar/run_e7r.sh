#!/bin/bash
# [E7r] Relaunch of E7 after the 20:41 OOM (4 jobs exceeded 15 GB host RAM; systemd stopped the whole e7 tmux scope),
# plus GDRay carpet/grid (E7b). One shared queue, never more than 3 training jobs: 2 lanes now while e7b's
# screw->leather lane runs, a 3rd lane after E7b_DONE. Same run settings as run_e7.sh / run_e7b.sh.
#   tmux new -d -s e7r "bash run_e7r.sh"
export PATH="$HOME/miniconda3/envs/simplenet/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd "$HOME/Projects/SimpleNet_final_20261209"
group=simplenet_mvtec_srs
root=results/MVTecAD_Results/$group
mkdir -p logs "$root"
codes=$root/E7r_exit_codes.txt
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
        > "logs/e7_$name.log" 2>&1
    echo "$name $? $(date -Is)" >> "$codes"
}
G="--synth_mode srs --srs_iso_frac 0 --dsc_loss graded --graded_target dist"
Q=$root/E7r_queue.txt
if ! test -e "$Q"; then
    { for c in carpet grid; do echo "GDRay_$c $c 0 --graded_grad 0.03 --graded_grad_mode ray"; done
      for c in screw leather carpet grid; do echo "GDSt30_$c $c 0 --graded_grad 0.3 --graded_grad_mode tangential"; done
      for c in screw leather carpet grid; do echo "GDSt10_$c $c 0 --graded_grad 0.1 --graded_grad_mode tangential"; done
      for c in screw leather carpet grid; do echo "GDSn_$c $c 0 --graded_grad 0.03 --graded_grad_mode norm"; done; } > "$Q"
fi
pop() { ( flock 9; head -n1 "$Q"; sed -i 1d "$Q" ) 9>"$Q.lock"; }
lane() { local job; while job=$(pop); test -n "$job"; do set -- $job; local n=$1 c=$2 s=$3; shift 3; train "$n" "$c" "$s" $G "$@"; done; }
lane &
lane &
( until test -e "$root/E7b_DONE"; do sleep 60; done; lane ) &
wait
touch "$root/E7_DONE" "$root/E7r_DONE"
