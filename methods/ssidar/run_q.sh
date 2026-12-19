#!/bin/bash
# Generic queue runner (Round 14+). Usage: tmux new -d -s <exp> "[LANE_GATES=...] [PERSIST=1] bash run_q.sh <EXP> [lanes]"
# Update this file on the server with mv (new inode), never in place: running bash instances read it from disk.
# Queue file results/.../<EXP>_queue.txt, one job per line:
#   NAME CLASS SEED PATCHSIZE RESIZE IMAGESIZE [extra main.py options...]   (training; GD flags are always added)
#   @NAME shell command ...                                                (analysis job, run with bash -c in this folder)
# Jobs are popped under flock, so the queue may be rewritten (flock'd) while running (early-stop gates, tools/sched.py).
# A popped job is recorded in <EXP>_inflight/<NAME> until it ends, so resume_after_boot.sh can requeue it after a reboot.
# Never overwrites: an existing run directory is skipped with code 99.
# PERSIST=1: lanes wait for new jobs instead of exiting when the queue is empty, until results/.../<EXP>_STOP exists.
export PATH="$HOME/miniconda3/envs/simplenet/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd "$HOME/Projects/SimpleNet_final_20261209"
EXP=$1; LANES=${2:-1}
group=simplenet_mvtec_srs; root=results/MVTecAD_Results/$group
codes=$root/${EXP}_exit_codes.txt; Q=$root/${EXP}_queue.txt; F=$root/${EXP}_inflight
mkdir -p logs "$F"; touch "$codes"
test -e "$Q" || { echo "write $Q first"; exit 1; }
G="--synth_mode srs --srs_iso_frac 0 --dsc_loss graded --graded_target dist"
logf() { echo "logs/$(echo "$EXP" | tr A-Z a-z)_$1.log"; }
train() {   # train NAME CLASS SEED PATCH RESIZE IMSIZE [main.py options...]   |   train @NAME command...
    local name=$1
    if [ "${name:0:1}" = "@" ]; then
        shift; bash -c "$*" > "$(logf "${name:1}")" 2>&1
        echo "$name $? $(date -Is)" >> "$codes"; return
    fi
    local cls=$2 seed=$3 ps=$4 rs=$5 is=$6; shift 6
    if test -e "$root/$name"; then echo "$name 99 exists" >> "$codes"; return; fi
    python main.py --gpu 0 --seed "$seed" --log_group $group --log_project MVTecAD_Results \
        --results_path results --run_name "$name" --train_stats $G "$@" \
        net -b wideresnet50 -le layer2 -le layer3 --pretrain_embed_dimension 1536 \
        --target_embed_dimension 1536 --patchsize "$ps" --meta_epochs 40 --embedding_size 256 \
        --gan_epochs 4 --noise_std 0.015 --dsc_hidden 1024 --dsc_layers 2 --dsc_margin 0.5 --pre_proj 1 \
        dataset --batch_size 4 --resize "$rs" --imagesize "$is" -d "$cls" mvtec "$HOME/datasets/MVTec_ad" \
        > "$(logf "$name")" 2>&1
    echo "$name $? $(date -Is)" >> "$codes"
}
pop() { ( flock 9; head -n1 "$Q"; sed -i 1d "$Q" ) 9>"$Q.lock"; }
lane() {
    set -f  # job lines are split into words; never glob-expand them
    local job n
    while :; do
        job=$(pop)
        if [ -z "$job" ]; then
            if [ -n "${PERSIST:-}" ] && ! test -e "$root/${EXP}_STOP"; then sleep 60; continue; fi
            break
        fi
        set -- $job; n=${1#@}
        echo "$job" > "$F/$n"
        if [ "${1:0:1}" != "@" ] && [ "${5:-0}" -ge 366 ]; then  # resize >= 366 (imagesize >= 320): one such run at a time (OOM 2026-12-11 23:53, D71)
            { flock 8; train "$@"; } 8>"$root/${EXP}_big.lock"
        else train "$@"; fi
        rm -f "$F/$n"
    done
}
# LANE_GATES="A B+C": lane 1 waits for marker A, lane 2 for B and C (files under $root); missing entry = start at once
gates=(${LANE_GATES:-})
gate() { local m; for m in ${1//+/ }; do until test -e "$root/$m"; do sleep 60; done; done; }
for i in $(seq 1 "$LANES"); do (sleep $((30 * (i - 1))); gate "${gates[$((i - 1))]:-}"; lane) & done
wait
touch "$root/${EXP}_DONE"
