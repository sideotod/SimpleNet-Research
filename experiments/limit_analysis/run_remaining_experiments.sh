#!/usr/bin/env bash
# REVIEW DRAFT: run only after user approval, from the isolated server copy.
# Sequential execution keeps inference timing free of concurrent GPU workloads.
# A failed/incomplete run stops the queue; existing runs and results are never overwritten.
set -euo pipefail
export PATH="$HOME/miniconda3/envs/simplenet/bin:$PATH"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
cd "$HOME/Projects/SimpleNet_research_20261128"
root=results/MVTecAD_Results/simplenet_mvtec_ablation
analysis_root=results/MVTecAD_Results/simplenet_mvtec_analysis
data="$HOME/datasets/MVTec_ad"
mkdir -p logs
trap 'code=$?; printf "Finished queue at %s, exit=%s\n" "$(date -Is)" "$code"' EXIT

complete_training() {
    local run=$1 classes=$2 c p
    test -f "$root/$run/results.csv" || return 1
    for c in $classes; do
        p="$root/$run/models/0/mvtec_$c"
        test -f "$p/last.pth" && test -f "$p/training_stats.json" || return 1
        python -c 'import json,sys; assert len(json.load(open(sys.argv[1]))["history"]) == 40' "$p/training_stats.json" || return 1
    done
}

train() {
    local run=$1 seed=$2 noise=$3 synth_mode=$4 loss=$5 classes=$6 c
    local -a datasets=()
    if test -e "$root/$run"; then
        if complete_training "$run" "$classes"; then
            echo "Already complete: $run"
            return
        fi
        echo "Incomplete existing run; refusing to overwrite: $root/$run" >&2
        exit 1
    fi
    for c in $classes; do datasets+=(-d "$c"); done
    echo "Starting $run: seed=$seed noise=$noise synthesis=$synth_mode loss=$loss classes=$classes at $(date -Is)"
    python main.py --gpu 0 --seed "$seed" --log_group simplenet_mvtec_ablation \
        --log_project MVTecAD_Results --results_path results --run_name "$run" \
        --train_stats --synth_mode "$synth_mode" --dsc_loss "$loss" \
        net -b wideresnet50 -le layer2 -le layer3 --pretrain_embed_dimension 1536 \
        --target_embed_dimension 1536 --patchsize 3 --meta_epochs 40 --embedding_size 256 \
        --gan_epochs 4 --noise_std "$noise" --dsc_hidden 1024 --dsc_layers 2 --dsc_margin 0.5 --pre_proj 1 \
        dataset --batch_size 4 --resize 256 --imagesize 224 "${datasets[@]}" mvtec "$data" \
        > "logs/$run.log" 2>&1
    complete_training "$run" "$classes"
    echo "Completed $run at $(date -Is)"
}

evaluate_run() {
    local run_path=$1 resize=$2 imagesize=$3 classes=$4 stage=$5 c out
    local -a class_args=() opts=(--standard_aupro)
    for c in $classes; do
        out="$run_path/models/0/mvtec_$c/eval_last"
        if test -e "$out"; then
            echo "Evaluation output already exists; refusing to overwrite: $out" >&2
            exit 1
        fi
        class_args+=("$c")
    done
    if [[ "$stage" == stage ]]; then opts+=(--stage_analysis); fi
    if [[ "$stage" == stage_bench ]]; then opts+=(--stage_analysis --bench); fi
    echo "Evaluating $run_path classes=$classes stage=$stage at $(date -Is)"
    python evaluate.py --run "$run_path" --data "$data" --ckpt last --resize "$resize" \
        --imagesize "$imagesize" "${opts[@]}" --classes "${class_args[@]}"
    for c in $classes; do
        out="$run_path/models/0/mvtec_$c/eval_last"
        test -f "$out/eval.json"
        if [[ "$stage" != plain ]]; then test -f "$out/stage.json"; fi
        python -c 'import json,sys; assert "aupro_030_standard" in json.load(open(sys.argv[1]))' "$out/eval.json"
    done
}

# Existing noise job is already running in tmux. Do not start a competing GPU job.
while tmux has-session -t simplenet_noise_0_005 2>/dev/null; do sleep 30; done
test -f logs/noise_sigma_0_005_exit
[[ "$(head -n 1 logs/noise_sigma_0_005_exit)" == 0 ]]
complete_training noise_sigma_0_005 'screw'

# The existing sigma=0.015 and GAS seed-0 checkpoints are reused.
train noise_sigma_0_030 0 0.030 gauss l1 'screw'
train matched_gaussian 0 0.015 matched l1 'screw grid'

# Fixed representative classes; seed 0 baseline is rerun only for missing gradient telemetry.
train baseline_seed_0_instrumented 0 0.015 gauss l1 'screw bottle'
train baseline_seed_1 1 0.015 gauss l1 'screw bottle'
train gas_bce_seed_1 1 0.015 gas bce 'screw bottle'
train baseline_seed_2 2 0.015 gauss l1 'screw bottle'
train gas_bce_seed_2 2 0.015 gas bce 'screw bottle'

# Accuracy for every requested scoring source; only resolution runs benchmark latency.
for run in bce gas gas_bce; do
    evaluate_run "$root/$run" 256 224 'screw grid cable bottle' stage
done
evaluate_run "$analysis_root/resolution_224" 256 224 'screw grid cable bottle' stage_bench
evaluate_run "$analysis_root/resolution_288" 329 288 'screw grid cable bottle' stage_bench

# Standard AU-PRO for additional training conditions, separate from legacy PRO.
for run in noise_sigma_0_005 noise_sigma_0_030; do
    evaluate_run "$root/$run" 256 224 'screw' plain
done
evaluate_run "$root/matched_gaussian" 256 224 'screw grid' plain
for run in baseline_seed_0_instrumented baseline_seed_1 gas_bce_seed_1 baseline_seed_2 gas_bce_seed_2; do
    evaluate_run "$root/$run" 256 224 'screw bottle' plain
done

# Four fixed checkpoints per class. The two existing screw analyses are checked and reused.
for run in base bce gas gas_bce; do
    for c in screw grid; do
        label=$run
        [[ "$run" == base ]] && label=baseline
        out="$analysis_root/synthetic_features/${label}_${c}"
        if test -e "$out"; then
            test -f "$out/summary.json" && test -f "$out/features_and_scores.npz" && \
                test -f "$out/score_distribution.png" && test -f "$out/feature_pca.png" || {
                    echo "Incomplete feature output; refusing to overwrite: $out" >&2; exit 1;
                }
            continue
        fi
        python synthetic_feature_analysis.py --checkpoint "$root/$run/models/0/mvtec_$c/last.pth" \
            --data "$data" --class_name "$c" --output "$out"
    done
done

# Existing summarizer writes new queue outputs; relabel its nonstandard metric explicitly.
test ! -e "$root/summary.md" && test ! -e "$root/epochs.csv"
python summarize_ablation.py --root "$root"
sed -i 's/AUPRO/legacy PRO/g' "$root/summary.md"
echo "All planned queue steps finished; standard AU-PRO is in each eval_last.csv/eval.json."
