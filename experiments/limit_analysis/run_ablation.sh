#!/bin/bash
# [HW2] Preliminary experiments on 4 classes (seed 0, last checkpoint).
# "base" repeats the baseline settings, so its last-checkpoint numbers should match
# results/MVTecAD_Results/simplenet_mvtec_paper/baseline for the same classes.
#   bash run_ablation.sh smoke    # 2 meta epochs on bottle, all variants: check that nothing crashes
#   bash run_ablation.sh main     # baseline / BCE / GAS / GAS+BCE on screw, grid, cable, bottle
#   bash run_ablation.sh extra    # noise scale, weight decay 0, stronger GAS (screw only)
#   bash run_ablation.sh res288   # stage analysis of the existing res288 checkpoints (no training)
set -eo pipefail
datapath=$HOME/datasets/MVTec_ad
mode=${1:-main}
group=simplenet_mvtec_ablation
[ "$mode" = smoke ] && group=simplenet_mvtec_smoke
root=results/MVTecAD_Results/$group
mkdir -p logs

classes="screw grid cable bottle"
meta=40
if [ "$mode" = smoke ]; then classes="bottle"; meta=2; fi

train() {   # train NAME NOISE_STD "CLASSES" [extra main.py options...]
    local name=$1 noise=$2 cls=($3); shift 3
    local flags=(); for c in "${cls[@]}"; do flags+=(-d "$c"); done
    echo "=== $mode / $name (noise $noise, ${cls[*]}) $(date)"
    python3 main.py --gpu 0 --seed 0 --log_group $group --log_project MVTecAD_Results \
        --results_path results --run_name "$name" --train_stats "$@" \
        net -b wideresnet50 -le layer2 -le layer3 --pretrain_embed_dimension 1536 \
        --target_embed_dimension 1536 --patchsize 3 --meta_epochs $meta --embedding_size 256 \
        --gan_epochs 4 --noise_std "$noise" --dsc_hidden 1024 --dsc_layers 2 --dsc_margin .5 --pre_proj 1 \
        dataset --batch_size 4 --resize 256 --imagesize 224 "${flags[@]}" mvtec "$datapath" \
        2>&1 | tee "logs/${group}_$name.log"
    python3 evaluate.py --run "$root/$name" --data "$datapath" --ckpt last --stage_analysis --classes "${cls[@]}"
}

four_variants() {
    train base     0.015 "$classes"
    train bce      0.015 "$classes" --dsc_loss bce
    train gas      0.015 "$classes" --synth_mode gas
    train gas_bce  0.015 "$classes" --synth_mode gas --dsc_loss bce
}

case "$mode" in
    smoke)
        four_variants ;;
    main)
        four_variants
        python3 summarize_ablation.py --root "$root" ;;
    extra)
        train noise005   0.005 "screw"
        train noise030   0.030 "screw"
        train wd0        0.015 "screw" --weight_decay 0
        # 20 steps x 0.03 = up to 0.6, about the norm of the Gaussian noise itself
        train gas_strong 0.015 "screw" --synth_mode gas --dsc_loss bce --gas_eta 0.03
        python3 summarize_ablation.py --root "$root" ;;
    res288)
        python3 evaluate.py --run results/MVTecAD_Results/simplenet_mvtec_paper/res288 \
            --data "$datapath" --ckpt last --stage_analysis --resize 329 --imagesize 288
        python3 make_figures.py --run results/MVTecAD_Results/simplenet_mvtec_paper/res288 ;;
    *)
        echo "usage: bash run_ablation.sh smoke|main|extra|res288"; exit 1 ;;
esac
