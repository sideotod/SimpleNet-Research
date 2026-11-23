datapath=$HOME/datasets/MVTec_ad
run=results/MVTecAD_Results/simplenet_mvtec_paper/baseline

# last: metrics + efficiency + layer analysis + PCA/t-SNE features + segmentation images
python3 evaluate.py --run $run --data $datapath --ckpt last --bench --layer_analysis --feat_dump --save_seg

# best (oracle, reference only): metrics
python3 evaluate.py --run $run --data $datapath --ckpt best

# collapsed epochs and the epoch right before each: metrics + features
python3 evaluate.py --run $run --data $datapath --ckpt collapse --feat_dump

python3 make_figures.py --run $run
