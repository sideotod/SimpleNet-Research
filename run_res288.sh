datapath=$HOME/datasets/MVTec_ad
datasets=('screw' 'pill' 'capsule' 'carpet' 'grid' 'tile' 'wood' 'zipper' 'cable' 'toothbrush' 'transistor' 'metal_nut' 'bottle' 'hazelnut' 'leather')
dataset_flags=($(for dataset in "${datasets[@]}"; do echo '-d '"${dataset}"; done))
run=results/MVTecAD_Results/simplenet_mvtec_paper/res288

# E4: same as run_paper.sh, only the input resolution changed to the GitHub setting
#     (resize 329, crop 288 -> 36x36 patch grid instead of 28x28)
python3 main.py \
--gpu 0 \
--seed 0 \
--log_group simplenet_mvtec_paper \
--log_project MVTecAD_Results \
--results_path results \
--run_name res288 \
net \
-b wideresnet50 \
-le layer2 \
-le layer3 \
--pretrain_embed_dimension 1536 \
--target_embed_dimension 1536 \
--patchsize 3 \
--meta_epochs 40 \
--embedding_size 256 \
--gan_epochs 4 \
--noise_std 0.015 \
--dsc_hidden 1024 \
--dsc_layers 2 \
--dsc_margin .5 \
--pre_proj 1 \
dataset \
--batch_size 4 \
--resize 329 \
--imagesize 288 "${dataset_flags[@]}" mvtec $datapath

# last checkpoint: metrics + efficiency at 288
python3 evaluate.py --run $run --data $datapath --ckpt last --bench --resize 329 --imagesize 288
python3 make_figures.py --run $run
