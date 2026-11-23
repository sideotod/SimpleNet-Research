datapath=$HOME/datasets/MVTec_ad
datasets=('screw' 'pill' 'capsule' 'carpet' 'grid' 'tile' 'wood' 'zipper' 'cable' 'toothbrush' 'transistor' 'metal_nut' 'bottle' 'hazelnut' 'leather')
dataset_flags=($(for dataset in "${datasets[@]}"; do echo '-d '"${dataset}"; done))

# Same as run_paper.sh + --feat_analysis (per-epoch feature analysis), run_name baseline
python3 main.py \
--gpu 0 \
--seed 0 \
--log_group simplenet_mvtec_paper \
--log_project MVTecAD_Results \
--results_path results \
--run_name baseline \
--feat_analysis \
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
--resize 256 \
--imagesize 224 "${dataset_flags[@]}" mvtec $datapath
