datapath=$HOME/datasets/MVTec_ad2/mvtec_ad_2
datasets=('can' 'fabric' 'fruit_jelly' 'rice' 'sheet_metal' 'vial' 'wallplugs' 'walnuts')
dataset_flags=($(for dataset in "${datasets[@]}"; do echo '-d '"${dataset}"; done))
run=results/MVTecAD2_Results/simplenet_mvtec2/baseline

# E3: same model / training as run_paper.sh on MVTec AD 2.
#     Whole image resized to 256x256 (no center crop), evaluated on test_public.
python3 main.py \
--gpu 0 \
--seed 0 \
--log_group simplenet_mvtec2 \
--log_project MVTecAD2_Results \
--results_path results \
--run_name baseline \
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
--imagesize 256 "${dataset_flags[@]}" mvtec2 $datapath

# last checkpoint: metrics + efficiency
python3 evaluate.py --run $run --data $datapath --dataset mvtec2 --ckpt last --bench --imagesize 256
python3 make_figures.py --run $run
