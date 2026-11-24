datapath=$HOME/datasets/MVTec_ad
run=results/MVTecAD_Results/simplenet_mvtec_paper/baseline

# E1: where the localization signal is lost (+ per defect size)
# E2: memory-bank kNN accuracy / speed / memory vs bank size
python3 evaluate.py --run $run --data $datapath --ckpt last --stage_analysis --knn_bench

python3 make_figures.py --run $run
