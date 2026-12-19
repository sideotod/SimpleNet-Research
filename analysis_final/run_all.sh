export PATH=$HOME/miniconda3/envs/simplenet/bin:$PATH
cd ~/Projects/simplenet_srs_gd/analysis_final
python score_distance_corr.py --configs base224 base288 && python score_distance_corr.py --configs gd224 gd288
