# SSIDAR 실험 자료 안내

보고서의 표와 그림별 근거 파일 경로는 최종 보고서 Appendix A에 정리했다. 아래 표는 같은 내용을 실행 이름과 선택 기준까지 포함해 설명한다. 표와 절 번호는 최종 보고서 기준이다.

## 수치 확인

[SOURCES.csv](SOURCES.csv)의 file과 log는 각각 원본 결과와 실행 로그의 상대 경로이다. I, P, PRO, AP는 training_stats.json의 history 마지막 행에서 i_auroc, p_auroc, pro, pixel_ap를 읽어 100을 곱한 값이다. AP21_40은 마지막 20개 epoch의 평균이다. collapse는 I-AUROC가 이전 최고치보다 0.05를 초과해 낮아진 epoch를 센다. 클래스 평균은 반올림 전 값의 산술평균이며 collapse는 합산한다. 학습 시간은 train_time_sec 합계, 메모리는 peak_train_vram_mib 최댓값이다.

| 보고서 | 파일과 선택 기준 |
|---|---|
| Figure 1, Tables 1, 6, A1, §4.2 | SOURCES.csv에서 AD 1의 baseline(224), res288, GD_*, GDr288_* 순서. run_paper는 동일 지표 확인용으로 중복 집계하지 않는다. 논문 인용 수치는 참고문헌 [1] 참조 |
| Table 2, 작은 결함 분석 | results/MVTecAD_Results/simplenet_mvtec_paper/baseline/figures/stage_summary.md 및 defect_size.csv |
| Tables 3, 4, Figure 3 | results/MVTecAD_Results/simplenet_mvtec_ablation/summary.md 및 epochs.csv, logs/limit_analysis/, experiments/limit_analysis/ |
| Tables 7, 8, §4.4 | SOURCES.csv의 S0(SRS+hinge), SG(무작위 방향), GD(SSIDAR). Table 7은 screw와 grid, Table 8은 15개 클래스 평균이다. GDshuf_screw, GA_screw, GDdense_screw는 보고서에서 제외한 GD 목표값 변형 실행이다. S0 로그에서 중복 지정된 dsc_loss는 마지막 l1을 사용한다. |
| §4.5 | analysis_final/knn288.json의 overall.backbone_knn_smooth와 GDr288_* |
| Table 9, A2, §4.6, §4.7 | analysis_final/score_distance_corr.csv, analysis_final/hyp_check.jsonl 및 hyp_agg.py, hyp_agg2.py |
| Table 11, §4.10 | results/efficiency_bench/<설정>/eval_last.csv와 <설정>/models/0/mvtec_<class>/eval_last/eval.json (base224, ss224, base288, ss288 = SimpleNet과 SSIDAR, 입력 224와 288; 표의 FPS, 지연 시간, 추론 VRAM은 lean 항목), results/efficiency_bench/run.sh, run.log. 학습 시간과 학습 VRAM은 SOURCES.csv, KNN 값은 results/MVTecAD_Results/simplenet_mvtec_paper/baseline/figures/knn_summary.md와 efficiency.md |
| Figures 5, A1, A2 | analysis_final/qual_maps.py, qual_compose_all.py. 정성 예시는 보고서에 수록 |
| §4.8, Figure 6, Table 12 | experiments/image_synthesis/ 아래 screw_pilot/graded_distance/metrics.jsonl, all_classes/results.md, local_crop_editing/training.log, analysis_final/gen_examples.py |
| Table 10, §4.9 | experiments/gd_extensions/summary.csv, by_class.csv 및 README.md. 기준 15개와 추가 45개 실행의 경로는 by_class.csv의 history, log, command 열에 있다. |
| Figure 2 | results/MVTecAD_Results/simplenet_mvtec_analysis/synthetic_features/baseline_screw/summary.json 및 score_distribution.png |
| Figures A3–A6 | experiments/image_synthesis/diagnostic_panels/의 정성 진단 사례 |
| Table A3 | SOURCES.csv의 MVTecAD2_Results 두 그룹. results/MVTecAD2_Results/simplenet_mvtec2/baseline/results.csv 및 results/MVTecAD2_Results/srs_gd_mvtec2/GD_*/results.csv |

## 실험 재현

루트 코드는 기존 SimpleNet 재현용이다. methods/ssidar는 AD 1 최종 방법과 S0, GA, GDdense, GDshuf에 사용한 서버 코드이며 methods/random_direction_control은 SG, methods/mvtec_ad2는 AD 2, experiments/image_synthesis/all_classes와 experiments/image_synthesis/local_crop_editing은 이미지 합성 탐색 코드다. 각 실험의 소스 루트에서 실행한다. 원래 서버의 절대 경로는 실행 환경에 맞게 변경한다. 진행용 큐 스크립트를 일괄 실행할 필요는 없다.

각 로그의 Command line arguments 행에 기록한 main.py 인자를 사용한다. 데이터셋 경로를 로컬 경로로, --results_path를 비어 있는 별도 출력 경로로 바꾼다. 예를 들어 logs/final/GDr288_screw.log는 methods/ssidar에서 실행한다. AD 2는 methods/mvtec_ad2/commands/에 원래 명령이 있으며 NIGHT_CACHE=1을 설정했다. 로그와 결과는 제출 구조에 맞게 재배치하였다. 데이터셋, 추출 특징, 학습 가중치는 포함하지 않는다.
