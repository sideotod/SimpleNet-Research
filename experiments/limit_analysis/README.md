# 한계 분석 예비 실험 (중간 보고서 5장)

SimpleNet의 학습 불안정성과 localization 한계를 확인하기 위한 예비 실험이다. 합성 이상을 Gaussian noise에서 gradient ascent(GAS)로 바꾸는 실험, loss를 truncated L1에서 BCE로 바꾸는 실험, noise 크기 σ 실험, 크기를 맞춘 Gaussian 대조(Matched-Gaussian)가 들어 있다. 대상은 screw, grid, cable, bottle 4개 클래스이고 입력은 baseline과 같은 224다. 최종 방법(SRS+GD)과는 별개의 실험이다.

## 폴더 구성

| 경로 | 내용 |
|---|---|
| `experiments/limit_analysis/code/` | 이 실험을 돌린 코드 그대로(`main.py`, `simplenet.py`, `synth.py`, `metrics.py`, `evaluate.py`, `synthetic_feature_analysis.py`). 루트 파일과의 차이는 `[HW2]` 옵션과 표준 AU-PRO(`--standard_aupro`) 추가뿐이고 기본값에서는 baseline과 같이 동작한다. `source_sha256.txt`는 실험 당시 기록한 해시이며 `code/`의 파일과 일치한다 |
| `experiments/limit_analysis/run_ablation.sh` | 4가지 조합(base, bce, gas, gas_bce)과 추가 설정(σ 등) 실행 스크립트 |
| `experiments/limit_analysis/run_remaining_experiments.sh` | σ=0.030, Matched-Gaussian, seed 1·2 반복, 해상도 비교 평가, 표준 AU-PRO 평가, 합성 feature 분석, 요약표 생성 |
| `experiments/limit_analysis/summarize_ablation.py` | `summary.md`와 `epochs.csv` 생성 |
| `experiments/limit_analysis/environment.txt` | 실험 환경(패키지 버전, GPU, 코드 기반 커밋) |
| `logs/limit_analysis/` | 학습·평가 로그. 학습 로그 첫 줄에 실행 명령이 기록되어 있다 |
| `results/MVTecAD_Results/simplenet_mvtec_ablation/` | 실험별 결과. `summary.md`(요약표), `epochs.csv`(epoch별 I-AUROC), `<run>/results.csv`, `<run>/models/0/<class>/{training_stats.json, eval_last/*.json}` |
| `results/MVTecAD_Results/simplenet_mvtec_analysis/` | `resolution_224`, `resolution_288`(해상도·scoring 방식 비교)와 `synthetic_features/`(합성 feature 분석, json과 png) |

다시 돌리려면 `code/`의 `.py` 파일을 저장소 루트에 복사한 뒤 스크립트를 루트에서 실행한다. 스크립트 안의 서버 경로(`$HOME/Projects/...`)는 실험 당시 값 그대로다.

```bash
cp experiments/limit_analysis/code/*.py .
bash experiments/limit_analysis/run_ablation.sh main
```

## 중간 보고서 표·그림과 근거 파일

run 이름: `base`(Gaussian + L1), `bce`, `gas`, `gas_bce`, `matched_gaussian`, `noise_sigma_0_005`, `noise_sigma_0_030`. σ=0.015인 `base`의 최종 평가(표준 AU-PRO 포함)는 `simplenet_mvtec_analysis/resolution_224`에 있다.

AU-PRO는 두 가지다. `summary.md`의 `legacy PRO`와 부록 표의 "AUPRO (Official)"는 원본 `compute_pro`(원본 코드의 지표)이고, 본문 표 9, 11, 13의 AU-PRO는 FPR 0.30까지 적분한 표준 AU-PRO다(`eval_last/eval.json`의 `aupro_030_standard`).

| 보고서 | 내용 | 수치 파일 | 로그 |
|---|---|---|---|
| 표 9, A6 | screw의 σ 민감도 | `simplenet_mvtec_ablation/summary.md`(σ 행), `epochs.csv`, 표준 AU-PRO는 `noise_sigma_*/models/0/mvtec_screw/eval_last/eval.json`과 `resolution_224/models/0/mvtec_screw/eval_last/eval.json`(σ=0.015) | `logs/limit_analysis/noise_sigma_0_005.log`, `noise_sigma_0_030.log`, 평가는 `remaining_experiments.log` |
| 표 11, A7 | 2×2 ablation | `summary.md`, `epochs.csv`, 표준 AU-PRO는 `bce/`, `gas/`, `gas_bce/`와 `resolution_224/`(base)의 `eval_last/eval.json`, adapter kNN은 `eval_last/stage.json` | `bce.log`, `gas.log`, `gas_bce.log`, 평가는 `remaining_experiments.log` |
| 표 12 | 결함 면적별 Pixel-AP | `summary.md`의 "Per defect size" 절, 원자료는 `<run>/models/0/<class>/eval_last/stage.json`의 `per_image` | 표 11과 같음 |
| 그림 12 | meta epoch별 test I-AUROC | `<run>/models/0/<class>/training_stats.json`의 `history` | 표 11과 같음 |
| 표 13 | Matched-Gaussian 대조 | `summary.md`, 표준 AU-PRO는 `matched_gaussian/`, `gas/`, `resolution_224/`의 `eval_last/eval.json` | `matched_gaussian.log`, `gas.log` |
| 표 A5 | 224/288, scoring 방식별 | `simplenet_mvtec_analysis/resolution_224/eval_last.csv`, `resolution_288/eval_last.csv` | `remaining_experiments.log`의 `resolution_224`, `resolution_288` 평가 구간 |
| 4.3 gradient·업데이트 크기 (screw, 94.06% → 47.28%) | 학습 중 gradient와 weight 업데이트 기록 | `baseline_seed_0_instrumented/models/0/mvtec_screw/training_stats.json`의 `history[*].train_stats`(같은 학습이라 `base`와 I-AUROC 궤적이 같다) | `baseline_seed_0_instrumented.log` |

`baseline_seed_1`, `baseline_seed_2`, `gas_bce_seed_1`, `gas_bce_seed_2`(seed 반복)와 `simplenet_mvtec_analysis/synthetic_features/`(`logs/limit_analysis/synthetic_feature_*.log`, `remaining_experiments.log`)는 중간 보고서에 인용되지 않은 보조 실험이다. feature 덤프(`features_and_scores.npz`)는 크기 때문에 저장소에 넣지 않았다.

## 로그가 없는 부분

- `base` run(4클래스 baseline)의 학습 로그와 그 stage 평가 출력은 서버에 남아 있지 않다. 결과 파일(`simplenet_mvtec_ablation/base/`)은 있고, 같은 클래스의 `simplenet_mvtec_paper/baseline` run과 40 epoch의 I-AUROC·Pixel-AP가 모두 일치한다. 같은 학습의 로그는 `logs/baseline.log`다.
