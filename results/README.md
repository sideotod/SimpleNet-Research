# 결과 파일 안내 (중간 보고서 표·그림 → 파일)

경로는 저장소 루트 기준이다. 체크포인트(`.pth`), TensorBoard 기록, feature 덤프(`.npz`), 이미지(`.png`)는 크기 때문에 저장소에 넣지 않았다. 표의 수치는 모두 아래 csv/json/md 파일에 있다.

```
results/
├── MVTecAD_Results/simplenet_mvtec_paper/
│   ├── run_paper/    1차 재현 run (지표, 학습 기록)
│   ├── baseline/     주 결과: 지표, 평가·분석, 표 파일(figures/)
│   └── res288/       입력 해상도 288 run
└── MVTecAD2_Results/simplenet_mvtec2/baseline/   MVTec AD 2 run
```

run 폴더 안의 구성은 같다.

| 파일 | 내용 |
|---|---|
| `results.csv` | 학습 중 평가한 클래스별 지표. `Mean` 행이 15클래스 평균. best와 last 열이 함께 있다 |
| `eval_last.csv`, `eval_best.csv`, `eval_collapse.csv` | `evaluate.py`가 checkpoint를 다시 평가한 지표와 효율 |
| `figures/*.md`, `figures/*.csv` | 보고서 표를 만든 요약표 (`make_figures.py`) |
| `models/0/<class>/training_stats.json` | meta epoch별 I-AUROC, P-AUROC, PRO, Pixel-AP, collapse, epoch별 feature 분석(`feature_analysis`) |
| `models/0/<class>/eval_last/*.json` | `eval.json`(지표, 효율), `stage.json`(단계별 kNN, 결함별 점수), `layer.json`(layer별 kNN) |

## 표·그림과 근거 파일

`B` = `results/MVTecAD_Results/simplenet_mvtec_paper/baseline`, `A` = `results/MVTecAD2_Results/simplenet_mvtec2/baseline`.

| 보고서 | 수치 파일 | 로그 |
|---|---|---|
| 표 2 (설정 비교) | `run_paper.sh`, `run_github.sh`, `run_baseline.sh`, `run_res288.sh`의 인자 | |
| 표 3, 부록 표 A1 (클래스별 baseline) | `B/results.csv`, `B/figures/results.md` | `logs/baseline.log` |
| 표 4 (추론 효율) | `B/figures/efficiency.md`의 `Mean` 행 | `logs/eval.log` |
| 표 5 (MVTec AD 2) | `A/results.csv`, `A/figures/results.md` | `logs/ad2.log` |
| 표 6 (단계별 분석) | `B/figures/stage_summary.md`, 클래스별 `models/0/<class>/eval_last/stage.json` | `logs/analysis.log` |
| 표 7, 부록 표 A3 (layer별 kNN) | `B/figures/layer.md`, `layer.csv` | `logs/eval.log` |
| 표 8 (해상도) | `res288/results.csv`의 `Mean` 행과 `B/results.csv` | `logs/res288.log`, `logs/baseline.log` |
| 표 10 (AD 2 단계별) | `A/figures/stage_summary.md` | 없음 (아래 참고) |
| 부록 표 A2 (memory bank 크기) | `B/figures/knn_summary.md`, `knn.csv` | `logs/analysis.log` |
| 부록 표 A4 (AD 2 결함 면적별) | `A/figures/defect_size.md` | 없음 (아래 참고) |
| 그림 4, A1 (epoch별 I-AUROC) | `models/0/<class>/training_stats.json`의 `history[*].i_auroc` | `logs/baseline.log` |
| 그림 5 (결함 면적별 Pixel-AP) | `B/figures/defect_size.md`, `defect_size.csv` | `logs/analysis.log` |
| 그림 9 (loss, p_true, p_fake) | `training_stats.json`의 `history[*].feature_analysis`(`p_true`, `p_fake`), epoch별 loss는 학습 로그 | `logs/baseline.log` |
| 그림 10 (지표·가중치 변화량) | `training_stats.json`의 `history[*].feature_analysis` | `logs/baseline.log` |
| 같은 설정 재현성 | `run_paper/results.csv`와 `B/results.csv`의 지표 열이 같다 | `logs/train_paper.log` |

정성 결과 그림(그림 2, 3, 6, 7, 8, 11, A2, A3)은 이미지이므로 저장소에 없고, 근거 checkpoint와 feature 덤프도 포함하지 않았다.

## 로그가 없는 부분

- MVTec AD 2의 단계별 분석(표 10, A4, 그림 11, A3)은 `A/models/0/<class>/eval_last/stage.json`과 `layer.json`만 있고, 이를 만든 실행의 로그가 없다. 이 파일들은 `logs/ad2.log`보다 나중에 생성되었다.
