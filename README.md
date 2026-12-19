# SSIDAR — 산업 이미지의 이상 탐지와 결함 위치 추정

[SimpleNet (CVPR 2023)](https://github.com/DonaldRR/SimpleNet)을 MVTec AD에서 재현하고, 합성 이상을 만드는 방식과 판별기의 학습 목표를 변경했다. SRS는 정상 패치와 다른 정상 이미지의 최근접 패치 사이의 차이를 이용해 합성 이상을 만든다. GD는 합성 이상과 정상 패치 집합 사이의 거리에 따라 목표 점수를 정한다. 추론 구조는 SimpleNet과 같다.

## 주요 결과

MVTec AD 15개 클래스 평균이며, 입력 해상도 288×288, seed 0, 마지막 epoch 기준이다. 단위는 %이다.

| 방법 | I-AUROC | P-AUROC | AU-PRO | Pixel-AP |
|---|---:|---:|---:|---:|
| SimpleNet | 98.21 | 97.12 | 89.99 | 52.89 |
| SSIDAR (SRS+GD) | 98.73 | 98.09 | 92.51 | 57.52 |

## 실험 코드

| 실험 | 경로 |
|---|---|
| SimpleNet 재현 | `main.py`, `simplenet.py`, `run_baseline.sh`, `run_res288.sh` |
| SSIDAR | `methods/ssidar/synth.py`, `methods/ssidar/simplenet.py`, `methods/ssidar/main.py` |
| 무작위 잔차 방향 대조 실험 | `methods/random_direction_control/` |
| GDSt, GDS, HPM | `experiments/gd_extensions/` |
| 이미지 편집을 통한 결함 합성 | `experiments/image_synthesis/` |
| MVTec AD 2 | `methods/mvtec_ad2/` |
| 한계 분석 및 결과 시각화 | `experiments/limit_analysis/`, `analysis_final/` |

### 디렉터리 구조

주요 실행 파일과 실험별 폴더를 아래에 표시했다.

```text
.
├── main.py, simplenet.py            # SimpleNet 재현
├── run_baseline.sh, run_res288.sh   # 입력 224, 288
├── requirements.txt
├── datasets/                        # 데이터 로더
├── methods/
│   ├── ssidar/                      # 최종 방법 (SRS + GD)
│   │   ├── main.py
│   │   ├── synth.py                 # 잔차 합성 및 거리 기반 손실
│   │   └── simplenet.py             # 학습과 추론
│   ├── random_direction_control/
│   └── mvtec_ad2/                   # 추가 데이터셋 평가
├── experiments/
│   ├── limit_analysis/
│   ├── image_synthesis/
│   └── gd_extensions/
│       ├── code/
│       ├── gradient_direction/      # GDSt
│       ├── full_gradient/           # GDS
│       └── hard_probe_mining/       # HPM
├── analysis_final/
├── logs/
│   ├── baseline.log, res288.log
│   ├── final/
│   └── ad2_final/
├── results/
│   ├── MVTecAD_Results/
│   └── MVTecAD2_Results/
├── SOURCES.csv
└── SOURCES.md
```

## 실행 환경과 설정

Python 3.11, PyTorch 2.7.1, torchvision 0.22.1, CUDA 12.8을 사용했다. 설치 순서는 `requirements.txt`에 정리했다. 데이터셋과 사전 학습 가중치는 별도로 준비한다.

SimpleNet은 루트에서, SSIDAR는 `methods/ssidar/`에서 실행한다. SSIDAR의 주요 옵션은 `--synth_mode srs --srs_iso_frac 0 --dsc_loss graded --graded_target dist`이다. 클래스별 전체 인자는 `logs/final/GD_<class>.log`(224)와 `logs/final/GDr288_<class>.log`(288)의 첫 줄에 기록했다. 실행 전 데이터셋 경로와 결과 저장 경로를 변경한다.

## 결과 출처

보고서의 표와 그림별 근거 파일 경로는 보고서 Appendix A(Table A1)와 [SOURCES.md](SOURCES.md)에 정리했다. [SOURCES.csv](SOURCES.csv)는 클래스별 결과와 학습 로그를 연결한다. 추가 실험의 결과는 [by_class.csv](experiments/gd_extensions/by_class.csv)와 [summary.csv](experiments/gd_extensions/summary.csv)에 있다.
