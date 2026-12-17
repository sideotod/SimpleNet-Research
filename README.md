# SimpleNet Baseline Reproduction (CV HW2)

![](imgs/cover.png)

**SimpleNet: A Simple Network for Image Anomaly Detection and Localization** (CVPR 2023)
*Zhikang Liu, Yiming Zhou, Yuansheng Xu, Zilei Wang*
[Paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Liu_SimpleNet_A_Simple_Network_for_Image_Anomaly_Detection_and_Localization_CVPR_2023_paper.pdf) · [Official code](https://github.com/DonaldRR/SimpleNet)

## 목적

이 레포는 Computer Vision HW2 연구 프로젝트의 **Baseline 재현용 레포**다.
SimpleNet 공식 코드를 기반으로, **원 코드의 동작은 최대한 유지**하면서 다음만 추가·수정했다.

1. 원 논문에 기재된 설정과 다른 부분을 논문에 맞게 수정했다 (Adapter bias, optimizer).
2. 보고서에 필요한 지표와 자원 사용량을 기록하는 코드를 추가했다 (Pixel AP, 학습 시간, Peak VRAM, checkpoint).
3. 현재 라이브러리 버전에서 **에러가 나는 부분만** 최소한으로 수정했다.

이후 개선 실험(GLASS 아이디어 차용, 독창적인 방법)은 이 Baseline과 **같은 split, 같은 지표**로 비교한다.

## 실험 설정

### Dataset: MVTec AD

| 항목 | 내용 |
|---|---|
| 출처 / 라이선스 | [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad), CC BY-NC-SA 4.0 |
| 구성 | 15개 클래스 (texture 5, object 10), 총 5,354장 |
| Split | 공식 split 그대로 사용. Train 3,629장(정상만) / Test 1,725장(정상 + 결함, pixel GT 포함) |
| Validation | 사용하지 않음 (논문과 동일) |
| Sampling | 하지 않음. 클래스별 전체 이미지 사용 |
| 학습 방식 | 클래스별 독립 학습 (one-class protocol) |
| 전처리 | Resize 256 → CenterCrop 224 → ImageNet mean/std 정규화. Augmentation 없음 |

### Paper vs Official GitHub

원 논문과 공식 GitHub 구현은 설정이 다르다. **기본 실험은 논문 설정** 으로 진행한다.
주 결과는 논문 설정에 epoch별 분석 기록만 더한 `run_baseline.sh`(run 이름 `baseline`)로 낸다. 학습 동작은 `run_paper.sh`와 같다.
결과가 논문 수치와 유의미하게 다르면 GitHub 설정(`run_github.sh`)으로 추가 실험해서 원인을 분석한다.

| | Paper (`run_paper.sh`) | GitHub (`run_github.sh`) |
|---|---|---|
| Resize / Crop | 256 / 224 | 329 / 288 |
| Batch size | 4 | 8 |
| Training epochs | 160 (= meta epoch 40 × gan epoch 4) | meta epoch 40 × gan epoch 4 |
| Adapter optimizer | Adam, weight decay 1e-5 | AdamW (weight decay 0.01) |
| Adapter bias | False | True |

두 스크립트 모두 Adapter는 논문 설정(Adam, bias 없음)을 쓴다. 이 두 줄은 `simplenet.py`를 직접 수정했기 때문이다 (아래 참고).

공통 하이퍼파라미터는 다음과 같다.
- Backbone: WideResNet-50 (ImageNet `IMAGENET1K_V1`), layer2 + layer3
- Feature 차원: 1536, patch size: 3
- Noise σ: 0.015
- Discriminator: 2-layer MLP (hidden 1024), margin 0.5
- Learning rate: Adapter 1e-4, Discriminator 2e-4
- Seed: 0

### run_paper와 baseline

논문 설정 학습은 두 번 돌렸고, 두 run의 결과는 같다.

| | `run_paper` | `baseline` |
|---|---|---|
| 스크립트 | `run_paper.sh` | `run_baseline.sh` (= `run_paper.sh` + `--feat_analysis`) |
| 목적 | 논문 설정 재현 (1차 실험) | 같은 재현 + epoch별 분석 기록. 이후 모든 분석의 기준 |
| 학습 동작 | 논문 설정 | 동일 (분석은 학습 난수 흐름 밖에서 실행) |
| 결과 위치 | `results/MVTecAD_Results/simplenet_mvtec_paper/run_paper/` (지표와 학습 기록만) | `.../baseline/` (지표, 평가·분석 결과, 그림) |
| 로그 | `logs/train_paper.log` | `logs/baseline.log` |
| 보고서 표의 근거 | 아니오 | 예 |

15개 클래스 모두에서 best와 last의 I-AUROC, P-AUROC, AUPRO, Pixel-AP(`results.csv`의 8개 열)가 두 run에서 정확히 같다(최대 차이 0.0, last 평균 I-AUROC 97.71, Pixel-AP 48.96). 학습 시간과 peak VRAM만 다르다. `--feat_analysis`가 분석을 추가로 실행하기 때문이다. `training_stats.json`의 history에는 `baseline`에만 `collapse`, `feature_analysis` 항목이 더 있다. 따라서 `run_paper`는 분석 코드가 학습 결과에 영향을 주지 않고, 같은 seed에서 결과가 재현된다는 근거로 남겨 둔다.

### 평가 지표

- 주 지표: **I-AUROC, P-AUROC** (논문과 비교)
- 보조 지표: **Pixel AP, AUPRO** (localization 분석)
- 효율: 학습 시간, Peak VRAM, Inference FPS / Latency (proposal 피드백에 따라 개선 방법과 함께 비교)

### Checkpoint 선택 기준

공식 코드는 매 meta epoch마다 **test set** 으로 평가하고, I-AUROC가 가장 높은 epoch를 결과로 쓴다.
이 방식은 test set으로 모델을 고르는 셈이라 결과가 낙관적으로 나올 수 있다.

그래서 이 프로젝트는 **마지막 meta epoch(`last`)를 주 결과**로 보고하고, 공식 방식(`best`)은 참고용으로 함께 기록한다.
매 epoch의 test 평가는 학습 곡선 모니터링 용도로만 쓴다.

## 코드 변경 사항

공식 코드 대비 변경점이다. 라인 번호는 현재 파일 기준이다.

### 논문 설정에 맞춘 수정 — `simplenet.py`
| 위치 | 원본 | 변경 |
|---|---|---|
| L76 | `torch.nn.Linear(_in, _out)` | `bias=False` (논문: bias 없는 FC Adapter) |
| L188 | `AdamW(..., lr*.1)` | `Adam(..., lr=lr*.1, weight_decay=1e-5)` |

### 기록 기능 추가
| 위치 | 내용 |
|---|---|
| `simplenet.py` L423 | `save_checkpoint()` 추가. `meta_epoch_010/020/030/040.pth`, `last.pth` 저장 |
| `simplenet.py` L533 | test I-AUROC 기준 best 모델을 `best.pth`로 저장 (원본은 `ckpt.pth`) |
| `simplenet.py` L437–L471 | meta epoch마다 discriminator 학습 시간, Peak VRAM 측정 (평가 시간은 제외). TensorBoard에 `train/time_sec`, `train/peak_vram_mib` 기록 |
| `simplenet.py` L489 | `training_stats.json`에 epoch별 지표, 시간, VRAM 저장 (매 epoch 갱신) |
| `simplenet.py` L382, L391, L468 | `_evaluate()`가 Pixel AP도 반환하도록 변경. TensorBoard에 `pixel-ap` 기록 |
| `metrics.py` L61 | Pixel AP 계산 추가. P-AUROC와 같은 GT 기준(`astype(int)`) 사용 |
| `main.py` L106–L149 | `results.csv`에 `pixel_ap`, `last_*` 열 추가. 클래스마다 결과를 저장하고 전체 `results.csv`도 갱신 |

### 에러 수정 (최신 라이브러리 호환)
| 위치 | 문제 | 수정 |
|---|---|---|
| `metrics.py` L96 | numpy ≥1.24에서 `np.bool`이 제거됨 | `bool` |
| `metrics.py` L95, L120–L122 | pandas 2.x에서 `DataFrame.append`가 제거됨 | list에 모은 뒤 `pd.DataFrame` |
| `simplenet.py` L409–L411 | `_evaluate()` 반환값이 4개인데 3개로 unpack | 4개로 받음 |
| `main.py` L100 | `train()` 반환값이 4개인데 3개로 unpack | 4개로 받음 |

### 분석 기능 추가 (중간 보고서용)
원본 코드는 지우지 않고, 원본 파일에는 새 코드와 연결하는 줄만 추가했다. 해당 줄에는 `# [HW2]` 주석이 붙어 있다.

| 위치 | 내용 |
|---|---|
| `simplenet.py` L25 | `import analysis` |
| `simplenet.py` L442–L444 | 학습 시작 전 붕괴 판정 변수 초기화. `--feat_analysis`일 때 분석용 feature 캐시 생성 |
| `simplenet.py` L473–L475 | **붕괴 판정**: I-AUROC가 이전 epoch까지의 최고값보다 5%p 넘게 낮으면 붕괴. `--feat_analysis`일 때 epoch별 feature 분석 실행 (학습 시간 측정이 끝난 뒤라 train time에 포함되지 않음) |
| `simplenet.py` L485–L486 | `training_stats.json` history에 `collapse`, `feature_analysis` 추가 |
| `simplenet.py` L513 | checkpoint 저장 조건에 epoch 1 추가 (`meta_epoch_001.pth`) |
| `simplenet.py` L518–L526 | 붕괴한 epoch와 그 직전 epoch를 `collapse_epoch_XXX.pth`, `collapse_epoch_XXX_prev.pth`로 저장 |
| `main.py` L40, L56, L98 | `--feat_analysis` 옵션 추가와 연결 |
| `main.py` L28 | 데이터셋 `mvtec2`(MVTec AD 2) 등록 |

새 파일:

| 파일 | 내용 |
|---|---|
| `analysis.py` | epoch별 feature 분석. 고정된 patch 집합(정상 train, 정상 test, 실제 결함, 가짜 결함)에 대해 점수 통계, patch AUROC, 최근접 거리(adapter 전/후), 가중치 변화량을 계산해 TensorBoard `fa/*`와 `training_stats.json`에 기록 |
| `evaluate.py` | 저장된 checkpoint 평가. 성능 지표는 원본 `_predict()`와 `_evaluate()`로 계산(학습 때와 같음). 효율(FPS, latency, peak VRAM), layer2/layer3 분석, PCA·t-SNE용 feature 저장 |
| `make_figures.py` | 결과를 읽어 보고서용 표와 그림 생성 (GPU 불필요) |
| `run_baseline.sh` | `run_paper.sh` + `--feat_analysis`, run 이름 `baseline` |
| `run_eval.sh` | `last` 평가(전체), `best` 평가(지표만), 붕괴 checkpoint 평가, 그림 생성 |
| `run_res288.sh` | **E4.** `run_paper.sh`에서 입력 해상도만 GitHub 설정(resize 329, crop 288 → patch 격자 36×36)으로 바꾼 학습, 이어서 `last` 평가(지표 + 효율)와 그림 생성. run 이름 `res288` |
| `datasets/mvtec2.py` | **E3.** MVTec AD 2 로더. `MVTecDataset`을 상속하고 경로와 전처리만 바꿈: test = `test_public`, mask = `test_public/ground_truth/bad/<name>_mask.png`, 이미지 전체를 `imagesize`×`imagesize`로 resize(center crop 없음, 가장자리 결함 보존, `resize` 무시). resize한 mask는 `> 0`으로 이진화. AD 2 결함은 매우 작아서(can 평균 면적 0.007%) MVTec 규칙(bilinear 후 `astype(int)`, 즉 값이 1인 픽셀만 결함)을 쓰면 결함이 사라짐(can 0/90장, fabric 36/90장만 남음) |
| `run_ad2.sh` | **E3.** `run_paper.sh`와 같은 모델·학습으로 MVTec AD 2 8개 클래스 학습(256×256, 격자 32×32), 이어서 `last` 평가(지표 + 효율, `test_public`)와 그림 생성. 결과 `results/MVTecAD2_Results/simplenet_mvtec2/baseline` |
| `run_analysis.sh` | 추가 분석 E1(`--stage_analysis`), E2(`--knn_bench`) 실행 후 그림 생성. 기존 `eval.json` 항목은 유지하고 새 항목만 더한다 |

**재현성:** `analysis.py`는 학습 쪽 난수 흐름을 건드리지 않는다. MVTec transform은 p=0이어도 torch RNG를 소비하므로, 분석은 모두 `torch.random.fork_rng` 안에서 `dataset[i]`로 이미지를 읽고 지역 생성기로만 샘플링한다. 같은 seed에서 `--feat_analysis`를 켜도 학습 수치가 끄고 돌린 것과 동일함을 확인했다.

### 그 외
- `run.sh`: `--gpu 4` → `--gpu 0`. 공식 설정 그대로이며 `run_github.sh`와 같다.
- `run_paper.sh`, `run_github.sh`: 논문 설정과 GitHub 설정 실행 스크립트를 새로 추가했다.

## 실험 환경

| 항목 | 사양 |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 Ti (16GB, Blackwell) |
| CPU | AMD Ryzen 7 9800X3D |
| OS | Windows + WSL2 (원격 접속: Tailscale) |
| Python | 3.11 |
| PyTorch | 2.7.1 + CUDA 12.8 (torchvision 0.22.1) |

원 레포는 Python 3.8 + torch 1.12 환경이다. RTX 5070 Ti(Blackwell)는 CUDA 12.8 빌드의 torch 2.7 이상이 필요하고, torch 2.7은 Python 3.9 이상만 지원해서 위 환경을 쓴다.

### 설치

```bash
conda create -n simplenet python=3.11 -y
conda activate simplenet
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

torch를 먼저 설치해야 한다. timm이 torch에 의존하기 때문에, 순서가 바뀌면 CPU용 torch가 설치될 수 있다.

설치 확인 (`sm_120` 포함, `True` 출력):
```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_arch_list())"
```

## 실행

### 데이터
MVTec AD를 받아 아래 구조로 둔다 (원본 구조 그대로).
WSL에서는 `/mnt/c` 아래가 아니라 리눅스 파일시스템(`$HOME`)에 두어야 I/O가 느려지지 않는다.

```
$HOME/datasets/MVTec_ad/
├── bottle/{train,test,ground_truth}
├── cable/...
└── ...
```

경로는 각 스크립트 첫 줄의 `datapath`에서 바꾼다.

### 학습 + 평가
```bash
bash run_baseline.sh  # 논문 설정 + epoch별 분석 기록 (주 결과, run 이름 baseline)
bash run_eval.sh      # baseline 평가 + 보고서용 표·그림
bash run_analysis.sh  # 추가 분석 E1(단계별 신호 손실, 결함 크기), E2(kNN 비용) + 그림
bash run_res288.sh    # E4: 해상도만 288로 바꾼 학습 + 평가 (run 이름 res288)
bash run_ad2.sh       # E3: MVTec AD 2 학습 + test_public 평가
bash run_paper.sh     # 논문 설정 (1차 실험, run 이름 run_paper)
bash run_github.sh    # 공식 GitHub 설정 (비교용)
```

원격 실행이라면 접속이 끊겨도 학습이 계속되도록 tmux 안에서 돌린다.
```bash
tmux new -s baseline
bash run_baseline.sh 2>&1 | tee logs/baseline.log
```

- 같은 `--run_name`으로 다시 실행하면 이전 결과를 **덮어쓴다**. 재실험할 때는 run_name을 바꾼다.

### 평가 (`evaluate.py`)
```bash
python evaluate.py --run results/MVTecAD_Results/simplenet_mvtec_paper/baseline \
    --data $HOME/datasets/MVTec_ad --ckpt last --bench --layer_analysis --feat_dump --save_seg
```

| 옵션 | 내용 |
|---|---|
| `--ckpt` | `last`, `best`, `meta_epoch_010` 등. `collapse`를 주면 모든 `collapse_epoch_*.pth`를 평가 |
| `--bench` | 학습과 같은 방식(`synchronize` + `perf_counter`, `max_memory_allocated`)으로 효율 측정. 경로 3가지: `model`(backbone→adapter→discriminator), `lean`(+ anomaly map 생성), `original`(원본 `_predict()` 그대로. 1536채널 feature map upsample 포함) |
| `--layer_analysis` | layer2 / layer3 / layer2+3(SimpleNet embedding) feature로 kNN anomaly map을 만들어 I-AUROC, P-AUROC, Pixel AP 비교. PCA→RGB 시각화 저장 |
| `--feat_dump` | PCA·t-SNE용 patch feature(adapter 전/후, 가짜 결함 포함)와 점수 저장 |
| `--save_seg` | 원본 `save_segmentation_images()` 호출 |
| `--stage_analysis` | **E1.** 같은 28×28 patch 격자를 ① backbone feature kNN, ② adapter 출력 kNN, ③ discriminator로 점수화하고, 각각 bilinear upsample만 한 지도와 Gaussian(σ=4)까지 적용한 지도를 비교해 localization 신호가 어느 단계에서 줄어드는지 측정. 결함 이미지마다 결함 면적 비율과 이미지별 Pixel AP도 기록(`stage.json`). kNN 저장소는 `--bank_per_image`개씩 샘플링 |
| `--knn_bench` | **E2.** SimpleNet backbone feature(adapter 입력)로 memory bank kNN을 만들어 저장소 크기별(`--knn_ratios`, 기본 100% / 10% / 1%, PatchCore 방식 greedy coreset) 정확도, FPS, latency, VRAM, 저장소 크기를 측정(`knn.json`). 측정 방식은 `--bench`와 같음 |
| `--dataset` | `mvtec`(기본) 또는 `mvtec2`. 결과 폴더 `models/0/<dataset>_<class>`를 읽음 |
| `--classes` | 일부 클래스만 평가 (기본: 해당 데이터셋 전체 클래스) |

### 표·그림 (`make_figures.py`)
```bash
python make_figures.py --run results/MVTecAD_Results/simplenet_mvtec_paper/baseline
```
`<run>/figures/`에 표(`results`, `efficiency`, `layer`의 csv와 md)와 그림(`epoch_auroc`, `train_dynamics`, `feature_dynamics`, `features_<class>`, `scores_<class>`)을 만든다.
E1, E2 결과가 있으면 `stage_summary`(단계별 평균), `defect_size`(결함 크기 구간별, 표와 그림), `defect_type.csv`, `knn_summary`(kNN vs SimpleNet)도 만든다.

가짜 결함의 최근접 거리(`nn_after/fake`)는 그림에서 뺐다. 가짜 결함의 원본 patch가 비교 대상에 들어 있어서 항상 noise 크기(0.015×√1536 ≈ 0.588)와 같기 때문이다.

### TensorBoard
```bash
tensorboard --logdir results --port 6006
```

기록되는 항목:
- 학습: `loss`, `p_true`, `p_fake` (iteration 단위)
- 평가: `i-auroc`, `p-auroc`, `pro`, `pixel-ap` (meta epoch 단위)
- 자원: `train/time_sec`, `train/peak_vram_mib` (meta epoch 단위)
- 분석 (`--feat_analysis`일 때, meta epoch 단위): `fa/score_mean/*`, `fa/auroc/*`, `fa/nn_after/*`, `fa/weight_change/*` 등

## 출력 구조

```
results/MVTecAD_Results/<log_group>/<run_name>/
├── results.csv                     # 전체 클래스 결과 + Mean (클래스마다 갱신)
├── eval_last.csv                   # evaluate.py 요약 (eval_best.csv, eval_collapse.csv)
├── figures/                        # make_figures.py 출력
└── models/0/mvtec_<class>/
    ├── results.csv                 # 해당 클래스 결과
    ├── training_stats.json         # epoch별 지표 / 학습 시간 / Peak VRAM / 붕괴 여부 / feature 분석
    ├── meta_epoch_001.pth, 010.pth ... 040.pth
    ├── collapse_epoch_XXX.pth      # 붕괴한 epoch
    ├── collapse_epoch_XXX_prev.pth # 그 직전 epoch
    ├── last.pth                    # 마지막 meta epoch (주 결과)
    ├── best.pth                    # test I-AUROC 최고 epoch (공식 방식, oracle 참고용)
    ├── eval_last/                  # evaluate.py 출력
    │   ├── eval.json               # 지표 + 효율
    │   ├── layer.json              # layer 분석
    │   ├── layer_vis/              # 이미지 | GT | PCA(RGB) | kNN map | SimpleNet map
    │   ├── features.npz            # PCA·t-SNE용 feature
    │   ├── stage.json              # E1 단계별 / 결함 크기별 분석
    │   ├── knn.json                # E2 kNN 정확도 / 속도 / 메모리
    │   └── output/                 # 원본 save_segmentation_images() 결과
    └── tb/                         # TensorBoard 로그
```

`results.csv`의 열:

| 열 | 의미 |
|---|---|
| `instance_auroc`, `full_pixel_auroc`, `anomaly_pixel_auroc`, `pixel_ap` | **best** epoch 기준 I-AUROC, P-AUROC, AUPRO, Pixel AP |
| `last_instance_auroc`, `last_full_pixel_auroc`, `last_anomaly_pixel_auroc`, `last_pixel_ap` | **last** epoch 기준 (주 결과) |

`anomaly_pixel_auroc`는 원 코드의 열 이름을 그대로 둔 것이고, 실제 값은 **AUPRO**다.

## 참고 사항

- GT mask는 bilinear로 resize되어 경계 픽셀이 0과 1 사이 값을 가진다. P-AUROC와 Pixel AP는 `astype(int)`를 쓰므로 **값이 1인 픽셀만** 결함으로 본다. 원 코드의 P-AUROC 기준을 따른 것이다.
- 매 meta epoch마다 test 평가(AUPRO 포함)를 해서 전체 실행 시간은 순수 학습 시간보다 길다. 보고서의 학습 시간은 평가가 빠진 `training_stats.json`의 `total_train_time_sec`을 쓴다.
- Seed와 `cudnn.deterministic=True`는 원 코드대로 고정했다. 그래도 GPU 연산 특성상 실행할 때마다 소수점 아래 자릿수가 조금 다를 수 있다.

## Citation
```
@inproceedings{liu2023simplenet,
  title={SimpleNet: A Simple Network for Image Anomaly Detection and Localization},
  author={Liu, Zhikang and Zhou, Yiming and Xu, Yuansheng and Wang, Zilei},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={20402--20411},
  year={2023}
}
```

## Acknowledgement

Thanks for great inspiration from [PatchCore](https://github.com/amazon-science/patchcore-inspection)

## 로그와 결과 위치

- `logs/`: 학습과 평가 로그. `baseline.log`(주 결과), `train_paper.log`(`run_paper`), `res288.log`, `ad2.log`, `eval.log`, `analysis.log`.
- `results/`: 지표, 설정, 학습 기록, 분석 결과(csv, json, md)만 저장소에 둔다. 체크포인트(`.pth`), TensorBoard 기록, feature 덤프(`.npz`), 이미지(`.png`)는 크기 때문에 제외했다(`.gitignore` 참고).

## License

All code within the repo is under [MIT license](https://mit-license.org/)
