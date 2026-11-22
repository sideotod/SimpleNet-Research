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

원 논문과 공식 GitHub 구현은 설정이 다르다. **기본 실험은 논문 설정(`run_paper.sh`)** 으로 진행한다.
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
| L75 | `torch.nn.Linear(_in, _out)` | `bias=False` (논문: bias 없는 FC Adapter) |
| L187 | `AdamW(..., lr*.1)` | `Adam(..., lr=lr*.1, weight_decay=1e-5)` |

### 기록 기능 추가
| 위치 | 내용 |
|---|---|
| `simplenet.py` L422 | `save_checkpoint()` 추가. `meta_epoch_010/020/030/040.pth`, `last.pth` 저장 |
| `simplenet.py` L514 | test I-AUROC 기준 best 모델을 `best.pth`로 저장 (원본은 `ckpt.pth`) |
| `simplenet.py` L441–L467 | meta epoch마다 discriminator 학습 시간, Peak VRAM 측정 (평가 시간은 제외). TensorBoard에 `train/time_sec`, `train/peak_vram_mib` 기록 |
| `simplenet.py` L479 | `training_stats.json`에 epoch별 지표, 시간, VRAM 저장 (매 epoch 갱신) |
| `simplenet.py` L381, L387 | `_evaluate()`가 Pixel AP도 반환하도록 변경. TensorBoard에 `pixel-ap` 기록 |
| `metrics.py` L61 | Pixel AP 계산 추가. P-AUROC와 같은 GT 기준(`astype(int)`) 사용 |
| `main.py` L103–L146 | `results.csv`에 `pixel_ap`, `last_*` 열 추가. 클래스마다 결과를 저장하고 전체 `results.csv`도 갱신 |

### 에러 수정 (최신 라이브러리 호환)
| 위치 | 문제 | 수정 |
|---|---|---|
| `metrics.py` L96 | numpy ≥1.24에서 `np.bool`이 제거됨 | `bool` |
| `metrics.py` L95, L120–L122 | pandas 2.x에서 `DataFrame.append`가 제거됨 | list에 모은 뒤 `pd.DataFrame` |
| `simplenet.py` L408–L410 | `_evaluate()` 반환값이 4개인데 3개로 unpack | 4개로 받음 |
| `main.py` L97 | `train()` 반환값이 4개인데 3개로 unpack | 4개로 받음 |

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
bash run_paper.sh     # 논문 설정 (기본 실험)
bash run_github.sh    # 공식 GitHub 설정 (비교용)
```

원격 실행이라면 접속이 끊겨도 학습이 계속되도록 tmux 안에서 돌린다.
```bash
tmux new -s baseline
bash run_paper.sh 2>&1 | tee train_paper.log
```

- 같은 `--run_name`으로 다시 실행하면 이전 결과를 **덮어쓴다**. 재실험할 때는 run_name을 바꾼다.

### TensorBoard
```bash
tensorboard --logdir results --port 6006
```

기록되는 항목:
- 학습: `loss`, `p_true`, `p_fake` (iteration 단위)
- 평가: `i-auroc`, `p-auroc`, `pro`, `pixel-ap` (meta epoch 단위)
- 자원: `train/time_sec`, `train/peak_vram_mib` (meta epoch 단위)

## 출력 구조

```
results/MVTecAD_Results/<log_group>/<run_name>/
├── results.csv                     # 전체 클래스 결과 + Mean (클래스마다 갱신)
└── models/0/mvtec_<class>/
    ├── results.csv                 # 해당 클래스 결과
    ├── training_stats.json         # epoch별 지표 / 학습 시간 / Peak VRAM
    ├── meta_epoch_010.pth ... 040.pth
    ├── last.pth                    # 마지막 meta epoch (주 결과)
    ├── best.pth                    # test I-AUROC 최고 epoch (공식 방식, 참고용)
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

## License

All code within the repo is under [MIT license](https://mit-license.org/)
