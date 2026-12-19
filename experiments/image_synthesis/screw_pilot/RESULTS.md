# Neon Auto E2/F2 Full-Pool Cyclic Normal 학습 및 최종 평가 결과 (ef_cycle/RESULTS.md)

- **작성 시각**: 2026-12-16 00:05 KST
- **실험 범위**: 단일 `screw` 클래스, `seed 0`, `288×288`, `40 epoch`, `320 steps/epoch`, `16 pairs/step`. `cd_direct` (`C_BCE`/`D_GD`)와 동일한 구조·초기화·쌍 순서·BN 패치 구성·손실식·GD 타깃을 유지하면서, 정상 손실의 나머지 50%(`x0`, `n0_h`) 소스만 **X 290장 전체(375,840패치)** 및 **High N 75장 전체(97,200패치)** 무복원 순환 풀로 교체한 **E2_BCE** vs **F2_GD** 비교.
- **원격 실행 경로**: `dlckdals@100.97.159.108:/home/dlckdals/Projects/SimpleNet_NeonAuto_1215/ef_cycle` (`tmux: neon_ef_cycle`)
- **로컬 산출물 경로**: `/Users/changmin/Desktop/projects/SimpleNet/research/discussion_20261209/SDRS/codex/neon_auto/ef_cycle`

---

## 1. 최종 평가 수치 (`screw` test, 사전 고정 평가)

### 1.1 E2_BCE vs F2_GD
| 지표 | E2_BCE (ep 21~40 평균 ± std) | F2_GD (ep 21~40 평균 ± std) | Δ (F2_GD − E2_BCE) | E2_BCE (ep 40 마지막) | F2_GD (ep 40 마지막) | Δ (ep 40) |
|---|---:|---:|---:|---:|---:|---:|
| **Pixel-AP (%)** | 33.38 ± 1.43 | **38.15 ± 0.35** | **+4.77%p** | 33.35 | **37.85** | **+4.50%p** |
| **I-AUROC (%)** | **94.04 ± 1.41** | 93.16 ± 0.50 | −0.89%p | **94.04** | 93.28 | −0.76%p |
| **AU-PRO (%)** | 80.61 ± 4.48 | **92.07 ± 0.68** | **+11.46%p** | 82.62 | **92.87** | **+10.25%p** |
| **Pixel-AUROC (%)** | 91.99 ± 2.13 | **97.07 ± 0.30** | **+5.07%p** | 92.39 | **97.36** | **+4.98%p** |

### 1.2 C/D 및 E/F 대비 비교 (ep 21~40 평균, 읽기 전용 참조)
| 조건 | 정상 `x0/n0_h` 및 배치 방식 | 손실 | Pixel-AP (%) | I-AUROC (%) | AU-PRO (%) | Pixel-AUROC (%) | `held_x_fp` (%) |
|---|---|---|---:|---:|---:|---:|---:|
| C_BCE | 동일 원본 원거리 128 고정 (16쌍/step) | BCE | 34.65 ± 0.91 | **94.53 ± 0.45** | 86.46 ± 0.96 | 93.29 ± 0.68 | 0.00 |
| D_GD | 동일 원본 원거리 128 고정 (16쌍/step) | GD | 37.92 ± 0.49 | 94.06 ± 0.46 | **92.19 ± 0.60** | **97.28 ± 0.26** | 0.03 |
| E_BCE | 전체 36×36 맵 4장=5184패치/step | BCE | 34.85 ± 1.40 | 93.91 ± 1.46 | 82.93 ± 6.14 | 91.90 ± 3.61 | 0.03 |
| F_GD | 전체 36×36 맵 4장=5184패치/step | GD | 34.66 ± 1.33 | 91.16 ± 0.98 | 79.03 ± 4.03 | 90.61 ± 1.96 | 0.18 |
| **E2_BCE** | **X290+HighN75 전체 순환 풀 (16쌍/step)** | BCE | 33.38 ± 1.43 | 94.04 ± 1.41 | 80.61 ± 4.48 | 91.99 ± 2.13 | **0.00** |
| **F2_GD** | **X290+HighN75 전체 순환 풀 (16쌍/step)** | GD | **38.15 ± 0.35** | 93.16 ± 0.50 | 92.07 ± 0.68 | 97.07 ± 0.30 | **0.00** |

- **핵심 비교 Δ (ep 21~40 평균)**:
  - **F2_GD − F_GD (E/F 전체맵 대비 회복)**: Pixel-AP **+3.49%p**, I-AUROC **+2.00%p**, AU-PRO **+13.04%p**, Pixel-AUROC **+6.46%p** (표준편차도 대폭 축소: `pro std 4.03% → 0.68%`).
  - **F2_GD − D_GD (C/D 고정 원거리 대비)**: Pixel-AP **+0.23%p** (최고치 38.15%), AU-PRO −0.12%p (ep 40에서는 92.87% > 92.16%), Pixel-AUROC −0.21%p, I-AUROC −0.90%p.
  - **E2_BCE − C_BCE**: Pixel-AP −1.27%p, I-AUROC −0.49%p, AU-PRO −5.85%p, Pixel-AUROC −1.30%p.

---

## 2. 무결성·동등성·순환 풀 커버리지 검증

| 검증 항목 | 결과 | 근거 / 해시 |
|---|---|---|
| 캐시 및 `cd_direct/bank.pt` 정합성 | 통과 | `features_565.npy` (`0..289` X, `290..364` High N, `365..564` D 제외)와 `cd_direct/bank.pt` 간 `F_D_964 / F_X_964 / F_HighN_274` max abs diff = `0.0`, `low_N_in_cache = 0` |
| C/D와의 40 epoch 동등성 | 통과 | `init_sha = 48205378f1...`, 40/40 `draws` (`ep40: dabc653cc5...`), 업데이트당 패치 구성(`n_fake`, `n_norm_x`, `n_norm_high_n`), 누적 이상 노출 수(`987,136`) 완전 일치, `n_norm_low_n = 0` |
| E2/F2 간 실제 입력 및 풀 인덱스 일치 | 통과 | 40/40 epoch `trace` (`ep40: 1ead661e6a...`) 및 `pool_hash` (`ep40: d1e48a9af0...`) 비트 단위 완전 일치 |
| X 290장 전체 풀 커버리지 (`375,840`) | 통과 | 누적 unique = **375,840 / 375,840 (100%)**, 최소 노출 **2회**, 최대 노출 **3회**, 완전 순환 **2회**, 총 추출 `987,136` |
| High N 75장 전체 풀 커버리지 (`97,200`) | 통과 | 누적 unique = **97,200 / 97,200 (100%)**, 최소 노출 **2회**, 최대 노출 **3회**, 완전 순환 **2회**, 총 추출 `280,576` |
| 종료 코드 | 통과 | `armE2.rc=0`, `armF2.rc=0`, `train_both.rc=0`, `evalE2.rc=0`, `evalF2.rc=0`, `eval_both.rc=0`, `all.rc=0` |

---

## 3. 산출물 경로
- 로컬 (`neon_auto/ef_cycle/`):
  - [STATUS.md](file:///Users/changmin/Desktop/projects/SimpleNet/research/discussion_20261209/SDRS/codex/neon_auto/ef_cycle/STATUS.md), [RESULTS.md](file:///Users/changmin/Desktop/projects/SimpleNet/research/discussion_20261209/SDRS/codex/neon_auto/ef_cycle/RESULTS.md), [report.json](file:///Users/changmin/Desktop/projects/SimpleNet/research/discussion_20261209/SDRS/codex/neon_auto/ef_cycle/report.json)
  - [E2_BCE/training.jsonl](file:///Users/changmin/Desktop/projects/SimpleNet/research/discussion_20261209/SDRS/codex/neon_auto/ef_cycle/E2_BCE/training.jsonl), [E2_BCE/metrics.jsonl](file:///Users/changmin/Desktop/projects/SimpleNet/research/discussion_20261209/SDRS/codex/neon_auto/ef_cycle/E2_BCE/metrics.jsonl)
  - [F2_GD/training.jsonl](file:///Users/changmin/Desktop/projects/SimpleNet/research/discussion_20261209/SDRS/codex/neon_auto/ef_cycle/F2_GD/training.jsonl), [F2_GD/metrics.jsonl](file:///Users/changmin/Desktop/projects/SimpleNet/research/discussion_20261209/SDRS/codex/neon_auto/ef_cycle/F2_GD/metrics.jsonl)
  - 소스: [train_arm.py](file:///Users/changmin/Desktop/projects/SimpleNet/research/discussion_20261209/SDRS/codex/neon_auto/ef_cycle/train_arm.py), [eval_arm.py](file:///Users/changmin/Desktop/projects/SimpleNet/research/discussion_20261209/SDRS/codex/neon_auto/ef_cycle/eval_arm.py)
- 원격 서버: `dlckdals@100.97.159.108:/home/dlckdals/Projects/SimpleNet_NeonAuto_1215/ef_cycle/` (`E2_BCE/21..40.pt`, `F2_GD/21..40.pt`, `*.log`, `*.rc`)

---

## 4. 비교 한계
- **원본·위치 차이**: `E2/F2`의 `x0, n0_h` 풀은 X 290장·High N 75장의 모든 1,296 위치를 순환하므로, `C/D`의 동일 원본·편집 외부 원거리 128 고정 샘플과 원본 이미지 및 공간 위치 분포(배경/전경 비율)가 다름.
- **단일 클래스·단일 시드**: `screw`, `seed 0` 1회 실행 결과이므로 다중 시드 분산 및 타 클래스 일반화는 미검증.
