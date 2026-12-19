# SSIDAR-288 추가 실험 · Table 10

MVTec AD 15개 클래스를 각각 학습하였다. SRS+GD를 기준으로 세 변형을 하나씩 적용했다. 최종 제출 방법은 SRS+GD이다.

|실험|클래스별 폴더|실행 소스|추가 설정|
|---|---|---|---|
|GDSt|gradient_direction|code/gradient_supervision|graded_grad 0.03, tangential. 점수 기울기의 방향을 KNN 거리 증가 방향에 맞춤|
|GDS|full_gradient|code/gradient_supervision|graded_grad 0.03, sobolev. 정규화한 기울기 벡터의 제곱 오차|
|HPM|hard_probe_mining|code/hard_probe_mining|synth.py에서 hard.py 호출. 목표 점수 사분위별 상위 20%를 올림해 선택하고 과소평가만 Huber 손실에 0.25로 추가|

각 클래스의 run.started는 서버에서 사용한 경로와 인자를 담은 JSON이다. run.exit과 run.verified는 종료 상태, training.log는 전체 로그, training_stats.json은 40개 epoch의 기록이다. results.csv는 마지막 epoch에 last_ 열을 쓴다. AU-PRO는 training_stats.json의 pro를 쓴다. 원본 큐와 프로토콜은 실행 이력 보존용이며 절대 경로와 당시의 일정이 포함된다. cached.sha256과 hpm.sha256이 실행 시점의 해시다. code.sha256은 캐시 적용 전 기록이다.

## 결과 집계
by_class.csv의 경로는 제출 루트 기준이다. 15개 클래스별 마지막 epoch와 21–40 평균을 각각 동일 가중치로 평균한다. collapse는 클래스별 이전 최고 I-AUROC보다 0.05 초과 하락한 epoch 수를 합한다. summary.csv에 반올림 전 값을 기록했다. 비교군의 원자료는 루트 SOURCES.csv에서 GDr288_로 찾을 수 있다.

## 재현
Linux/WSL2, Python 3.11, torch 2.7.1, torchvision 0.22.1, CUDA 12.8. 루트 requirements.txt의 설치 순서를 따른다. 공통 소스와 datasets 모듈은 각 코드 폴더에 포함했다. MVTec AD 원본과 ImageNet 사전학습 가중치가 필요하다. seed 0, resize 329, crop 288, batch 4, 40 meta epoch × 4 GAN epoch다. 세 변형 모두 NIGHT_CACHE=1로 동결된 학습 특징과 최근접 이웃을 FP32로 캐싱했다. GDSt와 GDS는 채택한 합성 patch의 12.5%를 표본으로 뽑는다.

각 클래스의 `run.started`에 기록된 `cmd`를 해당 실험의 코드 폴더에서 실행한다. Python 실행 파일, 데이터셋 및 출력 경로를 환경에 맞게 변경한다. HPM은 별도 구현인 `code/hard_probe_mining`에서 실행한다.
