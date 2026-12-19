# 정상 이미지 편집을 이용한 결함 합성

| 실험 | 원래 로그 명칭 | 코드 및 결과 |
|---|---|---|
| 나사 단일 클래스 예비 실험 | F2_GD | screw_pilot/train_arm.py, screw_pilot/graded_distance/metrics.jsonl. 21–40 epoch 평균 |
| 15개 클래스 자동 생성 | General15 | all_classes/generate.py, train_graded_distance.py, results.md. 마지막 epoch |
| 편집 영역 주변을 확대한 두 참조 이미지 | Zoom2 | local_crop_editing/generate_local_crops.py, train_graded_distance.py, training.log. cable, leather, transistor의 마지막 epoch |

각 행의 파일은 해당 폴더 기준이다. 원래 서버 실행 경로와 로그 안의 실험 식별자는 기록 보존을 위해 유지했다. 실행 환경에 맞게 경로를 지정해야 한다. 원본 및 생성 이미지와 가중치는 제외했다.

본문 Figure 6은 analysis_final/gen_examples.py에서 6개 클래스마다 처음 채택된 한 쌍을 비교한 결과이다. 부록 E의 그림은 별도의 진단 사례이다. diagnostic_panels의 screw.png(314, 404), pill.png(077, 012), examples_0.jpg~examples_2.jpg에서 선택한 6건과 transistor.png의 하단 두 행이 Figures A3–A6에 대응한다. 이미지 전체와 가중치는 제외하고 기존 비교판만 첨부하였다. render_paired_examples.py는 추가 시각화 도구이다.
