# wood 모델 예측 시각화 자료

각 모델 폴더에는 wood 카테고리의 대표 예시 이미지가 결함 유형별로 한 장씩 들어 있습니다. 같은 파일명(`000.png`)으로 모델 결과를 비교할 수 있습니다.

## 폴더 구성

- `patchcore/`: PatchCore 결과
- `efficientad/`: EfficientAD 결과 (1,000 steps)
- `padim/`: PaDiM 결과
- `fastflow/`: FastFlow 결과 (1에폭 예비 실행)

각 이미지는 원본 이미지, 정답 마스크, 이상 히트맵, 예측 마스크 순서로 구성됩니다. EfficientAD는 1,000스텝 결과이며 FastFlow는 1에폭 예비 실행 결과이므로, 정식 학습 결과와 구분해서 참고해 주세요.
