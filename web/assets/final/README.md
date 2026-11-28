# 대시보드용 최종 모델 히트맵 (wood)

`python src/visualization/dashboard_heatmaps.py`로 만든 폴더. 최종 학습 모델 7종의 wood 결과 이미지를
결함 유형(color·combined·hole·liquid·scratch·good)마다 2장(000·001)씩 모았다.

- 구조: `final/<모델>/wood/<결함 유형>/<번호>.png` (기존 `web/assets/fastflow/wood/...`와 같은 구조)
- 모델 폴더: fastflow, patchcore, padim, winclip, efficientad, reverse_distillation, autoencoder
- 이미지 한 장 = 원본 | 정답 마스크 | 이상 히트맵 | 예측 마스크 (1024×256)
- `manifest.json`: 모델 표시 이름, 학습 설정, wood Image·Pixel AUROC, 원본 결과 폴더
- 기존 `web/assets/fastflow`(1에폭 예비 실행)·`padim`(10/18 CPU 예비 실행)을 대신할 최종본.
  PatchCore·EfficientAD도 여기 있으므로 `results/`나 OneDrive 경로 없이 어느 PC에서나 보인다.
- 히트맵 색 세기는 모델마다 정규화 기준이 달라 모델끼리 직접 비교하지 않는다.

대시보드 연결 예시:

```python
FINAL_ASSETS = PROJECT_ROOT / "web" / "assets" / "final"
manifest = json.loads((FINAL_ASSETS / "manifest.json").read_text(encoding="utf-8"))
for m in manifest["models"]:
    image_path = FINAL_ASSETS / m["folder"] / "wood" / defect / sample_name   # defect, sample_name = 선택값
```
