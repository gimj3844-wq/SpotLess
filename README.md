# SpotLess

정상 사진만으로 기기 표면의 미세 결함을 찾고 위치를 히트맵으로 보여 주는 경량 이상 탐지 시스템입니다.
명지대학교 정보통신공학과 캡스톤디자인2 (IC-PBL, Weflo 연계) 과제입니다.

- **대시보드**: https://spotless.streamlit.app
- **팀**: 정승원(팀장) · 김지수 · 문지은 / 지도교수 안진현

## 결과 요약

| 항목 | 내용 |
|---|---|
| 탑재 모델 | 경량 PatchCore (MobileNetV3 백본 · coreset 1% · ONNX FP32) |
| 경량화 | 243 MB → 6 MB, CPU 1스레드 359 ms → 54.5 ms, 위치 정확도(Pixel AUROC) 0.932 → 0.949 (MVTec AD wood) |
| 새 제품 적용 | 재학습 없이 정상 사진 2장 등록(약 0.3초), tile Pixel AUROC 0.956 |
| 비교 실험 | 비지도 모델 7종 + 지도 학습 ResNet-18, 메타러닝 RegAD, INT8 사후 양자화 |

CPU 속도는 MacBook Air CPU 1스레드로 측정한 "저사양 기기 근사" 값입니다.

## 폴더 구조

| 경로 | 내용 |
|---|---|
| `web/app.py` | Streamlit 대시보드 (검사 · 새 제품 등록 · 모델 결과 비교 · 연구자용 상세 분석) |
| `deploy/patchcore_mnv3/` | 탑재 패키지: ONNX 모델, 제품별 메모리 뱅크, 판정 기준 (`meta.json`) |
| `src/deploy/` | ONNX 추론·제품 등록 코드 (`patchcore_onnx.py`), 시연 사진 선별 |
| `src/models/` | 비교 모델 학습·평가 (anomalib 기반, Autoencoder는 직접 구현) |
| `src/compression/` | 백본 교체 × coreset 축소, 양자화 |
| `src/metalearning/` | RegAD few-shot 메타러닝 |
| `outputs/metrics/` | 모든 실험 지표 (JSON/CSV) |
| `outputs/figures/` | 보고서·발표용 그림 |
| `outputs/demo_images/` | 시연용 사진 세트 |

## 실행

```bash
pip install -r web/requirements.txt
streamlit run web/app.py
```

실험 재현에는 `requirements.txt`(PyTorch, anomalib 등)가 필요하며, MVTec AD 데이터는 첫 실행 때 `data/MVTec`에 자동으로 내려받습니다.

## 데이터 출처

실험과 시연에 쓴 사진은 MVTec AD 데이터셋입니다.
P. Bergmann, M. Fauser, D. Sattlegger, C. Steger, "MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection," CVPR 2019.
MVTec AD는 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 라이선스이며, 이 저장소의 MVTec 사진과 그 사진으로 만든 그림도 같은 조건(비상업적 이용, 출처 표기, 동일 조건 변경 허락)을 따릅니다.
