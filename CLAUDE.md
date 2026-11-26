# SpotLess — 캡스톤디자인2 (IC-PBL, Weflo)

이 폴더는 명지대학교 정보통신공학과 캡스톤디자인2 과제 "SpotLess"의 프로젝트 폴더입니다.
Claude Code는 이 폴더에서 작업을 시작할 때마다 이 파일을 읽고 아래 맥락을 참고하세요.

## 과제 개요

- 과제명: 비지도 학습(이상 탐지) 기반 모빌리티 기기 표면 미세 결함 자동 탐지·위치 시각화 및 모델 경량화 AI 시스템 "SpotLess"
- 연계 기업: Weflo (IC-PBL 기업연계 과제)
- 담당 교수: 안진현
- 핵심 문제: 드론·로봇 등 모빌리티 기기 표면의 흠집·래핑 불량 같은 미세 결함을, 정상 이미지만 학습하는 비지도 이상 탐지(Anomaly Detection)로 자동 탐지·시각화
- 비교 축 1: 비지도 이상 탐지 3종(Autoencoder·PatchCore·EfficientAD) vs 지도 학습 CNN(ResNet) 베이스라인
- 비교 축 2: 백본 경량화(WideResNet-50 → ResNet-18 → MobileNetV3) + PatchCore coreset 축소 + 사후 양자화(PTQ, FP32→INT8, ONNX·OpenVINO)로 서버(GPU) vs 엣지(CPU) 디바이스별 정확도-속도-크기 트레이드오프 분석
- 최종 산출물: 이미지 업로드 → 결함 판별 → 히트맵 시각화 → 기법·디바이스별 성능 비교를 보여주는 웹 대시보드(Streamlit). **라즈베리파이 실물 배포는 하지 않기로 결정(11/11)** — CPU 1스레드 측정은 "저사양 기기 근사"로 부른다

## 팀 구성 및 역할 분담

| 이름 | 학번 | 역할 |
|---|---|---|
| 정승원 (팀장) | 60211972 | AI 이상 탐지 모델 및 경량화 실험 구현, 데이터 수집·전처리, 보고서·회의록 작성 |
| 김지수 | 60211912 | 웹 대시보드(프론트, Streamlit) 구현, AI 모델 학습·평가, (여유 시) 라즈베리파이 배포·발표 |
| 문지은 | 60222461 | 결과 시각화(히트맵), 성능 비교·트레이드오프 분석, PPT 제작 |

## 개발 환경 (이미 구축 완료)

- 로컬 머신: MacBook Air (Apple Silicon)
- 에디터: VS Code, 이 폴더(`SpotLess`, 기존 `캡디2`에서 한글 경로 문제로 영문명 변경)를 워크스페이스로 사용
- conda 가상환경: `anomaly`
  - Python 3.11.16
  - torch 2.14.1 (MPS 사용 가능 — Apple GPU)
  - timm 1.0.30
  - anomalib 2.6.2
- VS Code 인터프리터: `anomaly` 환경 (`/opt/anaconda3/envs/anomaly/bin/python`)으로 설정됨
- 패키지 목록: `~/anomaly-requirements.txt`에 저장됨 (`pip install -r`로 팀원과 환경 동기화 가능)
- MPS에서 지원 안 되는 연산으로 오류가 나면 `export PYTORCH_ENABLE_MPS_FALLBACK=1` 설정하거나 `accelerator="cpu"`로 전환
- **주의 (경로 관련)**: anomalib `validate_path`가 한글이 포함된 경로를 "non-printable characters"로 오판해 `ValueError`를 던진다. 프로젝트 폴더 경로(및 상위 폴더 경로)에 한글이 들어가지 않도록 할 것 — 데스크톱 폴더명을 `캡디2`에서 `SpotLess`로 변경한 이유도 이것. 팀원 로컬 환경에서도 프로젝트를 한글 경로(예: 바탕화면 폴더명에 한글 포함) 아래 두지 말 것.

## 데이터셋 결정 사항

- 공개 데이터셋 **MVTec AD**를 1차 데이터로 사용 (Weflo 실데이터가 제공되면 추후 도메인 적응 적용)
- anomalib의 `MVTecAD` 데이터모듈 사용, 루트는 `./data/MVTec`로 지정 (첫 실행 시 자동 다운로드, 전체 약 5GB)

```python
from anomalib.data import MVTecAD
datamodule = MVTecAD(root="./data/MVTec", category="wood")
```

- **카테고리 선정**: 아직 팀 최종 확정 전 — 과제의 "흠집·래핑 불량"과 개념적으로 가장 가까운 카테고리를 정성적으로 비교하는 중 (모델 비교 실험 전 단계이므로 성능 실험이 아닌 결함 정의·표면 특성 기준으로 판단)
  - **wood** (검토 1순위, 전처리 파이프라인을 이 카테고리로 구축·검증 완료 — `src/preprocessing/augment.py`): 결함 라벨에 "scratch"가 명시돼 있어 "흠집"과 직접 매칭, 텍스처형 카테고리라 평평한 표면 질감 분석에 적합, 데이터 규모도 적당
  - **tile** (검토 2순위): glue_strip·gray_stroke 결함이 표면 코팅/필름 들뜸과 비슷해 "래핑 불량" 대응에 적합
  - metal_nut도 scratch 결함이 있으나 객체형(너트 형태+배경)이라 표면 텍스처 분석 목적과는 결이 달라 후순위
  - → 팀 회의에서 최종 확정되면 이 부분 업데이트할 것

## 전처리·증강 방침 ("질감 보존 증강" = 비파괴적 증강)

이상 탐지는 정상 패턴만 학습하므로, 증강이 과하면 오히려 인공적인 이상 패턴을 만들 수 있음에 주의. 색조/채도처럼 실제 결함 유형(예: metal_nut의 "color" 결함)과 혼동될 수 있는 증강은 피하고, 약한 기하·밝기 증강만 사용.

**중요**: anomalib 2.x에서는 Resize·Normalize를 모델의 PreProcessor가 자동으로 처리하므로, 데이터모듈에 넘기는 augmentations에는 Resize/Normalize를 넣지 않는다 (넣으면 모델 전처리와 충돌). 증강(회전·밝기 등)만 `train_augmentations`로 넘긴다.

```python
from torchvision.transforms import v2
from anomalib.data import MVTecAD

train_augmentations = v2.Compose([
    v2.RandomRotation(degrees=5),                   # 미세 회전: ±5도만
    v2.ColorJitter(brightness=0.1, contrast=0.1),    # 밝기·대비만 ±10%, 색조/채도는 변경 금지
])

datamodule = MVTecAD(
    root="./data/MVTec",
    category="wood",
    train_augmentations=train_augmentations,
    val_augmentations=None,   # 검증/평가는 원본 그대로
    test_augmentations=None,
)
```

실제 구현은 `src/preprocessing/augment.py` 참고 (get_wood_datamodule 함수).

- PatchCore는 역전파 학습 없이 사전학습 백본 특징을 그대로 추출하는 방식이라 증강의 영향이 상대적으로 작음. Autoencoder·EfficientAD는 역전파 학습을 하므로 증강이 과적합 방지에 더 중요함. 세 모델 비교의 공정성을 위해 동일한 전처리 파이프라인을 공유할 것.

## 프로젝트 폴더 구조 (권장)

```
SpotLess/
├── CLAUDE.md
├── data/
│   └── MVTec/              # anomalib이 자동 다운로드하는 원본 데이터 (카테고리별 폴더)
├── src/
│   ├── preprocessing/
│   │   └── augment.py      # 증강·전처리 함수 (정승원 담당)
│   └── models/
├── notebooks/
│   └── 01_data_exploration.ipynb   # 카테고리별 샘플 비교 (문지은 담당)
├── outputs/                 # 실험 결과, 체크포인트, 히트맵
├── configs/                 # 모델·카테고리별 설정 파일
└── requirements.txt
```

## 전체 일정 (4~15주차)

| 주차 | 내용 |
|---|---|
| 4주차 | 문제 정의, 관련 연구 조사, 개발 환경 구축 (anomalib·timm) — 완료 |
| 5주차 | 데이터셋 확보 및 전처리 파이프라인 구축 (MVTec AD, 질감 보존 증강) — 진행 중 |
| 6~7주차 | 비지도 이상 탐지 3종(AE·PatchCore·EfficientAD) 구현 및 픽셀 히트맵 생성 |
| 8주차 | 지도 학습 CNN(ResNet) 비교군 구현 |
| 9주차 | 경량화 실험 — 백본 교체(WideResNet-50/ResNet-18/MobileNetV3)·coreset 축소 |
| 10주차 | 중간 보고 — 정확도·오인식률·AUROC·추론속도·모델크기 비교 |
| 11주차 | 사후 양자화(ONNX/OpenVINO) 및 디바이스 등급별(GPU/CPU) 성능 측정 |
| 12주차 | 웹 대시보드 구현 (업로드→판정→히트맵, 디바이스 토글·성능 비교) |
| 13주차 | 대시보드 고도화, 시연 리허설, 발표 PPT 작성 시작 (라즈베리파이 배포는 하지 않음) |
| 14주차 | 시스템 통합·테스트 (Weflo 실데이터 제공 시 도메인 적응 적용) |
| 15주차 | 최종 발표 및 보고서 제출 |

회의록(위클리 레포트)은 5주차부터 매주 일요일 자정까지 팀장이 제출.

## 예상 어려움 및 해결 방안 (과제제안서 기준)

1. **불량(결함) 데이터 확보의 불확실성**: Weflo 실데이터 제공 시점·규모가 불확실 → 공개 데이터셋(MVTec AD)으로 파이프라인·평가 체계를 먼저 완성하고, 실데이터 확보 시 순차적으로 도메인 적응 적용
2. **경량화에 따른 정확도 저하 폭 예측의 어려움** → 백본 교체 → coreset 축소 → 양자화 순으로 단계적 소거법(ablation) 실험을 진행해 각 기법의 영향을 분리 분석
3. **엣지 환경 성능 측정의 한계** (실물 라즈베리파이 없이 CPU 스레드 제한으로 근사) → CPU 단일 스레드 제한 실험으로 상대적 경향 확인 (제안서에는 13주차 라즈베리파이 교차 검증이 있었으나 11/11 팀 결정으로 하지 않음)

## 참고 문헌 핵심

- MVTec AD: P. Bergmann et al., CVPR 2019
- PatchCore: K. Roth et al., CVPR 2022
- EfficientAD: K. Batzner et al., WACV 2024
- anomalib: https://github.com/open-edge-platform/anomalib
- timm: https://github.com/huggingface/pytorch-image-models
- MobileNetV3: A. Howard et al., ICCV 2019

## 코드 공유·결과 저장 방식

- 이 폴더(`SpotLess/`)가 git 저장소 루트. `data/`·`results/`·체크포인트(`*.ckpt` 등)는 `.gitignore`로 제외 — 데이터는 첫 실행 시 자동 다운로드되고, 체크포인트가 필요하면 Google Drive 등으로 따로 공유
- 패키지 목록은 `requirements.txt` (`pip install -r requirements.txt`)
- 모델별 평가 지표는 `outputs/metrics/*.json`으로 자동 저장됨 (성능 비교표는 여기서 취합)
- 보고서·PPT용 히트맵 비교 그림은 `python src/visualization/make_figures.py` → `outputs/figures/*.png` (anomalib 결과 이미지를 잘라 모으므로 재학습 불필요, git에 포함). anomalib 히트맵은 모델마다 정규화 기준이 달라 색 세기를 모델 간에 직접 비교하면 안 됨
- 학습된 PatchCore는 `python src/models/patchcore.py --ckpt <체크포인트 경로>`로 재학습 없이 평가만 할 수 있음

## 모델 비교 확장 (교수님 중간 피드백, 10/15)

- 비지도 모델에 PaDiM·WinCLIP·FastFlow·Reverse Distillation 추가 (`src/models/<모델>.py`, anomalib 클래스 그대로 사용). 공통 유틸은 `src/models/common.py` (시드 42 고정, 지표 저장)
- PaDiM은 ResNet-18 백본 (WideResNet-50은 위치별 공분산이 수 GB라 MacBook에서 불가)
- WinCLIP은 `open-clip-torch` 필요 (requirements.txt에 추가), 제로샷이라 학습 없음
- Autoencoder: anomalib에 순수 AE가 없어 `src/models/autoencoder.py`에 직접 구현 (AnomalibModule 상속이라 전처리·지표·히트맵은 다른 모델과 같은 파이프라인). MVTec AD 논문 AE 기준 구조(256×256, latent 100, L2), 히트맵 = 복원 오차. `--max-epochs` 필수 (권장 200), benchmark·transfer·tradeoff 스크립트에 등록됨
- FastFlow·RD는 anomalib에 에폭 상한이 없어 `--max-epochs` 필수. MPS 실측 FastFlow 약 32초/에폭, RD 약 100초/에폭
- 전이 검증: `src/evaluation/transfer.py` (wood 체크포인트 그대로 다른 카테고리 평가, 임계값도 wood 기준) → `outputs/metrics/<모델>_transfer_<카테고리>.json`
- 경량화 확장 스켈레톤: `src/compression/pruning.py`, `src/compression/lora.py` (LoRA는 추론 경량화가 아니라 학습·적응 비용 경량화)
- **주의**: anomalib MVTecAD 기본값은 검증셋 = 테스트셋(`val_split_mode=SAME_AS_TEST`). 모든 모델의 F1 임계값이 테스트셋으로 정해지므로 F1은 낙관적인 값이고, 검증 지표로 조기 종료를 하면 테스트 누수가 됨

## 메타러닝 few-shot 전이 (교수님 피드백, 10/25)

- 방법: RegAD(ECCV 2022) 공식 코드(MIT)를 MPS용으로 옮김 (`src/metalearning/`). 대상(tile·wood)을 뺀 MVTec 14개 카테고리로 에피소딕 메타학습, 대상별 모델 1개(K=2, 25에폭, 약 75분)를 K=2/4/8 평가에 공통 사용
- 공식 코드는 대상 테스트셋으로 최고 에폭을 고르는 테스트 누수가 있어, 여기서는 고정 에폭 최종 모델을 씀
- 비교군: 메타학습 없는 RegAD(ablation), PatchCore·PaDiM·WinCLIP K-shot. 모든 방법이 시드 0/1/2마다 같은 support K장 사용 → `outputs/metrics/metalearning_fewshot_<카테고리>_k<K>.json`
- 데이터는 224x224 캐시 `data/processed/regad_224/` (최초 1회 생성, 약 0.85GB)
- **주의**: torchmetrics AUROC/F1은 0~1 밖 점수에 sigmoid를 씌우므로, 거리 기반 점수는 min-max 정규화 후 넣을 것
- 결과 요약: 메타학습은 두 카테고리 모두 Pixel AUROC를 2~7%p 올림(tile 0.874→0.943, K=2). 단, tile은 PatchCore K-shot이 정상 2장만으로 Image AUROC 1.000이라 전체 최고는 아님
- K별 학습(11/6): K=4·8 모델을 따로 학습(`results/RegAD/<카테고리>/k4·k8`, K=4 약 2시간, K=8 약 3.5시간, `--micro-batch` 16·8)해 평가해도 K=2 모델 공용보다 나아지지 않음 (Pixel AUROC 차이 ±0.015 이내, tile Image는 오히려 하락) → K=2 모델 하나로 충분. 이제 JSON의 `regad_meta`는 K별 모델 값이고, 이전 K=2 공용 모델 값은 `regad_meta_k2model`에 보관

## 경량화 1단계: 백본 교체 × coreset 축소 (10주차 중간보고)

- `src/compression/backbone_coreset.py`: PatchCore 백본 3종(WRN-50·ResNet-18·MobileNetV3-Large) × coreset 10/5/1% → `outputs/metrics/compression_patchcore_<백본>_cs<비율>_wood.json`. 층은 해상도를 맞춰 ResNet `layer2·layer3`, MobileNetV3 `blocks.2·blocks.4`
- `src/evaluation/benchmark_models.py`: 기존 wood 체크포인트를 재학습 없이 불러와 속도(MPS·CPU 1스레드, 전처리 제외 1장 중앙값)·크기(state_dict)·FPR/FNR 측정 → `benchmark_<모델>_wood.json`. RegAD는 적응(support 특징+가우시안 추정)과 1장 추론을 나눠 잼
- 그림·표: `python src/visualization/tradeoff_figure.py` → `outputs/figures/tradeoff_wood.png`, `outputs/metrics/tradeoff_summary_wood.csv`
- coreset 선택(greedy k-center)이 학습 시간 대부분: 10%는 MPS에서 약 35분, 1%는 약 5분. **덮개를 닫으면 caffeinate로도 잠자기를 막지 못하므로** 긴 실행은 전원 연결·덮개 열기
- anomalib 체크포인트는 PyTorch 2.6+에서 `load_from_checkpoint(..., weights_only=False)`로 열어야 함 (직접 학습한 파일만)
- 결과 요약: coreset 1%로 줄여도 Image AUROC 유지(0.98~0.99). MobileNetV3가 Pixel AUROC 최고(0.949)이면서 13MB. FPR은 정상 테스트 19장뿐이라 1장 = 0.053 차이이므로 참고용

## 11주차: 경량 PatchCore few-shot · 사후 양자화 (11/11)

- few-shot: `fewshot_eval.py`에 `patchcore_mnv3_kshot`(MobileNetV3, blocks.2·4, K장 메모리 뱅크, 재학습 없음) 추가. 비교표 `python src/visualization/fewshot_patchcore_table.py` → `outputs/metrics/fewshot_patchcore_backbones.csv`. tile K=2 Image 1.000·Pixel 0.956 (WRN-50과 같음), wood는 WRN-50보다 Pixel +0.015~0.02, 메모리 뱅크 1.2~4.8MB
- 탑재 모델 제안: 경량화 PatchCore(MobileNetV3) — 정확도는 FastFlow와 0.01 안팎 차이, 재학습 없이 새 제품 적응 가능. FastFlow는 고정 제품용 대안 (팀 회의에서 확정)
- 양자화: `python src/compression/quantize.py` → `outputs/metrics/quantization_<모델>_wood.json`, 요약 `quantization_summary_wood.csv`, 변환 파일 `results/compression/quantized/`. MobileNetV3 PatchCore(coreset 1%) 체크포인트는 `results/compression/patchcore_mnv3_cs0.01_wood.ckpt`에 저장
  - **보정은 정상 학습 이미지만** 사용 (anomalib export의 INT8_PTQ는 테스트셋으로 보정해 누수). anomalib 내보내기 그래프는 점수를 0~1로 잘라 AUROC를 왜곡하므로 원점수 그래프를 직접 만듦
  - 결과(Apple Silicon CPU 1스레드): **INT8은 이 CPU에서 속도 이득이 거의 없고 크기만 줄어듦**. 그래프 전체 INT8은 FastFlow를 망가뜨림(AUROC 약 0.5) → 백본만 INT8로 해야 유지. 가장 좋은 탑재 형식은 PatchCore = ONNX Runtime FP32(54ms, 6MB, 정확도 동일), FastFlow = OpenVINO FP32(61ms) 또는 OpenVINO 백본 INT8(60ms, 19MB, 정확도 동일)
  - onnxruntime 1.31 채널별 양자화는 FastFlow LayerNorm bias에서 오류 → FastFlow만 텐서 단위
  - 필요 패키지 onnx·onnxruntime·openvino·nncf (requirements.txt에 추가)

## 대시보드 탑재: 경량 PatchCore ONNX 배포 (11/15)

- `deploy/patchcore_mnv3/` (git 포함, 약 8 MB — `.gitignore`에서 `deploy/**/*.onnx`만 예외): `score.onnx`(입력 image + memory_bank → 점수·히트맵), `embed.onnx`(image → 패치 특징), `banks/<제품>.npy`, `meta.json`(제품별 임계값·표시 범위)
- 실행 코드 `src/deploy/patchcore_onnx.py`의 `PatchCoreONNX` (onnxruntime·numpy·Pillow만, torch 불필요): `predict(사진, product)`, `register_product(이름, 정상 사진 2장 이상)`. 메모리 뱅크를 입력으로 받아 제품이 바뀌어도 ONNX 하나로 판정
- 새 제품 임계값: 정상 사진 leave-one-out 최대 점수 × 여유 계수 (결함 사진 없이 정함). 등록 0.2초
- 여유 계수 검증(12주차, `src/deploy/verify_threshold.py` → `deploy_threshold_margin.json/csv`, tile·wood × K=2·4·8 × 시드 3): AUROC는 tile 1.000/0.957, wood 0.988/0.939로 좋지만 **임계값은 제품마다 안 맞음**. tile로 고른 ×1.05가 wood에선 FPR 0.31 (wood 나뭇결 편차가 커서 정상 몇 장으로는 정상 점수 범위를 1.2~1.5배 작게 추정). → 기본값 ×1.2(두 카테고리 균형 정확도 0.93 이상, wood 결과까지 보고 정한 값)로 바꾸고, 대시보드에서 `set_margin`·`predict(threshold=...)`로 조정
- 실행 형식: `score_int8.onnx`(백본만 INT8, 1.1 MB, 47 ms, wood 0.969/0.945) — `predict(..., fmt="int8")`. INT8은 점수가 약 1.08배 높게 나와 **형식별 임계값**을 둠 (wood는 정상 학습 이미지의 INT8/FP32 점수 비율로 환산, 새 제품은 등록 때 형식별 leave-one-out). 측정값은 `meta.json`의 `formats` (`python src/deploy/patchcore_onnx.py export_int8`)
- `register_product(..., persist=False)`면 파일에 쓰지 않음 (시연 중 저장소가 바뀌지 않게). tile 정상 2장(×1.2) 검증: Image 1.000, Pixel 0.957, FPR 0.00 → `deploy_patchcore_mnv3_verify.json`
- wood 임계값 31.6은 anomalib이 테스트셋으로 정한 값이라 낙관적. 재생성: `python src/deploy/patchcore_onnx.py export` (체크포인트 `results/compression/patchcore_mnv3_cs0.01_wood.ckpt` 필요), 검증: `... verify`
- 주의: 저장소 루트 `deploy/`(배포 파일)와 `src/deploy/`(코드)는 이름이 같아, 대시보드에서는 `sys.path.insert(0, src)` 후 `from deploy.patchcore_onnx import PatchCoreONNX`로 불러온다

## 13주차: RegAD 특징 + 메모리 뱅크, metal_nut few-shot (11/22)

- `fewshot_eval.py`에 `regad_meta_bank`(RegAD 메타학습 특징 + 최근접 거리, 증강 없음), `regad_meta_bank_aug`(RegAD 증강 22배 → greedy coreset으로 같은 크기), `regad_nometa_bank` 추가. 모두 K=2 메타학습 모델 공용, 학습 없음. `--aupro`로 anomalib 비교군에 AUPRO 추가
- 결과(K=2): 위치별 가우시안 2,406 MB → 메모리 뱅크 10.7 MB. 증강 없으면 Pixel이 떨어지고(tile 0.943→0.918, wood 0.950→0.923), 증강+coreset이면 거의 회복(0.941, 0.942) 단 등록에 약 4분. 메타학습 효과는 메모리 뱅크에서 더 큼(tile Pixel 0.753→0.918). 증강+coreset은 K=8에서 회당 1시간 이상이라 K=2만 실행
- 그래도 대시보드 탑재는 경량 PatchCore 유지: tile 1.000/0.956, wood 0.986/0.936, 메모리 뱅크 1.2 MB, 등록 0.3초
- metal_nut(물체형, PatchCore만 — 기존 RegAD는 metal_nut을 메타학습에 써서 제외): MobileNetV3가 WRN-50 이상. K=2 Image 0.915±0.015·Pixel 0.967·AUPRO 0.866, K=8 0.986·0.984·0.918. 물체형은 정상 2장으로는 판별이 불안정(WRN-50 Image ±0.039) → 4장 이상 권장
- 그림 `python src/visualization/week13_figures.py` → `outputs/figures/regad_bank_k2.png`, `metal_nut_fewshot.png`. **13주차로 새 실험 종료**

## 시연용 사진 세트 (11/26)

- `python src/deploy/make_demo_set.py` → `outputs/demo_images/` (사용 순서는 그 폴더의 README.md). 배포 ONNX로 미리 판정해 정상 점수 ≤ 임계값×0.85, 결함 점수 ≥ 임계값×1.15이면서 히트맵 상위 2% 중 50% 이상이 정답 마스크 안인 MVTec 테스트 사진만 고름 (시연 선별이지 성능 평가가 아님)
- wood(기본 제품), tile(정상 2장 등록, ×1.2), metal_nut(정상 8장 등록, **×1.0**)
- metal_nut은 기본 ×1.2면 결함을 77~95% 놓침 (AUROC는 0.93~0.99로 높은데 너트 방향 차이로 정상 leave-one-out 점수가 높게 나와 임계값이 과대). ×1.0이면 정상 8장 기준 FPR 0.00·FNR 0.14~0.15. wood(×1.2 이상 필요)와 반대 방향이라 판정 기준은 제품별 조정이 필요하다는 근거

## 작업 시 참고 사항

- 코드 작성 시 위 증강 방침·폴더 구조·카테고리 결정을 기본값으로 따를 것
- 새로운 결정 사항이 생기면 이 파일에 함께 업데이트해 팀 전체가 같은 맥락을 유지하도록 할 것
