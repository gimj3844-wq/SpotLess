"""
SpotLess - EfficientAD (비지도 이상 탐지 3종 중 2번째) wood 카테고리 학습/평가

EfficientAD는 student-teacher 구조로, 사전학습된 teacher의 특징을 student가
모방하도록 역전파로 학습한다 (PatchCore와 달리 실제 학습이 일어남). 논문 설계상
- train_batch_size는 반드시 1 (anomalib 구현 제약)
- 보조 자연 이미지셋(ImageNette)을 매 스텝 함께 사용해 student가 teacher를
  "통째로 베끼는" 것을 막는 정규화(penalty loss)를 건다
- 사전학습 teacher 가중치 + ImageNette 데이터셋을 최초 1회 자동 다운로드한다
  (teacher 가중치: GitHub 릴리즈, ImageNette: fast.ai S3, 총 약 1.5GB)

전처리/증강은 src/preprocessing/augment.py의 get_wood_datamodule을 재사용하되,
train_batch_size만 1로 덮어쓴다 (train_augmentations에 Normalize가 없어야 하는데,
augment.py는 이미 Resize/Normalize를 넣지 않는 방침이라 그대로 호환된다).

실행 방법:
    conda activate anomaly
    cd SpotLess
    python src/models/efficientad.py --max-steps 1000   # 빠른 검증용 (기본값)
    python src/models/efficientad.py --max-steps 70000  # 논문 기준 전체 학습 (매우 오래 걸림)
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from anomalib.engine import Engine
from anomalib.models import EfficientAd

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # SpotLess/
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from preprocessing.augment import CATEGORY, get_wood_datamodule  # noqa: E402

RESULTS_ROOT = PROJECT_ROOT / "results"
IMAGENETTE_DIR = PROJECT_ROOT / "data" / "imagenette"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"


def get_efficientad_datamodule():
    """EfficientAD는 anomalib 구현상 train_batch_size=1을 강제한다."""
    datamodule = get_wood_datamodule(train_batch_size=1, eval_batch_size=32, num_workers=0)
    return datamodule


def get_efficientad_model() -> EfficientAd:
    return EfficientAd(
        imagenet_dir=IMAGENETTE_DIR,
        model_size="small",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--max-steps",
        type=int,
        default=1000,
        help="학습 스텝 수 (논문 기준 70000, 기본값 1000은 빠른 파이프라인 검증용)",
    )
    args = parser.parse_args()

    datamodule = get_efficientad_datamodule()
    model = get_efficientad_model()

    accelerator = "mps" if torch.backends.mps.is_available() else "cpu"
    engine = Engine(
        default_root_dir=RESULTS_ROOT,
        accelerator=accelerator,
        devices=1,
        max_steps=args.max_steps,
    )

    print(
        f"[1/2] EfficientAD ({CATEGORY}) 학습 중... "
        f"(accelerator={accelerator}, max_steps={args.max_steps})"
    )
    engine.fit(model=model, datamodule=datamodule)

    print("[2/2] 테스트셋 평가 중...")
    test_results = engine.test(model=model, datamodule=datamodule)

    print("\n=== EfficientAD 평가 결과 ===")
    for result in test_results:
        for key, value in result.items():
            print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")

    # 세션이 끊겨도 결과가 남도록 지표를 파일로 저장 (10주차 성능 비교용)
    metrics_path = METRICS_DIR / f"efficientad_{CATEGORY}_steps{args.max_steps}.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps(
            {
                "model": "EfficientAd",
                "model_size": "small",
                "category": CATEGORY,
                "max_steps": args.max_steps,
                "accelerator": accelerator,
                "metrics": test_results[0] if test_results else {},
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"\n[saved] 평가 지표 -> {metrics_path}")

    print(f"\n완료. 체크포인트/시각화는 {RESULTS_ROOT}/EfficientAd/MVTecAD/{CATEGORY}/ 아래에서 확인하세요.")


if __name__ == "__main__":
    main()

