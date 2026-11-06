"""
SpotLess - PatchCore (비지도 이상 탐지 3종 중 1번째) wood 카테고리 학습/평가

PatchCore는 역전파 학습 없이 사전학습 백본(기본 WideResNet-50)에서 추출한 패치 특징을
coreset으로 압축해 저장해두고, 테스트 시 최근접 이웃 거리로 이상을 판정하는 방식이다.
그래서 "학습"은 실질적으로 정상 이미지들의 특징을 메모리 뱅크에 모으는 과정이다.

전처리/증강은 src/preprocessing/augment.py의 get_wood_datamodule을 그대로 재사용해
AE·EfficientAD와 공정하게 비교할 수 있도록 한다.

실행 방법:
    conda activate anomaly
    cd SpotLess
    python src/models/patchcore.py
    python src/models/patchcore.py --ckpt results/Patchcore/MVTecAD/wood/v1/weights/lightning/model.ckpt  # 학습 없이 평가만
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from anomalib.engine import Engine
from anomalib.models import Patchcore

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # SpotLess/
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from preprocessing.augment import CATEGORY, get_wood_datamodule  # noqa: E402

RESULTS_ROOT = PROJECT_ROOT / "results"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"


def get_patchcore_model() -> Patchcore:
    """CLAUDE.md 비교 축 2의 기본 백본(WideResNet-50)을 사용하는 PatchCore 모델."""
    return Patchcore(
        backbone="wide_resnet50_2",
        layers=("layer2", "layer3"),
        pre_trained=True,
        coreset_sampling_ratio=0.1,
        num_neighbors=9,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=None,
        help="저장된 체크포인트 경로. 지정하면 coreset 구축을 건너뛰고 평가만 한다",
    )
    args = parser.parse_args()

    datamodule = get_wood_datamodule(num_workers=0)
    model = get_patchcore_model()

    accelerator = "mps" if torch.backends.mps.is_available() else "cpu"
    engine = Engine(default_root_dir=RESULTS_ROOT, accelerator=accelerator, devices=1)

    if args.ckpt is None:
        print(f"[1/2] PatchCore ({CATEGORY}) coreset 구축 중... (accelerator={accelerator})")
        engine.fit(model=model, datamodule=datamodule)
    else:
        print(f"[1/2] 체크포인트 사용, 학습 생략: {args.ckpt}")

    print("[2/2] 테스트셋 평가 중...")
    test_results = engine.test(
        model=model,
        datamodule=datamodule,
        ckpt_path=str(args.ckpt) if args.ckpt else None,
    )

    print("\n=== PatchCore 평가 결과 ===")
    for result in test_results:
        for key, value in result.items():
            print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")

    # 세션이 끊겨도 결과가 남도록 지표를 파일로 저장 (10주차 성능 비교용)
    metrics_path = METRICS_DIR / f"patchcore_{CATEGORY}.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps(
            {
                "model": "Patchcore",
                "backbone": "wide_resnet50_2",
                "coreset_sampling_ratio": 0.1,
                "category": CATEGORY,
                "accelerator": accelerator,
                "checkpoint": str(args.ckpt) if args.ckpt else None,
                "metrics": test_results[0] if test_results else {},
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"\n[saved] 평가 지표 -> {metrics_path}")

    print(f"\n완료. 체크포인트/시각화는 {RESULTS_ROOT}/Patchcore/MVTecAD/{CATEGORY}/ 아래에서 확인하세요.")


if __name__ == "__main__":
    main()

